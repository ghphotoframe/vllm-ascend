### 修改目的与实现

本 PR 支持在昇腾 A2、A3 上运行 **Ling-3.0-flash BF16**、**Ling-3.1-flash W4A8** 和 **Ling-3.2-flash W4A8**。

三个模型都在连续几层 Kimi Delta Attention（KDA）之后接一层多头潜在注意力（MLA）。昇腾插件复用上游百灵模型的投影、门控和投机验证分组逻辑。

**★ 标出本次改动。** 图中的张量形状均为 TP=8 时的单卡形状。文件路径相对于 `vllm_ascend/`。

<details>

#### 返回各头的注意力结果，供百灵做逐头门控
常见MLA逻辑
```text
VLLM
  └── BailingMoeV3MLAAttention.forward
    └── backend_mla_impl(完成所有MLA操作，包括o_proj，返回完整的hidden_state)
```
百灵在mla的逻辑是attn->gate（逐头）->dense，当前下游实现还不支持mla中的gate操作，上游已经新增了`skip_o_proj` 跳过mla的o_proj操作，因此上游调用逻辑是mla_attn（skip o_proj）->gate->dense，
```text
VLLM
  └── BailingMoeV3MLAAttention.forward
    └── backend_mla_impl(★ 这里需要skip o_proj，并按head返回hidden_size)
    ├── g_proj → sigmoid → gate
    └── self.dense（百灵的输出投影）→ [5,4096]
```
因此ascend侧需要跳过o_proj并且返回hidden_size要按照head调整，。本PR`ops/mla.py` 将上游传入的 `skip_o_proj=True` 传给 `attention/mla_v1.py`，跳过 MLA 内部的输出投影。

以 Ling-3.1-flash 为例，每卡 8 个头，每头 128 列。假设本批有 5 个 token。

```text
BailingMoeV3MLAAttention.forward
    │ hidden_states [5,4096]，skip_o_proj=True
    ↓
AscendMultiHeadLatentAttention.forward
    └── ★ 分配 output [5,1024] → mla_forward(skip_o_proj=True)
            ↓
        AscendMLAImpl.forward
            ├── ★ o_proj_input = output.zero_()
            ├── 将注意力结果直接写入 output [5,1024]
            └── ★ 跳过 MLA 内部的 o_proj，返回本卡各头的结果
                    ↓
上游百灵
    ├── g_proj → sigmoid → gate [5,8]
    ├── reshape 后逐头相乘 → [5,8,128] × [5,8,1]
    ├── reshape → [5,1024]
    └── self.dense（百灵的输出投影）→ [5,4096]
```

默认值仍为 `skip_o_proj=False`。沿用默认值的模型保持原有输出形状和后端调用方式，共用该算子的 SFA 后端也不受影响。

#### 只写回本批 token 对应的 KV Cache 行

Ling-3.0-flash 用一次 `q_proj` 直接算出 Q（H->q_proj->Q），不满足 ProLog V3 对两段式 Q 投影的要求(H->q_a_proj->q_a_layernorm->q_b_proj)。不走ProLog V3算子的话，在普通路径中，将整层 KV Cache 的非连续张量传给 `npu_kv_rmsnorm_rope_cache`，可能触发整层缓存复制。本次复用 [#18845](https://github.com/vllm-project/vllm-ascend/pull/18845) 提供的连续临时空间，先写入本批的 KV，再按目标行号写回原缓存，保留原有内存排布。

假设本批两个 decode token 要写入的目标行是 `slots=[129,384]`。prefill 也复用这套写入逻辑。

```text
process_weights_after_loading()
    └── _prepare_strided_kv_workspace()
        └── ★ _needs_hybrid_kv_workspace() → 分配连续临时空间

分配 KV Cache
    └── ★ supports_strided_mla_writer() → 检查临时空间是否可用

_mla_preprocess() → mla_preprocess_decode() → exec_kv_decode()
    ├── ★ _should_use_strided_kv_writer()
    │   └── ★ _has_regular_kv_workspace() 且 KV Cache 张量不连续
    └── _exec_strided_kv_writer()
        ├── npu_kv_rmsnorm_rope_cache → 临时空间第 [0,1] 行
        └── reshape_and_cache → 原缓存 slots [129,384]
```

新增的临时空间仅用于混合模型中加载权重时就能确定无法使用 ProLog V3 写入的 MLA 层。还增加了需满足 PCP=DCP=1、启用 MLA RoPE、使用 BF16 且未启用 NZ 缓存格式，防止条件放的过宽。（主要是蚂蚁的医疗客户还在使用ling-3.0-flash-bf16版本，要求支持）

#### 主模型和草稿模型按图文坐标计算旋转位置编码

`prepare_attn()` 构建 MLA 元数据时只有一维position，调用`get_cos_and_sin_mla(position)`查找cos/sin。Ling-3.2-flash需要使用时间、高度、宽度三个坐标通过上游自定义的`select_cos_sin(3d_position)`查找旋转所需的 cos/sin，但是三维坐标要到 `model_states.prepare_inputs()` 才能拿到，因此在`prepare_attn()` 识别新增变量`model_writes_cos_sin`，表示由模型自己写cos/sin，`model_writes_cos_sin=True`则跳过框架的一维的cos/sin获取。`models/__init__.py` 注册 `models/bailing_moe_v3.py` 中的图文模型子类，由它的 model_states子类负责在 `model_states.prepare_inputs()`阶段按照三维坐标查找cos/sin，在进入forward之前把cos/sin准备好。

假设本批有 2 行 decode、3 行图像 prefill，最后补齐 1 行。

```text
AscendBailingMoeV3ModelState.__init__()
    └── ★ 为百灵图文模型的 MLA 层设置 model_writes_cos_sin=True

execute_model()
    ├── prepare_attn() → AscendMLAMetadataBuilder.build()
    │   └── ★ _get_metadata_rope() 跳过一维查表
    │       └── ★ get_mla_rotary_buffers() → 引用 _cos_mla 和 _sin_mla 的切片
    │           ├── decode  [0:2]
    │           └── prefill [2:6]，含补齐行
    ├── ★ AscendBailingMoeV3ModelState.prepare_inputs()
    │   └── _update_rotary() → select_cos_sin(三维坐标)
    │       ├── 原地写入有效行 [0:5]
    │       └── 补齐行 5 → cos=1，sin=0
    └── AscendMLAImpl.forward() → 从同一切片读取系数，旋转 Q、K
```

`ops/rotary_embedding.py` 提供访问已有缓冲区的接口，图回放时可沿用相同的内存地址。多 token 预测（MTP）的第一步与主模型的行顺序相同，直接复用主模型的系数。后续草稿步中，`worker/v2/spec_decode/mtp/speculator.py` 的 `AscendMTPSpeculator._decode()` 在模型提供 `prepare_mtp_rotary()` 时调用它。每个请求的位置偏移量只用于计算旋转位置，写入 KV Cache 的 slot 保持不变。

</details>

<details>
<summary><strong>KDA</strong>　用 AscendC 算子执行百灵 V3 的短卷积和状态更新</summary>

上游百灵使用 GPU 算子做短卷积和状态更新。`utils.py` 在现有算子注册表中增加一项。只有创建 `BailingMoeV3KimiDeltaAttention` 层时，框架才会选择 `ops/bailing_moe_v3_kda.py` 中的昇腾子类。其他类名仍对应原有实现。

```text
register_ascend_customop()
    ├── ★ REGISTERED_ASCEND_OPS["BailingMoeV3KimiDeltaAttention"]
    │       = AscendBailingMoeV3KimiDeltaAttention
    └── CustomOp.register_oot() → op_registry_oot
            ↓
PluggableLayer.__new__() → 创建昇腾子类实例
            ↓
上游 forward() → 投影
    ├── ★ 昇腾 _forward() → super()._forward() 按 token 行分组
    │   └── ★ _decode() / _prefill() → _run_group() → causal_conv1d
    │       ├── decode 或 MTP 验证 → run_recurrent_kda
    │       └── prefill → run_chunk_kda
    └── 上游 o_norm（归一化和门控）→ o_proj（输出投影）
```

启用 KV 传输时，昇腾子类在分组前等待该层缓存就绪，所有组算完后保存该层缓存。每层只等待一次、保存一次。

</details>

<details>
<summary><strong>ModelSlim</strong>　按百灵 V3 的权重名查找量化类型，保留百灵 2.5 兼容逻辑</summary>

`quantization/configs/modelslim_config.py` 只调整百灵模型的两处查找规则。

- **百灵 2.5 和 Ling 3.x 的文本模型**都使用 `bailing_hybrid`。沿用 2.5 的规则会去查 `attention.dense.weight`，找不到上游已映射的 KDA 权重 `self_attn.o_proj.weight`。现在 Ling 的 KDA 和 MLA 分别保留 `o_proj` 和 `dense`。百灵 2.5 未应用名称映射（`_mapper_applied=False`），仍将 `self_attn` 或 `linear_attn` 改为 `attention`，并用 `dense` 查询 `o_proj` 对应的量化描述。
- 对于 **Ling-3.2-flash 图文模型**，vLLM 把 Q 和 KV 的第一次投影合并为 `fused_qkv_a_proj`，`quant_model_description.json` 仍分别记录两份权重。ModelSlim 先核对 `q_a_proj.weight` 和 `kv_a_proj_with_mqa.weight` 的量化类型是否一致，再为合并后的投影选择计算方法。

</details>
