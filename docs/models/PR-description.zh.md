### 修改目的与实现

本 PR 支持在昇腾 A2、A3 上运行 **Ling-3.0-flash BF16**、**Ling-3.1-flash W4A8** 和 **Ling-3.2-flash W4A8**。

**★ 标出本次改动。**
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

`prepare_attn()` 构建 MLA 元数据时只有一维 position，默认调用 `get_cos_and_sin_mla(position)` 查找 cos/sin。Ling-3.2-flash 需要使用时间、高度、宽度三个坐标，通过上游自定义的 `select_cos_sin(3d_position)` 查找旋转所需的 cos/sin，但是三维坐标要到 `model_state.prepare_inputs()` 阶段才能拿到。

因此，在公共 MLA 中新增 `ModelMLARotary` 接口，允许模型自定义 cos/sin 的更新逻辑。`AscendMLAImpl.model_rotary` 默认为 `None`，沿用框架原有逻辑。当模型提供 `ModelMLARotary` 实例时，`prepare_attn()` 跳过框架的一维查表，仅返回全局 cos/sin 缓冲区的切片，随后在 `AscendMLAImpl.forward()` 中调用 `model_rotary.update(attn_metadata)`，由模型自行更新 cos/sin。

`models/__init__.py` 注册 `models/bailing_moe_v3.py` 中的图文模型子类，由其 `AscendBailingMoeV3ModelState` 在初始化时为不同的 MLA 层设置对应的 `ModelMLARotary` 实例。

- **主模型首个 MLA 层**：`_BailingTargetRotary` 重写 `update()`，使用 `prepare_inputs()` 准备好的三维坐标查表并写入 cos/sin。
- **主模型后续 MLA 层**：直接使用 `ModelMLARotary` 基类，`update()` 默认为空，复用首层写入的 cos/sin。
- **MTP 草稿模型**：`_BailingDraftRotary` 重写 `update()`，第一次草稿复用主模型的 cos/sin，后续草稿根据当前 position 和请求对应的 `position_delta` 更新 cos/sin。
- 由于主模型的 input_batch.idx_mapping 地址可能随 batch 变化，ModelRunner 将草稿模型地址固定、原地更新的 idx_mapping 引用共享给 ModelState，确保 MTP 在图回放和请求换序时仍能获取正确的 position_delta。

```text
★ 新增公共接口 ModelMLARotary
    └── update(attn_metadata) → 默认空实现，允许子类重写

模型初始化
    └── ★ layer.impl.model_rotary: ModelMLARotary | None
        ├── 普通模型 → None
        └── Ling-3.2-flash (AscendBailingMoeV3ModelState)
            ├── 主模型MLA 层 → _BailingTargetRotary()  继承并重写 update
            └── MTP 草稿层   → _BailingDraftRotary()   继承并重写 update

每批推理
    ├── prepare_attn()
    │   └── ★ _get_metadata_rope()
    │       ├── model_rotary is None
    │       │   └── 框架按原有逻辑查表，准备 cos/sin
    │       └── model_rotary is not None
    │           └── 跳过查表，只返回全局 cos/sin 缓冲区切片
    │
    ├── prepare_inputs()
    │   └── rope_state 准备百灵所需的三轴坐标 P
    │
    └── AscendMLAImpl.forward()
        ├── ★ model_rotary is None
        │   └── 直接使用框架准备好的 cos/sin
        │
        ├── ★ model_rotary is not None
        │   └── self.model_rotary.update(attn_metadata)
        │       ├── _BailingTargetRotary.update()
        │       │   └── select_cos_sin(P) → 写入整批 cos/sin
        │       └── _BailingDraftRotary.update()
        │           ├── draft_index = 0 → 复用主模型 cos/sin
        │           └── draft_index > 0 → 按请求偏移更新 cos/sin
        │
        └── 复用原有 MLA 融合算子，完成 Q、K 旋转
```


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
