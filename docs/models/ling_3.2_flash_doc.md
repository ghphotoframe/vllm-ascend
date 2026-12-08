# 一、模型介绍

12 月 8 日，蚂蚁百灵大模型正式开源 Ling-3.2-flash，模型权重已同步发布至 ModelScope 与 Hugging Face 社区。该模型为 Ling 系列最新一代**原生多模态模型**，此前已于 11 月 6 日在灵光 2.0 落地，主打复杂真实任务下的可靠执行与交付。

Ling-3.2-flash 总参数 **560B**，单步激活 **25B**，采用 63 KDA + 9 Gated MLA 交替堆叠的 **7:1 混合线性注意力架构**，原生支持**文本、图像、视频**三类输入，上下文窗口上限 **1M**。模型将多模态感知、深度推理与自主执行紧密结合，重点覆盖四大能力方向：**复杂视觉理解、多模态长程 Agent、3D 理解与交互、医疗多模态**。

在公开评测中，Ling-3.2-flash 相比上一代有明确提升：

- **DeepSWE** 多步工程任务解决率 **72.1%**（上一代 59.7%）
- **Terminal-Bench-Science 0.1** 终端科学工作流完成率 **19.1%**（上一代 4.3%）
- **GDP.pdf** 长文档任务全通过率由 12.6% 提升至 **24.8%**
- **OmniDocBench 1.5** 文档解析得分 **92.1**，为对比模型中最高
- **AA-Briefcase v1.1** Elo 评分 **1534**
- **Artificial Analysis 智能指数 v5.0.2** 得分 **33**（上一代 30）

模型权重与使用说明见 ModelScope 官方页面：https://modelscope.cn/models/inclusionAI/Ling-3.2-flash

<br/>

# 二、推理部署实战

随着大模型迭代速度的加快，新模型发布与推理框架原生支持之间往往存在"空窗期"。Ling-3.2-flash 发布后，昇腾第一时间完成 0day 适配，基于 **vLLM-Ascend v0.34.0RC1** 社区开源镜像，通过轻量级 Patch 注入方式，无需重装代码、无需重新编译，即可让容器内的 vLLM / vLLM-Ascend 快速具备 Ling-3.2-flash 的推理能力，为企业提供高性能、低成本、自主创新的 AI 部署新选择。

我们已在 GitHub 社区提交了完整的适配 PR（**PR 链接，待补充**）。基于这些已提交的 PR，我们提供**轻量级 Patch 部署方案**，为生产环境提供快速部署能力。

---

**硬件要求**：昇腾 A3 系列产品 8 卡；昇腾 A2 系列产品 8 卡；昇腾 A5 系列产品 8 卡

**代码版本（和镜像中代码一致）**：

```plain
vllm==v0.34.0rc1
vllm-ascend==v0.34.0rc1
```

**容器启动**：

```shell
# Atlas A2: quay.io/ascend/vllm-ascend:v0.34.0rc1-openeuler
# Atlas A3: quay.io/ascend/vllm-ascend:v0.34.0rc1-a3-openeuler
# Atlas A5: quay.io/ascend/vllm-ascend:v0.34.0rc1-a5-openeuler
export IMAGE=quay.io/ascend/vllm-ascend:v0.34.0rc1-a5-openeuler

docker run -it --privileged \
    --name vllm-ascend \
    --shm-size=1g \
    --net=host \
    --device /dev/davinci0 \
    --device /dev/davinci1 \
    --device /dev/davinci2 \
    --device /dev/davinci3 \
    --device /dev/davinci4 \
    --device /dev/davinci5 \
    --device /dev/davinci6 \
    --device /dev/davinci7 \
    --device /dev/davinci_manager \
    --device /dev/devmm_svm \
    --device /dev/hisi_hdc \
    -v /usr/local/dcmi:/usr/local/dcmi \
    -v /usr/local/Ascend/driver/tools/hccn_tool:/usr/local/Ascend/driver/tools/hccn_tool \
    -v /usr/local/bin/npu-smi:/usr/local/bin/npu-smi \
    -v /usr/local/Ascend/driver/lib64/:/usr/local/Ascend/driver/lib64/ \
    -v /usr/local/Ascend/driver/version.info:/usr/local/Ascend/driver/version.info \
    -v /etc/ascend_install.info:/etc/ascend_install.info \
    -v /root/.cache:/root/.cache \
    $IMAGE bash
```

### 一键 Patch 部署

**Ling-3.2-flash 适配的 PR 变更已经预先提取为 `.patch` 文件**，通过脚本直接注入社区开源镜像，跳过编译环节，实现快速部署。

与上一代 Ling-3.1-Plus 适配不同，本次因模型新增多模态能力，**vLLM 与 vLLM-Ascend 两侧均需注入补丁**：vLLM 侧补齐 Bailing VL 模型、多模态 RoPE 与视觉通路；vLLM-Ascend 侧完成 KDA、MLA、多模态位置编码与 W4A8 量化的昇腾落地。**A2/A3/A5 镜像共用同一份补丁**，脚本会依据源码 SHA-256 自动识别当前镜像基线状态，无需区分平台。

#### 1. 获取适配工具

下载并解压 Ling-3.2-flash 适配包（**适配包链接，待补充**）：

```shell
tar xzf ling-3.2-flash-adapter.tar.gz
cd ling-3.2-flash-adapter

ling-3.2-flash-adapter/
├── apply_ling_3.2_flash_patch.sh   # 自动化注入脚本（含校验与回滚）
├── ling_3.2_flash_vllm.patch       # vLLM 侧补丁
├── ling_3.2_flash_vllm_ascend.patch # vLLM-Ascend 侧补丁
└── serve_ling_3.2_flash.sh         # 模型启动脚本
```

#### 2. 应用补丁

先执行 `--check` 预检（不修改源码），确认补丁与当前镜像源码匹配：

```plain
bash apply_ling_3.2_flash_patch.sh --check
```

预检通过后正式注入：

```plain
bash apply_ling_3.2_flash_patch.sh
```

A2 与 A3 使用相同的命令。若安装位置无法自动探测，可显式指定：

```plain
bash apply_ling_3.2_flash_patch.sh \
  --vllm-path /vllm-workspace/vllm \
  --ascend-path /vllm-workspace/vllm-ascend
```

> 注意：一键 Patch 部署只支持 vllm-ascend 社区 v0.34.0rc1 开源镜像，
>
> A2: quay.io/ascend/vllm-ascend:v0.34.0rc1-openeuler
> A3: quay.io/ascend/vllm-ascend:v0.34.0rc1-a3-openeuler
> A5: quay.io/ascend/vllm-ascend:v0.34.0rc1-a5-openeuler
>
> 其他镜像需要 cherry-pick Ling-3.2-flash 适配 PR 自行编译安装。

脚本会先校验两个补丁文件的 SHA-256，再对两棵源码树分别做 `git apply --check`；任一仓库校验失败则两棵树都不落盘。写入过程若出现异常，会恢复本次修改前的文件。重复执行会提示已安装，不会重复注入；过程中如检测到无法识别的源码改动，会在写入前停止。

#### 3. 安全回退（可选）

如需恢复原始环境，执行反向操作即可干净卸载：

```plain
bash apply_ling_3.2_flash_patch.sh --reverse --check
bash apply_ling_3.2_flash_patch.sh --reverse
```

#### 模型启动

```shell
#!/bin/bash
export MODEL_PATH=/path/to/Ling-3.2-flash
export HCCL_BUFFSIZE=800
export VLLM_USE_V1=1
export VLLM_USE_V2_MODEL_RUNNER=1
export VLLM_VERSION=0.34.0

vllm serve "$MODEL_PATH" \
  --host 0.0.0.0 \
  --port 8000 \
  --trust-remote-code \
  --served-model-name auto \
  --distributed-executor-backend mp \
  --model-loader-extra-config '{"enable_multithread_load":true,"num_threads":8}' \
  --quantization ascend \
  --max-num-seqs 128 \
  --max-num-batched-tokens 8192 \
  --block-size 128 \
  --gpu-memory-utilization 0.90 \
  --async-scheduling \
  --mamba-cache-mode align \
  --mamba-cache-dtype auto \
  --mamba-ssm-cache-dtype float32 \
  --data-parallel-size 1 \
  --tensor-parallel-size 8 \
  --decode-context-parallel-size 2 \
  --enable-expert-parallel \
  --additional-config '{"enable_cpu_binding":true}' \
  --compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY"}' \
  --enable-auto-tool-choice \
  --tool-call-parser ling3 \
  --reasoning-parser ling3 \
  --enable-prefix-caching \
  --enable-chunked-prefill \
  > ./vllm.log 2>&1 &
```

> 说明：`--block-size 128` 为混合 Mamba 页对齐所需，运行时会按对齐规则调整实际页大小；命令行参数保持原样。

<br/>

# 三、特色介绍

本次适配覆盖 **A2 / A3 / A5** 三个昇腾平台，其中**百灵模型首次在昇腾 A5 平台（昇腾 950DT）落地支持**。由于各平台对低精度数据格式的支持能力不同，部署路径也有所区别：A5 可直接使用原生 FP8 权重，A2/A3 则通过 W4A8 量化版本落地。

### 3.1 原生 FP8：权重无需重新量化

Ling-3.2-flash 官方开源权重为 **FP8** 格式。在此前的 A2/A3 平台上，由于硬件不具备 FP8 原生推理支持，需要先将权重反量化、再重新量化并校准为 W4A8 格式才能完成部署。

昇腾 950DT **原生支持 FP8 / MXFP8 / MXFP4 / HiF8** 等低精度数据格式，因此 Ling-3.2-flash 的开源权重可以直接在 A5 平台上加载运行，**省去了"反量化 → 重新量化 → 精度校准"这一整条链路**：部署流程更短，也避免了重新量化引入的精度损失风险。

### 3.2 W4A8 量化：A2/A3 平台的部署路径

在 A2/A3 平台上，硬件尚不具备 FP8 权重的原生推理支持，因此本次同步提供了 **W4A8 量化版本**：权重采用 4bit 低比特存储，激活保持 8bit，在压缩显存占用的同时保证精度不出现明显损失。

对使用者的收益主要体现在：

- **显存占用显著下降**：权重体积大幅压缩，560B 总参数的模型可在 A3 / A2 各 8 卡规格内完成部署，无需更大规模集群
- **直接加载使用**：量化权重可被昇腾推理链路直接消费，通过 `--quantization ascend` 即可启用，无需用户自行转换权重格式
- **精度经过校准**：量化过程包含精度校准，避免低比特化带来的明显精度损失

这意味着在 A2/A3 的既有算力上，用户同样可以部署 Ling-3.2-flash，不必等待新硬件到位。

### 3.3 昇腾 950DT 平台特点

昇腾 950DT 是昇腾 950 系列中面向 **Decode 推理与训练**场景的芯片（同系列的 950PR 面向 Prefill 与推荐场景），主要特点包括：

- **原生低精度支持**：支持 FP8 / MXFP8 / MXFP4 / HiF8 等格式，在保证精度的同时降低显存占用、提升计算吞吐
- **大容量高带宽显存**：采用自研 HiZQ 2.0 HBM，容量 144GB、访存带宽 4TB/s，契合 Decode 阶段对访存带宽的高要求
- **更高的互联带宽**：互联带宽 2TB/s，较上一代昇腾 910C 提升 2.5 倍
- **面向 MoE 的访存优化**：针对混合专家模型的离散访存特征做了硬件级优化，缓解专家路由过程中的带宽瓶颈
- **计算架构升级**：第三代 DaVinci 架构，支持 Cube-Vector 融合通路与 SIMD/SIMT 双编程模型

对于 Ling-3.2-flash 这类**总参数 560B、MoE 架构、原生 FP8 权重**的模型，950DT 在低精度格式、显存带宽与 MoE 访存上的特性与其需求高度匹配，也为后续更大规模部署和长上下文场景提供了硬件基础。

---

> 说明：本次部署脚本与参数以 vLLM-Ascend v0.34.0rc1 环境实测为准；不同硬件规格、模型版本下参数可能需要微调。
