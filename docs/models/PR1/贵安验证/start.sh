#!/usr/bin/env bash
set -euo pipefail

# 在已挂载模型、已装入待验代码的贵安 A2 或 A3 八卡容器中运行。
: "${MODEL_PATH:?请把 MODEL_PATH 设为容器中实际挂载的模型目录}"
if [[ ! -r "$MODEL_PATH/config.json" ]]; then
  printf '模型目录下读不到 config.json：%s\n' "$MODEL_PATH" >&2
  exit 2
fi

# 让插件从已安装的 vLLM 读取版本。
unset VLLM_VERSION
export HCCL_BUFFSIZE=800

# 3.0 的两个公开包具有相同的 config.json，只有 W4A8 需要加载量化描述。
loader_args=(--dtype bfloat16)
if [[ -r "$MODEL_PATH/quant_model_description.json" ]]; then
  loader_args+=(--quantization ascend)
elif [[ -e "$MODEL_PATH/quant_model_weights.safetensors.index.json" || -e "$MODEL_PATH/quant_model_description.json" ]]; then
  printf '量化模型目录下读不到 quant_model_description.json：%s\n' "$MODEL_PATH" >&2
  exit 2
elif [[ ! -r "$MODEL_PATH/model.safetensors.index.json" ]]; then
  printf '模型目录下未找到 BF16 权重索引或量化描述：%s\n' "$MODEL_PATH" >&2
  exit 2
fi

exec vllm serve "$MODEL_PATH" \
  --host 127.0.0.1 --port 8000 --served-model-name auto \
  --trust-remote-code --distributed-executor-backend mp \
  --model-loader-extra-config '{"enable_multithread_load":true,"num_threads":8}' \
  "${loader_args[@]}" --block-size 128 --gpu-memory-utilization 0.90 \
  --data-parallel-size 1 --tensor-parallel-size 8 \
  --decode-context-parallel-size 1 --enable-expert-parallel \
  --max-model-len 4096 --max-num-batched-tokens 4096 --max-num-seqs 8 \
  --mamba-cache-dtype auto --mamba-ssm-cache-dtype float32 \
  --enable-chunked-prefill --no-enable-prefix-caching \
  --enforce-eager --no-async-scheduling --generation-config vllm
