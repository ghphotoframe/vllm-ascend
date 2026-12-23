#!/usr/bin/env bash
set -euo pipefail
cd /tmp/ling-pr1
model=${MODEL_PATH:-/home/admin/model}
orig=/vllm-workspace/vllm-ascend/vllm_ascend
for f in "$orig"/*.so "$orig"/{lib64,_version.py,_cann_ops_custom/vendors};do
 if [[ -e $f && ! -e src/vllm_ascend/${f#"$orig/"} ]];then ln -s "$f" "src/vllm_ascend/${f#"$orig/"}"; fi
done
if [[ -e "$orig/_build_info.py" ]];then ln -sfn "$orig/_build_info.py" src/vllm_ascend/;fi
export PYTHONPATH="$PWD/src:${PYTHONPATH:-}"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export MODEL_PATH="$model"
unset VLLM_VERSION
npu-smi info > init-npu.txt
python - <<'PY'
import json, pathlib, hashlib, os, importlib.util as u
p=pathlib.Path(os.environ['MODEL_PATH'])
for k in ('vllm','vllm_ascend'):
 path=pathlib.Path(u.find_spec(k).origin).parent
 print('import', k,path)
 assert path==pathlib.Path.cwd()/'src'/k
for n in ['config.json','quant_model_description.json','quant_model_weights.safetensors.index.json','tokenizer.json','chat_template.jinja']:
 if (p/n).exists(): print(n,hashlib.sha256((p/n).read_bytes()).hexdigest())
idx=next(p.glob('*.safetensors.index.json'))
files=set(json.loads(idx.read_bytes())['weight_map'].values())
assert all((p/n).stat().st_size>0 for n in files)
print(len(files), 'shards',sum((p/n).stat().st_size for n in files))
PY
unset VLLM_USE_V2_MODEL_RUNNER VLLM_USE_V1
exec bash start.sh
