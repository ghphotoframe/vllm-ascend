#!/usr/bin/env bash
# Run on the host that contains both repositories. Write to a fresh directory.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
root=$(cd "$here/../../.." && pwd)
out=${1:?请指定一个尚不存在的导出目录}
mkdir "$out"
out=$(cd "$out" && pwd)
mkdir "$out"/{src,base,tests}
up=9d86a6a39254f81fc16a0d45b6c1c4c6162f9d27
rev=284234bdadbc9d46fde186ab989d491ddc21b98e
base=ffd1b646096644297c5495263840887736de1fd4
git -C "$root/vllm" archive "$up" vllm | tar xf - -C "$out/src"
git -C "$root/vllm-ascend" archive "$rev" vllm_ascend | tar xf - -C "$out/src"
git -C "$root/vllm-ascend" archive "$base" vllm_ascend | tar xf - -C "$out/base"
testfile=tests/e2e/nightly/single_node/ops/singlecard_ops/triton/test_kda_state_copy_integration.py
git -C "$root/vllm-ascend" show "$rev:$testfile" > "$out/tests/${testfile##*/}"
git -C "$root/vllm-ascend" show "$rev:${testfile%/*}/test_copy_conv_state.py" > "$out/tests/test_copy_conv_state.py"
printf '%s\n' "$up" >"$out/vllm.rev"
printf '%s\n' "$rev" >"$out/ascend.rev"
# git archive does not include setuptools-scm's generated module.
cat > "$out/src/vllm/_version.py" <<'PY'
__version__ = "0.35.0rc0.dev655+g9d86a6a392"
__version_tuple__ = (0, 35, 0, "rc0", "dev655", "g9d86a6a392")
PY
cp "$here"/{setup.sh,start.sh,verify.sh,check-text.sh,accuracy.py,smoke.py,extra.py,inspect_shards.py,reg_trace.py,device_registration.py,gsm8k_sample.py} "$out/"
mkdir "$out/observe"
cp "$here"/observe/{sitecustomize.py,counts.py} "$out/observe/"
echo "$out"
