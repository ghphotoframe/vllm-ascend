"""Run in a fresh process. Do not query the current device before set_device."""
import sys
import torch
import torch_npu
import vllm_ascend.utils as utils
print("imported", utils.__file__, "before", torch.npu.is_initialized(), flush=True)
import traceback
original=torch_npu._C._npu_init
def initialize(*args, **kwargs):
    traceback.print_stack(limit=36)
    return original(*args,**kwargs)
torch_npu._C._npu_init=initialize
utils.register_ascend_customop()
torch_npu._C._npu_init=original
print("after", torch.npu.is_initialized(), "kda", utils.REGISTERED_ASCEND_OPS.get("BailingMoeV3KimiDeltaAttention"), flush=True)
if len(sys.argv) > 1:
    torch.npu.set_device(int(sys.argv[1]))
    print("selected", torch.npu.current_device(), "initialized", torch.npu.is_initialized(), flush=True)
