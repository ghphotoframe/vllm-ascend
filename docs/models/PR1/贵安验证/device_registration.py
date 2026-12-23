"""Observe each stage from npu-smi, without querying current_device before set_device."""
import os
import subprocess
import time

import torch
import torch_npu
import vllm_ascend.utils as utils


def report(stage):
    time.sleep(1)
    output = subprocess.check_output(["npu-smi","info"], text=True)
    rows = [line.strip() for line in output.splitlines()
            if len(line.split("|"))>=5 and line.split("|")[2].strip()==str(os.getpid())]
    print("device_check", stage, torch.npu.is_initialized(), "pid", os.getpid(), rows, flush=True)


print("using", utils.__file__, flush=True)
report("before")
utils.register_ascend_customop()
report("registered")
torch.npu.set_device(1)
report("selected")
print("selected logical id", torch.npu.current_device(), flush=True)
