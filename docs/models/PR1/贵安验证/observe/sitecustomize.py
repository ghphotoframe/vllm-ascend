"""Python 3.12, read only the names returned by the text model's weight loader."""
import os
import sys

if os.getenv("LING_TRACE_NAMES") == "1":
    monitor = sys.monitoring
    tool = 3

    def observe(code, offset, result):
        if code.co_name == "load_weights" and code.co_filename.endswith("/models/bailing_moe_v3.py"):
            if isinstance(result, set):
                gate = [k for k in result if ".mlp.gate." in k]
                print("LOADED_NAMES", os.getpid(), "gate.weight", sum(k.endswith(".gate.weight") for k in gate),
                      "gate.expert_bias", sum(k.endswith(".gate.expert_bias") for k in gate), flush=True)
        return monitor.DISABLE

    monitor.use_tool_id(tool, "print_loaded_names")
    monitor.register_callback(tool, monitor.events.PY_RETURN, observe)
    monitor.set_events(tool, monitor.events.PY_RETURN)
