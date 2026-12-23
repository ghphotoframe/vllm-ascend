"""在 vllm-ascend 的 CPU 单测环境中运行，依次传入本地的 3.0、3.1、3.2 W4A8 目录。
每个目录只需要 config.json 和 quant_model_description.json。只做配置和查表，不运行推理。
"""

import json
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import torch

import tests.ut.conftest  # noqa: F401  # 先加载仓库提供的无卡测试环境

# isort: split

from vllm.config import VllmConfig
from vllm.model_executor.layers.quantization import get_quantization_config
from vllm.model_executor.model_loader.utils import configure_quant_config
from vllm.model_executor.models.bailing_moe_v3 import BailingMoeV3ForCausalLM
from vllm.model_executor.models.bailing_moe_v3_vl import BailingMoeV3VLForConditionalGeneration

from vllm_ascend.quantization.configs import modelslim_config as slim


def inspect_directory(root):
    data = json.loads((root / "config.json").read_text())
    hf = SimpleNamespace(**data)
    text = SimpleNamespace(**data.get("text_config", data))
    if "text_config" in data:
        hf.text_config = text
    vl = hf.model_type == "bailing_moe_v3_vl"
    cls = BailingMoeV3VLForConditionalGeneration if vl else BailingMoeV3ForCausalLM
    assert cls.__name__ in hf.architectures
    print(f"\n{hf.model_type}  hidden_size={text.hidden_size}  text={text.model_type}")
    # 模拟参数解析后的字段。这里起使用 vLLM 的配置入口和实际读文件函数。
    model = SimpleNamespace(
        model=str(root),
        hf_config=hf,
        hf_text_config=text,
        dtype=torch.bfloat16,
        revision=None,
        hf_overrides={},
        quantization="ascend",
        quantization_config=None,
    )
    quant_cls = get_quantization_config(model.quantization)
    original = quant_cls.maybe_update_config

    def show_read(self, *args, **kwargs):
        print(f"{quant_cls.__name__}.maybe_update_config  读前 {len(self.quant_description)} 项")
        original(self, *args, **kwargs)
        print(f"读后 {len(self.quant_description)} 项  _mapper_applied={self._mapper_applied}")

    with patch.object(quant_cls, "maybe_update_config", show_read):
        config = VllmConfig._get_quantization_config(model, SimpleNamespace(download_dir=None))
    raw_key = "model.layers.0.attention.q_proj.weight"
    print(raw_key, config.quant_description[raw_key])
    configure_quant_config(config, cls)
    print(f"configure_quant_config  _mapper_applied={config._mapper_applied}")
    base = "language_model.model.layers." if vl else "model.layers."
    mapped_key = base + "0.self_attn.q_proj.weight"
    print(mapped_key, config.quant_description[mapped_key])
    assert raw_key not in config.quant_description
    assert cls.packed_modules_mapping is config.packed_modules_mapping
    print("来自模型类的规则", sorted(config.packed_modules_mapping))
    # 分别查询各个模块。即使旧版在第一个模块报错，也继续单独观察下一次查询。
    linear = MagicMock(spec=slim.LinearBase)
    first_mla = text.layer_group_size - 1
    query = "fused_qkv_a_proj" if text.q_lora_rank else "q_proj"
    targets = [(0, "qkvb_proj"), (0, "o_proj"), (first_mla, query), (first_mla, "dense")]
    current = SimpleNamespace(model_config=model, quant_config=config)
    with patch.object(slim, "get_current_vllm_config", return_value=current):
        for layer, name in targets:
            prefix = f"{base}{layer}.self_attn.{name}"
            print("  模块", prefix)
            with patch.object(slim, "_find_quant_description_key", wraps=slim._find_quant_description_key) as calls:
                try:
                    result = type(config.get_quant_method(linear, prefix)).__name__
                except KeyError as error:
                    result = f"KeyError {error}"
            for call in calls.call_args_list:
                desc, path = call.args
                key = slim._find_quant_description_key(desc, path)
                print("    ", key or path + ".weight", desc[key] if key else "未找到")
            print("  返回", result)
    assert cls.packed_modules_mapping is not config.packed_modules_mapping
    print(
        "当前对象中新增的规则",
        {k: v for k, v in config.packed_modules_mapping.items() if k not in cls.packed_modules_mapping},
    )


if __name__ == "__main__":
    if len(sys.argv) < 2:
        raise SystemExit("请传入至少一个 Ling 3.x W4A8 本地目录")
    for directory in sys.argv[1:]:
        inspect_directory(Path(directory).resolve())
