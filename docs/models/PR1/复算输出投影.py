"""CPU 对照。按顺序传入 2.5 原版、3.0/3.1/3.2 W4A8 四个模型的目录，所需文件见 1.1.md。"""

import json
import sys
from collections import Counter
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import tests.ut.conftest  # noqa: F401  # 使用仓库的无卡单测环境

# isort: split

from vllm.model_executor.model_loader.utils import configure_quant_config
from vllm.model_executor.models.bailing_moe_linear import BailingMoeV25ForCausalLM
from vllm.model_executor.models.bailing_moe_v3 import BailingMoeV3ForCausalLM
from vllm.model_executor.models.bailing_moe_v3_vl import BailingMoeV3VLForConditionalGeneration

from vllm_ascend.quantization.configs import modelslim_config as slim


def compare(version, root):
    data = json.loads((root / "config.json").read_text())
    kind = data["model_type"]
    text = data.get("text_config", data)
    legacy = version == "2.5"
    vl = version == "3.2"
    if legacy:
        cls = BailingMoeV25ForCausalLM
        assert data["architectures"][0] == "BailingMoeV2_5ForCausalLM"
        source = json.loads((root / "model.safetensors.index.json").read_text())["weight_map"]
    else:
        cls = BailingMoeV3VLForConditionalGeneration if vl else BailingMoeV3ForCausalLM
        assert cls.__name__ in data["architectures"]
        source = json.loads((root / "quant_model_description.json").read_text())

    # 只保留语言主干中待比较的输出投影。2.5 取索引里的名字，量化值人为指定。
    names = []
    desc = {}
    group = text["layer_group_size"]
    for i in range(text["num_hidden_layers"]):
        mla = (i + 1) % group == 0
        actual = [n for n in ("o_proj", "dense") if f"model.layers.{i}.attention.{n}.weight" in source]
        assert actual == (["dense"] if legacy or mla else ["o_proj"]), (version, i, actual)
        key = f"model.layers.{i}.attention.{actual[0]}.weight"
        desc[key] = "W8A8_DYNAMIC" if legacy else source[key]
        # vLLM 的 2.5 MLA 把文件中的 dense 叫作 o_proj。其余各层保留文件中的末段。
        names.append("o_proj" if legacy and mla else actual[0])
    print(f"\n{version}  {kind}  主干 {len(names)} 层  同层同时出现两个名字 0 层")
    counts = Counter(k.split(".")[-2] for k in desc)
    print("文件中 o_proj / dense", counts["o_proj"], counts["dense"])
    print("2.5 只用索引中的名字，W8A8_DYNAMIC 为模拟值" if legacy else f"描述中的值 {dict(Counter(desc.values()))}")
    base = "language_model.model.layers." if vl else "model.layers."
    current = SimpleNamespace(model_config=SimpleNamespace(hf_config=SimpleNamespace(model_type=kind)))
    layer = MagicMock(spec=slim.LinearBase)
    common = slim.UPDATED_PACKED_MODULES_MAPPING["bailing_hybrid"]
    for keep in (False, True):
        config = slim.AscendModelSlimConfig(desc.copy())
        configure_quant_config(config, cls)
        assert config._mapper_applied == (not legacy)
        case = "保留新条件，另给公共表加回规则" if keep else "提交后"
        print(case, f"_mapper_applied={config._mapper_applied}")
        # 每组重建配置。临时修改公共表只对本次比较生效。
        with (
            patch.dict(common, {"o_proj": ["dense"]} if keep else {}),
            patch.object(slim, "get_current_vllm_config", return_value=current),
            patch.object(slim, "create_scheme_for_layer") as scheme,
        ):
            attempts = 0
            for i, name in enumerate(names):
                prefix = f"{base}{i}.self_attn.{name}"
                scheme.reset_mock()
                with patch.object(slim, "_find_quant_description_key", wraps=slim._find_quant_description_key) as calls:
                    method = config.get_quant_method(layer, prefix)
                keys = [slim._find_quant_description_key(*call.args) for call in calls.call_args_list]
                attempts += len(keys)
                expected = f"model.layers.{i}.attention.dense.weight" if legacy else f"{prefix}.weight"
                assert keys[-1] == expected
                assert keys[:-1] == ([None] if keep and not legacy and not vl and name == "o_proj" else [])
                if legacy:
                    scheme.assert_called_once_with("W8A8_DYNAMIC", prefix.replace("self_attn", "attention"), "linear")
                else:
                    assert config.quant_description[expected] == "FLOAT"
                    assert type(method).__name__ == "AscendUnquantizedLinearMethod"
                if i in (0, group - 1, 7):
                    print("  输入", prefix)
                    for call, key in zip(calls.call_args_list, keys):
                        print("    ", key or call.args[1] + ".weight", config.quant_description[key] if key else "未找到")
            rule = config.packed_modules_mapping.get("o_proj", "未写入")
            print("  o_proj 规则", rule, "  查找函数调用次数", attempts)


def single_key():
    prefix = "model.layers.7.attention.o_proj"
    desc = {"model.layers.7.attention.dense.weight": "W8A8_DYNAMIC"}
    print("\n2.5 模拟例。固定替换后的路径，只比较是否给 o_proj 指定 dense")
    for mapping in ({}, {"o_proj": ["dense"]}):
        result = slim.get_quant_type_for_layer(desc, prefix, mapping)
        print("  ", mapping, "返回", result)
        assert result == ("W8A8_DYNAMIC" if mapping else None)


if __name__ == "__main__":
    if len(sys.argv) != 5:
        raise SystemExit("请依次传入 2.5 原版、3.0、3.1、3.2 W4A8 的本地目录")
    print("按第 0 层起的编号逐层核对。以下只打印第 0 层、第 7 层和首个 MLA 层的查询。")
    for version, path in zip(("2.5", "3.0", "3.1", "3.2"), sys.argv[1:]):
        compare(version, Path(path))
    single_key()

