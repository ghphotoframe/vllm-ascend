"""在仓库 CPU 单测环境里检查一层投影。输入为 Ling-3.0 W4A8 本地目录，矩阵元素为教学数据。"""

import json
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch

import tests.ut.conftest  # noqa: F401  # 使用仓库的无卡单测环境

# isort: split

from vllm.model_executor import parameter
from vllm.model_executor.model_loader.utils import configure_quant_config
from vllm.model_executor.models.bailing_moe_v3 import BailingMoeV3ForCausalLM

from vllm_ascend.ops import linear
from vllm_ascend.quantization.configs import modelslim_config as slim


class OneProjection(torch.nn.Module):
    """只提供一层的目标参数和配置，直接使用 Ling 的模型权重加载函数。"""

    hf_to_vllm_mapper = BailingMoeV3ForCausalLM.hf_to_vllm_mapper
    load_weights = BailingMoeV3ForCausalLM.load_weights

    def get_expert_mapping(self):
        return []


@torch.no_grad()
def run(root):
    cfg = SimpleNamespace(**json.loads((root / "config.json").read_text()))
    index = json.loads((root / "quant_model_weights.safetensors.index.json").read_text())["weight_map"]
    desc = json.loads((root / "quant_model_description.json").read_text())
    source = "model.layers.0.attention."
    target = "model.layers.0.self_attn."
    prefix = target + "qkvb_proj"
    names = ["q_proj", "k_proj", "v_proj", "b_proj"]
    keys = [source + name + ".weight" for name in names]
    assert cfg.hidden_size == 2560 and cfg.num_attention_heads == 32 and cfg.head_dim == 128
    assert all(k in index and desc[k] == "FLOAT" for k in keys)
    assert all(source + "qkvb_proj.weight" not in d for d in (index, desc))
    print("一、权重索引和量化描述")
    for k in keys:
        print(k, index[k], desc[k])
    slim_config = slim.AscendModelSlimConfig({k: desc[k] for k in keys})
    configure_quant_config(slim_config, BailingMoeV3ForCausalLM)
    assert slim_config.packed_modules_mapping["qkvb_proj"] == names
    assert slim_config.quant_description == {target + name + ".weight": "FLOAT" for name in names}

    rank, size = 2, 8
    width = cfg.num_attention_heads * cfg.head_dim
    sizes = [width, width, width, cfg.num_attention_heads]
    current = SimpleNamespace(model_config=SimpleNamespace(hf_config=cfg, hf_text_config=cfg))
    print("\n二、建层并检查实际查找顺序")
    with (
        patch.object(linear, "get_parallel_op", return_value=(None, rank, size)),
        patch.object(parameter, "get_tensor_model_parallel_rank", return_value=rank),
        patch.object(parameter, "get_tensor_model_parallel_world_size", return_value=size),
        patch.object(slim, "get_current_vllm_config", return_value=current),
        patch.object(slim, "_find_quant_description_key", wraps=slim._find_quant_description_key) as calls,
    ):
        layer = linear.AscendMergedColumnParallelLinear(
            cfg.hidden_size, sizes, bias=False, params_dtype=torch.bfloat16, quant_config=slim_config, prefix=prefix
        )
    assert [c.args[1] for c in calls.call_args_list] == [target + name for name in names]
    for call in calls.call_args_list:
        k = slim._find_quant_description_key(*call.args)
        print(k, slim_config.quant_description[k])
    print(prefix, type(layer.quant_method).__name__, list(layer.weight.shape))
    assert list(layer.weight.shape) == [1540, 2560]
    assert isinstance(layer.quant_method, linear.AscendUnquantizedLinearMethod)

    # 用一个最小的 nn.Module 保留和真实模型相同的参数路径，省去其余各层。
    model = OneProjection()
    model.config = cfg
    model.quant_config = slim_config
    model.model = torch.nn.Module()
    model.model.layers = torch.nn.ModuleList([torch.nn.Module()])
    model.model.layers[0].self_attn = torch.nn.Module()
    model.model.layers[0].self_attn.qkvb_proj = layer
    # 每张矩阵只在本卡负责的首行放两个示例数。其他数均为零。
    weights = []
    examples = [[1, 0], [0, 1], [1, 1], [2, 1]]
    for key, rows, values in zip(keys, sizes, examples):
        weight = torch.zeros(rows, cfg.hidden_size, dtype=layer.weight.dtype)
        weight[rank * (rows // size), :2] = torch.tensor(values)
        weights.append((key, weight))
    # 故意改变读取顺序，以检验写入位置是否由名字决定。
    print("\n三、按 V、Q、b、K 的顺序加载教学数据")
    with patch.object(layer.weight, "weight_loader", wraps=layer.weight.weight_loader) as load:
        loaded = model.load_weights(weights[i] for i in (2, 0, 3, 1))
        assert [c.args[2] for c in load.call_args_list] == [2, 0, 3, 1]
    assert loaded == {prefix + ".weight"}
    print("实际传给 weight_loader 的段号", [c.args[2] for c in load.call_args_list])
    for key, start, rows, (_, weight) in zip(keys, [0, 512, 1024, 1536], sizes, weights):
        n = rows // size
        assert torch.equal(layer.weight[start : start + n], weight[rank * n : (rank + 1) * n])
        print(key, "→", prefix + ".weight", f"[{start}:{start+n}]")
    x = torch.zeros(1, cfg.hidden_size)
    x[0, :2] = torch.tensor([2, 3])
    result = x @ layer.weight.float().T
    parts = result.split([512, 512, 512, 4], dim=-1)
    first = [part[0, 0].item() for part in parts]
    assert first == [2, 3, 5, 7] and result.count_nonzero().item() == 4
    print("CPU 矩阵乘法，按 Q、K、V、b 切开，各段首列", first)

    # 用一条修改过的描述检查是否真的保留了四个名字。
    print("\n四、只把 K 的描述改成 W8A8_DYNAMIC（模拟对照）")
    mixed = dict(slim_config.quant_description)
    mixed[target + "k_proj.weight"] = "W8A8_DYNAMIC"
    merged = {prefix + ".weight": mixed[target + name + ".weight"] for name in names}
    assert merged == {prefix + ".weight": "FLOAT"}
    print("若把四个名字提前写成同一个键，按 Q、K、V、b 的顺序写完只剩", merged)
    try:
        slim.get_quant_type_for_layer(mixed, prefix, slim_config.packed_modules_mapping)
    except ValueError as exc:
        assert "Not all shards" in str(exc)
        print("保留四个键，查表函数报告方案不一致", type(exc).__name__)
    else:
        raise AssertionError("未识别 K 的不同量化方法")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit("传入 Ling-3.0 W4A8 本地目录")
    run(Path(sys.argv[1]))

