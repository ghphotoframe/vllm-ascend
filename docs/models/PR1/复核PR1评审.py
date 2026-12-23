"""从项目的 CPU 单测环境执行。按审查文档所示把本文件复制到导出快照的 tests/ut/，再用 pytest -s 运行。
print 输出是被审查代码的实际表现。诊断完成不等于被审查行为正确。未调用真实设备算子。
"""
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import torch
from torch import nn

from tests.ut.attention import test_mla_prolog_v3_route as route
from tests.ut.ops import test_mla as mla_cases
from vllm_ascend.ops import mla


def test_projection_without_output_size():
    """一个不提供 output_size、但确实把 1024 列投影到 4096 列的假想模型。"""
    class OutputProjection(nn.Module):
        def forward(self, x, *, is_prefill=False):
            # 以 [I, I, I, I] 作线性变换，便于看清输出宽度。
            return torch.cat([x, x, x, x], dim=-1), None

    case = mla_cases.TestAscendMultiHeadLatentAttention()
    case.setUp()
    modules = case.mock_mla_modules
    modules.indexer = None
    modules.o_proj = OutputProjection()
    with (
        patch.object(mla, "get_tensor_model_parallel_world_size", return_value=8),
        patch.object(mla, "get_current_vllm_config") as config,
        patch.object(mla, "AscendMLAAttention"),
        patch.object(torch.ops.vllm, "mla_forward", create=True),
    ):
        config.return_value.compilation_config = mla_cases.CompilationConfig()
        wrapper = mla.AscendMultiHeadLatentAttention(
            hidden_size=4096, num_heads=8, scale=case.scale,
            qk_nope_head_dim=case.qk_nope_head_dim, qk_rope_head_dim=case.qk_rope_head_dim,
            v_head_dim=128, q_lora_rank=1536, kv_lora_rank=512, mla_modules=modules, prefix=case.prefix,
        )
        output = wrapper.forward(torch.arange(3), torch.zeros(3, 4096))
    value, _ = modules.o_proj(torch.ones(3, 1024))
    print("\n#8 人工投影，实际输出", list(value.shape), "共享层分配", list(output.shape))
    try:
        output.copy_(value)
    except (RuntimeError, ValueError) as error:
        print("#8 写入结果", str(error))
    else:
        print("#8 写入成功")


def test_strided_kv_boundaries():
    """只看算子被调用之前的 Python 校验。不会把错误形状送给设备算子。"""
    impl = route._make_direct_q_impl()
    impl.kv_a_proj_with_mqa = object()  # 不提供 .weight
    impl._prepare_strided_kv_workspace()
    print("\n#4 投影不提供 weight 仍可按归一化权重创建工作区", impl._strided_kv_workspace[0].device)
    for width, slot_count, target_width in [(576, 2, 64), (576, 1, 64), (576, 3, 64), (575, 2, 64), (576, 2, 63)]:
        cache = route._component_major_cache()
        cache = (cache[0], cache[1][..., :target_width])
        with (
            patch("torch_npu.npu_kv_rmsnorm_rope_cache") as norm,
            patch.object(route.mla_v1.DeviceOperator, "reshape_and_cache") as scatter,
        ):
            outcome = "继续执行"
            try:
                impl._exec_strided_kv_writer(
                    torch.zeros(2, width, dtype=torch.bfloat16), None, None, cache, torch.arange(slot_count)
                )
            except (RuntimeError, ValueError) as error:
                outcome = str(error).splitlines()[0]
            print(f"#6 两行输入，每行 {width}，槽数 {slot_count}，目标 RoPE 宽 {target_width}，"
                  f"归一化 {norm.call_count} 次，写缓存 {scatter.call_count} 次，{outcome}")


def test_kda_missing_metadata_and_empty_first_request():
    from tests.ut.ops import test_bailing_moe_v3_kda as cases
    from vllm_ascend.attention.gdn_attn_builder import _compact_empty_segments
    from vllm_ascend.ops import bailing_moe_v3_kda as kda

    case = cases.TestBailingKDA()
    case.setUp()
    layer = case.layer
    probe = torch.full((1, 2, 1, 2), 73.)
    with patch.object(kda, "get_forward_context", return_value=SimpleNamespace(attn_metadata=None)):
        layer._forward(None, None, None, None, None, probe)
    print("\n#1 无元数据时保留了原来的值", probe.flatten().tolist())
    assert (probe == 73).all()

    for starts in ((0,), (0, 1), (0, 0), (0, 0, 2)):
        offsets = torch.tensor(starts)
        print("#9 请求边界", starts, "每行是否有词元", (offsets[1:] > offsets[:-1]).tolist())

    # 两个请求的页号均有效。第一行为空，第二行从零状态开始。
    starts = (0, 0, 2)
    compact, _, keep = _compact_empty_segments(starts, None, device=torch.device("cpu"))
    assert keep.tolist() == [False, True]
    chunk = SimpleNamespace(
        cu_seqlens_host=starts, keep_meta=keep, cu_seqlens_kern=compact, chunk_indices_chunk64_host=(0, 0)
    )
    metadata = SimpleNamespace(
        non_spec_prefill_metadata=SimpleNamespace(chunk=chunk),
        prefill_state_indices=torch.tensor([2, 3]), prefill_has_initial_state=torch.tensor([True, False]),
    )
    state = torch.arange(4.).view(4, 1, 1, 1)
    layer.kv_cache = (None, state)
    layer.A_log = layer.dt_bias = torch.zeros(1)
    layer.gate_lower_bound = -5.
    plan = layer._ascend_kda_state_copy = MagicMock()
    plan.gather.side_effect = lambda s, i, f: s[i] * f[:, None, None, None]
    plan.scatter.side_effect = lambda s, x, i: s.index_copy_(0, i, x)
    x = torch.zeros(1, 2, 1, 2)

    def fake_chunk(q, k, v, gate, beta, initial, offsets, *args, **kw):
        assert list(offsets) == [0, 2] and initial.flatten().tolist() == [0.]
        return q, initial + 20

    with patch.object(kda, "run_chunk_kda", side_effect=fake_chunk):
        layer._prefill(metadata, x, x, x, x, x)
    read = plan.gather.call_args.args[1].tolist()
    write = plan.scatter.call_args.args[2].tolist()
    print("#3/#10 CPU 布尔筛选", keep.tolist(), "读页", read, "写页", write, "各页结果", state.flatten().tolist())
    assert read == write == [3] and state.flatten().tolist() == [0., 1., 2., 20.]

