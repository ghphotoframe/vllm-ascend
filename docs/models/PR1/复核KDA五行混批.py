"""PR1.2 的五行混批。用行号作为输入标记，核对形状、顺序和页号，不模拟算子精度。"""
from types import SimpleNamespace as NS
from unittest.mock import MagicMock, patch

import torch


def test_kda_five_rows():
    from vllm.model_executor.models import bailing_moe_v3 as up
    from vllm_ascend.ops import bailing_moe_v3_kda as a
    layer = object.__new__(a.AscendBailingMoeV3KimiDeltaAttention)
    torch.nn.Module.__init__(layer)
    layer.prefix = "model.layers.0.self_attn"
    layer.local_num_heads, layer.head_dim, layer.projection_size_per_partition = 8, 128, 1024
    layer.separate_b_proj = layer._conv_state_dim_first = False
    layer._conv_weight = torch.zeros(4, 3072)
    layer.A_log, layer.dt_bias, layer.gate_lower_bound = torch.zeros(8), torch.zeros(1024), -5.0
    state = torch.arange(5.).view(5, 1, 1, 1).expand(-1, 8, 128, 128).clone()
    layer.kv_cache = (torch.zeros(5, 3, 3072), state)
    plan = layer._ascend_kda_state_copy = MagicMock()
    plan.gather.side_effect = lambda s, i, f: s[i] * f[:, None, None, None]
    plan.scatter.side_effect = lambda s, x, i: s.index_copy_(0, i, x)
    pages, starts = torch.tensor([3, 4, 1]), torch.tensor([0, 1, 3, 5])
    flags = torch.tensor([True, True, False])
    conv = NS(query_start_loc=starts, cache_indices=pages, initial_state_mode=flags)
    chunk = NS(cu_seqlens_host=(0, 2, 4), keep_meta=None, chunk_indices_chunk64_host=(0, 0, 1, 0))
    meta = MagicMock(spec=a.GDNAttentionMetadata)
    meta.num_actual_tokens, meta.spec_sequence_masks = 5, None
    meta.num_decodes, meta.num_decode_tokens, meta.num_prefills = 1, 1, 2
    meta.non_spec_query_start_loc, meta.non_spec_state_indices_tensor = starts, pages
    meta.prefill_state_indices, meta.prefill_has_initial_state = pages[1:], flags[1:]
    meta.non_spec_prefill_metadata = NS(causal_conv1d=conv, chunk=chunk)
    ctx = NS(attn_metadata={layer.prefix: meta}, no_compile_layers={layer.prefix: layer})
    x = torch.arange(5.).view(5, 1).expand(5, 4096).clone()
    y = torch.zeros_like(x)

    def project(hidden):
        z = torch.cat((hidden[:, :3072], torch.zeros(5, 8)), dim=1)
        print("\nFLOW 1", list(hidden.shape), "qkvb", list(z.shape))
        return z, None

    def convolution(packed, weights, history, offsets, slots, **kw):
        assert offsets.tolist() == [0, 1, 3, 5] and slots.tolist() == [3, 4, 1]
        assert kw["run_mode"] == 0 and packed.shape == (5, 3072)
        print("FLOW 4 packed", list(packed.shape), "starts", offsets.tolist(), "pages", slots.tolist())
        return packed

    def decode(q, k, v, gate, beta, s, offsets, slots, *args, **kwargs):
        assert slots.tolist() == [3] and q.shape == (1, 1, 8, 128) and (beta == 0.5).all()
        print("FLOW 6a q", list(q.shape), "beta", list(beta.shape), "pages", slots.tolist())
        s[slots] += 10
        return q + 10

    def prefill(q, k, v, gate, beta, initial, offsets, *args, **kwargs):
        assert offsets == (0, 2, 4) and q.shape == (1, 4, 8, 128)
        assert q[0, :, 0, 0].tolist() == [1, 2, 3, 4] and initial[:, 0, 0, 0].tolist() == [4, 0]
        assert (beta == 0.5).all() and torch.equal(gate, q + 1)
        print("FLOW 6b q", list(q.shape), "beta", list(beta.shape), "offsets", offsets)
        return q + 20, initial + 20

    def norm(core, gate):
        assert core.shape == (1, 5, 8, 128) and gate.shape == (5, 8, 128)
        assert gate[:, 0, 0].tolist() == [2, 3, 4, 5, 6]
        print("FLOW 7 core", list(core.shape), "row labels", core[0, :, 0, 0].tolist())
        return core

    layer.qkvb_proj = project
    layer.f_proj = lambda h: (h[:, :1024] + 1, None)
    layer.g_proj = lambda h: (h[:, :1024] + 2, None)
    layer.o_norm = norm
    layer.o_proj = lambda h: (h.repeat(1, 4), None)
    with (
        patch.object(up, "get_forward_context", return_value=ctx),
        patch.object(a, "get_forward_context", return_value=ctx),
        patch.object(torch.ops.vllm, "bailing_v3_kda_attention", up.bailing_v3_kda_attention, create=True),
        patch.object(a, "wait_for_kv_layer_from_connector"),
        patch.object(a, "maybe_save_kv_layer_to_connector"),
        patch.object(a, "causal_conv1d", side_effect=convolution),
        patch.object(a, "run_recurrent_kda", side_effect=decode),
        patch.object(a, "run_chunk_kda", side_effect=prefill),
    ):
        layer.forward(x, torch.arange(5), y)
    print("FLOW 8 output", list(y.shape), "pages 0..4", state[:, 0, 0, 0].tolist())
    assert y[:, 0].tolist() == [10, 21, 22, 23, 24]
    assert state[:, 0, 0, 0].tolist() == [0, 20, 2, 13, 24]

