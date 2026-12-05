# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
import torch

from tests.ut.ops.test_gdn_attn_builder import (
    BatchSpec,
    _build_attn_metadata,
    _patch_missing_runtime_cdiv,
)
from vllm_ascend.ops.bailing_moe_v3_kda import AscendBailingMoeV3KimiDeltaAttention


@pytest.mark.parametrize(
    ("seq_lens", "query_lens", "draft_tokens"),
    [
        pytest.param([3, 4], [3, 2], None, id="prefill"),
        pytest.param([10, 20], [1, 1], None, id="decode"),
        pytest.param([10, 8, 7], [1, 4, 2], None, id="decode-prefill"),
        pytest.param([10, 20], [3, 3], [2, 2], id="spec"),
        pytest.param([10, 7, 20], [3, 4, 1], [2, -1, -1], id="spec-prefill-decode"),
    ],
)
def test_forward_routes_real_builder_metadata_and_clears_tail(monkeypatch, seq_lens, query_lens, draft_tokens):
    _patch_missing_runtime_cdiv(monkeypatch)
    num_speculative_tokens = 2 if draft_tokens is not None else 0
    _, _, metadata = _build_attn_metadata(
        BatchSpec(seq_lens=seq_lens, query_lens=query_lens),
        num_speculative_tokens=num_speculative_tokens,
        num_decode_draft_tokens_cpu=None if draft_tokens is None else torch.tensor(draft_tokens, dtype=torch.int32),
    )
    num_actual_tokens = sum(query_lens)
    num_allocated_tokens = num_actual_tokens + 2
    head_dim = 2
    q = torch.arange(num_allocated_tokens * head_dim, dtype=torch.float32).reshape(-1, head_dim)
    k = q + 100
    v = q + 200
    raw_gate = torch.zeros(1, num_allocated_tokens, 1, head_dim)
    beta = torch.full((1, num_allocated_tokens, 1), 0.5)

    def conv_forward(mixed, meta, **kwargs):
        assert meta.query_start_loc[-1] == mixed.shape[0]
        return mixed

    def recurrent_forward(_q, _k, value, _gate, _beta, _state, starts, *_args, **_kwargs):
        assert starts[-1] == value.shape[1]
        return value + 10

    def prefill_forward(_q, _k, value, _gate, _beta, _state, state_indices, has_state, chunk_metadata):
        assert chunk_metadata.cu_seqlens_host[-1] == value.shape[1]
        assert state_indices is metadata.prefill_state_indices
        assert has_state is metadata.prefill_has_initial_state
        return value + 20

    conv = MagicMock(side_effect=conv_forward)
    recurrent = MagicMock(side_effect=recurrent_forward)
    prefill = MagicMock(side_effect=prefill_forward)
    attention = SimpleNamespace(
        prefix="model.layers.0.linear_attn",
        head_dim=head_dim,
        num_speculative_tokens=num_speculative_tokens,
        kv_cache=(torch.zeros(1), torch.zeros(1)),
        _convolve=conv,
        _split_qkv=lambda x: tuple(y.reshape(1, -1, 1, head_dim) for y in x.chunk(3, dim=-1)),
        _run_recurrent=recurrent,
        _run_prefill=prefill,
    )
    core_attn_out = torch.full((1, num_allocated_tokens, 1, head_dim), torch.nan)

    with patch(
        "vllm_ascend.ops.bailing_moe_v3_kda.get_forward_context",
        return_value=SimpleNamespace(attn_metadata={attention.prefix: metadata}),
    ):
        AscendBailingMoeV3KimiDeltaAttention._forward(
            attention,
            q,
            k,
            v,
            raw_gate,
            beta,
            core_attn_out,
        )

    expected = torch.zeros_like(core_attn_out)
    if metadata.spec_sequence_masks is not None:
        assert metadata.num_decodes == 0
        spec_indices = metadata.spec_token_indx
        expected[0, spec_indices, 0] = v[spec_indices] + 10
        if metadata.num_prefills:
            non_spec_indices = metadata.non_spec_token_indx
            expected[0, non_spec_indices, 0] = v[non_spec_indices] + 20
        assert (
            recurrent.call_args.kwargs["num_accepted_tokens"]
            is metadata.spec_decode_metadata.spec_causal_conv1d.num_accepted_tokens
        )
        assert conv.call_args_list[0].kwargs["max_query_len"] == num_speculative_tokens + 1
    else:
        split = metadata.num_decode_tokens
        expected[0, :split, 0] = v[:split] + 10
        expected[0, split:num_actual_tokens, 0] = v[split:num_actual_tokens] + 20
    torch.testing.assert_close(core_attn_out, expected)
