# SPDX-License-Identifier: Apache-2.0
"""Numerical regressions for Bailing KDA state across MTP steps."""

from types import SimpleNamespace

import pytest
import torch
import torch_npu  # noqa: F401
from torch.nn import functional as F
from vllm.v1.attention.backends.utils import NULL_BLOCK_ID, PAD_SLOT_ID

from vllm_ascend.ops.bailing_moe_v3_kda import AscendBailingMoeV3KimiDeltaAttention
from vllm_ascend.ops.kda import run_recurrent_kda
from vllm_ascend.ops.triton.kda.accepted_state import rebase_short_kda_queries

_HEADS = 8
_HEAD_DIM = 128
_SLOTS = 8


@pytest.mark.skipif(not torch.npu.is_available(), reason="NPU hardware required")
@pytest.mark.parametrize("length,accepted", [(2, 2), (1, 4), (2, 4)])
def test_short_verify_matches_explicitly_selected_prior_state(length, accepted):
    padding = 64
    torch.npu.set_device(0)
    torch.manual_seed(17)
    payload = _HEADS * _HEAD_DIM * _HEAD_DIM
    backing = torch.zeros(_SLOTS * (payload + padding), dtype=torch.float32, device="npu")
    state = torch.as_strided(
        backing, (_SLOTS, _HEADS, _HEAD_DIM, _HEAD_DIM), (payload + padding, _HEAD_DIM * _HEAD_DIM, _HEAD_DIM, 1)
    )
    for slot in range(1, 5):
        state[slot].fill_(slot / 32)
    reference = torch.zeros_like(state)
    reference[1].copy_(state[accepted])
    inputs = [(torch.randn(1, length, _HEADS, _HEAD_DIM) * 0.2).to("npu", torch.bfloat16) for _ in range(4)]
    beta = torch.full((1, length, _HEADS), 0.5, device="npu")
    a_log = torch.zeros(_HEADS, device="npu")
    bias = torch.zeros(_HEADS, _HEAD_DIM, device="npu")
    slots = torch.tensor([[1, 2, 3, 4]], dtype=torch.int32, device="npu")
    starts = torch.tensor([0, length], dtype=torch.int32, device="npu")
    counts = torch.tensor([accepted], dtype=torch.int32, device="npu")
    adjusted = rebase_short_kda_queries(state, slots, starts, counts)
    actual = run_recurrent_kda(
        *inputs, beta, state, starts, slots, a_log, bias, lower_bound=-5.0, num_accepted_tokens=adjusted
    )
    expected = run_recurrent_kda(
        *inputs,
        beta,
        reference,
        starts,
        slots,
        a_log,
        bias,
        lower_bound=-5.0,
        num_accepted_tokens=torch.ones_like(counts),
    )
    torch.npu.synchronize()
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    torch.testing.assert_close(state[1 : 1 + length], reference[1 : 1 + length], rtol=0, atol=0)
    assert counts.cpu().tolist() == [accepted]


@pytest.mark.parametrize("destinations", [(NULL_BLOCK_ID, 1), (1, NULL_BLOCK_ID)])
@torch.inference_mode()
def test_short_query_skips_row_with_invalid_destination(destinations):
    # An invalid first or later destination must leave even the valid pages untouched.
    state = torch.arange(32, dtype=torch.float32, device="npu").reshape(4, 1, 2, 4)
    before = state.clone()
    slots = torch.tensor([[*destinations, 2, 3]], dtype=torch.int32, device="npu")
    starts = torch.tensor([0, 2], dtype=torch.int32, device="npu")
    counts = torch.tensor([4], dtype=torch.int32, device="npu")
    adjusted = rebase_short_kda_queries(state, slots, starts, counts)
    torch.testing.assert_close(state, before, rtol=0, atol=0)
    torch.testing.assert_close(adjusted, counts, rtol=0, atol=0)


@pytest.mark.parametrize("layout,cache_dtype", [("ds", torch.float32), ("page_strided", torch.bfloat16)])
@torch.inference_mode()
def test_causal_conv_null_warmup_then_active_packed_row_zero(layout, cache_dtype):
    """Null/padded requests must not access state; packed row zero must run."""
    requests, query_len, slots, state_len, dim = 32, 4, 4, 6, 1536
    attention = AscendBailingMoeV3KimiDeltaAttention.__new__(AscendBailingMoeV3KimiDeltaAttention)
    torch.nn.Module.__init__(attention)
    attention._conv_state_dim_first = layout == "ds"
    state_shape = (dim, state_len) if layout == "ds" else (state_len, dim)
    backing = torch.ones((slots * 2, *state_shape), dtype=cache_dtype, device="npu")
    storage = backing[::2] if layout == "page_strided" else backing[:slots]
    original = backing.cpu()
    mixed_qkv = torch.full((requests * query_len, dim), 0.25, dtype=torch.bfloat16, device="npu")
    weights = torch.zeros((4, dim), dtype=mixed_qkv.dtype, device="npu")
    weights[-1].fill_(1)  # Only the current token contributes to the reference.
    starts = torch.arange(0, (requests + 1) * query_len, query_len, dtype=torch.int32, device="npu")
    indices = torch.full((requests, query_len), NULL_BLOCK_ID, dtype=torch.int32, device="npu")
    accepted = torch.full((requests,), query_len, dtype=torch.int32, device="npu")

    attention.conv_weight = weights
    attention.kv_cache = (storage, None)
    meta = SimpleNamespace(query_start_loc=starts, cache_indices=indices, num_accepted_tokens=accepted)

    def run():
        return attention._convolve(mixed_qkv, meta, update=True, max_query_len=query_len)

    # Exercise the real gather, FLA update and scatter with MRV2's all-null input.
    output = run()
    torch.testing.assert_close(output.cpu(), torch.zeros_like(output.cpu()), atol=0, rtol=0)
    torch.testing.assert_close(backing.cpu(), original, atol=0, rtol=0)
    # Request zero becomes packed row zero,
    # while explicit padding and reserved null slots must remain inactive.
    indices[0, 0] = 2
    indices[2, 0] = PAD_SLOT_ID
    indices[3, 0] = 3
    output = run()

    expected_output = torch.zeros_like(mixed_qkv.cpu())
    for request in (0, 3):
        expected_output[request * query_len : (request + 1) * query_len] = F.silu(
            mixed_qkv[request * query_len : (request + 1) * query_len].float().cpu()
        ).to(mixed_qkv.dtype)
    torch.testing.assert_close(output.cpu(), expected_output, atol=2e-3, rtol=2e-2)
    expected_storage = original[::2] if layout == "page_strided" else original[:slots]
    expected_state = expected_storage.transpose(-1, -2) if layout == "ds" else expected_storage
    expected_state[2:4, -query_len:].fill_(0.25)
    # Includes null slot zero, unrelated slots and gaps between strided pages.
    torch.testing.assert_close(backing.cpu(), original, atol=0, rtol=0)
