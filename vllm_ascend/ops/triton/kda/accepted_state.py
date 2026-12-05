# SPDX-License-Identifier: Apache-2.0
"""Commit a prior accepted KDA state before a shorter verification query.

AscendC currently bounds the previous accepted count by the *current* query
length. Rebase only this boundary case onto slot zero and pass a local count
of one. Current-step destination slots and host acceptance metadata are kept.
"""

import torch
from vllm.triton_utils import tl, triton
from vllm.v1.attention.backends.utils import NULL_BLOCK_ID

KDA_MAX_VERIFY_TOKENS = 8
_STATE_COPY_BLOCK_SIZE = 4096


@triton.jit
def _rebase_short_query_kernel(
    state,
    slots,
    query_start,
    accepted,
    adjusted,
    state_stride,
    capacity,
    payload,
    slots_row_stride,
    slots_col_stride,
    slot_columns,
    NULL_SLOT: tl.constexpr,
    MAX_STEP: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    tile = tl.program_id(1)
    old_accepted = tl.load(accepted + row).to(tl.int64)
    length = (tl.load(query_start + row + 1) - tl.load(query_start + row)).to(tl.int64)
    source_column = tl.minimum(tl.maximum(old_accepted - 1, 0), slot_columns - 1)
    source = tl.load(slots + row * slots_row_stride + source_column * slots_col_stride).to(tl.int64)
    dest = tl.load(slots + row * slots_row_stride).to(tl.int64)
    active = (
        (length > 0)
        & (old_accepted > length)
        & (old_accepted <= MAX_STEP)
        & (source > NULL_SLOT)
        & (source < capacity)
        & (dest > NULL_SLOT)
        & (dest < capacity)
    )
    # The first destination is already checked above. Validate the rest before copying.
    for step in range(1, MAX_STEP):
        index = tl.load(slots + row * slots_row_stride + step * slots_col_stride, mask=step < length, other=0).to(
            tl.int64
        )
        active = active & ((step >= length) | ((index > NULL_SLOT) & (index < capacity)))
    offsets = tile * BLOCK + tl.arange(0, BLOCK)
    values = tl.load(state + source * state_stride + offsets, mask=active & (offsets < payload), other=0)
    tl.store(state + dest * state_stride + offsets, values, mask=active & (offsets < payload))
    if tile == 0:
        tl.store(adjusted + row, tl.where(active, 1, old_accepted))


def rebase_short_kda_queries(
    state: torch.Tensor,
    state_indices: torch.Tensor,
    query_start_loc: torch.Tensor,
    num_accepted_tokens: torch.Tensor,
) -> torch.Tensor:
    """Device-only state commit; never truncate or disable speculative tokens.

    Cache slots written by distinct sequences must be disjoint, as required by
    the original in-place recurrent kernel. Invalid/padding rows remain intact.
    """
    if state_indices.ndim != 2 or num_accepted_tokens.numel() == 0:
        return num_accepted_tokens
    rows, columns = state_indices.shape
    # Worker initialization checks the dense inner VK payload and page stride.
    inner = state.shape[1] * state.shape[2] * state.shape[3]
    adjusted = torch.empty_like(num_accepted_tokens)
    _rebase_short_query_kernel[(rows, triton.cdiv(inner, _STATE_COPY_BLOCK_SIZE))](
        state,
        state_indices,
        query_start_loc,
        num_accepted_tokens,
        adjusted,
        state.stride(0),
        state.shape[0],
        inner,
        state_indices.stride(0),
        state_indices.stride(1),
        columns,
        NULL_SLOT=NULL_BLOCK_ID,
        MAX_STEP=min(columns, KDA_MAX_VERIFY_TOKENS),
        BLOCK=_STATE_COPY_BLOCK_SIZE,
    )
    return adjusted
