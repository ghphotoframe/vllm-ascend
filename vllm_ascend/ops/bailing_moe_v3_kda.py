# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Ascend backend for the Bailing/Ling V3 Kimi Delta Attention layer."""

import torch
from einops import rearrange
from fla_npu.ops.ascendc import causal_conv1d_fn, causal_conv1d_update
from vllm.compilation.breakable_cudagraph import eager_break_during_capture
from vllm.forward_context import get_forward_context
from vllm.model_executor.custom_op import PluggableLayer
from vllm.model_executor.layers.mamba.mamba_utils import is_conv_state_dim_first
from vllm.model_executor.models.bailing_moe_v3 import BailingMoeV3KimiDeltaAttention
from vllm.v1.attention.backend import AttentionBackend
from vllm.v1.attention.backends.utils import NULL_BLOCK_ID, PAD_SLOT_ID

from vllm_ascend.ops.gdn_attn_builder import AscendGDNAttentionBackend
from vllm_ascend.ops.kda import run_chunk_kda, run_recurrent_kda
from vllm_ascend.ops.triton.kda.accepted_state import KDA_MAX_VERIFY_TOKENS, rebase_short_kda_queries
from vllm_ascend.ops.triton.kda.conv_state import copy_conv_state


def _zero_padded_spec_output(output: torch.Tensor, query_start_loc: torch.Tensor) -> torch.Tensor:
    """Clear graph-padding rows that the recurrent kernel does not write."""
    token_indices = torch.arange(output.shape[1], dtype=query_start_loc.dtype, device=output.device)
    valid_tokens = token_indices < query_start_loc[-1]
    return torch.where(valid_tokens.view(1, -1, 1, 1), output, 0.0)


@PluggableLayer.register_oot(name="BailingMoeV3KimiDeltaAttention")
class AscendBailingMoeV3KimiDeltaAttention(BailingMoeV3KimiDeltaAttention):
    """Run Bailing/Ling V3 KDA with the current Ascend GDN metadata and ops."""

    # Worker startup prepares this layer after KV-cache binding on every device.
    _requires_kda_state_copy = True

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self._ascend_kda_state_copy = None
        # The short-query adapter supports this many verification positions,
        # including the base token. Native recurrent limits vary by FLA version.
        if self.num_speculative_tokens + 1 > KDA_MAX_VERIFY_TOKENS:
            raise ValueError(
                "Bailing/Ling V3 Ascend KDA supports at most "
                f"{KDA_MAX_VERIFY_TOKENS - 1} speculative tokens, got {self.num_speculative_tokens}."
            )
        self._conv_state_dim_first = is_conv_state_dim_first()
        # Exclude derived FLA storage from strict checkpoint key tracking.
        self.register_buffer(
            "conv_weight",
            torch.empty(
                self.conv_size,
                3 * self.projection_size_per_partition,
                dtype=self.model_config.dtype,
                device=self.q_conv1d.weight.device,
            ),
            persistent=False,
        )

    def get_attn_backend(self) -> type[AttentionBackend]:
        return AscendGDNAttentionBackend

    def forward(
        self,
        hidden_states: torch.Tensor,
        positions: torch.Tensor,
        output: torch.Tensor,
    ) -> None:
        del positions
        num_tokens = hidden_states.size(0)
        if self.separate_b_proj:
            qkv = self.qkv_proj(hidden_states)[0]
            q, k, v = qkv.split(self.projection_size_per_partition, dim=-1)
            beta_logits = self.b_proj(hidden_states)[0]
        else:
            qkvb = self.qkvb_proj(hidden_states)[0]
            q, k, v, beta_logits = qkvb.split(
                [
                    self.projection_size_per_partition,
                    self.projection_size_per_partition,
                    self.projection_size_per_partition,
                    self.local_num_heads,
                ],
                dim=-1,
            )

        beta = beta_logits.float().sigmoid().unsqueeze(0)
        # AscendC performs the A_log/dt_bias gate conversion in-kernel. Passing
        # vLLM's CUDA-preprocessed gate here would apply that conversion twice.
        raw_gate = rearrange(self.f_proj(hidden_states)[0], "n (h d) -> 1 n h d", d=self.head_dim)
        output_gate = rearrange(
            self.g_proj(hidden_states)[0],
            "n (h d) -> n h d",
            d=self.head_dim,
        )

        core_attn_out = torch.empty(
            (1, num_tokens, self.local_num_heads, self.head_dim),
            dtype=hidden_states.dtype,
            device=hidden_states.device,
        )
        torch.ops.vllm.bailing_v3_kda_attention(q, k, v, raw_gate, beta, core_attn_out, self.prefix)
        core_attn_out = self.o_norm(core_attn_out, output_gate)
        core_attn_out = rearrange(core_attn_out, "1 n h d -> n (h d)")
        output[:] = self.o_proj(core_attn_out)[0]

    @torch.no_grad()
    def process_weights_after_loading(self) -> None:
        # The parent's deferred post-load runs after all three child convolutions.
        weights = torch.cat([self.q_conv1d.weight, self.k_conv1d.weight, self.v_conv1d.weight])
        packed = weights.squeeze(1).T.to(dtype=self.model_config.dtype).contiguous()
        if self.conv_weight.device != packed.device:
            # CPU offload moves parameters, but not buffers, for initial post-load.
            self.conv_weight = packed
        else:
            # Captured graphs must continue to read the same address after a reload.
            self.conv_weight.copy_(packed)

    def _convolve(self, x, metadata, *, update, max_query_len=-1):
        state = self.kv_cache[0]
        if self._conv_state_dim_first:
            state = state.transpose(-1, -2)
        starts = metadata.query_start_loc
        slots = metadata.cache_indices
        if slots.ndim == 2:
            slots = slots[:, 0]
        # AscendC fixed-row decode can read a padded entry even with an empty
        # query range. Slot zero is a shared null page and must never be written.
        active = (slots > NULL_BLOCK_ID) & (slots < state.shape[0]) & (starts[1:] > starts[:-1])
        null_slot = NULL_BLOCK_ID
        needs_copy = state.stride(-1) != 1 or state.dtype != x.dtype
        if needs_copy:
            # FLA expects [slot, history, contiguous channels] in the input dtype.
            # Stage just this batch for DS or mixed-dtype convolution history.
            null_slot = slots.numel()
            kernel_state = x.new_empty((null_slot + 1, *state.shape[1:]))
            kernel_slots = torch.empty_like(slots, dtype=torch.int32, memory_format=torch.contiguous_format)
            slots = torch.where(active, slots, PAD_SLOT_ID)
            copy_conv_state(state, kernel_state, slots, starts, kernel_slots, write_back=False)
        else:
            kernel_state = state
            kernel_slots = torch.where(active, slots, null_slot)
        if update:
            result = causal_conv1d_update(
                x,
                kernel_state,
                self.conv_weight,
                bias=None,
                activation="silu",
                conv_state_indices=kernel_slots,
                query_start_loc=starts,
                num_accepted_tokens=getattr(metadata, "num_accepted_tokens", None),
                max_query_len=max_query_len,
                null_block_id=null_slot,
                out=torch.zeros_like(x),
            )
        else:
            result = causal_conv1d_fn(
                x,
                self.conv_weight,
                None,
                conv_states=kernel_state,
                query_start_loc=starts,
                cache_indices=kernel_slots,
                has_initial_state=metadata.initial_state_mode,
                activation="silu",
                pad_slot_id=PAD_SLOT_ID,
                null_block_id=null_slot,
            )
        if needs_copy:
            copy_conv_state(state, kernel_state, slots, starts, kernel_slots, write_back=True)
        return result

    def _run_recurrent(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        raw_gate: torch.Tensor,
        beta: torch.Tensor,
        recurrent_state: torch.Tensor,
        cu_seqlens: torch.Tensor,
        state_indices: torch.Tensor,
        *,
        num_accepted_tokens: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if num_accepted_tokens is not None:
            # Accepted count describes the previous verification, whose length
            # may exceed this query after a shortened speculative proposal.
            num_accepted_tokens = rebase_short_kda_queries(
                recurrent_state, state_indices, cu_seqlens, num_accepted_tokens
            )
        return run_recurrent_kda(
            q,
            k,
            v,
            raw_gate,
            beta,
            recurrent_state,
            cu_seqlens,
            state_indices,
            self.A_log,
            self.dt_bias,
            lower_bound=self.lower_bound if self.safe_gate else None,
            num_accepted_tokens=num_accepted_tokens,
        )

    def _run_prefill(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        raw_gate: torch.Tensor,
        beta: torch.Tensor,
        recurrent_state: torch.Tensor,
        state_indices: torch.Tensor,
        has_initial_state: torch.Tensor,
        prebuilt_metadata,
    ) -> torch.Tensor:
        cu_seqlens = (
            prebuilt_metadata.cu_seqlens_host
            if prebuilt_metadata.cu_seqlens_kern is None
            else prebuilt_metadata.cu_seqlens_kern
        )
        keep = prebuilt_metadata.keep_meta
        if keep is not None:
            state_indices = state_indices[keep]
            has_initial_state = has_initial_state[keep]

        # Hybrid pages can pad the state row stride on A3 as well as A5.
        # The worker selects the shared fused or byte-copy plan; both gather
        # only selected rows without materializing the whole state pool.
        state_copy = self._ascend_kda_state_copy
        initial_state = state_copy.gather(recurrent_state, state_indices, has_initial_state)
        output, final_state = run_chunk_kda(
            q,
            k,
            v,
            raw_gate,
            beta,
            initial_state,
            cu_seqlens,
            prebuilt_metadata.chunk_indices_chunk64_host,
            self.A_log,
            self.dt_bias,
            lower_bound=self.lower_bound if self.safe_gate else None,
        )
        state_copy.scatter(recurrent_state, final_state, state_indices)
        return output

    @eager_break_during_capture
    def _forward(
        self,
        q_proj_states: torch.Tensor,
        k_proj_states: torch.Tensor,
        v_proj_states: torch.Tensor,
        g1: torch.Tensor,
        beta: torch.Tensor,
        core_attn_out: torch.Tensor,
    ) -> None:
        metadata = get_forward_context().attn_metadata
        meta = metadata.get(self.prefix) if metadata is not None else None
        # Profile, idle rows and FULL-graph padding have no valid KDA output.
        core_attn_out.zero_()
        if meta is None:
            return
        n = meta.num_actual_tokens
        qkv = torch.cat((q_proj_states[:n], k_proj_states[:n], v_proj_states[:n]), dim=-1)
        raw_gate = g1[:, :n]
        beta = beta[:, :n]
        output = core_attn_out[:, :n]
        recurrent_state = self.kv_cache[1]

        has_spec = meta.spec_sequence_masks is not None
        has_normal = meta.num_prefills > 0 or meta.num_decodes > 0
        mixed = has_spec and has_normal

        if has_spec:
            indices = meta.spec_token_indx
            spec = meta.spec_decode_metadata.spec_causal_conv1d
            features = self._convolve(
                qkv.index_select(0, indices) if mixed else qkv,
                spec,
                update=True,
                max_query_len=self.num_speculative_tokens + 1,
            )
            q, k, v = self._split_qkv(features)
            result = self._run_recurrent(
                q,
                k,
                v,
                raw_gate.index_select(1, indices) if mixed else raw_gate,
                beta.index_select(1, indices) if mixed else beta,
                recurrent_state,
                meta.spec_query_start_loc,
                meta.spec_state_indices_tensor,
                num_accepted_tokens=spec.num_accepted_tokens,
            )
            result = _zero_padded_spec_output(result, meta.spec_query_start_loc)
            if mixed:
                output.index_copy_(1, indices, result)
            else:
                output.copy_(result)

        if has_normal:
            if mixed:
                indices = meta.non_spec_token_indx
                qkv, raw_gate, beta = (
                    qkv.index_select(0, indices),
                    raw_gate.index_select(1, indices),
                    beta.index_select(1, indices),
                )
            if qkv.shape[0] == 0:
                return
            if meta.num_prefills:
                prefill = meta.non_spec_prefill_metadata
                features = self._convolve(qkv, prefill.causal_conv1d, update=False)
            else:
                features = self._convolve(
                    qkv, meta.non_spec_decode_metadata.causal_conv1d, update=True, max_query_len=1
                )
            q, k, v = self._split_qkv(features)
            # Without a speculative partition, GDN places ordinary decode rows first.
            split = not has_spec and meta.num_decodes > 0 and meta.num_prefills > 0
            decode_tokens = meta.num_decode_tokens if split else (0 if meta.num_prefills else q.shape[1])
            if decode_tokens:
                decode_result = self._run_recurrent(
                    q[:, :decode_tokens],
                    k[:, :decode_tokens],
                    v[:, :decode_tokens],
                    raw_gate[:, :decode_tokens],
                    beta[:, :decode_tokens],
                    recurrent_state,
                    meta.non_spec_query_start_loc[: meta.num_decodes + 1],
                    meta.non_spec_state_indices_tensor[: meta.num_decodes],
                )
            if meta.num_prefills:
                result = self._run_prefill(
                    q[:, decode_tokens:],
                    k[:, decode_tokens:],
                    v[:, decode_tokens:],
                    raw_gate[:, decode_tokens:],
                    beta[:, decode_tokens:],
                    recurrent_state,
                    meta.prefill_state_indices,
                    meta.prefill_has_initial_state,
                    prefill.chunk,
                )
                if split:
                    result = torch.cat((decode_result, result), dim=1)
            else:
                result = decode_result
            if mixed:
                output.index_copy_(1, indices, result)
            else:
                output.copy_(result)

    def _split_qkv(self, features: torch.Tensor):
        return tuple(x.reshape(1, x.shape[0], self.local_num_heads, self.head_dim) for x in features.chunk(3, dim=-1))
