# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Bailing V3 projections and cache dispatch for AscendC KDA."""

import torch
from vllm.compilation.breakable_cudagraph import eager_break_during_capture
from vllm.forward_context import get_forward_context
from vllm.model_executor.layers.mamba.mamba_utils import is_conv_state_dim_first
from vllm.model_executor.models.bailing_moe_v3 import BailingMoeV3KimiDeltaAttention
from vllm.v1.attention.backends.gdn_attn import GDNAttentionMetadata

from vllm_ascend.attention.gdn_attn_builder import AscendGDNHostMetadataBackend
from vllm_ascend.attention.utils import maybe_save_kv_layer_to_connector, wait_for_kv_layer_from_connector
from vllm_ascend.models.glm5next.ops.causal_conv1d import causal_conv1d
from vllm_ascend.ops.kda import run_chunk_kda, run_recurrent_kda


class AscendBailingMoeV3KimiDeltaAttention(BailingMoeV3KimiDeltaAttention):
    """Keep the upstream parameter names and per-layer custom-op dispatch."""

    _requires_kda_state_copy = True
    use_contiguous_conv_indices = True

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._conv_state_dim_first = is_conv_state_dim_first()
        self.gate_lower_bound = self.lower_bound if self.safe_gate else None
        self.register_buffer("_conv_weight", None, persistent=False)

    def get_attn_backend(self):
        return AscendGDNHostMetadataBackend

    def get_cache_checkpoint_alignment(self) -> int | None:
        # The upstream Triton layer advertises 64-token checkpoints. AscendC
        # returns only the final state, so the scheduler must split at the boundary.
        return None

    @torch.no_grad()
    def process_weights_after_loading(self, act_dtype: torch.dtype | None = None) -> None:
        # Each channel is independent. Pack Q, K and V in the same order as
        # the state cache, after all three FP32 convolutions have been loaded.
        weights = [layer.weight.squeeze(1) for layer in (self.q_conv1d, self.k_conv1d, self.v_conv1d)]
        packed = torch.cat(weights).t().to(dtype=act_dtype or self.model_config.dtype).contiguous()
        if self._conv_weight is None:
            self._conv_weight = packed
        else:
            self._conv_weight.copy_(packed)

    def forward(self, hidden_states: torch.Tensor, positions: torch.Tensor, output: torch.Tensor) -> None:
        n = hidden_states.shape[0]
        width = self.projection_size_per_partition
        if self.separate_b_proj:
            q, k, v = self.qkv_proj(hidden_states)[0].split(width, dim=-1)
            beta_logits = self.b_proj(hidden_states)[0]
        else:
            q, k, v, beta_logits = self.qkvb_proj(hidden_states)[0].split(
                [width, width, width, self.local_num_heads], dim=-1
            )
        beta = beta_logits.float().sigmoid().unsqueeze(0)
        # Both AscendC kernels apply A_log and dt_bias. Passing the result of
        # fused_kda_gate here would apply the decay transformation twice.
        shape = (1, n, self.local_num_heads, self.head_dim)
        raw_gate = self.f_proj(hidden_states)[0].reshape(shape)
        output_gate = self.g_proj(hidden_states)[0].reshape(shape[1:])
        core = hidden_states.new_zeros(shape)
        torch.ops.vllm.bailing_v3_kda_attention(q, k, v, raw_gate, beta, core, self.prefix)
        normalized = self.o_norm(core, output_gate)
        output[:] = self.o_proj(normalized.reshape(n, width))[0]

    def _prefill(self, metadata, q, k, v, raw_gate, beta):
        chunk = metadata.non_spec_prefill_metadata.chunk
        indices = metadata.prefill_state_indices
        flags = metadata.prefill_has_initial_state
        if flags is None:
            raise ValueError("KDA needs an initial-state flag for each prefill request")
        starts = chunk.cu_seqlens_host
        if chunk.keep_meta is not None:
            indices = indices[chunk.keep_meta]
            flags = flags[chunk.keep_meta]
            starts = chunk.cu_seqlens_kern
        state = self.kv_cache[1]
        initial = self._ascend_kda_state_copy.gather(state, indices, flags)
        result, final = run_chunk_kda(
            q,
            k,
            v,
            raw_gate,
            beta,
            initial,
            starts,
            chunk.chunk_indices_chunk64_host,
            self.A_log,
            self.dt_bias,
            lower_bound=self.gate_lower_bound,
        )
        self._ascend_kda_state_copy.scatter(state, final, indices)
        return result

    def _run_group(self, metadata, packed, raw_gate, beta, *, speculative):
        """Convolve a group once, then split regular decode and prefill at the token boundary."""
        accepted = None
        if speculative:
            conv = metadata.spec_decode_metadata.spec_causal_conv1d
            accepted = conv.num_accepted_tokens
            starts = metadata.spec_query_start_loc
            indices = metadata.spec_state_indices_tensor
        else:
            phase = metadata.non_spec_prefill_metadata if metadata.num_prefills else metadata.non_spec_decode_metadata
            conv = phase.causal_conv1d
            starts = metadata.non_spec_query_start_loc[: metadata.num_decodes + 1]
            indices = metadata.non_spec_state_indices_tensor[: metadata.num_decodes]

        conv_state, state = self.kv_cache
        if self._conv_state_dim_first:
            conv_state = conv_state.transpose(-1, -2)
        prefill = not speculative and metadata.num_prefills > 0
        convolved = causal_conv1d(
            packed,
            self._conv_weight,
            conv_state,
            conv.query_start_loc,
            conv.cache_indices,
            run_mode=0 if prefill else 1,
            initial_state_mode=conv.initial_state_mode if prefill else None,
            num_accepted_tokens=accepted,
        )
        q, k, v = (x.view(1, -1, self.local_num_heads, self.head_dim) for x in convolved.chunk(3, dim=-1))
        # GDN orders non-speculative decode tokens before prefill tokens.
        n = metadata.num_decode_tokens if prefill else packed.shape[0]
        if n:
            decoded = run_recurrent_kda(
                q[:, :n],
                k[:, :n],
                v[:, :n],
                raw_gate[:, :n],
                beta[:, :n],
                state,
                starts,
                indices,
                self.A_log,
                self.dt_bias,
                lower_bound=self.gate_lower_bound,
                num_accepted_tokens=accepted,
            )
            if speculative:
                # A captured draft batch can include unused token rows.
                rows = torch.arange(n, device=starts.device, dtype=starts.dtype)
                return torch.where((rows < starts[-1]).view(1, -1, 1, 1), decoded, 0.0)
            if not prefill:
                return decoded
        prompt = self._prefill(metadata, q[:, n:], k[:, n:], v[:, n:], raw_gate[:, n:], beta[:, n:])
        return torch.cat((decoded, prompt), dim=1) if n else prompt

    @eager_break_during_capture
    def _forward(self, q_proj_states, k_proj_states, v_proj_states, g1, beta, core_attn_out):
        by_layer = get_forward_context().attn_metadata
        metadata = by_layer.get(self.prefix) if by_layer else None
        if metadata is None or not metadata.num_actual_tokens:
            return
        assert isinstance(metadata, GDNAttentionMetadata)
        wait_for_kv_layer_from_connector(self.prefix)
        n = metadata.num_actual_tokens
        packed = torch.cat((q_proj_states[:n], k_proj_states[:n], v_proj_states[:n]), dim=-1)
        raw_gate, beta = g1[:, :n], beta[:, :n]
        out = core_attn_out[:, :n]
        has_drafts = metadata.spec_sequence_masks is not None
        if has_drafts and (metadata.num_prefills or metadata.num_decodes):
            for speculative, rows in ((True, metadata.spec_token_indx), (False, metadata.non_spec_token_indx)):
                if rows.numel():
                    result = self._run_group(
                        metadata,
                        packed.index_select(0, rows),
                        raw_gate.index_select(1, rows),
                        beta.index_select(1, rows),
                        speculative=speculative,
                    )
                    out.index_copy_(1, rows, result)
        elif has_drafts or metadata.num_prefills or metadata.num_decodes:
            out.copy_(self._run_group(metadata, packed, raw_gate, beta, speculative=has_drafts))
        maybe_save_kv_layer_to_connector(self.prefix, list(self.kv_cache))
