# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import torch

import vllm_ascend.ops.bailing_moe_v3_kda as kda
from vllm_ascend.attention.gdn_attn_builder import _compact_empty_segments


class TestBailingKDA(unittest.TestCase):
    def setUp(self):
        cls = kda.AscendBailingMoeV3KimiDeltaAttention
        self.layer = object.__new__(cls)
        torch.nn.Module.__init__(self.layer)
        self.layer.prefix = "model.layers.0.self_attn"
        self.layer.head_dim = 2
        self.layer.local_num_heads = 1
        self.layer._conv_weight = None

    def test_v3_kda_uses_the_registered_ascend_layer(self):
        from vllm.model_executor.models.bailing_moe_v3 import BailingMoeV3KimiDeltaAttention

        # Exercise PluggableLayer selection without allocating model weights.
        layer = BailingMoeV3KimiDeltaAttention.__new__(BailingMoeV3KimiDeltaAttention)
        self.assertIs(type(layer), kda.AscendBailingMoeV3KimiDeltaAttention)

    def test_final_state_only_prefill_requires_scheduler_split(self):
        self.assertIsNone(self.layer.get_cache_checkpoint_alignment())

    def test_pack_convolutions_and_reload(self):
        layer = self.layer
        weights = torch.arange(24, dtype=torch.float32).reshape(6, 1, 4)
        layer.q_conv1d, layer.k_conv1d, layer.v_conv1d = (SimpleNamespace(weight=w) for w in weights.chunk(3))
        layer.process_weights_after_loading(torch.bfloat16)
        packed = layer._conv_weight
        torch.testing.assert_close(packed, weights.squeeze(1).t().bfloat16())
        weights[4:].add_(7)
        layer.process_weights_after_loading(torch.bfloat16)
        self.assertIs(packed, layer._conv_weight)
        torch.testing.assert_close(packed, weights.squeeze(1).t().bfloat16())

    def test_raw_decay_and_sigmoid_beta(self):
        layer = self.layer
        layer.separate_b_proj = False
        layer.projection_size_per_partition = 2
        layer.qkvb_proj = lambda x: (torch.cat((x, x, x, x[:, :1]), dim=1),)
        layer.f_proj = lambda x: (x + 4,)
        layer.g_proj = lambda x: (x - 1,)
        layer.o_proj = lambda x: (x,)
        layer.o_norm = MagicMock(side_effect=lambda core, gate: core + gate)
        x = torch.tensor([[0.0, 2.0], [1.0, 3.0]])
        output = torch.empty_like(x)

        def dispatch(q, k, v, raw_gate, beta, core, prefix):
            torch.testing.assert_close(raw_gate.reshape_as(x), x + 4)
            torch.testing.assert_close(beta.flatten(), x[:, 0].sigmoid())
            core.copy_(raw_gate)

        with patch.object(torch.ops.vllm, "bailing_v3_kda_attention", dispatch, create=True):
            layer.forward(x, torch.arange(2), output)
        torch.testing.assert_close(output, 2 * x + 3)

    def test_mixed_decode_and_prefill_keep_distinct_pages(self):
        for empty_first in (False, True):
            with self.subTest(empty_first=empty_first):
                self._check_mixed_pages(empty_first)

    def _check_mixed_pages(self, empty_first):
        layer = self.layer
        layer._conv_state_dim_first = False
        layer.A_log = layer.dt_bias = torch.zeros(1)
        layer.gate_lower_bound = -5.0
        state = torch.arange(5.0).view(5, 1, 1, 1).expand(-1, 1, 2, 2).clone()
        layer.kv_cache = (torch.zeros(5, 3, 6), state)
        layer._ascend_kda_state_copy = MagicMock()
        layer._ascend_kda_state_copy.gather.side_effect = lambda s, i, f: s[i] * f[:, None, None, None]
        layer._ascend_kda_state_copy.scatter.side_effect = lambda s, x, i: s.index_copy_(0, i, x)
        # A valid page (2) with no tokens must remain untouched next to active pages 4 and 1.
        pages = torch.tensor([3, 2, 4, 1] if empty_first else [3, 4, 1])
        starts = torch.tensor([0, 1, 1, 3, 5] if empty_first else [0, 1, 3, 5])
        flags = torch.tensor([True, False, True, False] if empty_first else [True, True, False])
        conv = SimpleNamespace(query_start_loc=starts, cache_indices=pages, initial_state_mode=flags)
        offsets = tuple((starts[1:] - starts[1]).tolist())
        compact, _, keep = _compact_empty_segments(offsets, None, device=pages.device)
        if empty_first:
            self.assertEqual(keep.device, pages.device)
            self.assertEqual(keep.tolist(), [False, True, True])
        chunk = SimpleNamespace(
            cu_seqlens_host=offsets,
            cu_seqlens_kern=tuple(compact),
            keep_meta=keep,
            chunk_indices_chunk64_host=(0, 0, 1, 0),
        )
        metadata = SimpleNamespace(
            num_decodes=1,
            num_decode_tokens=1,
            num_prefills=len(pages) - 1,
            checkpoint=None,
            non_spec_query_start_loc=starts,
            non_spec_state_indices_tensor=pages,
            prefill_state_indices=pages[1:],
            prefill_has_initial_state=flags[1:],
            non_spec_prefill_metadata=SimpleNamespace(causal_conv1d=conv, chunk=chunk),
        )

        def decode(q, k, v, g, b, s, lengths, slots, *args, **kwargs):
            torch.testing.assert_close(slots, pages[:1])
            s[slots] += 10
            return q + 1

        def prefill(q, k, v, g, b, initial, lengths, *args, **kwargs):
            self.assertEqual(lengths, (0, 2, 4))
            torch.testing.assert_close(initial[:, 0, 0, 0], torch.tensor([4.0, 0.0]))
            return q + 2, initial + 20

        x = torch.arange(30.0).view(5, 6)
        with (
            patch.object(kda, "causal_conv1d", side_effect=lambda x, *a, **kw: x),
            patch.object(kda, "run_recurrent_kda", side_effect=decode),
            patch.object(kda, "run_chunk_kda", side_effect=prefill),
        ):
            result = layer._run_group(metadata, x, torch.zeros(1, 5, 1, 2), torch.ones(1, 5, 1), speculative=False)
        torch.testing.assert_close(result.reshape(5, 2), x[:, :2] + torch.tensor([1, 2, 2, 2, 2])[:, None])
        torch.testing.assert_close(state[:, 0, 0, 0], torch.tensor([0.0, 20.0, 2.0, 13.0, 24.0]))
