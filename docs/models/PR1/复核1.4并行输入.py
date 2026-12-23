"""在候选分支根目录用仓库的 CPU 单测环境执行本文件，依赖当前分支 tests/ut 的初始化。
只检查算子接收的数据。没有实际执行多卡通信、录图回放或 NPU 计算。
"""

import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest


def setup_branch(self):
    import torch
    from vllm.model_executor.layers.rotary_embedding.bailing_mrope import (
        BailingMRotaryEmbedding,
    )
    from vllm_ascend import models
    from vllm_ascend.attention.mla_v1 import AscendMLAAttention
    from vllm_ascend.worker.v2.model_states.default import AscendModelState

    config = self.mock_vllm_config
    config.scheduler_config.max_num_batched_tokens = 8
    config.compilation_config.max_cudagraph_capture_size = 0
    config.model_config.hf_text_config.qk_rope_head_dim = 64
    rope = object.__new__(BailingMRotaryEmbedding)
    torch.nn.Module.__init__(rope)
    rope.rotary_dim, rope.spatial_size = 64, 24
    rope.cos_sin_cache = torch.arange(12 * 64, dtype=torch.float32).reshape(12, 64)
    layers = {}
    for name in ("first", "second", "draft"):
        layer = object.__new__(AscendMLAAttention)
        torch.nn.Module.__init__(layer)
        layer.is_draft_layer = name == "draft"
        layer.impl = SimpleNamespace(
            rotary_emb=rope,
            use_mla_rope=True,
            use_flashmla=False,
            use_quant_flashmla=False,
        )
        layers[name] = layer
    config.compilation_config.static_forward_context = layers
    if hasattr(models, "get_mla_rotary_selector"):
        from vllm.v1.worker.gpu.model_states.default import DefaultModelState

        from vllm_ascend.models import get_mla_rotary_selector

        self.assertIsNone(get_mla_rotary_selector(None))
        for layer in layers.values():
            layer.impl.rotary_selector = get_mla_rotary_selector(rope)

        def init(state, *args):
            state.model_config, state.rope_state, state.model = (
                config.model_config,
                MagicMock(),
                SimpleNamespace(),
            )
            state.model_config.use_mla = True

        with (
            patch.object(DefaultModelState, "__init__", init),
            patch(
                "vllm_ascend.worker.v2.model_states.default.get_ascend_config"
            ) as ascend_config,
        ):
            ascend_config.return_value.sparse_kv_offload_config.enabled = False
            state = AscendModelState(config, None, None, self.mock_device)
        self.assertEqual(len(state._mla_rotary_tables), 1)
        table = state._mla_rotary_tables[0]

    else:
        from vllm_ascend.models.bailing_moe_v3 import (
            AscendBailingMoeV3ModelState,
            AscendBailingMoeV3VLForConditionalGeneration,
        )
        from vllm_ascend.worker.v2.model_states import _resolve_ascend_model_state_cls
        from vllm_ascend.worker.v2.model_states.mamba_hybrid import (
            AscendMambaHybridModelState,
        )

        model = object.__new__(AscendBailingMoeV3VLForConditionalGeneration)
        state_cls = _resolve_ascend_model_state_cls(config, model)
        self.assertIs(state_cls, AscendBailingMoeV3ModelState)
        with patch.object(AscendMambaHybridModelState, "__init__", return_value=None):
            state = state_cls(config, model, None, self.mock_device)
        state.model = SimpleNamespace()
        state.rope_state = MagicMock()
        self.assertEqual(len(state.rotary_tables), 1)
        table = state.rotary_tables[0]

    return config, rope, state, table


def pytest_collection_modifyitems(items):
    [item] = items

    def run(self):
        import numpy as np
        import torch
        from types import SimpleNamespace as NS
        from unittest.mock import patch, MagicMock
        import vllm_ascend.attention.mla_v1 as mla
        from vllm_ascend.attention.context_parallel import common_cp, mla_cp
        from vllm_ascend.attention.mla_v1 import (
            AscendAttentionState,
            AscendCommonAttentionMetadata,
        )

        print("source", mla.__file__)
        for dcp, pcp, shard, rank in [
            (2, 1, False, 0),
            (2, 1, False, 1),
            (1, 2, False, 0),
            (1, 2, True, 0),
            (2, 2, False, 1),
        ]:
            for pure in (False, True):
                config, rope, state, table = setup_branch(self)
                config.parallel_config.decode_context_parallel_size = dcp
                config.parallel_config.prefill_context_parallel_size = pcp
                config.parallel_config.cp_kv_cache_interleave_size = 1
                config.parallel_config.pcp_shard_decode_requests = shard
                with (
                    patch.object(mla, "is_dcp_enabled", return_value=dcp > 1),
                    patch.object(
                        common_cp,
                        "get_dcp_group",
                        return_value=NS(world_size=dcp, rank_in_group=rank),
                    ),
                ):
                    cls = mla.AscendMLABackend.get_builder_cls()
                    assert (cls is mla_cp.AscendMlaDCPMetadataBuilder) == (dcp > 1)
                    builder = cls(
                        self.kv_cache_spec,
                        ["draft", "first", "second"],
                        config,
                        self.mock_device,
                    )
                builder.attn_mask_builder = MagicMock()
                builder.chunked_prefill_enabled = False
                n, real, padded = (2, 2, 3) if pure else (3, 5, 6)
                starts = torch.tensor([0, 1, 2, 5][: n + 1])
                indices = torch.tensor([11, 5, 0, 1, 2, 0][:padded])
                lens = torch.tensor([12, 6, 3][:n])
                block = torch.zeros(n, 1)
                flags = torch.tensor([False, False, True][:n])
                context = (
                    NS(
                        global_batch=NS(
                            is_prefilling_np=flags.numpy(),
                            num_reqs=n,
                            seq_lens_np=lens.numpy(),
                        ),
                        global_block_tables=[block],
                        local_to_global_req_indices=np.arange(n),
                    )
                    if pcp > 1
                    else None
                )
                common = AscendCommonAttentionMetadata(
                    query_start_loc=starts,
                    query_start_loc_cpu=starts,
                    seq_lens_cpu=lens,
                    num_reqs=n,
                    num_actual_tokens=real,
                    num_input_tokens=padded,
                    max_query_len=1 if pure else 3,
                    max_seq_len=12,
                    block_table_tensor=block,
                    slot_mapping=torch.arange(padded * pcp),
                    positions=indices,
                    seq_lens=None,
                    is_prefilling=flags,
                    pcp_context=context,
                    pcp_cache_group_idx=0,
                    attn_state=AscendAttentionState.DecodeOnly
                    if pure
                    else AscendAttentionState.ChunkedPrefill,
                )
                batch = NS(
                    num_tokens=real,
                    num_tokens_after_padding=padded,
                    num_reqs=n,
                    positions=indices,
                    idx_mapping=torch.arange(n),
                    query_start_loc=starts,
                )
                P = torch.tensor(
                    [
                        [3, 5, 0, 0, 0, 99, 0],
                        [3, 5, -1, 0, 1, 99, 0],
                        [3, 5, 1, -1, 0, 99, 0],
                    ]
                )[:, :padded]
                P[:, real:] = 99  # intentionally outside the selector table
                state.rope_state.get_positions.return_value = P
                if pure:
                    # Capture-time MLA reads all three query rows. At runtime only two rows
                    # remain, so a retained capture view must also see the updated tail.
                    from dataclasses import replace

                    cap_starts = torch.arange(padded + 1)
                    cap_flags = torch.zeros(padded, dtype=torch.bool)
                    cap_context = (
                        NS(
                            global_batch=NS(
                                is_prefilling_np=cap_flags.numpy(), num_reqs=padded
                            )
                        )
                        if pcp > 1
                        else None
                    )
                    cap_common = replace(
                        common,
                        num_reqs=padded,
                        num_actual_tokens=padded,
                        is_prefilling=cap_flags,
                        query_start_loc=cap_starts,
                        query_start_loc_cpu=cap_starts,
                        block_table_tensor=torch.zeros(padded, 1),
                        seq_lens_cpu=torch.ones(padded, dtype=torch.long),
                        pcp_context=cap_context,
                        positions=torch.zeros(padded, dtype=torch.long),
                    )
                    captured = builder.build_for_cudagraph_capture(cap_common)
                    assert captured.decode.cos.shape[0] == padded
                meta = builder.build(0, common)
                assert isinstance(meta.decode, mla_cp.AscendMLADCPDecodeMetadata) == (
                    dcp > 1
                )
                assert meta.num_decode_tokens == 2
                assert meta.uses_pcp_sharded_layout == (pcp > 1)
                assert (meta.pcp_cos is not None) == shard
                if not pure and pcp > 1:
                    assert meta.prefill.pcp_local_num_input_tokens == padded
                by_layer = dict.fromkeys(["draft", "first", "second"], meta)
                builder.prepare_step_metadata(by_layer, list(by_layer), real, set())
                draft = by_layer["draft"]
                assert draft is not meta and draft.decode is not meta.decode
                assert draft.slot_mapping is meta.slot_mapping
                assert draft.decode.cos.data_ptr() != meta.decode.cos.data_ptr()
                if shard:
                    assert draft.pcp_cos.data_ptr() != meta.pcp_cos.data_ptr()
                    assert draft.pcp_cos.shape[0] == padded
                # 两个方案的主表都由状态对象持有。解码位于表头，构造器应保留同一段存储。
                assert meta.decode.cos.data_ptr() == table.cos.data_ptr()
                assert meta.decode.sin.data_ptr() == table.sin.data_ptr()
                ptrs = (table.cos.data_ptr(), table.sin.data_ptr())
                # Simulate a previous longer batch, force stale tail to be overwritten.
                table.cos[real:padded].fill_(71)
                table.sin[real:padded].fill_(71)

                class StopReader(Exception):
                    pass

                impl_cls = mla_cp.AscendMlaDCPImpl if dcp > 1 else mla.AscendMLAImpl
                impl = object.__new__(impl_cls)
                impl.use_pcp = pcp > 1
                impl.dcp_q_replicate_enabled = False
                impl.q_projection_heads = 1
                impl.qk_head_dim, impl.qk_nope_head_dim = 64, 0
                impl.q_proj = lambda x: (x,)
                impl._q_proj_and_k_up_proj = lambda x: (x, x)
                impl.reorg_decode_q = lambda a, b: (a, b)
                x = torch.zeros((padded, 64))
                for turn in (0, 1):
                    if turn:
                        P[1, 0] = -3
                        if not pure:
                            P[1, 2] = 1
                    state.prepare_inputs(batch, MagicMock())
                    assert ptrs == (table.cos.data_ptr(), table.sin.data_ptr())
                    expected = [
                        torch.cat(
                            [
                                t.repeat(1, 2)[:, None, None, :],
                                torch.full((1, 1, 1, 64), float(fill)),
                            ]
                        )
                        for t, fill in zip(rope.select_cos_sin(P[:, :real]), [1, 0])
                    ]

                    def compare(c, s, lo, hi):
                        torch.testing.assert_close(c, expected[0][lo:hi])
                        torch.testing.assert_close(s, expected[1][lo:hi])

                    compare(table.cos[:padded], table.sin[:padded], 0, padded)

                    def probe(lo, hi, stop=True):
                        def observe(x, c, s, *args, **kw):
                            compare(c, s, lo, hi)
                            assert x.shape[0] == hi - lo
                            if stop:
                                raise StopReader
                            return x

                        return observe

                    impl.rope_single = probe(0, 2)
                    with pytest.raises(StopReader):
                        impl.mla_preprocess_decode(x, x, None, meta)
                    if pure:
                        impl.rope_single = probe(0, padded)
                        with pytest.raises(StopReader):
                            impl.mla_preprocess_decode(x, x, None, captured)
                    if not pure:
                        impl.rope_single = probe(2, real, False)
                        impl.exec_kv_prefill = probe(2, padded if pcp > 1 else real)
                        with pytest.raises(StopReader):
                            impl.mla_preprocess_prefill(x, x, None, meta)
                    if shard:
                        # 分卡解码还会读本卡整段的系数，草稿也要保留自己的表及补齐行。
                        for values, want, fill in zip(
                            (draft.pcp_cos, draft.pcp_sin),
                            rope.select_cos_sin(indices[:real]),
                            (1, 0),
                        ):
                            torch.testing.assert_close(
                                values[:real], want.repeat(1, 2)[:, None, None, :]
                            )
                            assert values[real:padded].eq(fill).all()
                        compare(meta.pcp_cos, meta.pcp_sin, 0, padded)
                        assert meta.pcp_prolog_decode_rows == (padded if pure else 2)
                        impl._run_prolog_v3 = probe(0, padded if pure else 2)
                        with (
                            patch.object(
                                mla, "get_pcp_group", return_value=NS(world_size=pcp)
                            ),
                            pytest.raises(StopReader),
                        ):
                            impl._pcp_preprocess_decode_prolog(
                                "first", x, None, meta, (x, x, indices)
                            )
                print(
                    f"PASS dcp={dcp} rank={rank} pcp={pcp} shard={shard} capture_metadata={pure} real={real} padded={padded} rounds=2",
                    flush=True,
                )

    setattr(item.cls, item.name, run)
    item._obj = run.__get__(item.instance, item.cls)


if __name__ == "__main__":
    sys.path.insert(0, str(Path.cwd()))
    sys.exit(
        pytest.main(
            [
                "-q",
                "-s",
                "-p",
                "no:cacheprovider",
                "--tb=short",
                "tests/ut/attention/test_mla_v1.py::TestAscendMLAMetadataBuilderBuild::test_model_rotary_rows_are_updated_after_metadata_build",
            ],
            plugins=[sys.modules[__name__]],
        )
    )
