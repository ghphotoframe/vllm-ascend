"""在方案三的 vllm-ascend 根目录和 CPU 单测环境执行。模拟设备，使用仓库的真实分组与注册流程。"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path.cwd()))
from types import SimpleNamespace as NS
from unittest.mock import MagicMock, patch
from tests.ut import conftest
import torch
import vllm_ascend
from vllm import ModelRegistry
from vllm.config import set_current_vllm_config, CompilationConfig, CUDAGraphMode
from vllm.transformers_utils.configs.bailing_moe_v3_vl import BailingMoeV3VLConfig
from vllm.model_executor.models.bailing_moe_v3 import _build_mla_rotary_embedding
from vllm.v1.worker.utils import AttentionGroup
from vllm_ascend.attention.mla_v1 import (
    AscendMLAAttention,
    AscendMLABackend,
    AscendAttentionState,
)
from vllm_ascend.worker.v2.model_states.mamba_hybrid import AscendMambaHybridModelState
from vllm_ascend.worker.v2.model_states import init_asecnd_model_state
from vllm_ascend.worker.v2.attn_utils import build_attn_metadata
from tests.ut.attention.test_mla_v1 import TestAscendMLAMetadataBuilderBuild

print("source", vllm_ascend.__file__)
vllm_ascend.register_model()
case = TestAscendMLAMetadataBuilderBuild()
case.setUp()
config, device = case.mock_vllm_config, case.mock_device
config.scheduler_config.max_num_batched_tokens = 8
config.compilation_config.max_cudagraph_capture_size = 10
config.model_config.hf_text_config.qk_rope_head_dim = 64
config.model_config.is_hybrid = True
config.model_config.enable_prompt_embeds = False


def instantiate(section, mtp):
    config.speculative_config = NS(num_speculative_tokens=3) if mtp else None
    config.num_spec_tokens_for_verification = 3 if mtp else 0
    vl = BailingMoeV3VLConfig(
        text_config={"max_position_embeddings": 64}, mrope_section=section
    )
    arch = vl.architectures[0]
    cls, key = ModelRegistry.resolve_model_cls(arch, NS(model_impl="vllm"))
    config.model_config.architecture = key
    model = object.__new__(cls)
    torch.nn.Module.__init__(model)
    layers = {}
    for name in ["first", "second", "draft"] if mtp else ["first", "second"]:
        with set_current_vllm_config(
            NS(compilation_config=CompilationConfig(custom_ops=["none"]))
        ):
            rope = _build_mla_rotary_embedding(vl.text_config, 64)
        layer = object.__new__(AscendMLAAttention)
        torch.nn.Module.__init__(layer)
        layer.is_draft_layer = name == "draft"
        layer.impl = NS(
            rotary_emb=rope,
            use_mla_rope=True,
            use_flashmla=False,
            use_quant_flashmla=False,
        )
        layers[name] = layer
    config.compilation_config.static_forward_context = layers
    with patch.object(AscendMambaHybridModelState, "__init__", return_value=None):
        state = init_asecnd_model_state(config, model, None, device)
    assert state.__class__.__name__ == "AscendBailingMoeV3ModelState"
    state.vllm_config = config
    state.num_accepted_tokens_gpu = torch.ones(8, dtype=torch.int32)
    state.prefix_caching = False
    state.recoverssm = None
    state.model_config = config.model_config
    state.model = model
    state.rope_state = MagicMock()
    return vl.mrope_section, rope, state


def groups_for(layout):
    result = []
    for names in layout:
        group = AttentionGroup(AscendMLABackend, names, case.kv_cache_spec, 0)
        group.create_metadata_builders(config, device)
        builder = group.get_metadata_builder(0)
        builder.attn_mask_builder = MagicMock()
        builder.chunked_prefill_enabled = False
        result.append(group)
    return [result]


def assemble(groups, phase, offset, state=None):
    if phase == "prefill":
        starts, lens, raw = [0, 1, 2, 7], [12, 6, 5], [11, 5, 0, 1, 2, 3, 4, 0]
    elif phase == "capture":
        starts, lens, raw = [0, 1, 2, 3], [1, 1, 1], [0, 0, 0]
    else:
        starts, lens, raw = [0, 1, 2], [12, 6], [11, 5, 0]
    n = len(lens)
    count, width = starts[-1], len(raw)
    lens, raw, starts = torch.tensor(lens), torch.tensor(raw), torch.tensor(starts)
    raw[:count] += offset
    batch = NS(
        num_tokens=count,
        num_tokens_after_padding=width,
        num_reqs=n,
        positions=raw,
        idx_mapping=torch.arange(n),
        query_start_loc=starts,
    )
    if state is not None:
        batch.is_dummy = phase == "capture"
        batch.num_reqs_after_padding = n
        batch.is_prefilling_np = (starts.diff() > 1).numpy()
        batch.prefill_runs_as_decode_np = None
        batch.num_draft_tokens_per_req = None
        batch.num_scheduled_tokens = starts.diff().numpy()
        batch.mamba_prefill_checkpoints = None
        batch.query_start_loc_np = starts.numpy()
        batch.seq_lens = lens
        batch.seq_lens_np = lens.numpy()
        batch.dcp_local_seq_lens = None
        batch.attn_state = (
            AscendAttentionState.ChunkedPrefill
            if phase == "prefill"
            else AscendAttentionState.DecodeOnly
        )
        metadata = state.prepare_attn(
            batch,
            CUDAGraphMode.FULL if phase == "decode" else CUDAGraphMode.NONE,
            (torch.zeros(n, 1, dtype=torch.int32),),
            torch.arange(width).view(1, -1),
            groups,
            NS(kv_cache_groups=[None]),
            for_capture=phase == "capture",
        )
        assert metadata is state.attn_metadata
    else:
        metadata = build_attn_metadata(
            attn_groups=groups,
            num_reqs=n,
            num_tokens=width,
            num_actual_tokens=count,
            num_input_tokens=width,
            num_actual_reqs=n,
            query_start_loc_gpu=starts,
            query_start_loc_cpu=starts,
            max_query_len=5 if phase == "prefill" else 1,
            seq_lens=lens,
            seq_lens_np=lens.numpy(),
            max_seq_len=64,
            block_tables=[torch.zeros(n, 1, dtype=torch.int32)],
            slot_mappings=torch.arange(width).view(1, -1),
            kv_cache_config=NS(kv_cache_groups=[None]),
            positions=raw,
            is_prefilling=(starts.diff() > 1),
            for_cudagraph_capture=phase == "capture",
            attn_state=AscendAttentionState.ChunkedPrefill
            if phase == "prefill"
            else AscendAttentionState.DecodeOnly,
            skip_ring_state_update=False,
        )
    P = torch.tensor(
        [
            [3, 5, 0, 0, 0, 1, 1, 0],
            [3, 5, -1, 0, 1, -1, 1, 0],
            [3, 5, 1, -1, 0, 1, -1, 0],
        ]
    )[:, :width].clone()
    P[:, 0] += offset
    P[:, count:] = 99
    return metadata, batch, P


def check(meta, coords, count, rope):
    cos, sin = rope.select_cos_sin(coords[..., :count])
    for v, field, pad in ((cos, "cos", 1), (sin, "sin", 0)):
        truth = v.repeat(1, 2)[:, None, None, :]
        decode = getattr(meta.decode, field)
        active = meta.num_decode_tokens
        torch.testing.assert_close(decode[:active], truth[:active])
        assert decode[active:].eq(pad).all()
        if meta.prefill is not None:
            prompt = getattr(meta.prefill, field)
            torch.testing.assert_close(prompt[: count - active], truth[active:count])
            assert prompt[count - active :].eq(pad).all()


def run(section, layout):
    resolved, rope, state = instantiate(section, "draft" in sum(layout, []))
    groups = groups_for(layout)
    all_names = sorted(sum(layout, []))
    pointers = {}
    target = state if "first" in all_names else None
    captured, _, _ = assemble(groups, "capture", 0, target)
    for mode in ["decode", "prefill"]:
        for offset in [0, 2]:
            by_layer, b, P = assemble(groups, mode, offset, target)
            assert sorted(by_layer) == all_names
            if "first" in by_layer:
                state.rope_state.get_positions.return_value = P
                result = state.prepare_inputs(b, MagicMock())
                assert result["positions"] is P
                assert by_layer["first"] is by_layer["second"]
            if "first" in by_layer and "draft" in by_layer:
                assert by_layer["first"] is not by_layer["draft"]
                assert (
                    by_layer["first"].decode.cos.data_ptr()
                    != by_layer["draft"].decode.cos.data_ptr()
                )
            for name in all_names:
                coords = b.positions if name == "draft" else P
                check(by_layer[name], coords, b.num_tokens, rope)
                if mode == "decode":
                    old = captured[name].decode
                    c, s = rope.select_cos_sin(coords[..., : b.num_tokens])
                    torch.testing.assert_close(old.cos[:2, 0, 0], c.repeat(1, 2))
                    torch.testing.assert_close(old.sin[:2, 0, 0], s.repeat(1, 2))
                    assert old.cos[2].eq(1).all() and old.sin[2].eq(0).all()
                before = pointers.setdefault(name, by_layer[name].decode.cos.data_ptr())
                assert before == by_layer[name].decode.cos.data_ptr()
                assert before == captured[name].decode.cos.data_ptr()
    if "first" in all_names and "draft" in all_names:
        saved = by_layer["first"].decode.cos.clone()
        fresh = groups_for([["draft"]])
        draft, b2, _ = assemble(fresh, "decode", 5)
        check(draft["draft"], b2.positions, b2.num_tokens, rope)
        torch.testing.assert_close(by_layer["first"].decode.cos, saved)
    print(
        "PASS",
        resolved,
        layout,
        "capture+decode+prefill, alternating batches and position sources",
    )


try:
    with patch(
        "vllm_ascend.attention.utils.is_pd_decode_recompute_scheduler_enabled",
        return_value=False,
    ):
        for section in [None, [8, 12, 12]]:
            for layout in [
                [["first", "second", "draft"]],
                [["draft", "first", "second"]],
                [["first", "second"]],
                [["draft"]],
                [["first", "second"], ["draft"]],
            ]:
                run(section, layout)
finally:
    case.tearDown()
    case.doCleanups()
