# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Actual NPU bounded KV writer for Ling VL's direct-Q hybrid cache."""

from types import SimpleNamespace

import torch
import torch_npu
from vllm.model_executor.layers.rotary_embedding import BailingMRotaryEmbedding

import vllm_ascend.ops  # noqa: F401  # Register ops before attention/device imports.
from vllm_ascend.attention.mla_v1 import AscendMLAImpl
from vllm_ascend.device.hardware_profile import HardwareCapability, get_current_hardware_profile

BLOCK_SIZE = 256
NOPE_DIM = 512
ROPE_DIM = 64
FUSED_DIM = NOPE_DIM + ROPE_DIM
SENTINEL = -37


def _impl():
    torch.npu.set_device(0)
    impl = AscendMLAImpl.__new__(AscendMLAImpl)
    impl.rotary_emb = object.__new__(BailingMRotaryEmbedding)
    impl.q_lora_rank = impl.fused_qkv_a_proj = impl.q_a_layernorm = None
    impl.support_fp8_attention = get_current_hardware_profile().supports(HardwareCapability.FP8_ATTENTION)
    impl.is_draft_model = False
    impl.use_mla_rope = True
    impl.dtype = torch.bfloat16
    impl.kv_lora_rank, impl.qk_rope_head_dim, impl.num_kv_heads = NOPE_DIM, ROPE_DIM, 1
    impl.fa_quant_layer = impl.enable_kv_nz = impl.use_pcp = impl.use_dcp = False
    impl.kv_a_layernorm = SimpleNamespace(
        weight=torch.rand(NOPE_DIM, dtype=impl.dtype, device="npu"), variance_epsilon=1e-6
    )
    impl.vllm_config = SimpleNamespace(
        scheduler_config=SimpleNamespace(max_num_batched_tokens=8),
        compilation_config=SimpleNamespace(cudagraph_capture_sizes=[4, 16]),
        cache_config=SimpleNamespace(block_size=BLOCK_SIZE),
    )
    impl._strided_kv_workspace = None
    impl._prepare_strided_kv_workspace()
    assert impl._uses_strided_kv_adapter()
    return impl


def _cache():
    page = BLOCK_SIZE * FUSED_DIM + 128
    offset = 16
    backing = torch.full((offset + 3 * page,), SENTINEL, dtype=torch.bfloat16, device="npu")
    nope = backing.as_strided((3, BLOCK_SIZE, 1, NOPE_DIM), (page, NOPE_DIM, NOPE_DIM, 1), offset)
    rope = backing.as_strided(
        (3, BLOCK_SIZE, 1, ROPE_DIM), (page, ROPE_DIM, ROPE_DIM, 1), offset + BLOCK_SIZE * NOPE_DIM
    )
    return backing, (nope, rope)


def _inputs():
    kv = torch.randn(4, FUSED_DIM, dtype=torch.bfloat16, device="npu")
    angles = torch.randn(4, ROPE_DIM // 2, device="npu")
    cos = angles.cos().to(kv.dtype).repeat(1, 2)[:, None, None]
    sin = angles.sin().to(kv.dtype).repeat(1, 2)[:, None, None]
    slots = torch.tensor([BLOCK_SIZE - 1, BLOCK_SIZE, 2 * BLOCK_SIZE + 5, -1], device="npu")
    return kv, cos, sin, slots


def _dense_reference(impl, kv, cos, sin):
    nope = torch.empty(1, BLOCK_SIZE, 1, NOPE_DIM, dtype=kv.dtype, device=kv.device)
    rope = torch.empty(1, BLOCK_SIZE, 1, ROPE_DIM, dtype=kv.dtype, device=kv.device)
    torch_npu.npu_kv_rmsnorm_rope_cache(
        kv.view(4, 1, 1, FUSED_DIM),
        impl.kv_a_layernorm.weight,
        cos,
        sin,
        torch.arange(4, dtype=torch.int64, device=kv.device),
        rope,
        nope,
        epsilon=impl.kv_a_layernorm.variance_epsilon,
        cache_mode="PA",
        is_output_kv=False,
    )
    return rope.flatten(0, 1)[:4].cpu(), nope.flatten(0, 1)[:4].cpu()


def _expected_backing(backing, cache, slots, reference):
    expected = backing.cpu().clone()
    for component, values in zip(cache, reversed(reference)):
        view = expected.as_strided(component.shape, component.stride(), component.storage_offset())
        for token, slot in enumerate(slots.cpu().tolist()):
            if slot >= 0:
                view[slot // BLOCK_SIZE, slot % BLOCK_SIZE].copy_(values[token])
    return expected


@torch.inference_mode()
def test_bailing_mla_writer_preserves_padding_and_skips_invalid_slots():
    impl = _impl()
    backing, cache = _cache()
    kv, cos, sin, slots = _inputs()
    reference = _dense_reference(impl, kv, cos, sin)
    expected = _expected_backing(backing, cache, slots, reference)
    rope, nope = impl._exec_strided_kv_writer(kv, cos, sin, cache, slots)
    torch.testing.assert_close(rope.cpu(), reference[0], rtol=0, atol=0)
    torch.testing.assert_close(nope.cpu(), reference[1], rtol=0, atol=0)
    torch.testing.assert_close(backing.cpu(), expected, rtol=0, atol=0)
