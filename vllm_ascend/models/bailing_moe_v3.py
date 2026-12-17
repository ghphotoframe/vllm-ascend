# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Bailing V3 MLA output geometry."""

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from vllm.config import ModelConfig


_TEXT_ARCHITECTURES = ("BailingMoeV3ForCausalLM", "BailingMoeV3MTPModel")


def is_bailing_moe_v3(model_config: "ModelConfig | None") -> bool:
    # VL and audio models can embed a V3 text backbone under a different outer architecture.
    architecture = getattr(model_config, "architecture", None)
    if architecture in _TEXT_ARCHITECTURES or architecture == "BailingMoeV3VLForConditionalGeneration":
        return True
    text = getattr(model_config, "hf_text_config", None)
    # A resolved text model takes precedence over other candidates in its config.
    if architecture and text is getattr(model_config, "hf_config", None):
        return False
    architectures = getattr(text, "architectures", None) or ()
    return any(name in _TEXT_ARCHITECTURES for name in architectures)


def mla_output_size(num_local_heads: int, v_head_dim: int) -> int:
    # BailingMoeV3MLAAttention applies its gate and dense projection after MLA.
    return num_local_heads * v_head_dim
