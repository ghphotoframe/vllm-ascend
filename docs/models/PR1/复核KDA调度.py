"""在 vllm-ascend 仓库的 CPU 单测快照运行。详见 PR1/1.2.md。"""
import inspect
from types import SimpleNamespace as NS
from unittest.mock import patch

import torch


def test_alignment_and_scheduling():
    from vllm.model_executor.layers.mamba import abstract
    from vllm.model_executor.models.bailing_moe_v3 import BailingMoeV3KimiDeltaAttention as Upstream
    from vllm.models.kimi_k3.nvidia.kda import KimiK3DeltaAttention as UpstreamKimi, resolve_kda_prefill_backend
    from vllm.v1.core.sched.scheduler import Scheduler
    from vllm.v1.core.single_type_kv_cache_manager import MambaManager
    from vllm_ascend.ops.bailing_moe_v3_kda import AscendBailingMoeV3KimiDeltaAttention as Ascend
    from vllm_ascend.models.kimi_k3.kimi_k3 import AscendKimiK3DeltaAttention as Kimi

    # 跳过权重与硬件初始化，只调用层的能力查询方法。
    ling = object.__new__(Ascend)
    kimi = object.__new__(Kimi)
    kimi.kda_prefill_backend = resolve_kda_prefill_backend("auto", 128, torch.bfloat16, torch.float32, -5.0)
    print("\nKimi auto backend", kimi.kda_prefill_backend)
    assert kimi.kda_prefill_backend == "triton"
    kimi._ascend_internal_checkpoint_enabled = False
    # 直接调无装饰的上游分段函数，隔离平台的额外分支。
    split = inspect.unwrap(Scheduler._mamba_block_aligned_split)

    def schedule(layer):
        cfg = NS(cache_config=NS(enable_prefix_caching=True, block_size=128, prefix_match_unit=None,
                                 mamba_block_size=128))
        with patch.object(abstract, "get_layers_from_vllm_config", return_value={"kda": layer}):
            align = abstract.get_kv_cache_checkpoint_alignment(cfg)
        sched = NS(cache_config=cfg.cache_config, hash_block_size=128, block_size=128,
                   mamba_partial_cache_hit=False, mamba_shared_prefix_checkpoint=False,
                   mamba_has_prefill_checkpoint_blocks=align is not None,
                   mamba_prefill_checkpoint_alignment=align, num_hash_lookahead_tokens=0)
        mgr = NS(has_prefill_checkpoint_blocks=align is not None, prefill_checkpoint_alignment=align,
                 block_size=128, block_pool=NS(num_hash_lookahead_tokens=0, hash_block_size=128),
                 cache_hit_alignment_tokens=128, _is_prefill_chunk=MambaManager._is_prefill_chunk)
        req = NS(num_computed_tokens=0, num_prompt_tokens=160, num_tokens=160, shared_prefix_boundary=0)
        steps = []
        while req.num_computed_tokens < 160:
            start = req.num_computed_tokens
            count = split(sched, req, 160 - start)
            assert 0 < count <= 160 - start
            offset = MambaManager._select_prefill_checkpoint(mgr, start, start + count, 160, 160, None)
            steps.append((count, offset))
            req.num_computed_tokens += count
        return align, steps

    # 1.2 中方法总是返回 None。3.2 在是否满足前提的两种判定下检查接口。
    ling._ascend_internal_checkpoint_enabled = False
    current = schedule(ling)
    if "initialize_kda_checkpoints" in vars(inspect.getmodule(Ascend)):
        ling._ascend_internal_checkpoint_enabled = True
        enabled = schedule(ling)
        print("Ling PR3 enabled", enabled)
        assert enabled == (64, [(160, 128)])
        ling._ascend_internal_checkpoint_enabled = False
    # 模拟删掉子类的覆盖。其余变量不变，直接使用父类方法。
    with patch.object(Ascend, "get_cache_checkpoint_alignment", Upstream.get_cache_checkpoint_alignment):
        inherited = schedule(ling)
    kimi_result = schedule(kimi)
    print("Ling without internal export", current)
    print("Ling inherited", inherited)
    if Kimi.get_cache_checkpoint_alignment is not UpstreamKimi.get_cache_checkpoint_alignment:
        print("Kimi K3 without internal export", kimi_result)
        assert kimi_result == (None, [(128, 0), (32, 0)])
        kimi._ascend_internal_checkpoint_enabled = True
        kimi_result = schedule(kimi)
        print("Kimi K3 PR3 enabled", kimi_result)
    else:
        print("Kimi K3 inherited", kimi_result)
    assert current == (None, [(128, 0), (32, 0)])
    assert inherited == kimi_result == (64, [(160, 128)])

