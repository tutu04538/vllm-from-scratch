"""CPU unit tests for Phase 1 config, layout, and parallel_state abstractions."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

from dsv4_vllm.config import (
    CacheConfig,
    CompilationConfig,
    KernelConfig,
    ModelConfig,
    ParallelConfig,
    SchedulerConfig,
    SpeculativeConfig,
    VllmConfig,
)
from dsv4_vllm.distributed.parallel_state import GroupCoordinator
from dsv4_vllm.v1.kv_cache_interface import build_deepseek_v4_kv_cache_groups

MODEL_DIR = Path("/data/syh/models/DeepSeek-V4-Flash-0731")


@pytest.mark.skipif(not MODEL_DIR.exists(), reason="DeepSeek-V4 checkpoint not mounted")
def test_vllm_config_from_model_path():
    cfg = VllmConfig.from_model_path(
        MODEL_DIR,
        moe_backend="hybrid",
        mhc_backend="tilelang",
        compress_backend="cute",
    )
    assert cfg.model_config.num_hidden_layers == 43
    assert cfg.model_config.hidden_size == 4096
    assert cfg.model_config.n_routed_experts == 256
    assert cfg.model_config.num_experts_per_tok == 6
    assert cfg.parallel_config.world_size == 8
    assert cfg.parallel_config.expert_parallel_size == 8
    assert cfg.kernel_config.moe_backend == "hybrid"
    assert cfg.kernel_config.mhc_backend == "tilelang"
    assert cfg.kernel_config.compress_backend == "cute"


def test_config_validation():
    with pytest.raises(ValueError):
        ParallelConfig(tensor_parallel_size=0)
    with pytest.raises(ValueError):
        CacheConfig(block_size=128)
    with pytest.raises(ValueError):
        KernelConfig(moe_backend="invalid")  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        SpeculativeConfig(method="dspark", num_speculative_tokens=9)


def test_group_coordinator_single_rank_helpers():
    g = GroupCoordinator([0], 0, 0, None, group_name="tp")
    x = torch.randn(5, 8)
    assert torch.equal(g.all_reduce(x), x)
    assert torch.equal(g.all_gather_single(x), x)
    assert torch.equal(g.reduce_scatter_single(x), x)
    assert torch.equal(g.shard_tokens(x), x)
    assert torch.equal(g.gather_tokens(x, 5), x)
    assert g.local_expert_range(256) == range(0, 256)

    ep8 = GroupCoordinator(list(range(8)), 3, 3, None, group_name="ep")
    assert ep8.local_expert_range(256) == range(96, 128)


def test_hybrid_kv_cache_groups():
    ratios = [0, 0] + [4] * 21 + [128] * 20
    groups, bytes_per_block, n_main, n_aux, n_c128_kv, split_idx = build_deepseek_v4_kv_cache_groups(ratios)
    assert len(groups) == 5
    assert [g.name for g in groups] == ["swa_lo", "swa_hi", "full_history", "c4_state", "c128_state"]
    assert n_main == 22 and n_aux == 21 and n_c128_kv == 20 and split_idx == 22
    assert bytes_per_block > 0
