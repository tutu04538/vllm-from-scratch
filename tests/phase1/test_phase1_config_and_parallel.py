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
from dsv4_vllm.model_executor.models.deepseek_v4.layout import CacheLayout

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


def test_cache_layout_bounds():
    layout = CacheLayout(blocks=8192, max_requests=128, max_len=9216, max_batch_tokens=2048)
    assert layout.swa_pages == 1 + 3 * 128 + 32
    assert layout.c4_state_pages == 1 + 2 * 128 + 256
    assert layout.c128_state_pages == 1 + 16 * 128 + 256
    sizes = layout.sizes([0, 0, 4, 128])
    assert all(v > 0 for v in sizes.values())
