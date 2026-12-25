"""CacheConfig mirroring `vllm/config/cache.py`."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class CacheConfig:
    """KV cache block sizing, prefix caching, and GPU memory budget."""

    block_size: int = 64
    history_block_size: int = 256
    kv_cache_dtype: str = "fp8"
    gpu_memory_utilization: float = 0.94
    num_gpu_blocks: int | None = None
    memory_budget_gib: float | None = None
    enable_prefix_caching: bool = False

    def __post_init__(self) -> None:
        if self.block_size != 64:
            raise ValueError("DeepSeek-V4 SM120 SWA page size is fixed to 64")
        if not 0.0 < self.gpu_memory_utilization <= 1.0:
            raise ValueError("gpu_memory_utilization must be in (0, 1]")
