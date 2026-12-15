"""Hybrid KV cache coordinator and manager mirroring `vllm/v1/core/kv_cache_coordinator.py`
and `vllm/v1/core/kv_cache_manager.py`.

DeepSeek-V4 uses 3 hybrid attention cache groups (SWA-128, C4 compressed, C128 compressed)
driven from a unified logical 64-token block pool; `HybridKVCacheCoordinator` tracks
logical block allocation while exposing the exact `CacheLayout` physical page capacities
for the SWA/C4/C128/History pools owned by MRV2 `BlockTables`.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import ceil

from ...model_executor.models.deepseek_v4.layout import PAGE, CacheLayout
from ..request import Request
from .block_pool import BlockPool, KVCacheBlock


@dataclass(frozen=True)
class KVCacheBlocks:
    """Allocated logical blocks for one request (matches vLLM `KVCacheBlocks` interface)."""

    blocks: tuple[KVCacheBlock, ...]

    def get_block_ids(self) -> tuple[list[int], ...]:
        return ([b.block_id for b in self.blocks],)


class HybridKVCacheCoordinator:
    """Coordinates logical KV block allocation across DeepSeek-V4's hybrid attention groups."""

    def __init__(
        self,
        block_pool: BlockPool,
        block_size: int,
        max_model_len: int,
        max_num_seqs: int,
        max_num_batched_tokens: int,
    ) -> None:
        self.block_pool = block_pool
        self.block_size = block_size
        self.max_model_len = max_model_len
        self.layout = CacheLayout(
            blocks=block_pool.num_gpu_blocks,
            max_requests=max_num_seqs,
            max_len=max_model_len,
            max_batch_tokens=max_num_batched_tokens,
        )
        self.req_to_blocks: dict[str, list[KVCacheBlock]] = {}

    def get_num_free_blocks(self) -> int:
        return self.block_pool.get_num_free_blocks()

    def get_blocks(self, request_id: str) -> KVCacheBlocks:
        return KVCacheBlocks(tuple(self.req_to_blocks.get(request_id, ())))

    def get_block_ids(self, request_id: str) -> tuple[int, ...]:
        return tuple(b.block_id for b in self.req_to_blocks.get(request_id, ()))

    def allocate_slots(
        self,
        request: Request,
        num_new_tokens: int,
        *,
        reserve_full_history: bool = False,
    ) -> KVCacheBlocks | None:
        existing = self.req_to_blocks.get(request.request_id, [])
        end_pos = request.num_computed_tokens + num_new_tokens
        fit_pos = max(end_pos, request.num_tokens) if reserve_full_history else end_pos
        needed_total_for_fit = ceil(fit_pos / self.block_size)
        if needed_total_for_fit > len(existing) + self.block_pool.get_num_free_blocks():
            return None
        needed_now = ceil(end_pos / self.block_size)
        missing = needed_now - len(existing)
        if missing > 0:
            new_blocks = self.block_pool.get_new_blocks(missing)
            self.req_to_blocks.setdefault(request.request_id, []).extend(new_blocks)
        return self.get_blocks(request.request_id)

    def free(self, request_id: str) -> None:
        blocks = self.req_to_blocks.pop(request_id, None)
        if blocks:
            self.block_pool.free_blocks(blocks)


class KVCacheManager:
    """High-level KV cache manager mirroring `vllm/v1/core/kv_cache_manager.py`."""

    def __init__(
        self,
        num_gpu_blocks: int,
        max_model_len: int,
        max_num_seqs: int,
        max_num_batched_tokens: int,
        block_size: int = PAGE,
    ) -> None:
        self.block_pool = BlockPool(num_gpu_blocks, reserve_null_block=True)
        self.coordinator = HybridKVCacheCoordinator(
            self.block_pool,
            block_size=block_size,
            max_model_len=max_model_len,
            max_num_seqs=max_num_seqs,
            max_num_batched_tokens=max_num_batched_tokens,
        )
        self.block_size = block_size

    def num_free_blocks(self) -> int:
        return self.coordinator.get_num_free_blocks()

    def allocate_slots(
        self,
        request: Request,
        num_new_tokens: int,
        *,
        reserve_full_history: bool = False,
    ) -> KVCacheBlocks | None:
        return self.coordinator.allocate_slots(
            request, num_new_tokens, reserve_full_history=reserve_full_history
        )

    def get_blocks(self, request_id: str) -> KVCacheBlocks:
        return self.coordinator.get_blocks(request_id)

    def get_block_ids(self, request_id: str) -> tuple[int, ...]:
        return self.coordinator.get_block_ids(request_id)

    def free(self, request: Request | str) -> None:
        key = request.request_id if isinstance(request, Request) else request
        self.coordinator.free(key)
