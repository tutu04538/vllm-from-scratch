"""SingleTypeKVCacheManager hierarchy mirroring `vllm/v1/core/single_type_kv_cache_manager.py`.

Each hybrid KV group owns one manager (`FullAttentionManager` or `SlidingWindowManager`),
all allocating from and immediately returning evicted sliding-window blocks to the SAME
shared `BlockPool`.
"""

from __future__ import annotations

from collections.abc import Callable
from math import ceil

from ..kv_cache_interface import KVCacheSpec, SlidingWindowSpec
from .block_pool import BlockPool, KVCacheBlock


class SingleTypeKVCacheManager:
    """Base per-group block manager backed by the shared `BlockPool`."""

    def __init__(
        self,
        kv_cache_spec: KVCacheSpec,
        block_pool: BlockPool,
        *,
        active: bool = True,
    ) -> None:
        self.kv_cache_spec = kv_cache_spec
        self.block_size = kv_cache_spec.block_size
        self.block_pool = block_pool
        self.active = active
        self.req_to_blocks: dict[str, list[KVCacheBlock]] = {}

    def get_blocks(self, request_id: str) -> list[KVCacheBlock]:
        return self.req_to_blocks.get(request_id, [])

    def get_block_ids(self, request_id: str) -> tuple[int, ...]:
        blocks = self.req_to_blocks.get(request_id)
        if not blocks:
            return ()
        return tuple(b.block_id for b in blocks)

    def get_num_blocks_needed(
        self, request_id: str, end_pos: int, *, fit_pos: int | None = None
    ) -> int:
        if not self.active or end_pos <= 0:
            return 0
        existing = self.req_to_blocks.get(request_id, [])
        target = max(end_pos, fit_pos) if fit_pos is not None else end_pos
        needed = ceil(target / self.block_size)
        return max(0, needed - len(existing))

    def allocate_new_blocks(self, request_id: str, end_pos: int) -> list[KVCacheBlock]:
        if not self.active or end_pos <= 0:
            return self.req_to_blocks.setdefault(request_id, [])
        blocks = self.req_to_blocks.setdefault(request_id, [])
        needed = ceil(end_pos / self.block_size)
        missing = needed - len(blocks)
        if missing > 0:
            blocks.extend(self.block_pool.get_new_blocks(missing))
        return blocks

    def remove_skipped_blocks(self, request_id: str, committed_pos: int) -> bool:
        """Evict blocks strictly outside the sliding window back to the shared `BlockPool`."""
        return False

    def free(self, request_id: str) -> None:
        blocks = self.req_to_blocks.pop(request_id, None)
        if not blocks:
            return
        null_block = self.block_pool.blocks[0]
        to_free = [b for b in blocks if b is not null_block and b.block_id != 0]
        if to_free:
            self.block_pool.free_blocks(to_free)


class FullAttentionManager(SingleTypeKVCacheManager):
    """Full-history KV block manager (blocks retained until request finishes or is preempted)."""


class SlidingWindowManager(SingleTypeKVCacheManager):
    """Sliding-window block manager that immediately frees out-of-window blocks to `BlockPool`."""

    def __init__(
        self,
        kv_cache_spec: SlidingWindowSpec,
        block_pool: BlockPool,
        retain_from_fn: Callable[[int], int],
        *,
        active: bool = True,
    ) -> None:
        super().__init__(kv_cache_spec, block_pool, active=active)
        self.sliding_window = kv_cache_spec.sliding_window
        self.retain_from_fn = retain_from_fn
        self._first_retained_idx: dict[str, int] = {}

    def get_num_blocks_needed(
        self, request_id: str, end_pos: int, *, fit_pos: int | None = None
    ) -> int:
        if not self.active or end_pos <= 0:
            return 0
        existing = self.req_to_blocks.get(request_id, [])
        needed_now = ceil(end_pos / self.block_size)
        add_now = max(0, needed_now - len(existing))
        if fit_pos is not None and fit_pos > end_pos:
            # Sliding-window groups only ever hold at most window_blocks simultaneously,
            # never full prompt history!
            window_blocks = ceil(self.sliding_window / self.block_size) + 2
            live_now = sum(1 for b in existing if b.block_id != 0)
            return max(add_now, max(0, window_blocks - live_now))
        return add_now

    def remove_skipped_blocks(self, request_id: str, committed_pos: int) -> bool:
        if not self.active or committed_pos <= 0:
            return False
        blocks = self.req_to_blocks.get(request_id)
        if not blocks:
            return False
        retain_pos = self.retain_from_fn(committed_pos)
        first_keep = min(len(blocks), retain_pos // self.block_size)
        prev_first = self._first_retained_idx.get(request_id, 0)
        if first_keep <= prev_first:
            return False
        null_block = self.block_pool.blocks[0]
        evicted: list[KVCacheBlock] = []
        for idx in range(prev_first, first_keep):
            blk = blocks[idx]
            if blk is not null_block and blk.block_id != 0:
                evicted.append(blk)
                blocks[idx] = null_block
        self._first_retained_idx[request_id] = first_keep
        if evicted:
            self.block_pool.free_blocks(evicted)
            return True
        return False

    def free(self, request_id: str) -> None:
        self._first_retained_idx.pop(request_id, None)
        super().free(request_id)
