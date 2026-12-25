"""Physical block pool with 2-tier Uncached-First + O(1) LRU Automatic Prefix Caching.

Block 0 is permanently reserved as the null/padding block so CUDA Graph capture
and padded batch rows never corrupt live KV cache state.

Why 2-tier free queues (`uncached_free_blocks` vs `cached_free_queue`)?
In DeepSeek-V4's unified 5-group hybrid pool, transient sliding-window and compressor
state blocks (`c4_state` bs=4, `c128_state` bs=8, non-boundary `swa` blocks) churn
hundreds of uncached scratch blocks per prefill chunk. Draining `uncached_free_blocks`
before evicting from `cached_free_queue` guarantees that transient compressor/SWA churn
NEVER flushes hot prefix-cached blocks out of the LRU cache!
"""

from __future__ import annotations

from collections import OrderedDict
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Any


@dataclass(slots=True)
class KVCacheBlock:
    block_id: int
    ref_cnt: int = 0
    block_hash: tuple[Any, ...] | None = None


class BlockPool:
    """2-tier O(1) allocator & LRU prefix-cache table (`1 .. num_gpu_blocks - 1`)."""

    def __init__(
        self,
        num_gpu_blocks: int,
        *,
        reserve_null_block: bool = True,
        enable_caching: bool = False,
    ) -> None:
        if num_gpu_blocks < 2:
            raise ValueError(f"num_gpu_blocks must be >= 2, got {num_gpu_blocks}")
        self.num_gpu_blocks = num_gpu_blocks
        self.null_block_id = 0 if reserve_null_block else -1
        self.enable_caching = enable_caching
        start = 1 if reserve_null_block else 0
        self.blocks = [KVCacheBlock(i) for i in range(num_gpu_blocks)]
        # Tier 1: uncached free blocks (always allocated FIRST; zero prefix-cache eviction!).
        self.uncached_free_blocks: list[KVCacheBlock] = [
            self.blocks[i] for i in range(num_gpu_blocks - 1, start - 1, -1)
        ]
        # Tier 2: cached free blocks in O(1) LRU order (head = oldest, evicted only when Tier 1 empty).
        self.cached_free_queue: OrderedDict[int, KVCacheBlock] = OrderedDict()
        # cache_key -> {block_id: KVCacheBlock}
        self.cached_block_hash_to_block: dict[tuple[Any, ...], dict[int, KVCacheBlock]] = {}

    @property
    def null_block(self) -> KVCacheBlock:
        return self.blocks[0]

    def get_num_free_blocks(self) -> int:
        return len(self.uncached_free_blocks) + len(self.cached_free_queue)

    def get_cached_block(self, cache_key: tuple[Any, ...]) -> KVCacheBlock | None:
        if not self.enable_caching:
            return None
        bucket = self.cached_block_hash_to_block.get(cache_key)
        if not bucket:
            return None
        first_blk: KVCacheBlock | None = None
        for blk in bucket.values():
            if blk.ref_cnt > 0:
                return blk
            if first_blk is None:
                first_blk = blk
        return first_blk

    def cache_block(self, blk: KVCacheBlock, cache_key: tuple[Any, ...]) -> None:
        if not self.enable_caching or blk.block_id == self.null_block_id:
            return
        if blk.block_hash is not None:
            if blk.block_hash == cache_key:
                return
            self._evict_hash(blk)
        blk.block_hash = cache_key
        self.cached_block_hash_to_block.setdefault(cache_key, {})[blk.block_id] = blk

    def touch(self, blocks: Iterable[KVCacheBlock]) -> None:
        for blk in blocks:
            if blk.block_id == self.null_block_id:
                continue
            if blk.ref_cnt == 0:
                if blk.block_id in self.cached_free_queue:
                    self.cached_free_queue.pop(blk.block_id, None)
                else:
                    try:
                        self.uncached_free_blocks.remove(blk)
                    except ValueError:
                        pass
            blk.ref_cnt += 1

    def _evict_hash(self, blk: KVCacheBlock) -> None:
        key = blk.block_hash
        if key is None:
            return
        bucket = self.cached_block_hash_to_block.get(key)
        if bucket is not None:
            bucket.pop(blk.block_id, None)
            if not bucket:
                self.cached_block_hash_to_block.pop(key, None)
        blk.block_hash = None

    def get_new_blocks(self, num_blocks: int) -> list[KVCacheBlock]:
        if num_blocks <= 0:
            return []
        avail = self.get_num_free_blocks()
        if num_blocks > avail:
            raise ValueError(
                f"Cannot allocate {num_blocks} blocks; only {avail} free"
            )
        allocated: list[KVCacheBlock] = []
        uncached = self.uncached_free_blocks
        cached = self.cached_free_queue
        for _ in range(num_blocks):
            if uncached:
                blk = uncached.pop()
            else:
                _, blk = cached.popitem(last=False)
                if blk.block_hash is not None:
                    self._evict_hash(blk)
            blk.ref_cnt = 1
            allocated.append(blk)
        return allocated

    def free_blocks(self, blocks: list[KVCacheBlock]) -> None:
        # Free in reverse order so suffix blocks sit at LRU head (evicted before prefixes).
        for blk in reversed(blocks):
            if blk.block_id == self.null_block_id:
                continue
            if blk.ref_cnt <= 0:
                continue
            blk.ref_cnt -= 1
            if blk.ref_cnt == 0:
                if self.enable_caching and blk.block_hash is not None:
                    self.cached_free_queue[blk.block_id] = blk
                else:
                    if blk.block_hash is not None:
                        self._evict_hash(blk)
                    self.uncached_free_blocks.append(blk)
