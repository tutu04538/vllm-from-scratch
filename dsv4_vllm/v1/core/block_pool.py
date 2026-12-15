"""Physical block pool mirroring `vllm/v1/core/block_pool.py`.

Block 0 is permanently reserved as the null/padding block so CUDA Graph capture
and padded batch rows never corrupt live KV cache state.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass


@dataclass(slots=True)
class KVCacheBlock:
    block_id: int
    ref_cnt: int = 0


class BlockPool:
    """O(1) free-list allocator for physical KV cache blocks (`1 .. num_gpu_blocks - 1`)."""

    def __init__(self, num_gpu_blocks: int, *, reserve_null_block: bool = True) -> None:
        if num_gpu_blocks < 2:
            raise ValueError(f"num_gpu_blocks must be >= 2, got {num_gpu_blocks}")
        self.num_gpu_blocks = num_gpu_blocks
        self.null_block_id = 0 if reserve_null_block else -1
        start = 1 if reserve_null_block else 0
        self.blocks = [KVCacheBlock(i) for i in range(num_gpu_blocks)]
        self.free_block_ids: deque[int] = deque(range(start, num_gpu_blocks))

    def get_num_free_blocks(self) -> int:
        return len(self.free_block_ids)

    def get_new_blocks(self, num_blocks: int) -> list[KVCacheBlock]:
        if num_blocks <= 0:
            return []
        if num_blocks > len(self.free_block_ids):
            raise ValueError(
                f"Cannot allocate {num_blocks} blocks; only {len(self.free_block_ids)} free"
            )
        allocated: list[KVCacheBlock] = []
        for _ in range(num_blocks):
            bid = self.free_block_ids.popleft()
            blk = self.blocks[bid]
            blk.ref_cnt = 1
            allocated.append(blk)
        return allocated

    def free_blocks(self, blocks: list[KVCacheBlock]) -> None:
        for blk in blocks:
            if blk.block_id == self.null_block_id:
                continue
            blk.ref_cnt = max(0, blk.ref_cnt - 1)
            if blk.ref_cnt == 0:
                self.free_block_ids.appendleft(blk.block_id)
