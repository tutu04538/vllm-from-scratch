"""Hybrid KV cache coordinator & manager mirroring `vllm/v1/core/kv_cache_coordinator.py`
and `vllm/v1/core/kv_cache_manager.py`.

All 5 DeepSeek-V4 hybrid cache groups (`swa_lo`, `swa_hi`, `full_history`, `c4_state`,
`c128_state`) share ONE unified physical `BlockPool`. Sliding-window managers immediately
return out-of-window blocks to the shared `BlockPool` upon step commit (`update_from_output`),
eliminating all legacy static `CacheLayout` reservation formulas and worker-side allocators.
"""

from __future__ import annotations

from dataclasses import dataclass

from ..kv_cache_interface import (
    FULL_HISTORY_BLOCK_SIZE,
    SWA_WINDOW,
    KVCacheGroupSpec,
    SlidingWindowSpec,
    build_deepseek_v4_kv_cache_groups,
)
from ..request import Request
from .block_pool import BlockPool, KVCacheBlock
from .single_type_kv_cache_manager import (
    FullAttentionManager,
    SingleTypeKVCacheManager,
    SlidingWindowManager,
)


def _swa_retain_from(pos: int) -> int:
    return max(0, pos + 1 - SWA_WINDOW)


def _c4_retain_from(pos: int) -> int:
    return max(0, (pos // 4 - 1) * 4)


def _c128_retain_from(pos: int) -> int:
    return (pos // 128) * 128


@dataclass(frozen=True)
class KVCacheBlocks:
    """Per-group allocated physical blocks for one request (matches vLLM V1 `KVCacheBlocks`)."""

    blocks: tuple[tuple[KVCacheBlock, ...], ...]

    def get_block_ids(self) -> tuple[tuple[int, ...], ...]:
        return tuple(tuple(b.block_id for b in grp) for grp in self.blocks)


class HybridKVCacheCoordinator:
    """Coordinates 5 `SingleTypeKVCacheManager`s sharing ONE unified `BlockPool`."""

    def __init__(
        self,
        block_pool: BlockPool,
        kv_cache_groups: tuple[KVCacheGroupSpec, ...],
        max_model_len: int,
    ) -> None:
        self.block_pool = block_pool
        self.kv_cache_groups = kv_cache_groups
        self.max_model_len = max_model_len

        retain_fns = {
            "swa_lo": _swa_retain_from,
            "swa_hi": _swa_retain_from,
            "c4_state": _c4_retain_from,
            "c128_state": _c128_retain_from,
        }
        managers: list[SingleTypeKVCacheManager] = []
        for grp in kv_cache_groups:
            spec = grp.kv_cache_spec
            active = len(grp.layer_names) > 0
            if isinstance(spec, SlidingWindowSpec):
                managers.append(
                    SlidingWindowManager(
                        spec,
                        block_pool,
                        retain_fns[grp.name],
                        active=active,
                    )
                )
            else:
                managers.append(FullAttentionManager(spec, block_pool, active=active))
        self.single_type_managers: tuple[SingleTypeKVCacheManager, ...] = tuple(managers)

    def get_num_free_blocks(self) -> int:
        return self.block_pool.get_num_free_blocks()

    def get_blocks(self, request_id: str) -> KVCacheBlocks:
        return KVCacheBlocks(
            tuple(tuple(m.get_blocks(request_id)) for m in self.single_type_managers)
        )

    def get_block_ids(self, request_id: str) -> tuple[tuple[int, ...], ...]:
        return tuple(m.get_block_ids(request_id) for m in self.single_type_managers)

    def allocate_slots(
        self,
        request: Request,
        num_new_tokens: int,
        *,
        reserve_full_history: bool = False,
    ) -> KVCacheBlocks | None:
        req_id = request.request_id
        end_pos = request.num_computed_tokens + num_new_tokens
        fit_pos = max(end_pos, request.num_tokens) if reserve_full_history else None

        total_needed = sum(
            m.get_num_blocks_needed(req_id, end_pos, fit_pos=fit_pos)
            for m in self.single_type_managers
        )
        if total_needed > self.block_pool.get_num_free_blocks():
            return None

        for m in self.single_type_managers:
            m.allocate_new_blocks(req_id, end_pos)
        return self.get_blocks(req_id)

    def remove_skipped_blocks(self, request_id: str, committed_pos: int) -> bool:
        """Immediately recycle out-of-window blocks back to the unified `BlockPool`."""
        changed = False
        for m in self.single_type_managers:
            if m.remove_skipped_blocks(request_id, committed_pos):
                changed = True
        return changed

    def free(self, request_id: str) -> None:
        for m in self.single_type_managers:
            m.free(request_id)

    def statistics(self) -> dict[str, int]:
        usable = self.block_pool.num_gpu_blocks - 1
        free = self.block_pool.get_num_free_blocks()
        return {
            "num_gpu_blocks": usable,
            "num_free_blocks": free,
            "num_used_blocks": usable - free,
        }


class KVCacheManager:
    """High-level vLLM V1 KV cache manager backed by one unified `BlockPool`."""

    def __init__(
        self,
        num_gpu_blocks: int,
        max_model_len: int,
        max_num_seqs: int = 128,
        max_num_batched_tokens: int = 2048,
        *,
        kv_cache_groups: tuple[KVCacheGroupSpec, ...] | None = None,
        compress_ratios: list[int] | None = None,
        block_size: int = FULL_HISTORY_BLOCK_SIZE,
    ) -> None:
        if kv_cache_groups is None:
            ratios = compress_ratios if compress_ratios is not None else ([0, 0] + [4] * 21 + [128] * 20)
            kv_cache_groups, *_ = build_deepseek_v4_kv_cache_groups(ratios)
        self.block_pool = BlockPool(num_gpu_blocks, reserve_null_block=True)
        self.kv_cache_groups = kv_cache_groups
        self.coordinator = HybridKVCacheCoordinator(
            self.block_pool,
            kv_cache_groups=kv_cache_groups,
            max_model_len=max_model_len,
        )
        self.block_size = block_size
        self.max_num_seqs = max_num_seqs
        self.max_num_batched_tokens = max_num_batched_tokens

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

    def remove_skipped_blocks(self, request_id: str, committed_pos: int) -> bool:
        return self.coordinator.remove_skipped_blocks(request_id, committed_pos)

    def get_blocks(self, request_id: str) -> KVCacheBlocks:
        return self.coordinator.get_blocks(request_id)

    def get_block_ids(self, request_id: str) -> tuple[tuple[int, ...], ...]:
        return self.coordinator.get_block_ids(request_id)

    def free(self, request: Request | str) -> None:
        key = request.request_id if isinstance(request, Request) else request
        self.coordinator.free(key)
