"""Hybrid KV cache coordinator & manager mirroring `vllm/v1/core/kv_cache_coordinator.py`
and `vllm/v1/core/kv_cache_manager.py`, with exact 5-group DeepSeek-V4 Hybrid Automatic
Prefix Caching (APC).

All 5 DeepSeek-V4 hybrid cache groups (`swa_lo`, `swa_hi`, `full_history`, `c4_state`,
`c128_state`) share ONE unified physical `BlockPool`.

Hybrid Prefix Caching Invariant at any 256-token boundary `H = 256 * m` (`m >= 1`):
  - Group 0 (`swa_lo`, bs=64, window=128): needs 2 blocks `[4m-2, 4m-1]` covering `[H-128, H)`
  - Group 1 (`swa_hi`, bs=64, window=128): needs 2 blocks `[4m-2, 4m-1]` covering `[H-128, H)`
  - Group 2 (`full_history`, bs=256): needs all `m` contiguous blocks `[0 .. m-1]`
  - Group 3 (`c4_state`, bs=4, overlap=True): needs 1 block `[64m-1]` covering `[H-4, H)`
  - Group 4 (`c128_state`, bs=8, overlap=False): needs 0 blocks (`(H // 128) * 128 == H`)
All earlier sliding-window / state slots are filled with `null_block` (id=0).
"""

from __future__ import annotations

from dataclasses import dataclass

from ..kv_cache_interface import (
    FULL_HISTORY_BLOCK_SIZE,
    SWA_WINDOW,
    KVCacheConfig,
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

_GID_SWA_LO = 0
_GID_SWA_HI = 1
_GID_FULL_HIST = 2
_GID_C4_STATE = 3
_GID_C128_STATE = 4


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
        self._num_cached_256_blocks: dict[str, int] = {}

        # Prefix-cache telemetry
        self.num_prefix_queries = 0
        self.num_prefix_hits = 0
        self.num_prompt_tokens_queried = 0
        self.num_cached_tokens_hit = 0

    def get_num_free_blocks(self) -> int:
        return self.block_pool.get_num_free_blocks()

    def get_blocks(self, request_id: str) -> KVCacheBlocks:
        return KVCacheBlocks(
            tuple(tuple(m.get_blocks(request_id)) for m in self.single_type_managers)
        )

    def get_block_ids(self, request_id: str) -> tuple[tuple[int, ...], ...]:
        return tuple(m.get_block_ids(request_id) for m in self.single_type_managers)

    def get_computed_blocks(
        self,
        request: Request,
        *,
        max_hit_tokens: int | None = None,
    ) -> tuple[KVCacheBlocks | None, int]:
        """Find longest reconciled 5-group hybrid prefix cache hit at 256-token boundaries."""
        if not self.block_pool.enable_caching:
            return None, 0
        limit = (
            max(0, request.num_tokens - 1)
            if max_hit_tokens is None
            else max(0, min(max_hit_tokens, request.num_tokens - 1))
        )
        self.num_prefix_queries += 1
        self.num_prompt_tokens_queried += request.num_prompt_tokens

        max_m = limit // FULL_HISTORY_BLOCK_SIZE
        if max_m <= 0:
            return None, 0

        block_hashes = request.get_block_hashes(
            FULL_HISTORY_BLOCK_SIZE, max_tokens=max_m * FULL_HISTORY_BLOCK_SIZE
        )
        if not block_hashes:
            return None, 0

        mgrs = self.single_type_managers
        fh_active = mgrs[_GID_FULL_HIST].active
        swa_lo_active = mgrs[_GID_SWA_LO].active
        swa_hi_active = mgrs[_GID_SWA_HI].active
        c4_active = mgrs[_GID_C4_STATE].active

        # 1) Walk forward on `full_history` (downward-closed: needs all blocks 0..m-1).
        fh_blocks: list[KVCacheBlock] = []
        if fh_active:
            for m in range(1, len(block_hashes) + 1):
                blk = self.block_pool.get_cached_block((_GID_FULL_HIST, block_hashes[m - 1]))
                if blk is None:
                    break
                fh_blocks.append(blk)
            best_m = len(fh_blocks)
        else:
            best_m = len(block_hashes)

        if best_m <= 0:
            return None, 0

        # 2) Walk backward from `best_m` to find the longest boundary where ALL active
        #    sliding-window & compressor-state boundary blocks are also cached.
        hit_m = 0
        hit_swa_lo: tuple[KVCacheBlock, KVCacheBlock] | None = None
        hit_swa_hi: tuple[KVCacheBlock, KVCacheBlock] | None = None
        hit_c4: KVCacheBlock | None = None

        for m in range(best_m, 0, -1):
            h_m = block_hashes[m - 1]
            if swa_lo_active:
                b0 = self.block_pool.get_cached_block((_GID_SWA_LO, h_m, 0))
                b1 = self.block_pool.get_cached_block((_GID_SWA_LO, h_m, 1))
                if b0 is None or b1 is None:
                    continue
                hit_swa_lo = (b0, b1)
            if swa_hi_active:
                b0 = self.block_pool.get_cached_block((_GID_SWA_HI, h_m, 0))
                b1 = self.block_pool.get_cached_block((_GID_SWA_HI, h_m, 1))
                if b0 is None or b1 is None:
                    continue
                hit_swa_hi = (b0, b1)
            if c4_active:
                bc4 = self.block_pool.get_cached_block((_GID_C4_STATE, h_m))
                if bc4 is None:
                    continue
                hit_c4 = bc4
            hit_m = m
            break

        if hit_m <= 0:
            return None, 0

        null_blk = self.block_pool.null_block
        per_group: list[tuple[KVCacheBlock, ...]] = []
        if swa_lo_active:
            assert hit_swa_lo is not None
            per_group.append((null_blk,) * (4 * hit_m - 2) + hit_swa_lo)
        else:
            per_group.append(())
        if swa_hi_active:
            assert hit_swa_hi is not None
            per_group.append((null_blk,) * (4 * hit_m - 2) + hit_swa_hi)
        else:
            per_group.append(())
        if fh_active:
            per_group.append(tuple(fh_blocks[:hit_m]))
        else:
            per_group.append(())
        if c4_active:
            assert hit_c4 is not None
            per_group.append((null_blk,) * (64 * hit_m - 1) + (hit_c4,))
        else:
            per_group.append(())
        if mgrs[_GID_C128_STATE].active:
            per_group.append((null_blk,) * (32 * hit_m))
        else:
            per_group.append(())

        hit_tokens = hit_m * FULL_HISTORY_BLOCK_SIZE
        self.num_prefix_hits += 1
        self.num_cached_tokens_hit += hit_tokens
        return KVCacheBlocks(tuple(per_group)), hit_tokens

    def cache_blocks(self, request: Request, committed_pos: int) -> int:
        """Register every newly completed 256-token boundary into the shared `BlockPool`."""
        if not self.block_pool.enable_caching or committed_pos < FULL_HISTORY_BLOCK_SIZE:
            return 0
        req_id = request.request_id
        num_full_m = min(committed_pos, len(request.all_token_ids)) // FULL_HISTORY_BLOCK_SIZE
        prev_m = self._num_cached_256_blocks.get(req_id, 0)
        if num_full_m <= prev_m:
            return 0

        block_hashes = request.get_block_hashes(
            FULL_HISTORY_BLOCK_SIZE, max_tokens=num_full_m * FULL_HISTORY_BLOCK_SIZE
        )
        mgrs = self.single_type_managers
        null_blk = self.block_pool.null_block
        newly_cached = 0

        for m in range(prev_m + 1, num_full_m + 1):
            h_m = block_hashes[m - 1]
            if mgrs[_GID_FULL_HIST].active:
                fh = mgrs[_GID_FULL_HIST].get_blocks(req_id)
                if m - 1 < len(fh) and fh[m - 1] is not null_blk and fh[m - 1].block_id != 0:
                    self.block_pool.cache_block(fh[m - 1], (_GID_FULL_HIST, h_m))
            for gid in (_GID_SWA_LO, _GID_SWA_HI):
                if mgrs[gid].active:
                    blks = mgrs[gid].get_blocks(req_id)
                    i0, i1 = 4 * m - 2, 4 * m - 1
                    if (
                        i1 < len(blks)
                        and blks[i0] is not null_blk
                        and blks[i1] is not null_blk
                        and blks[i0].block_id != 0
                        and blks[i1].block_id != 0
                    ):
                        self.block_pool.cache_block(blks[i0], (gid, h_m, 0))
                        self.block_pool.cache_block(blks[i1], (gid, h_m, 1))
            if mgrs[_GID_C4_STATE].active:
                blks = mgrs[_GID_C4_STATE].get_blocks(req_id)
                ic4 = 64 * m - 1
                if ic4 < len(blks) and blks[ic4] is not null_blk and blks[ic4].block_id != 0:
                    self.block_pool.cache_block(blks[ic4], (_GID_C4_STATE, h_m))
            newly_cached += 1

        self._num_cached_256_blocks[req_id] = num_full_m
        return newly_cached

    def allocate_slots(
        self,
        request: Request,
        num_new_tokens: int,
        *,
        num_new_computed_tokens: int = 0,
        new_computed_blocks: KVCacheBlocks | None = None,
        reserve_full_history: bool = False,
    ) -> KVCacheBlocks | None:
        req_id = request.request_id
        total_computed = request.num_computed_tokens + num_new_computed_tokens
        end_pos = total_computed + num_new_tokens
        fit_pos = max(end_pos, request.num_tokens) if reserve_full_history else None

        # Mirror upstream vLLM `KVCacheManager.allocate_slots`:
        # Recycle out-of-window blocks on the strictly processed-token basis BEFORE
        # checking free capacity and allocating new blocks, so blocks read by any
        # in-flight step (including chunked prefill chunks or spec tokens) are never
        # prematurely evicted.
        self.remove_skipped_blocks(
            req_id,
            max(0, total_computed - request.num_in_flight_tokens),
        )

        if new_computed_blocks is not None:
            evictable_ids: set[int] = set()
            to_touch: list[KVCacheBlock] = []
            for grp_blks in new_computed_blocks.blocks:
                for blk in grp_blks:
                    if blk.block_id != 0:
                        to_touch.append(blk)
                        if blk.ref_cnt == 0:
                            evictable_ids.add(blk.block_id)
            total_needed_new = sum(
                m.get_num_blocks_needed(
                    req_id,
                    end_pos,
                    fit_pos=fit_pos,
                    existing_len_override=len(grp_blks),
                )
                for m, grp_blks in zip(self.single_type_managers, new_computed_blocks.blocks)
            )
            if len(evictable_ids) + total_needed_new > self.block_pool.get_num_free_blocks():
                return None

            # CRITICAL: touch() cached blocks FIRST so `get_new_blocks()` cannot evict them!
            self.block_pool.touch(to_touch)
            hit_m = total_computed // FULL_HISTORY_BLOCK_SIZE
            first_retained_by_gid = (
                max(0, 4 * hit_m - 2),   # swa_lo
                max(0, 4 * hit_m - 2),   # swa_hi
                0,                       # full_history
                max(0, 64 * hit_m - 1),  # c4_state
                32 * hit_m,              # c128_state
            )
            for gid, (m, grp_blks) in enumerate(
                zip(self.single_type_managers, new_computed_blocks.blocks)
            ):
                m.attach_computed_blocks(
                    req_id, list(grp_blks), first_retained_idx=first_retained_by_gid[gid]
                )
            self._num_cached_256_blocks[req_id] = hit_m
        else:
            total_needed = sum(
                m.get_num_blocks_needed(req_id, end_pos, fit_pos=fit_pos)
                for m in self.single_type_managers
            )
            if total_needed > self.block_pool.get_num_free_blocks():
                return None

        for m in self.single_type_managers:
            m.allocate_new_blocks(req_id, end_pos)

        # Mirror upstream vLLM `KVCacheManager.allocate_slots`:
        # Register completed prefix blocks immediately upon allocation, capped at
        # `request.num_tokens` so speculative placeholders / unverified drafts are
        # never cached before verification.
        if self.block_pool.enable_caching:
            self.cache_blocks(request, min(end_pos, request.num_tokens))

        return self.get_blocks(req_id)

    def remove_skipped_blocks(self, request_id: str, committed_pos: int) -> bool:
        """Immediately recycle out-of-window blocks back to the unified `BlockPool`."""
        changed = False
        for m in self.single_type_managers:
            if m.remove_skipped_blocks(request_id, committed_pos):
                changed = True
        return changed

    def free(self, request_id: str) -> None:
        self._num_cached_256_blocks.pop(request_id, None)
        for m in self.single_type_managers:
            m.free(request_id)

    def statistics(self) -> dict[str, int | float]:
        usable = self.block_pool.num_gpu_blocks - 1
        free = self.block_pool.get_num_free_blocks()
        hit_rate = (
            self.num_cached_tokens_hit / self.num_prompt_tokens_queried
            if self.num_prompt_tokens_queried > 0
            else 0.0
        )
        return {
            "num_gpu_blocks": usable,
            "num_free_blocks": free,
            "num_used_blocks": usable - free,
            "prefix_cache_queries": self.num_prefix_queries,
            "prefix_cache_hits": self.num_prefix_hits,
            "prefix_cache_hit_tokens": self.num_cached_tokens_hit,
            "prefix_cache_token_hit_rate": round(hit_rate, 4),
        }


class KVCacheManager:
    """High-level vLLM V1 KV cache manager backed by one unified `BlockPool`."""

    def __init__(
        self,
        num_gpu_blocks: int,
        max_model_len: int | KVCacheConfig,
        max_num_seqs: int = 128,
        max_num_batched_tokens: int = 2048,
        *,
        kv_cache_groups: tuple[KVCacheGroupSpec, ...] | None = None,
        compress_ratios: list[int] | None = None,
        block_size: int = FULL_HISTORY_BLOCK_SIZE,
        enable_caching: bool = False,
    ) -> None:
        if isinstance(max_model_len, KVCacheConfig):
            kv_cache_groups = max_model_len.kv_cache_groups
            resolved_max_len = 0
        else:
            resolved_max_len = int(max_model_len)
        if kv_cache_groups is None:
            ratios = compress_ratios if compress_ratios is not None else ([0, 0] + [4] * 21 + [128] * 20)
            kv_cache_groups, *_ = build_deepseek_v4_kv_cache_groups(ratios)
        self.enable_caching = enable_caching
        self.block_pool = BlockPool(
            num_gpu_blocks, reserve_null_block=True, enable_caching=enable_caching
        )
        self.kv_cache_groups = kv_cache_groups
        self.coordinator = HybridKVCacheCoordinator(
            self.block_pool,
            kv_cache_groups=kv_cache_groups,
            max_model_len=resolved_max_len,
        )
        self.block_size = block_size
        self.max_num_seqs = max_num_seqs
        self.max_num_batched_tokens = max_num_batched_tokens

    def num_free_blocks(self) -> int:
        return self.coordinator.get_num_free_blocks()

    def get_computed_blocks(
        self, request: Request, *, max_hit_tokens: int | None = None
    ) -> tuple[KVCacheBlocks | None, int]:
        return self.coordinator.get_computed_blocks(request, max_hit_tokens=max_hit_tokens)

    def cache_blocks(self, request: Request, committed_pos: int) -> int:
        return self.coordinator.cache_blocks(request, committed_pos)

    def allocate_slots(
        self,
        request: Request,
        num_new_tokens: int,
        *,
        num_new_computed_tokens: int = 0,
        new_computed_blocks: KVCacheBlocks | None = None,
        reserve_full_history: bool = False,
    ) -> KVCacheBlocks | None:
        return self.coordinator.allocate_slots(
            request,
            num_new_tokens,
            num_new_computed_tokens=num_new_computed_tokens,
            new_computed_blocks=new_computed_blocks,
            reserve_full_history=reserve_full_history,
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

    def statistics(self) -> dict[str, int | float]:
        return self.coordinator.statistics()
