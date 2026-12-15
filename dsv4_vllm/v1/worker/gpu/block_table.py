"""MRV2 BlockTables + DeepSeek-V4 sliding/compressed window page tables.

Mirrors `vllm/v1/worker/gpu/block_table.py`:
- `BlockTables.logical`: logical 64-token page table (`StagedWriteTensor`)
- `BlockTables.windows`: physical page pools for SWA-128, C4 state, C128 state,
  and 256-token History pages, with atomic `prepare()` and deferred `retire()`
  (essential for DSpark speculative rejection safety).
"""

from __future__ import annotations

from collections import deque
from math import ceil

import torch

from ....model_executor.models.deepseek_v4.layout import (
    HISTORY_PAGE,
    PAGE,
    STATE_PAGE,
    SWA_WINDOW,
    CacheLayout,
)
from .buffer_utils import StagedWriteTensor


class CachePageTable:
    """Per-group physical page allocator with window retirement."""

    def __init__(
        self,
        blocks: int,
        page_size: int,
        layout: CacheLayout,
        device: torch.device,
        retain_from=None,
    ) -> None:
        self.page_size = page_size
        self.retain_from = retain_from
        owners = layout.max_requests + 1
        self.table = StagedWriteTensor(
            (owners, ceil(layout.max_len / page_size)), torch.int32, device
        )
        self.free: deque[int] = deque(range(1, blocks))
        self.pages: list[dict[int, int]] = [{} for _ in range(owners)]
        self.blocks = blocks
        self.peak_used = 0

    def release_owner(self, owner: int) -> None:
        pages = self.pages[owner]
        self.free.extend(pages.values())
        pages.clear()

    def plan(self, spans: dict[int, tuple[int, int]]) -> list[tuple[int, bool, int, int]]:
        size = self.page_size
        available = len(self.free)
        actions: list[tuple[int, bool, int, int]] = []
        for owner, (start, end) in spans.items():
            pages = self.pages[owner]
            reset = start == 0 and bool(pages)
            first = self.retain_from(start) // size if self.retain_from else 0
            last = (end - 1) // size
            if reset:
                available += len(pages)
            missing = (
                max(first, next(reversed(pages)) + 1) if pages and not reset else first
            )
            if reset or missing <= last:
                count = max(0, last - missing + 1)
                available -= count
                actions.append((owner, reset, missing, count))
        if available < 0:
            raise RuntimeError("DeepSeek-V4 cache page capacity invariant failed")
        return actions

    def apply(self, actions: list[tuple[int, bool, int, int]]) -> None:
        for owner, reset, _, _ in actions:
            if reset:
                self.release_owner(owner)
        for owner, _, missing, count in actions:
            new_pages = [self.free.popleft() for _ in range(count)]
            self.pages[owner].update(zip(range(missing, missing + count), new_pages))
            self.table.stage_write(owner, missing, new_pages)
        self.peak_used = max(self.peak_used, self.blocks - 1 - len(self.free))
        self.table.apply_write()

    def retire(self, spans: dict[int, tuple[int, int]]) -> None:
        if self.retain_from is None:
            return
        for owner, (_, end) in spans.items():
            pages = self.pages[owner]
            first = self.retain_from(end) // self.page_size
            while pages:
                oldest = next(iter(pages))
                if oldest >= first:
                    break
                self.free.append(pages.pop(oldest))

    @property
    def used(self) -> int:
        return self.blocks - 1 - len(self.free)


def _c4_retain_from(pos: int) -> int:
    return max(0, (pos // 4 - 1) * 4)


def _c128_retain_from(pos: int) -> int:
    return (pos // 128) * 128


class DeepSeekV4WindowTables:
    """Coordinated physical window page pools for SWA, C4 state, C128 state, and History."""

    def __init__(self, layout: CacheLayout, device: torch.device) -> None:
        self.swa = CachePageTable(
            layout.swa_pages,
            PAGE,
            layout,
            device,
            lambda pos: max(0, pos + 1 - SWA_WINDOW),
        )
        self.c4 = CachePageTable(
            layout.c4_state_pages, STATE_PAGE, layout, device, _c4_retain_from
        )
        self.c128 = CachePageTable(
            layout.c128_state_pages, STATE_PAGE, layout, device, _c128_retain_from
        )
        self.history = CachePageTable(
            layout.history_pages, HISTORY_PAGE, layout, device
        )
        self.pools = (self.swa, self.c4, self.c128, self.history)

    def release_owner(self, owner: int) -> None:
        for pool in self.pools:
            pool.release_owner(owner)

    def clear(self) -> None:
        for owner in range(1, len(self.swa.pages)):
            self.release_owner(owner)

    def prepare(
        self,
        owners: list[int],
        positions: list[int],
        *,
        precomputed_spans: dict[int, tuple[int, int]] | None = None,
    ) -> dict[int, tuple[int, int]]:
        if precomputed_spans is not None:
            spans = precomputed_spans
        else:
            spans = {}
            for owner, pos in zip(owners, positions):
                span = spans.get(owner)
                if span is None:
                    spans[owner] = (pos, pos + 1)
                else:
                    if span[1] != pos:
                        raise ValueError("expected consecutive positions per request")
                    spans[owner] = (span[0], pos + 1)
        actions = [pool.plan(spans) for pool in self.pools]
        for pool, planned in zip(self.pools, actions):
            pool.apply(planned)
        return spans

    def rows(self, owners_gpu: torch.Tensor) -> tuple[torch.Tensor, ...]:
        return tuple(pool.table.gpu.index_select(0, owners_gpu) for pool in self.pools)

    def retire(self, spans: dict[int, tuple[int, int]]) -> None:
        for pool in self.pools:
            pool.retire(spans)

    def statistics(self) -> dict[str, dict[str, int]]:
        return {
            name: {
                "capacity": pool.blocks - 1,
                "used": pool.used,
                "peak_used": pool.peak_used,
            }
            for name, pool in zip(
                ("swa", "c4_state", "c128_state", "history_256"), self.pools
            )
        }


class BlockTables:
    """MRV2 unified block-table container (logical table + DeepSeek-V4 physical window pools)."""

    def __init__(self, layout: CacheLayout, device: torch.device) -> None:
        self.logical = StagedWriteTensor(
            (layout.max_requests + 1, ceil(layout.max_len / PAGE)),
            torch.int32,
            device,
        )
        self.windows = DeepSeekV4WindowTables(layout, device)

    @property
    def logical_gpu(self) -> torch.Tensor:
        return self.logical.gpu

    def stage_logical(self, owner: int, block_ids: tuple[int, ...]) -> None:
        self.logical.stage_write(owner, 0, block_ids)

    def apply_staged(self) -> None:
        self.logical.apply_write()

    def release_owner(self, owner: int) -> None:
        self.windows.release_owner(owner)
