"""Scheduler-side allocation of the short-lived cache pages and coarse history."""

from collections import deque
from math import ceil

import torch

from ...models.deepseek_v4.layout import HISTORY_PAGE, PAGE, STATE_PAGE, SWA_WINDOW
from .buffer_utils import StagedWriteTensor


class CachePageTable:
    def __init__(self, blocks, page_size, layout, device, retain_from=None):
        self.page_size = page_size
        self.retain_from = retain_from
        owners = layout.max_requests + 1
        self.table = StagedWriteTensor(
            (owners, ceil(layout.max_len / page_size)), torch.int32, device
        )
        self.free = deque(range(1, blocks))
        self.pages = [{} for _ in range(owners)]
        self.blocks = blocks
        self.peak_used = 0

    def release_owner(self, owner):
        pages = self.pages[owner]
        self.free.extend(pages.values())
        pages.clear()

    def plan(self, spans):
        size = self.page_size
        available = len(self.free)
        actions = []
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
            raise RuntimeError("DeepSeek V4 cache page capacity invariant failed")
        return actions

    def apply(self, actions):
        # Return every reset page before new assignments in this batch.
        for owner, reset, _, _ in actions:
            if reset:
                self.release_owner(owner)
        for owner, _, missing, count in actions:
            new_pages = [self.free.popleft() for _ in range(count)]
            self.pages[owner].update(zip(range(missing, missing + count), new_pages))
            self.table.stage_write(owner, missing, new_pages)
        self.peak_used = max(self.peak_used, self.blocks - 1 - len(self.free))
        self.table.apply_write()

    def retire(self, spans):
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
    def used(self):
        return self.blocks - 1 - len(self.free)


def _c4_start(pos):
    # First input that the next 4-token compression boundary can reference.
    return max(0, (pos // 4 - 1) * 4)


def _c128_start(pos):
    return pos // 128 * 128


class DeepseekV4CacheTables:
    def __init__(self, layout, device):
        self.swa = CachePageTable(
            layout.swa_pages,
            PAGE,
            layout,
            device,
            lambda pos: max(0, pos + 1 - SWA_WINDOW),
        )
        self.c4 = CachePageTable(
            layout.c4_state_pages, STATE_PAGE, layout, device, _c4_start
        )
        self.c128 = CachePageTable(
            layout.c128_state_pages, STATE_PAGE, layout, device, _c128_start
        )
        self.history = CachePageTable(
            layout.history_pages, HISTORY_PAGE, layout, device
        )
        self.pools = (self.swa, self.c4, self.c128, self.history)

    def release_owner(self, owner):
        for pool in self.pools:
            pool.release_owner(owner)

    def clear(self):
        for owner in range(1, len(self.swa.pages)):
            self.release_owner(owner)

    def prepare(self, owners, positions):
        spans = {}
        for owner, pos in zip(owners, positions):
            span = spans.get(owner)
            if span is None:
                spans[owner] = (pos, pos + 1)
            else:
                if span[1] != pos:
                    raise ValueError("expected consecutive positions for each request")
                spans[owner] = (span[0], pos + 1)
        # Check all pools before mutating page ownership or device tables.
        actions = [pool.plan(spans) for pool in self.pools]
        for pool, planned in zip(self.pools, actions):
            pool.apply(planned)
        return spans

    def rows(self, owners):
        return tuple(pool.table.gpu.index_select(0, owners) for pool in self.pools)

    def retire(self, spans):
        for pool in self.pools:
            pool.retire(spans)

    def statistics(self):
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
