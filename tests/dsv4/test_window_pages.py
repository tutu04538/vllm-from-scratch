"""Check physical page ownership at sliding, compaction and reuse boundaries."""

import pytest
import torch

from minivllm.models.deepseek_v4.layout import CacheLayout
from minivllm.worker.gpu import dsv4_cache_tables as pages


class HostTable:
    def __init__(self, shape, dtype, device):
        self.gpu = torch.zeros(shape, dtype=dtype, device=device)

    def stage_write(self, owner, start, blocks):
        self.gpu[owner, start : start + len(blocks)] = torch.tensor(blocks)

    def apply_write(self):
        pass


def test_multi_token_window_keeps_old_and_new_pages_until_reads_finish(monkeypatch):
    monkeypatch.setattr(pages, "StagedWriteTensor", HostTable)
    table = pages.DeepseekV4CacheTables(CacheLayout(25, 2, 1024), "cpu")
    spans = table.prepare([1] * 128, range(128))
    table.retire(spans)
    state = table.swa.pages[1].copy()
    c4 = table.c4.pages[1].copy()
    assert list(state) == [0, 1] and list(c4) == [15]
    assert table.c128.used == 0

    spans = table.prepare([1] * 256, range(128, 384))
    assert len(table.swa.pages[1]) == 6
    assert all(table.swa.pages[1][i] == old for i, old in state.items())
    assert table.c4.pages[1][15] == c4[15]
    assert list(table.c128.pages[1]) == list(range(16, 48))
    table.retire(spans)
    assert list(table.swa.pages[1]) == [4, 5]
    assert list(table.history.pages[1]) == [0, 1]
    assert table.c128.used == 0
    table.release_owner(1)
    assert all(pool.used == 0 for pool in table.pools)

    spans = table.prepare([1] * 4 + [2] * 4, list(range(4)) * 2)
    for pool in table.pools:
        assert pool.pages[1][0] != pool.pages[2][0]
    table.retire(spans)
    table.clear()
    assert all(pool.used == 0 for pool in table.pools)


def test_large_mixed_step_preserves_window_pages(monkeypatch):
    monkeypatch.setattr(pages, "StagedWriteTensor", HostTable)
    table = pages.DeepseekV4CacheTables(CacheLayout(150, 2, 9216, 2048), "cpu")
    prefix = table.prepare([1] * 127 + [2] * 127, list(range(127)) * 2)
    table.retire(prefix)
    old_pages = [pool.pages[1].copy() for pool in table.pools[:3]]

    spans = table.prepare([1] * 2047 + [2], [*range(127, 2174), 127])
    for pool, old in zip(table.pools[:3], old_pages, strict=True):
        assert all(pool.pages[1][logical] == physical for logical, physical in old.items())
        assert len(pool.pages[1]) > len(old)

    table.retire(spans)
    assert len(table.swa.pages[1]) == 3
    assert list(table.c4.pages[1]) == [271]
    assert len(table.c128.pages[1]) == 16
    assert len(table.history.pages[1]) == 9
    table.clear()
    assert all(pool.used == 0 for pool in table.pools)


def test_failed_history_admission_changes_no_windows(monkeypatch):
    monkeypatch.setattr(pages, "StagedWriteTensor", HostTable)
    cache = pages.DeepseekV4CacheTables(CacheLayout(3, 2, 1024), "cpu")
    cache.history.free.clear()
    with pytest.raises(RuntimeError, match="cache page capacity"):
        cache.prepare([1], [0])
    assert all(pool.used == 0 for pool in cache.pools[:3])
    assert all(not pool.table.gpu.any() for pool in cache.pools)
