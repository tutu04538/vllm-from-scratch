"""Pure passive MRV2 BlockTables mirroring `vllm/v1/worker/gpu/block_table.py`.

Holds one GPU `StagedWriteTensor` per hybrid `KVCacheGroupSpec` (`swa_lo`, `swa_hi`,
`full_history`, `c4_state`, `c128_state`). All block allocation and sliding-window eviction
live exclusively in the Scheduler's `HybridKVCacheCoordinator` (Single Source of Truth).
"""

from __future__ import annotations

from math import ceil

import torch

from ...kv_cache_interface import KVCacheConfig
from .buffer_utils import StagedWriteTensor


class BlockTables:
    """MRV2 passive multi-group block tables backed by `StagedWriteTensor`."""

    def __init__(
        self,
        kv_cache_config: KVCacheConfig,
        max_requests: int,
        max_model_len: int,
        device: torch.device,
    ) -> None:
        self.kv_cache_config = kv_cache_config
        self.group_names = tuple(g.name for g in kv_cache_config.kv_cache_groups)
        self.block_sizes = tuple(g.kv_cache_spec.block_size for g in kv_cache_config.kv_cache_groups)
        rows = max_requests + 1
        self.tables: tuple[StagedWriteTensor, ...] = tuple(
            StagedWriteTensor(
                (rows, max(1, ceil(max_model_len / bs))),
                torch.int32,
                device,
            )
            for bs in self.block_sizes
        )
        self._committed_len: list[list[int]] = [
            [0] * rows for _ in self.tables
        ]

    def stage_groups(
        self,
        owner: int,
        block_ids_by_group: tuple[tuple[int, ...], ...],
        *,
        overwrite_all: bool = False,
    ) -> None:
        """Stage per-group physical block IDs from SchedulerOutput into pinned buffers."""
        for g_idx, (tbl, ids) in enumerate(zip(self.tables, block_ids_by_group)):
            if not ids:
                continue
            prev = self._committed_len[g_idx][owner]
            if overwrite_all or prev == 0 or len(ids) < prev:
                tbl.stage_write(owner, 0, list(ids))
            elif len(ids) > prev:
                tbl.stage_write(owner, prev, list(ids[prev:]))
            else:
                # Sliding window may have nulled old entries; update full row if needed
                tbl.stage_write(owner, 0, list(ids))
            self._committed_len[g_idx][owner] = len(ids)

    def apply_staged(self) -> None:
        for tbl in self.tables:
            tbl.apply_write()

    def release_owner(self, owner: int) -> None:
        for g_idx in range(len(self.tables)):
            self._committed_len[g_idx][owner] = 0

    def rows(self, owners_gpu: torch.Tensor) -> tuple[torch.Tensor, ...]:
        """Gather per-token block tables for all 5 hybrid groups on GPU (CUDA-Graph safe)."""
        return tuple(tbl.gpu.index_select(0, owners_gpu) for tbl in self.tables)
