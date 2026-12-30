"""Pure MRV2 BlockTables mirroring `vllm/v1/worker/gpu/block_table.py` 1:1.

Holds one GPU `StagedWriteTensor` per hybrid `KVCacheGroupSpec` (`swa_lo`, `swa_hi`,
`full_history`, `c4_state`, `c128_state`) and commits all 5 groups in a single fused
Triton `_apply_write_kernel` launch via `FusedStagedWriter`.
"""

from __future__ import annotations

from math import ceil

import torch

from ...kv_cache_interface import KVCacheConfig
from .buffer_utils import FusedStagedWriter, StagedWriteTensor


class BlockTables:
    """MRV2 passive multi-group block tables backed by `StagedWriteTensor` + `FusedStagedWriter`."""

    def __init__(
        self,
        kv_cache_config: KVCacheConfig,
        max_requests: int,
        max_model_len: int,
        device: torch.device,
    ) -> None:
        self.kv_cache_config = kv_cache_config
        self.group_names = tuple(g.name for g in kv_cache_config.kv_cache_groups)
        self.block_sizes = tuple(
            g.kv_cache_spec.block_size for g in kv_cache_config.kv_cache_groups
        )
        rows = max_requests + 1
        self.tables: tuple[StagedWriteTensor, ...] = tuple(
            StagedWriteTensor(
                (rows, max(1, ceil(max_model_len / bs))),
                torch.int32,
                device,
            )
            for bs in self.block_sizes
        )
        self._table_ptrs = torch.tensor(
            [t.gpu.data_ptr() for t in self.tables], dtype=torch.int64, device=device
        )
        self._table_strides = torch.tensor(
            [t.gpu.stride(0) for t in self.tables], dtype=torch.int64, device=device
        )
        self._fused_writer = FusedStagedWriter(
            device=device, max_writes=max(64, len(self.tables) * rows * 2)
        )
        self._committed_len: list[list[int]] = [[0] * rows for _ in self.tables]

    def append_block_ids(
        self,
        req_index: int,
        block_ids_by_group: tuple[tuple[int, ...], ...],
        *,
        overwrite: bool = False,
    ) -> None:
        """Stage per-group block table updates (mirrors upstream `BlockTables.append_block_ids`)."""
        for g_idx, (tbl, ids) in enumerate(zip(self.tables, block_ids_by_group)):
            if not ids:
                continue
            prev = self._committed_len[g_idx][req_index]
            if overwrite or prev == 0 or len(ids) < prev:
                tbl.stage_write(req_index, 0, ids)
            elif len(ids) > prev:
                tbl.stage_write(req_index, prev, ids[prev:])
            else:
                tbl.stage_write(req_index, 0, ids)
            self._committed_len[g_idx][req_index] = len(ids)

    def apply_staged_writes(self) -> None:
        self._fused_writer.apply(self.tables, self._table_ptrs, self._table_strides)

    def release_owner(self, req_index: int) -> None:
        for g_idx in range(len(self.tables)):
            self._committed_len[g_idx][req_index] = 0

    def rows(self, owners_gpu: torch.Tensor) -> tuple[torch.Tensor, ...]:
        """Gather per-token block tables for all 5 hybrid groups on GPU (CUDA-Graph safe)."""
        return tuple(tbl.gpu.index_select(0, owners_gpu) for tbl in self.tables)
