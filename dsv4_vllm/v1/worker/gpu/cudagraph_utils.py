"""CUDA Graph capture & replay manager mirroring `vllm/v1/worker/gpu/cudagraph_utils.py`."""

from __future__ import annotations

from bisect import bisect_left
from collections import Counter

import torch


class CUDAGraphManager:
    """Manages decode CUDA Graph buckets (plus DSpark verification stride buckets)."""

    def __init__(
        self,
        capture_sizes: tuple[int, ...],
        max_requests: int,
        max_tokens: int,
        device: torch.device,
        *,
        dspark_candidates: int = 0,
        dspark_max_batch: int = 0,
    ) -> None:
        self.device = device
        sizes = set(capture_sizes)
        limit_cap = min(max_requests, max_tokens)
        if dspark_candidates > 0 and dspark_max_batch > 0:
            stride = dspark_candidates + 1
            for b in (1, 2, 4, 8, 16):
                if b <= dspark_max_batch and stride * b <= limit_cap:
                    sizes.add(stride * b)
            if stride * dspark_max_batch <= limit_cap:
                sizes.add(stride * dspark_max_batch)
        self.sizes = tuple(sorted(s for s in sizes if 1 <= s <= limit_cap))
        if not self.sizes:
            self.sizes = (1,)
        self.pool = torch.cuda.graph_pool_handle()
        self.graphs: dict[int, torch.cuda.CUDAGraph] = {}
        self.capture_memory: dict[int, dict[str, int]] = {}
        self.replays: Counter[int] = Counter()
        self.eager: Counter[str] = Counter()

    @property
    def max_captured_size(self) -> int:
        return max(self.sizes)

    def match_bucket(self, global_rows: int, *, decode: bool, allow_graph: bool) -> int | None:
        if not (decode and allow_graph):
            return None
        at = bisect_left(self.sizes, global_rows)
        if at >= len(self.sizes):
            return None
        chosen = self.sizes[at]
        return chosen if chosen in self.graphs else None

    @torch.inference_mode()
    def capture_all(self, execute_fn, sizes: tuple[int, ...] | None = None) -> None:
        target_sizes = self.sizes if sizes is None else sizes
        for n in sorted(target_sizes, reverse=True):
            if n in self.graphs:
                continue
            execute_fn(n, True)
            torch.cuda.synchronize(self.device)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, pool=self.pool):
                execute_fn(n, True)
            self.graphs[n] = graph
            if (not torch.distributed.is_initialized()) or torch.distributed.get_rank() == 0:
                print(f"  [cudagraph] captured bucket n={n}", flush=True)
            torch.cuda.synchronize(self.device)
            self.capture_memory[n] = {
                "allocated": torch.cuda.memory_allocated(self.device),
                "reserved": torch.cuda.memory_reserved(self.device),
                "free": torch.cuda.mem_get_info(self.device)[0],
            }

    def close(self) -> None:
        torch.cuda.synchronize(self.device)
        for graph in self.graphs.values():
            graph.reset()
        self.graphs.clear()
