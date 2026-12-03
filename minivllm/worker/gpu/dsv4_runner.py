"""Paged V2 input buffers and synchronized graph dispatch for the EP8 model."""

from bisect import bisect_left
from collections import Counter
from math import ceil

import torch

from ...models.deepseek_v4.paged import PAGE, PagedBatch
from .block_table import BlockTables
from .input_batch import InputBuffers

CAPTURE_SIZES = (
    1,
    2,
    4,
    8,
    16,
    24,
    32,
    40,
    48,
    56,
    64,
    72,
    80,
    88,
    96,
    104,
    112,
    120,
    128,
)


class DeepseekV4Runner:
    def __init__(
        self, model, max_requests=128, max_tokens=256, capture_sizes=CAPTURE_SIZES
    ):
        self.model = model
        self.device = model.device
        self.buffers = InputBuffers(max_requests + 1, max_tokens, self.device)
        self.owners = torch.zeros(max_tokens, device=self.device, dtype=torch.long)
        self.tables = BlockTables(
            [PAGE],
            max_requests + 1,
            max_tokens,
            [ceil(model.max_len / PAGE)],
            self.device,
            [PAGE],
        )
        self.table = self.tables.block_tables[0].gpu
        self.table.zero_()
        self.sizes = tuple(sorted(set(capture_sizes)))
        if any(n < 1 or n > min(max_requests, max_tokens) for n in self.sizes):
            raise ValueError("capture shape exceeds runner capacity")
        self.graphs = {}
        self.pool = torch.cuda.graph_pool_handle()
        self.output = torch.empty(
            (max_tokens, model.config["vocab_size"]),
            device=self.device,
            dtype=torch.float32,
        )
        self.sampled = torch.empty(max_tokens, device=self.device, dtype=torch.long)
        self.replays = Counter()
        self.eager = Counter()

    def close(self):
        torch.cuda.synchronize(self.device)
        for graph in self.graphs.values():
            graph.reset()
        self.graphs.clear()
        torch.cuda.synchronize(self.device)

    def _execute(self, n, long_index):
        b = self.buffers
        owners = self.owners[:n]
        meta = PagedBatch(
            b.input_ids[:n],
            b.positions[:n],
            owners,
            self.table.index_select(0, owners),
            ~b.is_padding[:n],
            self.model.max_len,
            long_index and self.model.max_len >= 2052,
        )
        hidden = self.model.forward(meta)
        logits = self.model.logits(hidden)
        self.output[:n].copy_(logits)
        torch.argmax(logits, dim=1, out=self.sampled[:n])

    @torch.inference_mode()
    def capture(self, sizes=None):
        # Slot zero and page zero are permanently reserved. Warmup and capture
        # can therefore be called at request boundaries without touching live KV.
        self.buffers.input_ids.zero_()
        self.buffers.positions.zero_()
        self.buffers.is_padding.fill_(True)
        self.owners.zero_()
        for n in sorted(self.sizes if sizes is None else sizes, reverse=True):
            if n in self.graphs:
                continue
            if n not in self.sizes:
                raise ValueError("unconfigured capture size")
            self._execute(n, True)
            torch.cuda.synchronize()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, pool=self.pool):
                self._execute(n, True)
            self.graphs[n] = graph

    @torch.inference_mode()
    def step(self, ids, positions, owners, *, rows, decode, allow_graph=True):
        if (
            not (len(ids) == len(positions) == len(owners) <= rows <= len(self.owners))
            or rows < 1
        ):
            raise ValueError("invalid active row count or runner capacity")
        at = bisect_left(self.sizes, rows)
        chosen = (
            self.sizes[at] if decode and allow_graph and at < len(self.sizes) else None
        )
        graph = self.graphs.get(chosen)
        n = chosen if graph is not None else rows
        b = self.buffers
        for tensor, values in [
            (b.input_ids, ids),
            (b.positions, positions),
            (self.owners, owners),
        ]:
            tensor[:n].zero_()
            tensor[: len(ids)].copy_(
                torch.as_tensor(values, dtype=tensor.dtype, device=tensor.device)
            )
        b.is_padding[:n].fill_(True)
        b.is_padding[: len(ids)].fill_(False)
        if graph is None:
            reason = (
                "prefill_or_mixed"
                if not decode
                else ("disabled" if not allow_graph else "uncaptured")
            )
            self.eager[reason] += 1
            self._execute(n, max(positions, default=0) >= 2051)
        else:
            graph.replay()
            self.replays[chosen] += 1
            reason = None
        return self.sampled[: len(ids)], {
            "active": len(ids),
            "global_rows": rows,
            "bucket": n if graph is not None else None,
            "padding": n - len(ids),
            "fallback": reason,
        }
