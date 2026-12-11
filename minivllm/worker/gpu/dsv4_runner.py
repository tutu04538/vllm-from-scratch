"""Paged V2 input buffers and synchronized graph dispatch for the EP8 model."""

from bisect import bisect_left
from collections import Counter
from math import ceil

import torch

from ...models.deepseek_v4.decode_options import DecodeOptions
from ...models.deepseek_v4.layout import PAGE
from ...models.deepseek_v4.paged import C4Streams, PagedBatch
from ...models.deepseek_v4.sampler import sample_from_logits
from ...utils.torch_utils import async_tensor_h2d
from .block_table import BlockTables
from .dsv4_cache_tables import DeepseekV4CacheTables
from .input_batch import InputBuffers

DEFAULT_C4_AUX_STREAMS = False
# Larger prefill GEMMs occupy the GPU on their own.
C4_AUX_MAX_ROWS = 1024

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
        self,
        model,
        max_requests=128,
        max_tokens=None,
        capture_sizes=CAPTURE_SIZES,
        *,
        full_logits=False,
        c4_aux_streams=DEFAULT_C4_AUX_STREAMS,
        decode_options=DecodeOptions(),
    ):
        if max_tokens is None:
            max_tokens = model.layout.max_batch_tokens
        if (
            not 0 < max_tokens <= model.layout.max_batch_tokens
            or max_requests > model.layout.max_requests
        ):
            raise ValueError("input capacity exceeds cache layout")
        self.model = model
        if model.draft is not None:
            model.draft.bind(max_tokens)
        self.defer_retirement = False
        self.decode_options = decode_options
        self.shared_expert_stream = (
            torch.cuda.Stream(model.device) if decode_options.parallel_shared_experts else None
        )
        self.c4_streams = C4Streams(model.device) if c4_aux_streams else None
        self.cache_tables = DeepseekV4CacheTables(model.layout, model.device)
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
        sizes = set(capture_sizes)
        if model.draft is not None:
            stride = model.draft.candidates + 1
            limit_cap = min(max_requests, max_tokens)
            for b in (1, 2, 4, 8, 16):
                if b <= model.draft.max_batch and stride * b <= limit_cap:
                    sizes.add(stride * b)
            if stride * model.draft.max_batch <= limit_cap:
                sizes.add(stride * model.draft.max_batch)
        self.sizes = tuple(sorted(sizes))
        if any(n < 1 or n > min(max_requests, max_tokens) for n in self.sizes):
            raise ValueError("capture shape exceeds runner capacity")
        self.graphs = {}
        self.pool = torch.cuda.graph_pool_handle()
        self.output = (
            torch.empty(
                (max_tokens, model.config["vocab_size"]),
                device=self.device,
                dtype=torch.float32,
            )
            if full_logits
            else None
        )
        self.compress_scratch = torch.empty(
            (max_tokens, 512), device=self.device, dtype=torch.float32
        )
        self.capture_memory = {}
        self.hidden = torch.empty(
            (max(self.sizes), model.config["hidden_size"]),
            device=self.device,
            dtype=torch.bfloat16,
        )
        self._last_hidden = None
        self.sampled = torch.empty(max_tokens, device=self.device, dtype=torch.long)
        self.replays = Counter()
        self.eager = Counter()

    def close(self):
        torch.cuda.synchronize(self.device)
        if self.model.draft:
            self.model.draft.release_graphs()
        for graph in self.graphs.values():
            graph.reset()
        self.graphs.clear()
        torch.cuda.synchronize(self.device)

    def _execute(self, n, long_index, sample_rows=None, *, decode=True):
        b = self.buffers
        owners = self.owners[:n]
        opts = self.decode_options
        meta = PagedBatch(
            b.input_ids[:n],
            b.positions[:n],
            self.table.index_select(0, owners),
            self.cache_tables.rows(owners),
            ~b.is_padding[:n],
            self.model.max_len,
            long_index and self.model.max_len >= 2052,
            self.compress_scratch[:n],
            shared_expert_stream=(
                self.shared_expert_stream if decode and n <= opts.shared_max_rows else None
            ),
            fuse_c4_page_indices=decode and opts.fuse_c4_page_indices and n <= opts.c4_max_rows,
            group_ep_all_gather=decode and opts.group_ep_all_gather and n <= opts.ep_gather_max_rows,
            c4_streams=self.c4_streams if n <= C4_AUX_MAX_ROWS else None,
        )
        draft = self.model.draft
        if draft is None:
            hidden = self.model.forward(meta)
        else:
            # A wider pure-decode graph is only reachable on the ordinary path.
            limit = (draft.candidates + 1) * draft.max_batch
            at = bisect_left(self.sizes, limit)
            limit = self.sizes[at] if at < len(self.sizes) else limit
            hidden = self.model.forward(meta, collect_draft=not decode or n <= limit)
        if decode and n <= len(self.hidden):
            self.hidden[:n].copy_(hidden)
        else:
            self._last_hidden = hidden
        if self.output is not None:
            logits = self.model.logits(hidden)
            self.output[:n].copy_(logits)
            torch.argmax(logits, dim=1, out=self.sampled[:n])
        elif sample_rows is None:
            self.sampled[:n].copy_(self.model.greedy(hidden))
        else:
            # EP requires all replicas in the model forward. Here the LM head
            # uses separate TP groups, so one replica may have no samples.
            if sample_rows:
                index = torch.as_tensor(
                    sample_rows, device=self.device, dtype=torch.long
                )
                self.sampled.index_copy_(
                    0, index, self.model.greedy(hidden.index_select(0, index))
                )

    @torch.inference_mode()
    def capture(self, sizes=None):
        # Slot zero and page zero are permanently reserved. Warmup and capture
        # can therefore be called at request boundaries without touching live KV.
        if self.model.draft and self.model.draft.graph is None:
            self.model.draft.capture_one(pool=self.pool, shared_expert_stream=self.shared_expert_stream)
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
            torch.cuda.synchronize(self.device)
            self.capture_memory[n] = {
                "allocated": torch.cuda.memory_allocated(self.device),
                "reserved": torch.cuda.memory_reserved(self.device),
                "free": torch.cuda.mem_get_info(self.device)[0],
            }

    def last_hidden(self, active):
        src = self.hidden if self._last_hidden is None else self._last_hidden
        return src[:active]

    @torch.inference_mode()
    def step(
        self,
        ids,
        positions,
        owners,
        *,
        rows,
        decode,
        allow_graph=True,
        sample_rows=None,
        previous_rows=None,
        sampling_specs=None,
    ):
        if (
            not (len(ids) == len(positions) == len(owners) <= rows <= len(self.owners))
            or rows < 1
        ):
            raise ValueError("invalid active row count or runner capacity")
        spans = self.cache_tables.prepare(owners, positions)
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
            if previous_rows is None:
                source = torch.as_tensor(values, dtype=tensor.dtype, device=tensor.device)
            else:
                source = async_tensor_h2d(values, tensor.device, tensor.dtype)
            tensor[: len(ids)].copy_(source)
        if previous_rows:
            src = async_tensor_h2d(list(previous_rows.values()), self.device, torch.long)
            dst = async_tensor_h2d(list(previous_rows), self.device, torch.long)
            tokens = self.sampled.index_select(0, src).to(b.input_ids.dtype)
            b.input_ids.index_copy_(0, dst, tokens)
        b.is_padding[:n].fill_(True)
        b.is_padding[: len(ids)].fill_(False)
        if graph is None:
            reason = (
                "prefill_or_mixed"
                if not decode
                else ("disabled" if not allow_graph else "uncaptured")
            )
            self.eager[reason] += 1
            self._last_hidden = None
            self._execute(n, max(positions, default=0) >= 2051, sample_rows, decode=decode)
        else:
            self._last_hidden = None
            graph.replay()
            self.replays[chosen] += 1
            reason = None
        if sampling_specs:
            src_hidden = self.hidden if (self._last_hidden is None) else self._last_hidden
            row_idxs = sorted(sampling_specs)
            idx_t = torch.tensor(row_idxs, device=self.device, dtype=torch.long)
            sub_logits = self.model.logits(src_hidden.index_select(0, idx_t))
            specs = [sampling_specs[r][0] for r in row_idxs]
            gens = [sampling_specs[r][1] for r in row_idxs]
            toks = sample_from_logits(
                sub_logits, specs, gens, parallel=self.model.parallel
            )
            self.sampled.index_copy_(0, idx_t, toks)
        if not self.defer_retirement:
            self.cache_tables.retire(spans)
        return self.sampled[: len(ids)], {
            "active": len(ids),
            "global_rows": rows,
            "bucket": n if graph is not None else None,
            "padding": n - len(ids),
            "fallback": reason,
        }
