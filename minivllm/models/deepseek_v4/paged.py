"""Batched physical address translation and sparse MLA for prefill and decode."""

import math

import deep_gemm
import torch
import torch.nn.functional as F

from .cache import Pages
from .kernels.c4_page_indices import single_row_c4_indices
from .kernels.fused_indexer_q import fused_indexer_q_rope_quant
from .kernels.stable_c4_topk import stable_c4_topk
from .layout import HISTORY_PAGE, PAGE, STATE_PAGE, SWA_WINDOW


class C4Streams:
    """One set per runner, shared by the sequential C4 layers and graph sizes."""

    def __init__(self, device):
        self.compressor = torch.cuda.Stream(device)
        self.index_compressor = torch.cuda.Stream(device)
        self.weights = torch.cuda.Stream(device)

    def project_and_compress(self, attn, x, batch, cache, trace):
        main = torch.cuda.current_stream(x.device)
        ready = main.record_event()
        self.compressor.wait_event(ready)
        with torch.cuda.stream(self.compressor):
            attn.pool("attn.compressor", x, batch.pos, cache, 512, batch)
        self.index_compressor.wait_event(ready)
        with torch.cuda.stream(self.index_compressor):
            attn.pool("attn.indexer.compressor", x, batch.pos, cache, 128, batch)

        weights = None
        if batch.long_index:
            self.weights.wait_event(ready)
            with torch.cuda.stream(self.weights):
                weights = F.linear(x, attn.w["attn.indexer.weights_proj.weight"])

        q, qr = attn.project_input(x, batch.pos, batch.slots, cache, trace)
        ids, lens = batch.extra(attn, x, qr, cache, weights=weights)
        if not batch.long_index:
            # No logits kernel consumes index_pages on this step. Join its
            # writer before the next layer/step or allocator reuse.
            main.wait_stream(self.index_compressor)
        main.wait_stream(self.compressor)
        return q, ids, lens


class LayerCache:
    def __init__(self, layout, ratio, device):
        self.swa = Pages(layout.swa_pages * PAGE, PAGE, device)
        self.compressed = None
        self.pool_states = {}
        self.index_pages = None
        if ratio == 4:
            self.compressed = Pages(layout.blocks * 16, 64, device)
            self.pool_states["attn.compressor"] = torch.zeros(
                layout.c4_state_pages,
                STATE_PAGE,
                2048,
                device=device,
                dtype=torch.float32,
            )
            self.pool_states["attn.indexer.compressor"] = torch.zeros(
                layout.c4_state_pages,
                STATE_PAGE,
                512,
                device=device,
                dtype=torch.float32,
            )
            self.index_pages = torch.zeros(
                layout.history_pages, 64, 132, dtype=torch.uint8, device=device
            )
        elif ratio == 128:
            self.compressed = Pages(layout.history_pages * 2, 2, device)
            self.pool_states["attn.compressor"] = torch.zeros(
                layout.c128_state_pages,
                STATE_PAGE,
                1024,
                device=device,
                dtype=torch.float32,
            )


class PagedBatch:
    def __init__(
        self,
        ids,
        positions,
        row_tables,
        cache_tables,
        valid,
        max_len,
        long_index,
        compress_scratch,
        *,
        c4_streams=None,
        shared_expert_stream=None,
        fuse_c4_page_indices=False,
        group_ep_all_gather=False,
    ):
        self.ids, self.pos, self.tables = ids, positions, row_tables
        self.max_len, self.long_index = max_len, long_index
        self.compress_scratch = compress_scratch
        self.c4_streams = c4_streams
        self.shared_expert_stream = shared_expert_stream
        self.fuse_c4_page_indices = fuse_c4_page_indices
        self.group_ep_all_gather = group_ep_all_gather
        dev = ids.device
        self.rows = torch.arange(len(ids), device=dev, dtype=torch.int32)
        self.current_page = (
            row_tables.gather(1, (positions // PAGE)[:, None]).flatten().long()
        )
        swa, c4, c128, self.index_table = cache_tables
        swa_page = swa.gather(1, (positions // PAGE)[:, None]).flatten().long()
        self.slots = torch.where(valid, swa_page * PAGE + positions % PAGE, -1)
        self.index_stride = math.ceil(max_len / HISTORY_PAGE) * 64
        self.state_tables = {4: c4, 128: c128}
        self.state_slots = {
            ratio: torch.where(
                valid,
                table.gather(1, (positions // STATE_PAGE)[:, None]).flatten().long()
                * STATE_PAGE
                + positions % STATE_PAGE,
                -1,
            )
            for ratio, table in self.state_tables.items()
        }
        width = SWA_WINDOW
        self.swa_lengths = torch.where(valid, (positions + 1).clamp_max(width), 0).int()
        off = torch.arange(width, device=dev)
        logical = (positions + 1 - width).clamp_min(0)[:, None] + off
        p = swa.gather(1, (logical // PAGE).clamp_max(swa.size(1) - 1)).long()
        self.swa = (
            (p * PAGE + logical % PAGE)
            .masked_fill(off >= self.swa_lengths[:, None], -1)
            .int()
        )
        self.valid = valid
        # These positions and page tables are shared by every layer in this step.
        self._compressed_slots = {}
        self._static_extra = {}
        self.prepared = {}
        for r in (4, 128):
            width = 512 if r == 4 else math.ceil(max_len / 128 / 128) * 128
            available = torch.where(valid, (positions + 1) // r, 0).int()
            col = torch.arange(width, device=dev, dtype=torch.int32).expand(
                len(ids), -1
            )
            self.prepared[r] = (available, col)
        if long_index:
            lengths = self.prepared[4][0].reshape(-1, 1)
            self.plan = deep_gemm.get_paged_mqa_logits_metadata(
                lengths, 64, torch.cuda.get_device_properties(dev).multi_processor_count
            )

    def compressed_slots(self, ratio, dim):
        key = (ratio, dim)
        cached = self._compressed_slots.get(key)
        if cached is not None:
            return cached
        pos = self.pos
        if ratio == 4 and dim == 512:
            slots = self.current_page * 16 + (pos % PAGE) // 4
        else:
            page = (
                self.index_table.gather(1, (pos // HISTORY_PAGE)[:, None])
                .flatten()
                .long()
            )
            page_size = HISTORY_PAGE // ratio
            slots = page * page_size + (pos % HISTORY_PAGE) // ratio
        slots = torch.where(self.valid, slots, -1).long()
        self._compressed_slots[key] = slots
        return slots

    def extra(self, attn, x, qr, cache, *, weights=None):
        r = attn.r
        if r == 4 and self.long_index:
            return self._build_extra(attn, x, qr, cache, weights)
        cached = self._static_extra.get(r)
        if cached is None:
            cached = self._build_extra(attn, x, qr, cache)
            self._static_extra[r] = cached
        return cached

    def _build_extra(self, attn, x, qr, cache, weights=None):
        r = attn.r
        available, col = self.prepared[r]
        logical = col
        if r == 4 and self.long_index:
            q = attn.w.projection("attn.indexer.wq_b", qr).view(-1, 64, 128)
            if weights is None:
                weights = F.linear(x, attn.w["attn.indexer.weights_proj.weight"])
            else:
                torch.cuda.current_stream(x.device).wait_stream(self.c4_streams.weights)
            q, weights = fused_indexer_q_rope_quant(
                self.pos, q, attn.trig, weights, 128**-0.5, 64**-0.5, use_fp4=False
            )
            lengths = available.reshape(-1, 1)
            if self.c4_streams is not None:
                torch.cuda.current_stream(x.device).wait_stream(self.c4_streams.index_compressor)
            scores = deep_gemm.fp8_fp4_paged_mqa_logits(
                (q[:, None], None),
                cache.index_pages.unsqueeze(2),
                weights,
                lengths,
                self.index_table,
                self.plan,
                self.index_stride,
                clean_logits=False,
            )
            # Stable ties select the earlier logical entry. Ordering the chosen
            # set by position also fixes the floating-point MLA reduction order.
            if scores.size(1) <= 4096:
                logical = stable_c4_topk(scores, available)
            else:
                invalid = torch.arange(scores.size(1), device=x.device) >= lengths
                ordered = torch.argsort(
                    scores.masked_fill(invalid, float("-inf")),
                    dim=1,
                    descending=True,
                    stable=True,
                )
                top = ordered[:, :512].sort(1).values.int()
                logical = torch.where(available[:, None] > 512, top, col)
            if self.fuse_c4_page_indices:
                return single_row_c4_indices(logical, self.tables, available, self.max_len)
        lens = available.clamp_max(col.shape[1])
        # A compressed entry belongs to the page containing the last source token.
        last = ((logical.long() + 1) * r - 1).clamp(0, self.max_len - 1)
        if r == 4:
            page = self.tables.gather(1, last // PAGE)
            ids = page * 16 + (last % PAGE) // r
        else:
            page = self.index_table.gather(1, last // HISTORY_PAGE)
            ids = page * 2 + (last % HISTORY_PAGE) // r
        return ids.masked_fill(col >= lens[:, None], -1).int(), lens


def paged_attention(attn, x, batch, cache, *, partial_output=False):
    trace = {}
    opts = {}
    if attn.r == 4 and batch.c4_streams is not None:
        q, ids, lens = batch.c4_streams.project_and_compress(attn, x, batch, cache, trace)
    else:
        q, qr = attn.project_input(x, batch.pos, batch.slots, cache, trace)
        if attn.r:
            attn.pool("attn.compressor", x, batch.pos, cache, 512, batch)
            if attn.r == 4:
                attn.pool("attn.indexer.compressor", x, batch.pos, cache, 128, batch)
            ids, lens = batch.extra(attn, x, qr, cache)
    if attn.r:
        opts = {
            "extra_kv_cache": cache.compressed.data,
            "extra_indices": ids,
            "extra_topk_length": lens,
        }
    out = torch.empty_like(q)
    attn.runner.run(
        q,
        cache.swa.data,
        batch.swa,
        out,
        512**-0.5,
        topk_length=batch.swa_lengths,
        attn_sink=attn.w["attn.attn_sink"],
        **opts,
    )
    return attn.project_output(x, out, batch.pos, trace, partial_output=partial_output)
