"""Batched physical address translation and sparse MLA for prefill and decode."""

import math

import deep_gemm
import torch
import torch.nn.functional as F

from .cache import Pages
from .kernels.fused_indexer_q import fused_indexer_q_rope_quant

PAGE = 64


class LayerCache:
    def __init__(self, blocks, owners, max_len, ratio, device):
        self.capacity = blocks * PAGE
        self.swa = Pages(self.capacity, PAGE, device)
        self.compressed = (
            Pages(blocks * max(1, PAGE // ratio), 256 // ratio, device)
            if ratio
            else None
        )
        self.pool_states = {}
        # DeepGEMM SM120 reads 64 compact keys per physical index page.
        self.index_pages = (
            torch.zeros(
                (owners * math.ceil(max_len / 256), 64, 132),
                dtype=torch.uint8,
                device=device,
            )
            if ratio == 4
            else None
        )


class PagedBatch:
    def __init__(self, ids, positions, owners, row_tables, valid, max_len, long_index):
        self.ids, self.pos, self.owners, self.tables = (
            ids,
            positions,
            owners,
            row_tables,
        )
        self.max_len, self.long_index = max_len, long_index
        dev = ids.device
        self.rows = torch.arange(len(ids), device=dev, dtype=torch.int32)
        page = row_tables.gather(1, (positions // PAGE)[:, None]).flatten().long()
        self.slots = torch.where(valid, page * PAGE + positions % PAGE, -1)
        self.index_stride = math.ceil(max_len / 256) * 64
        self.state_tables = {
            64: row_tables,
            8: (
                row_tables[:, :, None] * 8
                + torch.arange(8, device=dev, dtype=torch.int32)
            ).flatten(1),
        }
        width = 128
        self.swa_lengths = torch.where(valid, (positions + 1).clamp_max(width), 0).int()
        off = torch.arange(width, device=dev)
        logical = (positions + 1 - width).clamp_min(0)[:, None] + off
        p = row_tables.gather(
            1, (logical // PAGE).clamp_max(row_tables.size(1) - 1)
        ).long()
        self.swa = (
            (p * PAGE + logical % PAGE)
            .masked_fill(off >= self.swa_lengths[:, None], -1)
            .int()
        )
        self.valid = valid
        self.current_page = page
        self.prepared = {}
        for r in (4, 128):
            width = 512 if r == 4 else math.ceil(max_len / 128 / 128) * 128
            available = torch.where(valid, (positions + 1) // r, 0).int()
            col = torch.arange(width, device=dev, dtype=torch.int32).expand(
                len(ids), -1
            )
            self.prepared[r] = (available, col)
        if long_index:
            stride = self.index_stride // 64
            self.index_table = (
                owners.int()[:, None] * stride
                + torch.arange(stride, device=dev, dtype=torch.int32)
            ).contiguous()
            lengths = self.prepared[4][0].reshape(-1, 1)
            self.plan = deep_gemm.get_paged_mqa_logits_metadata(
                lengths, 64, torch.cuda.get_device_properties(dev).multi_processor_count
            )

    def compressed_slots(self, ratio, dim):
        pos = self.pos
        slots = (
            self.owners * self.index_stride + pos // 4
            if dim == 128
            else self.current_page * max(1, PAGE // ratio) + (pos % PAGE) // ratio
        )
        return torch.where(self.valid, slots, -1).long()

    def extra(self, attn, x, qr, cache):
        r = attn.r
        available, col = self.prepared[r]
        lens = available.clamp_max(col.shape[1])
        logical = col
        if r == 4 and self.long_index:
            q = attn.w.projection("attn.indexer.wq_b", qr).view(-1, 64, 128)
            weights = F.linear(x, attn.w["attn.indexer.weights_proj.weight"])
            q, weights = fused_indexer_q_rope_quant(
                self.pos, q, attn.trig, weights, 128**-0.5, 64**-0.5, use_fp4=False
            )
            lengths = available.reshape(-1, 1)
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
            invalid = torch.arange(scores.size(1), device=x.device) >= lengths
            ordered = torch.argsort(
                scores.masked_fill(invalid, float("-inf")),
                dim=1,
                descending=True,
                stable=True,
            )
            top = ordered[:, :512].sort(1).values.int()
            logical = torch.where(available[:, None] > 512, top, col)
        # A compressed entry belongs to the page containing the last source token.
        last = ((logical.long() + 1) * r - 1).clamp(0, self.max_len - 1)
        page = self.tables.gather(1, last // PAGE)
        ids = page * max(1, PAGE // r) + (last % PAGE) // r
        return ids.masked_fill(col >= lens[:, None], -1).int(), lens


def paged_attention(attn, x, batch, cache):
    trace = {}
    q, qr = attn.project_input(x, batch.pos, batch.slots, cache, trace)
    opts = {}
    if attn.r:
        attn.pool("attn.compressor", x, batch.pos, cache, 512, batch)
        if attn.r == 4:
            attn.pool("attn.indexer.compressor", x, batch.pos, cache, 128, batch)
        ids, lens = batch.extra(attn, x, qr, cache)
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
    return attn.project_output(x, out, batch.pos, trace)
