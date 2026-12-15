"""Paged KV tensors and per-step AttentionMetadata for DeepSeek-V4 SM120 sparse MLA.

Mirrors vLLM V1's `AttentionMetadata` + per-layer KV cache tensors in
`vllm/v1/attention/backends/` and `vllm/models/deepseek_v4/nvidia/`.
"""

from __future__ import annotations

import math

import deep_gemm
import torch
import torch.nn.functional as F

from ....kernels.c4_page_indices import c4_page_indices
from ....kernels.fused_indexer_q import fused_indexer_q_rope_quant
from ....kernels.stable_c4_topk import stable_c4_topk
from .layout import HISTORY_PAGE, PAGE, STATE_PAGE, SWA_WINDOW, CacheLayout


class PagedKVTensor:
    """Physical FP8 sparse-MLA KV pages including the SM120 8-byte scale footer (584 B/slot)."""

    def __init__(self, capacity_slots: int, page_size: int, device: torch.device) -> None:
        self.page_size = page_size
        self.data = torch.zeros(
            max(1, math.ceil(capacity_slots / page_size)),
            page_size,
            584,
            dtype=torch.uint8,
            device=device,
        )


class LayerKVCache:
    """All physical cache tensors owned by one DeepSeek-V4 decoder layer."""

    def __init__(self, layout: CacheLayout, compress_ratio: int, device: torch.device) -> None:
        self.compress_ratio = compress_ratio
        self.swa = PagedKVTensor(layout.swa_pages * PAGE, PAGE, device)
        self.compressed: PagedKVTensor | None = None
        self.pool_states: dict[str, torch.Tensor] = {}
        self.index_pages: torch.Tensor | None = None
        if compress_ratio == 4:
            self.compressed = PagedKVTensor(layout.blocks * 16, 64, device)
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
        elif compress_ratio == 128:
            self.compressed = PagedKVTensor(layout.history_pages * 2, 2, device)
            self.pool_states["attn.compressor"] = torch.zeros(
                layout.c128_state_pages,
                STATE_PAGE,
                1024,
                device=device,
                dtype=torch.float32,
            )


class C4AuxStreams:
    """Auxiliary CUDA streams overlapping C4 main/indexer compression with QKV projection."""

    def __init__(self, device: torch.device) -> None:
        self.compressor = torch.cuda.Stream(device)
        self.index_compressor = torch.cuda.Stream(device)
        self.weights = torch.cuda.Stream(device)

    def project_and_compress(self, attn, x, attn_meta, cache, *, fp8_input=None):
        main = torch.cuda.current_stream(x.device)
        ready = main.record_event()
        self.compressor.wait_event(ready)
        with torch.cuda.stream(self.compressor):
            attn.compress_pool("attn.compressor", x, attn_meta, cache, 512)
        self.index_compressor.wait_event(ready)
        with torch.cuda.stream(self.index_compressor):
            attn.compress_pool("attn.indexer.compressor", x, attn_meta, cache, 128)

        weights = None
        if attn_meta.long_index:
            self.weights.wait_event(ready)
            with torch.cuda.stream(self.weights):
                weights = F.linear(x, attn.indexer_weights_proj)

        q, qr = attn.project_qkv(x, attn_meta, cache, fp8_input=fp8_input)
        ids, lens = attn_meta.extra_indices(attn, x, qr, cache, weights=weights)
        if not attn_meta.long_index:
            main.wait_stream(self.index_compressor)
        main.wait_stream(self.compressor)
        return q, ids, lens


class AttentionMetadata:
    """Shared per-step address translation and sparse-MLA index metadata across all 43 layers.

    Mirrors vLLM V1 `AttentionMetadata` built once per forward pass in `GPUModelRunner`.
    """

    def __init__(
        self,
        positions: torch.Tensor,
        logical_block_tables: torch.Tensor,
        cache_tables: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
        valid_mask: torch.Tensor,
        max_len: int,
        long_index: bool,
        compress_scratch: torch.Tensor,
        *,
        c4_streams: C4AuxStreams | None = None,
        shared_expert_stream: torch.cuda.Stream | None = None,
        fuse_c4_page_indices: bool = False,
        group_ep_all_gather: bool = False,
    ) -> None:
        self.pos = positions
        self.tables = logical_block_tables
        self.valid = valid_mask
        self.max_len = max_len
        self.long_index = long_index
        self.compress_scratch = compress_scratch
        self.c4_streams = c4_streams
        self.shared_expert_stream = shared_expert_stream
        self.fuse_c4_page_indices = fuse_c4_page_indices
        self.group_ep_all_gather = group_ep_all_gather

        dev = positions.device
        num_tokens = len(positions)
        self.rows = torch.arange(num_tokens, device=dev, dtype=torch.int32)
        self.current_page = (
            logical_block_tables.gather(1, (positions // PAGE)[:, None]).flatten().long()
        )
        swa, c4, c128, self.index_table = cache_tables
        swa_page = swa.gather(1, (positions // PAGE)[:, None]).flatten().long()
        self.slots = torch.where(valid_mask, swa_page * PAGE + positions % PAGE, -1)
        self.index_stride = math.ceil(max_len / HISTORY_PAGE) * 64
        self.state_tables = {4: c4, 128: c128}
        self.state_slots = {
            ratio: torch.where(
                valid_mask,
                table.gather(1, (positions // STATE_PAGE)[:, None]).flatten().long()
                * STATE_PAGE
                + positions % STATE_PAGE,
                -1,
            )
            for ratio, table in self.state_tables.items()
        }

        width = SWA_WINDOW
        self.swa_lengths = torch.where(
            valid_mask, (positions + 1).clamp_max(width), 0
        ).int()
        off = torch.arange(width, device=dev)
        logical = (positions + 1 - width).clamp_min(0)[:, None] + off
        p = swa.gather(1, (logical // PAGE).clamp_max(swa.size(1) - 1)).long()
        self.swa = (
            (p * PAGE + logical % PAGE)
            .masked_fill(off >= self.swa_lengths[:, None], -1)
            .int()
        )

        # Shared across all layers in this step (metadata reuse optimization).
        self._compressed_slots: dict[tuple[int, int], torch.Tensor] = {}
        self._static_extra: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
        self.prepared: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
        for r in (4, 128):
            w = 512 if r == 4 else math.ceil(max_len / 128 / 128) * 128
            available = torch.where(valid_mask, (positions + 1) // r, 0).int()
            col = torch.arange(w, device=dev, dtype=torch.int32).expand(num_tokens, -1)
            self.prepared[r] = (available, col)
        if long_index:
            lengths = self.prepared[4][0].reshape(-1, 1)
            self.plan = deep_gemm.get_paged_mqa_logits_metadata(
                lengths,
                64,
                torch.cuda.get_device_properties(dev).multi_processor_count,
            )

    def compressed_slots(self, ratio: int, dim: int) -> torch.Tensor:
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

    def extra_indices(
        self, attn, x: torch.Tensor, qr: torch.Tensor, cache: LayerKVCache, *, weights=None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        r = attn.compress_ratio
        if r == 4 and self.long_index:
            return self._build_extra(attn, x, qr, cache, weights)
        cached = self._static_extra.get(r)
        if cached is None:
            cached = self._build_extra(attn, x, qr, cache)
            self._static_extra[r] = cached
        return cached

    def _build_extra(
        self, attn, x: torch.Tensor, qr: torch.Tensor, cache: LayerKVCache, weights=None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        r = attn.compress_ratio
        available, col = self.prepared[r]
        logical = col
        if r == 4 and self.long_index:
            q = attn.indexer_wq_b(qr).view(-1, 64, 128)
            if weights is None:
                weights = F.linear(x, attn.indexer_weights_proj)
            else:
                torch.cuda.current_stream(x.device).wait_stream(self.c4_streams.weights)
            q, weights = fused_indexer_q_rope_quant(
                self.pos, q, attn.trig, weights, 128**-0.5, 64**-0.5, use_fp4=False
            )
            lengths = available.reshape(-1, 1)
            if self.c4_streams is not None:
                torch.cuda.current_stream(x.device).wait_stream(
                    self.c4_streams.index_compressor
                )
            assert cache.index_pages is not None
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
                return c4_page_indices(logical, self.tables, available, self.max_len)
        lens = available.clamp_max(col.shape[1])
        last = ((logical.long() + 1) * r - 1).clamp(0, self.max_len - 1)
        if r == 4:
            page = self.tables.gather(1, last // PAGE)
            ids = page * 16 + (last % PAGE) // r
        else:
            page = self.index_table.gather(1, last // HISTORY_PAGE)
            ids = page * 2 + (last % HISTORY_PAGE) // r
        return ids.masked_fill(col >= lens[:, None], -1).int(), lens
