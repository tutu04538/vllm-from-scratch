"""Unified physical KV cache pool & per-step AttentionMetadata for DeepSeek-V4 SM120 MLA.

Mirrors vLLM V1's shared-tensor hybrid KV pool (`vllm/v1/core/kv_cache_utils.py` +
`vllm/models/deepseek_v4/compressor.py`):
- Allocates ONE unified physical pool indexed by `block_id in [0, num_blocks)`
- All 5 hybrid groups (`swa_lo`, `swa_hi`, `full_history`, `c4_state`, `c128_state`)
  alias the same physical storage via zero-copy views (100% contiguous for FlashInfer/DeepGEMM
  KV/Indexer tensors; strided float32 views for Triton/CuTe compressor states)
- Zero cross-`block_id` aliasing: each `block_id` is owned by at most ONE group at any instant.
"""

from __future__ import annotations

import math

import deep_gemm
import torch
import torch.nn.functional as F

from ....kernels.c4_page_indices import c4_page_indices
from ....kernels.fused_indexer_q import fused_indexer_q_rope_quant
from ....kernels.stable_c4_topk import stable_c4_topk
from ....v1.kv_cache_interface import (
    AUX_PAGE_BYTES,
    C4_STATE_BLOCK_SIZE,
    C128_KV_PAGE_BYTES,
    C128_STATE_BLOCK_SIZE,
    FULL_HISTORY_BLOCK_SIZE,
    MAIN_PAGE_BYTES,
    SWA_BLOCK_SIZE,
    SWA_WINDOW,
    KVCacheConfig,
    build_deepseek_v4_kv_cache_groups,
)

STATE_BLOCK_SIZES = {4: C4_STATE_BLOCK_SIZE, 128: C128_STATE_BLOCK_SIZE}


class PagedKVTensor:
    """Zero-copy view over contiguous FP8 sparse-MLA physical KV pages (584 B/slot)."""

    def __init__(self, data: torch.Tensor, page_size: int) -> None:
        self.page_size = page_size
        self.data = data


class LayerKVCache:
    """Zero-copy per-layer views into the shared `UnifiedKVCachePool`."""

    def __init__(
        self,
        *,
        swa_group: int,
        swa_data: torch.Tensor,
        compress_ratio: int,
        compressed: PagedKVTensor | None = None,
        pool_states: dict[str, torch.Tensor] | None = None,
        index_pages: torch.Tensor | None = None,
    ) -> None:
        self.swa_group = swa_group
        self.compress_ratio = compress_ratio
        self.swa = PagedKVTensor(swa_data, SWA_BLOCK_SIZE)
        self.compressed = compressed
        self.pool_states: dict[str, torch.Tensor] = pool_states or {}
        self.index_pages = index_pages


class UnifiedKVCachePool:
    """Single physical GPU pool backing all 5 hybrid KV cache groups via zero-copy views."""

    def __init__(
        self,
        num_blocks: int,
        compress_ratios: list[int],
        device: torch.device,
    ) -> None:
        (
            groups,
            bytes_per_block,
            n_main,
            n_aux,
            n_c128_kv,
            split_idx,
        ) = build_deepseek_v4_kv_cache_groups(compress_ratios)
        self.config = KVCacheConfig(
            num_blocks=num_blocks,
            kv_cache_groups=groups,
            bytes_per_block=bytes_per_block,
            n_main_planes=n_main,
            n_aux_planes=n_aux,
            n_c128_kv_planes=n_c128_kv,
            swa_split_idx=split_idx,
        )
        self.device = device
        self.main_pool = torch.zeros(
            (n_main, num_blocks, MAIN_PAGE_BYTES), dtype=torch.uint8, device=device
        )
        self.aux_pool = (
            torch.zeros((n_aux, num_blocks, AUX_PAGE_BYTES), dtype=torch.uint8, device=device)
            if n_aux > 0
            else None
        )
        self.c128_kv_pool = (
            torch.zeros(
                (n_c128_kv, num_blocks, C128_KV_PAGE_BYTES), dtype=torch.uint8, device=device
            )
            if n_c128_kv > 0
            else None
        )

        # Build zero-copy per-layer views
        main_f32_stride0 = MAIN_PAGE_BYTES // 4  # 9,344 float32 elems
        aux_f32_stride0 = AUX_PAGE_BYTES // 4    # 2,112 float32 elems
        layer_caches: list[LayerKVCache] = []
        c4_idx = 0
        c128_idx = 0
        for i, ratio in enumerate(compress_ratios):
            if i < split_idx:
                swa_group = 0
                swa_data = self.main_pool[i].view(num_blocks, SWA_BLOCK_SIZE, 584)
            else:
                swa_group = 1
                swa_data = self.main_pool[i - split_idx].view(num_blocks, SWA_BLOCK_SIZE, 584)

            compressed: PagedKVTensor | None = None
            pool_states: dict[str, torch.Tensor] = {}
            index_pages: torch.Tensor | None = None

            if ratio == 4:
                assert self.aux_pool is not None
                # 64 compressed slots per 256-token history block -> [num_blocks, 64, 584] contiguous!
                compressed = PagedKVTensor(
                    self.main_pool[c4_idx].view(num_blocks, 64, 584), 64
                )
                index_pages = self.aux_pool[c4_idx].view(num_blocks, 64, 132)
                pool_states["attn.compressor"] = (
                    self.main_pool[c4_idx]
                    .view(torch.float32)
                    .as_strided((num_blocks, C4_STATE_BLOCK_SIZE, 2048), (main_f32_stride0, 2048, 1))
                )
                pool_states["attn.indexer.compressor"] = (
                    self.aux_pool[c4_idx]
                    .view(torch.float32)
                    .as_strided((num_blocks, C4_STATE_BLOCK_SIZE, 512), (aux_f32_stride0, 512, 1))
                )
                c4_idx += 1
            elif ratio == 128:
                assert self.c128_kv_pool is not None
                compressed = PagedKVTensor(
                    self.c128_kv_pool[c128_idx].view(num_blocks, 2, 584), 2
                )
                pool_states["attn.compressor"] = (
                    self.main_pool[c128_idx]
                    .view(torch.float32)
                    .as_strided((num_blocks, C128_STATE_BLOCK_SIZE, 1024), (main_f32_stride0, 1024, 1))
                )
                c128_idx += 1

            layer_caches.append(
                LayerKVCache(
                    swa_group=swa_group,
                    swa_data=swa_data,
                    compress_ratio=ratio,
                    compressed=compressed,
                    pool_states=pool_states,
                    index_pages=index_pages,
                )
            )
        self.layer_caches = layer_caches

    def total_bytes(self) -> int:
        total = self.main_pool.numel() * self.main_pool.element_size()
        if self.aux_pool is not None:
            total += self.aux_pool.numel() * self.aux_pool.element_size()
        if self.c128_kv_pool is not None:
            total += self.c128_kv_pool.numel() * self.c128_kv_pool.element_size()
        return total


class C4AuxStreams:
    """Two auxiliary CUDA streams overlapping C4 indexer weights/compressor with QKV."""

    def __init__(self, device: torch.device) -> None:
        self.weights = torch.cuda.Stream(device)
        self.index_compressor = torch.cuda.Stream(device)

    def project_and_compress(
        self, attn, x: torch.Tensor, attn_meta: AttentionMetadata, cache: LayerKVCache, *, fp8_input=None
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        main = torch.cuda.current_stream(x.device)
        self.weights.wait_stream(main)
        with torch.cuda.stream(self.weights):
            weights = F.linear(x, attn.indexer_weights_proj)
        self.index_compressor.wait_stream(main)
        with torch.cuda.stream(self.index_compressor):
            attn.compress_pool("attn.indexer.compressor", x, attn_meta, cache, 128)
        q, qr = attn.project_qkv(x, attn_meta, cache, fp8_input=fp8_input)
        attn.compress_pool("attn.compressor", x, attn_meta, cache, 512)
        ids, lens = attn_meta.extra_indices(attn, x, qr, cache, weights=weights)
        main.wait_stream(self.index_compressor)
        main.wait_stream(self.weights)
        weights.record_stream(main)
        return q, ids, lens


class AttentionMetadata:
    """Per-step shared attention metadata built from the 5 MRV2 GPU block tables."""

    def __init__(
        self,
        positions: torch.Tensor,
        group_tables: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
        valid_mask: torch.Tensor,
        max_len: int,
        long_index: bool,
        compress_scratch: torch.Tensor,
        *,
        c4_streams: C4AuxStreams | None = None,
        shared_expert_stream: torch.cuda.Stream | None = None,
        fuse_c4_page_indices: bool = False,
        group_ep_all_gather: bool = False,
        force_prefill_a2a: bool = False,
    ) -> None:
        self.pos = positions
        self.valid = valid_mask
        self.max_len = max_len
        self.long_index = long_index
        self.compress_scratch = compress_scratch
        self.c4_streams = c4_streams
        self.shared_expert_stream = shared_expert_stream
        self.fuse_c4_page_indices = fuse_c4_page_indices
        self.group_ep_all_gather = group_ep_all_gather
        self.force_prefill_a2a = force_prefill_a2a

        swa_lo, swa_hi, history_table, c4_state, c128_state = group_tables
        self.history_table = history_table
        self.tables = history_table
        self.index_table = history_table

        dev = positions.device
        num_tokens = len(positions)
        self.rows = torch.arange(num_tokens, device=dev, dtype=torch.int32)
        self.index_stride = math.ceil(max_len / FULL_HISTORY_BLOCK_SIZE) * 64

        width = SWA_WINDOW
        self.swa_lengths = torch.where(
            valid_mask, (positions + 1).clamp_max(width), 0
        ).int()
        off = torch.arange(width, device=dev)
        logical_swa = (positions + 1 - width).clamp_min(0)[:, None] + off

        swa_slots: list[torch.Tensor] = []
        swa_indices: list[torch.Tensor] = []
        for swa_tbl in (swa_lo, swa_hi):
            cur_blk = (positions // SWA_BLOCK_SIZE).clamp_max(swa_tbl.size(1) - 1)
            swa_page = swa_tbl.gather(1, cur_blk[:, None]).flatten().long()
            swa_slots.append(
                torch.where(valid_mask, swa_page * SWA_BLOCK_SIZE + positions % SWA_BLOCK_SIZE, -1)
            )
            p = swa_tbl.gather(
                1, (logical_swa // SWA_BLOCK_SIZE).clamp_max(swa_tbl.size(1) - 1)
            ).long()
            swa_indices.append(
                (p * SWA_BLOCK_SIZE + logical_swa % SWA_BLOCK_SIZE)
                .masked_fill(off >= self.swa_lengths[:, None], -1)
                .int()
            )
        self.swa_slots = (swa_slots[0], swa_slots[1])
        self.swa_indices = (swa_indices[0], swa_indices[1])

        self.state_tables = {4: c4_state, 128: c128_state}
        self.state_slots = {}
        for ratio, table in self.state_tables.items():
            bs = STATE_BLOCK_SIZES[ratio]
            blk_col = (positions // bs).clamp_max(table.size(1) - 1)
            self.state_slots[ratio] = torch.where(
                valid_mask,
                table.gather(1, blk_col[:, None]).flatten().long() * bs + positions % bs,
                -1,
            )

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
        blk_col = (pos // FULL_HISTORY_BLOCK_SIZE).clamp_max(self.history_table.size(1) - 1)
        page = self.history_table.gather(1, blk_col[:, None]).flatten().long()
        page_size = FULL_HISTORY_BLOCK_SIZE // ratio  # 64 for C4 (kv & idx), 2 for C128
        slots = page * page_size + (pos % FULL_HISTORY_BLOCK_SIZE) // ratio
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
                return c4_page_indices(
                    logical, self.history_table, available, self.max_len, FULL_HISTORY_BLOCK_SIZE
                )
        lens = available.clamp_max(col.shape[1])
        last = ((logical.long() + 1) * r - 1).clamp(0, self.max_len - 1)
        blk_col = (last // FULL_HISTORY_BLOCK_SIZE).clamp_max(self.history_table.size(1) - 1)
        page = self.history_table.gather(1, blk_col)
        slots_per_page = FULL_HISTORY_BLOCK_SIZE // r  # 64 for C4, 2 for C128
        ids = page * slots_per_page + (last % FULL_HISTORY_BLOCK_SIZE) // r
        return ids.masked_fill(col >= lens[:, None], -1).int(), lens
