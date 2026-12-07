"""Single-layer eager attention with request-owned pages and SM120 sparse MLA."""

from types import SimpleNamespace

import deep_gemm
import torch
import torch.nn.functional as F
from deep_gemm import fp8_fp4_mqa_logits
from flashinfer.mla._sparse_mla_sm120 import _SparseMLAPagedAttentionRunner

from .kernels.compress_cute import compress_norm_rope_store_cutedsl
from .kernels.fp8 import rope_cache, weight_layout
from .kernels.fused_compress_quant_cache import compress_norm_rope_store_triton
from .kernels.fused_indexer_q import fused_indexer_q_rope_quant
from .kernels.inverse_rope import fused_inv_rope_fp8_quant
from .kernels.native import native_ops
from .kernels.qkv_norm import fused_q_kv_rmsnorm
from .kernels.save_partial_states import save_partial_states


class Attention:
    def __init__(self, weights, layer, capacity):
        self.w, self.c = weights, weights.config
        self.pool_weights = {}
        self.r = self.c["compress_ratios"][layer]
        c = self.c
        self.heads = c["num_attention_heads"] // weights.parallel.tp
        self.groups = c["o_groups"] // weights.parallel.tp
        self.trig = rope_cache(c, self.r, capacity, weights.device)
        self.runner = _SparseMLAPagedAttentionRunner(
            device=torch.device(weights.device)
        )
        self.wo = weight_layout(
            weights["attn.wo_a.weight"], weights["attn.wo_a.scale"], self.groups
        )

    def prepare_pool_weight(self, name, *, release_originals=False):
        if name not in self.pool_weights:
            names = (name + ".wkv.weight", name + ".wgate.weight")
            self.pool_weights[name] = torch.cat(tuple(self.w[k] for k in names))
            if release_originals:
                for k in names:
                    self.w.tensors.pop(k)

    def pool(self, name, x, pos, cache, dim, batch=None):
        r = self.r
        width = dim * (2 if r == 4 else 1)
        state_page = 8 if batch is not None or r == 128 else 64
        if name not in cache.pool_states:
            pages = (cache.capacity + state_page - 1) // state_page
            cache.pool_states[name] = torch.zeros(
                pages, state_page, width * 2, device=x.device, dtype=torch.float32
            )
        state = cache.pool_states[name]
        self.prepare_pool_weight(name)
        state_slots = pos if batch is None else batch.state_slots[r]
        kv, score = torch.mm(
            x, self.pool_weights[name].T, out_dtype=torch.float32
        ).split(width, -1)
        flags = {"launch_pdl": False}
        save_partial_states(
            kv=kv,
            score=score,
            ape=self.w[name + ".ape"],
            positions=pos,
            state_cache=state,
            slot_mapping=state_slots,
            block_size=state_page,
            state_width=width,
            compress_ratio=r,
            pdl_kwargs=flags,
        )
        store = (
            compress_norm_rope_store_cutedsl
            if dim == 512
            else compress_norm_rope_store_triton
        )
        store(
            state_cache=state,
            num_actual=len(pos),
            token_to_req_indices=torch.zeros_like(pos, dtype=torch.int32)
            if batch is None
            else batch.rows,
            positions=pos,
            slot_mapping=state_slots,
            block_table=(
                torch.arange(len(state), device=x.device, dtype=torch.int32)[None]
                if batch is None
                else batch.state_tables[r]
            ),
            block_size=state_page,
            state_width=width,
            cos_sin_cache=self.trig,
            kv_cache=cache.compressed.data if dim == 512 else cache.index_pages,
            k_cache_metadata=SimpleNamespace(
                slot_mapping=pos // r
                if batch is None
                else batch.compressed_slots(r, dim)
            ),
            pdl_kwargs=flags,
            head_dim=dim,
            rope_head_dim=64,
            compress_ratio=r,
            overlap=r == 4,
            use_fp4_cache=False,
            rms_norm_weight=self.w[name + ".norm.weight"],
            rms_norm_eps=self.c["rms_norm_eps"],
            quant_block=64 if dim == 512 else 128,
            token_stride=576 if dim == 512 else 128,
            scale_dim=8 if dim == 512 else 4,
            **(
                {"compress_scratch": batch.compress_scratch}
                if batch is not None and r == 128
                else {}
            ),
        )

    @staticmethod
    def cutoff(scores, k):
        pair = scores.topk(k + 1).values[-2:]
        return (pair[0] - pair[1]).item()

    def select(self, x, qr, pos, cache, end, trace):
        count = end // self.r
        available = (pos + 1) // self.r
        width = (
            self.c["index_topk"]
            if self.r == 4
            else max(128, ((count + 127) // 128) * 128)
        )
        if self.r == 4 and count > width:
            q = self.w.projection("attn.indexer.wq_b", qr).view(-1, 64, 128)
            weights = F.linear(x, self.w["attn.indexer.weights_proj.weight"])
            q, weights = fused_indexer_q_rope_quant(
                pos, q, self.trig, weights, 128**-0.5, 64**-0.5, use_fp4=False
            )
            if isinstance(q, tuple):
                q = q[0]
            if len(pos) == 1:
                from deep_gemm import (
                    fp8_fp4_paged_mqa_logits,
                    get_paged_mqa_logits_metadata,
                )

                lengths = available.int().reshape(1, 1)
                table = torch.arange(
                    len(cache.index_pages), device=x.device, dtype=torch.int32
                )[None]
                sms = torch.cuda.get_device_properties(x.device).multi_processor_count
                plan = get_paged_mqa_logits_metadata(lengths, 64, sms)
                scores = fp8_fp4_paged_mqa_logits(
                    (q[None], None),
                    cache.index_pages.unsqueeze(2),
                    weights,
                    lengths,
                    table,
                    plan,
                    cache.capacity // 4,
                    clean_logits=False,
                )
                if trace.get("measure_cutoff", False):
                    trace["index_cutoff"] = self.cutoff(scores[-1, :count], width)
                ids = torch.empty((1, width), device=x.device, dtype=torch.int32)
                scratch = torch.empty(1024 * 1024, device=x.device, dtype=torch.uint8)
                native_ops().persistent_topk(
                    scores, lengths, ids, scratch, width, scores.size(1)
                )
                return ids, available.int().clamp_max(width)
            raw = cache.index_pages.flatten(1)
            key = (
                raw[:, : 64 * 128]
                .reshape(-1, 128)
                .view(torch.float8_e4m3fn)[:count]
                .contiguous()
            )
            scale = (
                raw[:, 64 * 128 :]
                .contiguous()
                .view(torch.float32)
                .reshape(-1)[:count]
                .contiguous()
            )
            begin = torch.zeros_like(pos, dtype=torch.int32)
            finish = available.int()
            scores = fp8_fp4_mqa_logits(
                (q, None), (key, scale), weights, begin, finish, clean_logits=False
            )
            if trace.get("measure_cutoff", False):
                trace["index_cutoff"] = self.cutoff(scores[-1, :count], width)
            ids = torch.full((len(pos), width), -1, dtype=torch.int32, device=x.device)
            native_ops().top_k_per_row_prefill(
                scores,
                begin,
                finish,
                ids,
                len(pos),
                scores.stride(0),
                scores.stride(1),
                width,
            )
        else:
            ids = torch.arange(width, device=x.device).expand(len(x), -1)
        lens = available.clamp_max(width).int()
        ids = ids.masked_fill(
            torch.arange(width, device=x.device) >= lens[:, None], -1
        ).int()
        return ids.contiguous(), lens

    def __call__(self, x, pos, cache, trace):
        c, w = self.c, self.w
        start = cache.length
        end = start + len(x)
        q, qr = self.project_input(x, pos, pos, cache, trace)
        window = c["sliding_window"]
        lens = (pos + 1).clamp_max(window).int()
        offset = torch.arange(window, device=x.device)
        swa = (
            ((pos + 1 - window).clamp_min(0)[:, None] + offset)
            .masked_fill(offset >= lens[:, None], -1)
            .int()
        )
        opts = {}
        if self.r:
            self.pool("attn.compressor", x, pos, cache, 512)
            if self.r == 4:
                self.pool("attn.indexer.compressor", x, pos, cache, 128)
            ids, extra_lens = self.select(x, qr, pos, cache, end, trace)
            trace["compressed_ids"] = ids
            opts = {
                "extra_kv_cache": cache.compressed.data,
                "extra_indices": ids,
                "extra_topk_length": extra_lens,
            }
        out = torch.empty_like(q)
        self.runner.run(
            q,
            cache.swa.data,
            swa,
            out,
            512**-0.5,
            topk_length=lens,
            attn_sink=w["attn.attn_sink"],
            **opts,
        )
        trace.update(q_last=q[-1], mla_last=out[-1], swa_slots=swa[-1, : int(lens[-1])])
        return self.project_output(x, out, pos, trace)

    def project_input(self, x, pos, slots, cache, trace):
        w, c = self.w, self.c
        trace["qkv"] = w.projection("attn.qkv", x)
        qa, kv = trace["qkv"].split((c["q_lora_rank"], c["head_dim"]), -1)
        qr, kv = fused_q_kv_rmsnorm(
            qa, kv, w["attn.q_norm.weight"], w["attn.kv_norm.weight"], c["rms_norm_eps"]
        )
        q = w.projection("attn.wq_b", qr).view(-1, self.heads, 512)
        q = native_ops().fused_deepseek_v4_qnorm_rope_kv_rope_quant_insert(
            q,
            kv,
            cache.swa.data.flatten(1),
            slots,
            pos,
            self.trig,
            self.heads,
            c["rms_norm_eps"],
            cache.swa.page_size,
        )
        return q, qr

    def project_output(self, x, out, pos, trace, *, partial_output=False):
        w, c = self.w, self.c
        fp8, scales = fused_inv_rope_fp8_quant(
            out,
            pos,
            self.trig,
            n_groups=self.groups,
            heads_per_group=8,
            nope_dim=448,
            rope_dim=64,
            tma_aligned_scales=True,
        )
        z = x.new_empty((len(x), self.groups, c["o_lora_rank"]))
        deep_gemm.fp8_einsum(
            "bhr,hdr->bhd", (fp8, scales), self.wo, z, recipe=(1, 1, 128)
        )
        flat = z.flatten(1)
        trace["wo_b_input_last"] = flat[-1]
        projected = w.projection("attn.wo_b", flat)
        return projected if partial_output else w.parallel.sum_tp(projected)
