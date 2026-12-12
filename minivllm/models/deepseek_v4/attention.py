"""Paged attention with request-owned pages and SM120 sparse MLA."""

from types import SimpleNamespace

import deep_gemm
import torch
import torch.nn.functional as F
from flashinfer.mla._sparse_mla_sm120 import _SparseMLAPagedAttentionRunner

from .kernels.compress_main_triton import compress_norm_rope_store_triton_main as compress_main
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

    def pool(self, name, x, pos, cache, dim, batch):
        r = self.r
        width = dim * (2 if r == 4 else 1)
        state_page = 8
        state = cache.pool_states[name]
        self.prepare_pool_weight(name)
        state_slots = batch.state_slots[r]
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
            compress_main
            if dim == 512
            else compress_norm_rope_store_triton
        )
        store(
            state_cache=state,
            num_actual=len(pos),
            token_to_req_indices=batch.rows,
            positions=pos,
            slot_mapping=state_slots,
            block_table=batch.state_tables[r],
            block_size=state_page,
            state_width=width,
            cos_sin_cache=self.trig,
            kv_cache=cache.compressed.data if dim == 512 else cache.index_pages,
            k_cache_metadata=SimpleNamespace(
                slot_mapping=batch.compressed_slots(r, dim)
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
                if r == 128
                else {}
            ),
        )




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
