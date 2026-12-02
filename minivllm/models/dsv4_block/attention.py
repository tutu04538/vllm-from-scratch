"""Single-layer eager attention with request-owned pages and SM120 sparse MLA."""

from types import SimpleNamespace

import torch
import torch.nn.functional as F
from flashinfer.mla._sparse_mla_sm120 import _SparseMLAPagedAttentionRunner
from vllm import _custom_ops as ops
from vllm.config import VllmConfig, set_current_vllm_config
from vllm.model_executor.layers.quantization.utils.fp8_utils import (
    deepgemm_post_process_fp8_weight_block,
)
from vllm.models.common.ops import fused_q_kv_rmsnorm
from vllm.models.deepseek_v4.common.ops.fused_compress_quant_cache import (
    compress_norm_rope_store_triton,
)
from vllm.models.deepseek_v4.common.ops.fused_indexer_q import (
    fused_indexer_q_rope_quant,
)
from vllm.models.deepseek_v4.common.ops.save_partial_states import save_partial_states
from vllm.models.deepseek_v4.common.rope import build_deepseek_v4_rope
from vllm.models.deepseek_v4.nvidia.ops.o_proj import (
    compute_fp8_einsum_recipe,
    deep_gemm_fp8_o_proj,
)
from vllm.models.deepseek_v4.nvidia.ops.sparse_attn_compress_cutedsl import (
    compress_norm_rope_store_cutedsl,
)
from vllm.utils.deep_gemm import fp8_fp4_mqa_logits


class Attention:
    def __init__(self, weights, layer, capacity):
        self.w, self.c = weights, weights.config
        self.pool_weights = {}
        self.r = self.c["compress_ratios"][layer]
        c = self.c
        rope_config = SimpleNamespace(
            **c,
            rope_parameters=dict(
                c["rope_scaling"], rope_type=c["rope_scaling"]["type"]
            ),
        )
        with set_current_vllm_config(VllmConfig()), torch.device(weights.device):
            rope = build_deepseek_v4_rope(
                rope_config,
                head_dim=512,
                rope_head_dim=64,
                max_position_embeddings=capacity,
                compress_ratio=self.r,
            )
        self.trig = rope.cos_sin_cache.to(device=weights.device)
        self.runner = _SparseMLAPagedAttentionRunner(
            device=torch.device(weights.device)
        )
        wo, scale = deepgemm_post_process_fp8_weight_block(
            weights["attn.wo_a.weight"],
            weights["attn.wo_a.scale"],
            (128, 128),
            True,
            True,
            c["o_groups"],
        )
        self.wo = SimpleNamespace(weight=wo, weight_scale=scale)

    def pool(self, name, x, pos, cache, dim):
        r = self.r
        width = dim * (2 if r == 4 else 1)
        state_page = 8 if r == 128 else 64
        if name not in cache.pool_states:
            pages = (cache.capacity + state_page - 1) // state_page
            cache.pool_states[name] = torch.zeros(
                pages, state_page, width * 2, device=x.device, dtype=torch.float32
            )
        state = cache.pool_states[name]
        if name not in self.pool_weights:
            self.pool_weights[name] = torch.cat(
                (self.w[name + ".wkv.weight"], self.w[name + ".wgate.weight"])
            )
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
            slot_mapping=pos,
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
            token_to_req_indices=torch.zeros_like(pos, dtype=torch.int32),
            positions=pos,
            slot_mapping=pos,
            block_table=torch.arange(len(state), device=x.device, dtype=torch.int32)[
                None
            ],
            block_size=state_page,
            state_width=width,
            cos_sin_cache=self.trig,
            kv_cache=cache.compressed.data if dim == 512 else cache.index_pages,
            k_cache_metadata=SimpleNamespace(slot_mapping=pos // r),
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
                from vllm.model_executor.layers.sparse_attn_indexer import (
                    RADIX_TOPK_WORKSPACE_SIZE,
                )
                from vllm.utils.deep_gemm import (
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
                scratch = torch.empty(
                    RADIX_TOPK_WORKSPACE_SIZE, device=x.device, dtype=torch.uint8
                )
                torch.ops._C.persistent_topk(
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
            ops.top_k_per_row_prefill(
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
        trace["qkv"] = w.projection("attn.qkv", x)
        qa, kv = trace["qkv"].split((c["q_lora_rank"], c["head_dim"]), -1)
        qr, kv = fused_q_kv_rmsnorm(
            qa, kv, w["attn.q_norm.weight"], w["attn.kv_norm.weight"], c["rms_norm_eps"]
        )
        q = w.projection("attn.wq_b", qr).view(-1, 64, 512)
        q = torch.ops._C.fused_deepseek_v4_qnorm_rope_kv_rope_quant_insert(
            q,
            kv,
            cache.swa.data.flatten(1),
            pos,
            pos,
            self.trig,
            64,
            c["rms_norm_eps"],
            cache.swa.page_size,
        )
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
        recipe, tma = compute_fp8_einsum_recipe()

        def project_out(z):
            trace["wo_b_input_last"] = z[-1]
            return w.projection("attn.wo_b", z)

        return deep_gemm_fp8_o_proj(
            out,
            pos,
            self.trig,
            self.wo,
            project_out,
            n_groups=8,
            heads_per_group=8,
            nope_dim=448,
            rope_dim=64,
            o_lora_rank=1024,
            einsum_recipe=recipe,
            tma_aligned_scales=tma,
        )
