"""DeepseekV4Attention mirroring `vllm/models/deepseek_v4/nvidia/attention.py`.

Integrates:
- DeepGEMM FP8 QKV / wq_b / wo_a / wo_b / indexer_wq_b projections
- FlashInfer SM120 `_SparseMLAPagedAttentionRunner`
- Selectable Triton or CuTe DSL C4/C128 main KV compressor (`KernelConfig.compress_backend`)
"""

from __future__ import annotations

from types import SimpleNamespace

import torch
import torch.nn as nn
from flashinfer.mla._sparse_mla_sm120 import _SparseMLAPagedAttentionRunner

from ....config.vllm import VllmConfig
from ....distributed.parallel_state import get_tp_group
from ...layers.layernorm import fused_q_kv_rmsnorm
from ...layers.linear import FP8BlockLinear, FP8GroupedEinsum
from ....kernels.fp8 import rope_cache
from ....kernels.fused_compress_quant_cache import compress_norm_rope_store_triton
from ....kernels.inverse_rope import fused_inv_rope_fp8_quant
from ....kernels.native import native_ops
from ....kernels.save_partial_states import save_partial_states
from .kv_cache import AttentionMetadata, LayerKVCache


def _resolve_main_compressor(backend: str):
    if backend == "triton":
        from ....kernels.compress_main_triton import (
            compress_norm_rope_store_triton_main,
        )

        return compress_norm_rope_store_triton_main
    if backend == "cute":
        from ....kernels.compress_cute import compress_norm_rope_store_cutedsl

        return compress_norm_rope_store_cutedsl
    raise ValueError(f"Unsupported compress_backend: {backend!r}")


class DeepseekV4Attention(nn.Module):
    """Sparse MLA + SWA + C4/C128 compressed KV attention for one DeepSeek-V4 layer."""

    def __init__(
        self,
        vllm_config: VllmConfig,
        layer_idx: int,
        device: torch.device,
    ) -> None:
        super().__init__()
        mc = vllm_config.model_config
        tp = get_tp_group()
        self.layer_idx = layer_idx
        self.device = device
        self.compress_ratio = mc.compress_ratios[layer_idx]
        self.q_lora_rank = mc.q_lora_rank
        self.head_dim = mc.head_dim
        self.o_lora_rank = mc.o_lora_rank
        self.rms_norm_eps = mc.rms_norm_eps
        self.heads = mc.num_attention_heads // tp.world_size
        self.groups = mc.o_groups // tp.world_size

        self.trig = rope_cache(mc.hf_config, self.compress_ratio, mc.max_model_len, device)
        # Decode graphs retain the LSE pointer even when eager prefill runs
        # later. Cover the 16-row eager bucket and TP-aligned profiling rows
        # up front, including fixed-block launches that skip profiling.
        sc = vllm_config.scheduler_config
        self.runner = _SparseMLAPagedAttentionRunner(
            device=device,
            max_num_tokens=sc.padded_token_capacity(tp.world_size),
            max_num_heads=self.heads,
        )
        self._compress_main = _resolve_main_compressor(
            vllm_config.kernel_config.compress_backend
        )

        # FP8 linear projections (loaded via weight_loader)
        self.qkv_proj = FP8BlockLinear(
            mc.hidden_size, mc.q_lora_rank + mc.head_dim, device=device
        )
        self.wq_b = FP8BlockLinear(
            mc.q_lora_rank, self.heads * mc.head_dim, device=device
        )
        self.wo_a = FP8GroupedEinsum(self.groups)
        self.wo_b = FP8BlockLinear(
            self.groups * mc.o_lora_rank,
            mc.hidden_size,
            reduce_results=True,
            device=device,
        )
        self.indexer_wq_b: FP8BlockLinear | None = (
            FP8BlockLinear(mc.q_lora_rank, 64 * 128, device=device)
            if self.compress_ratio == 4
            else None
        )

        # Non-FP8 norm / sink / compressor weights
        self.q_norm_weight: torch.Tensor | None = None
        self.kv_norm_weight: torch.Tensor | None = None
        self.attn_sink: torch.Tensor | None = None
        self.indexer_weights_proj: torch.Tensor | None = None
        self.pool_weights: dict[str, torch.Tensor] = {}
        self.pool_ape: dict[str, torch.Tensor] = {}
        self.pool_norm: dict[str, torch.Tensor] = {}

    def load_layer_tensors(self, tensors: dict[str, torch.Tensor]) -> None:
        qkv_w = torch.cat((tensors["attn.wq_a.weight"], tensors["attn.wkv.weight"]), dim=0)
        qkv_s = torch.cat((tensors["attn.wq_a.scale"], tensors["attn.wkv.scale"]), dim=0)
        self.qkv_proj.load_fp8_weight(qkv_w, qkv_s)
        self.wq_b.load_fp8_weight(tensors["attn.wq_b.weight"], tensors["attn.wq_b.scale"])
        self.wo_a.load_fp8_weight(tensors["attn.wo_a.weight"], tensors["attn.wo_a.scale"])
        self.wo_b.load_fp8_weight(tensors["attn.wo_b.weight"], tensors["attn.wo_b.scale"])

        self.q_norm_weight = tensors["attn.q_norm.weight"]
        self.kv_norm_weight = tensors["attn.kv_norm.weight"]
        self.attn_sink = tensors["attn.attn_sink"]

        if self.compress_ratio:
            self._load_pool(tensors, "attn.compressor")
        if self.compress_ratio == 4:
            assert self.indexer_wq_b is not None
            self.indexer_wq_b.load_fp8_weight(
                tensors["attn.indexer.wq_b.weight"],
                tensors["attn.indexer.wq_b.scale"],
            )
            self.indexer_weights_proj = tensors["attn.indexer.weights_proj.weight"]
            self._load_pool(tensors, "attn.indexer.compressor")

    def _load_pool(self, tensors: dict[str, torch.Tensor], name: str) -> None:
        self.pool_weights[name] = torch.cat(
            (tensors[name + ".wkv.weight"], tensors[name + ".wgate.weight"]), dim=0
        )
        self.pool_ape[name] = tensors[name + ".ape"]
        self.pool_norm[name] = tensors[name + ".norm.weight"]

    def compress_pool(
        self,
        name: str,
        x: torch.Tensor,
        attn_meta: AttentionMetadata,
        cache: LayerKVCache,
        dim: int,
    ) -> None:
        r = self.compress_ratio
        width = dim * (2 if r == 4 else 1)
        state_page = 4 if r == 4 else 8
        state = cache.pool_states[name]
        state_slots = attn_meta.state_slots[r]
        kv, score = torch.mm(
            x, self.pool_weights[name].T, out_dtype=torch.float32
        ).split(width, -1)
        flags = {"launch_pdl": False}
        save_partial_states(
            kv=kv,
            score=score,
            ape=self.pool_ape[name],
            positions=attn_meta.pos,
            state_cache=state,
            slot_mapping=state_slots,
            block_size=state_page,
            state_width=width,
            compress_ratio=r,
            pdl_kwargs=flags,
        )
        store = self._compress_main if dim == 512 else compress_norm_rope_store_triton
        assert cache.compressed is not None
        store(
            state_cache=state,
            num_actual=len(attn_meta.pos),
            token_to_req_indices=attn_meta.rows,
            positions=attn_meta.pos,
            slot_mapping=state_slots,
            block_table=attn_meta.state_tables[r],
            block_size=state_page,
            state_width=width,
            cos_sin_cache=self.trig,
            kv_cache=cache.compressed.data if dim == 512 else cache.index_pages,
            k_cache_metadata=SimpleNamespace(
                slot_mapping=attn_meta.compressed_slots(r, dim)
            ),
            pdl_kwargs=flags,
            head_dim=dim,
            rope_head_dim=64,
            compress_ratio=r,
            overlap=r == 4,
            use_fp4_cache=False,
            rms_norm_weight=self.pool_norm[name],
            rms_norm_eps=self.rms_norm_eps,
            quant_block=64 if dim == 512 else 128,
            token_stride=576 if dim == 512 else 128,
            scale_dim=8 if dim == 512 else 4,
            **({"compress_scratch": attn_meta.compress_scratch} if r == 128 else {}),
        )

    def project_qkv(
        self,
        x: torch.Tensor | None,
        attn_meta: AttentionMetadata,
        cache: LayerKVCache,
        *,
        fp8_input: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        assert self.q_norm_weight is not None and self.kv_norm_weight is not None
        x_carrier = fp8_input[0] if (x is None and fp8_input is not None) else x
        assert x_carrier is not None
        qa, kv = self.qkv_proj(x_carrier, fp8_input=fp8_input).split(
            (self.q_lora_rank, self.head_dim), -1
        )
        qr, kv = fused_q_kv_rmsnorm(
            qa, kv, self.q_norm_weight, self.kv_norm_weight, self.rms_norm_eps
        )
        q = self.wq_b(qr).view(-1, self.heads, self.head_dim)
        q = native_ops().fused_deepseek_v4_qnorm_rope_kv_rope_quant_insert(
            q,
            kv,
            cache.swa.data.flatten(1),
            attn_meta.swa_slots[cache.swa_group],
            attn_meta.pos,
            self.trig,
            self.heads,
            self.rms_norm_eps,
            cache.swa.page_size,
        )
        return q, qr

    def project_output(
        self,
        x: torch.Tensor | None,
        attn_out: torch.Tensor,
        positions: torch.Tensor,
        *,
        partial_output: bool = False,
    ) -> torch.Tensor:
        fp8, scales = fused_inv_rope_fp8_quant(
            attn_out,
            positions,
            self.trig,
            n_groups=self.groups,
            heads_per_group=8,
            nope_dim=448,
            rope_dim=64,
            tma_aligned_scales=True,
        )
        z = attn_out.new_empty((attn_out.size(0), self.groups, self.o_lora_rank))
        self.wo_a((fp8, scales), z)
        return self.wo_b(z.flatten(1), partial_output=partial_output)

    def forward(
        self,
        x: torch.Tensor | None,
        attn_meta: AttentionMetadata,
        cache: LayerKVCache,
        *,
        partial_output: bool = False,
        fp8_input: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> torch.Tensor:
        opts = {}
        if self.compress_ratio == 4 and attn_meta.c4_streams is not None:
            assert x is not None
            q, ids, lens = attn_meta.c4_streams.project_and_compress(
                self, x, attn_meta, cache, fp8_input=fp8_input
            )
        else:
            q, qr = self.project_qkv(x, attn_meta, cache, fp8_input=fp8_input)
            if self.compress_ratio:
                self.compress_pool("attn.compressor", x, attn_meta, cache, 512)
                if self.compress_ratio == 4:
                    self.compress_pool("attn.indexer.compressor", x, attn_meta, cache, 128)
                ids, lens = attn_meta.extra_indices(self, x, qr, cache)
        if self.compress_ratio:
            assert cache.compressed is not None
            opts = {
                "extra_kv_cache": cache.compressed.data,
                "extra_indices": ids,
                "extra_topk_length": lens,
            }
        out = torch.empty_like(q)
        self.runner.run(
            q,
            cache.swa.data,
            attn_meta.swa_indices[cache.swa_group],
            out,
            512**-0.5,
            topk_length=attn_meta.swa_lengths,
            attn_sink=self.attn_sink,
            **opts,
        )
        return self.project_output(x, out, attn_meta.pos, partial_output=partial_output)
