"""Standalone TP1 eager DeepSeek-V4-Flash-0731 decoder block. No LM head."""

import torch
import torch.nn.functional as F
from vllm.model_executor.kernels.mhc.tilelang import (
    mhc_fused_post_pre_tilelang,
    mhc_post_tilelang,
    mhc_pre_tilelang,
)
from vllm.model_executor.layers.fused_moe.activation import ApplyMoEActivationConfig
from vllm.model_executor.layers.fused_moe.experts.marlin_moe import fused_marlin_moe
from vllm.scalar_type import scalar_types

from .attention import Attention
from .cache import RequestCache
from .weights import LayerWeights


class DeepSeekV4Block:
    def __init__(self, model, layer, capacity=2304, device="cuda:0"):
        if capacity < 1:
            raise ValueError("capacity must be positive")
        device = torch.device(device)
        if device.type != "cuda" or (
            device.index is not None and device.index != torch.cuda.current_device()
        ):
            raise ValueError("select the block GPU as the current CUDA device")
        if torch.cuda.get_device_capability(device) != (12, 0):
            raise ValueError("this block targets the SM120 sparse MLA backend")
        self.layer, self.capacity = layer, capacity
        self.w = LayerWeights(model, layer, device)
        self.w.merge("attn.qkv", "attn.wq_a", "attn.wkv")
        self.w.merge(
            "ffn.shared_experts.gate_up",
            "ffn.shared_experts.w1",
            "ffn.shared_experts.w3",
        )
        self.c = self.w.config
        if (
            self.c["model_type"],
            self.c["num_attention_heads"],
            self.c["head_dim"],
            self.c["o_groups"],
        ) != ("deepseek_v4", 64, 512, 8):
            raise ValueError("expected the DeepSeek-V4-Flash-0731 attention geometry")
        self.attn = Attention(self.w, layer, capacity)
        table = self.w.tensors.get("ffn.gate.tid2eid")
        self.hash_table = None if table is None else table.int()
        self.packed = self.w.pack_experts()

    def new_cache(self):
        return RequestCache(self.capacity, self.attn.r, self.w.device, self.layer)

    def pre(self, x, name):
        w, c = self.w, self.c
        return mhc_pre_tilelang(
            x,
            w[f"hc_{name}_fn"],
            w[f"hc_{name}_scale"],
            w[f"hc_{name}_base"],
            c["rms_norm_eps"],
            c["hc_eps"],
            c["hc_eps"],
            2.0,
            c["hc_sinkhorn_iters"],
            norm_weight=w[name + "_norm.weight"],
            norm_eps=c["rms_norm_eps"],
        )

    def route(self, x, ids):
        gate = self.w["ffn.gate.weight"]
        # vLLM GateLinear uses the BF16 linear fallback on this SM120 path.
        logits = F.linear(x, gate).float()
        from vllm.model_executor.layers.fused_moe.router.fused_topk_bias_router import (
            fused_topk_bias,
        )

        return fused_topk_bias(
            hidden_states=x,
            gating_output=logits,
            scoring_func=self.c["scoring_func"],
            e_score_correction_bias=self.w.tensors.get("ffn.gate.bias"),
            topk=self.c["num_experts_per_tok"],
            renormalize=True,
            indices_type=torch.int32,
            input_tokens=ids,
            hash_indices_table=self.hash_table,
            routed_scaling_factor=self.c["routed_scaling_factor"],
        )

    def experts(self, x, weights, ids):
        gate_up, down, gs, ds = self.packed
        return fused_marlin_moe(
            x,
            gate_up,
            down,
            None,
            None,
            gs,
            ds,
            weights,
            ids,
            scalar_types.float4_e2m1f.id,
            global_num_experts=self.c["n_routed_experts"],
            activation_config=ApplyMoEActivationConfig(
                clamp_limit=self.c["swiglu_limit"]
            ),
        )

    @torch.inference_mode()
    def forward(self, hidden, ids, positions, cache, *, trace=None):
        if positions.dtype != torch.int64 or ids.dtype not in (
            torch.int32,
            torch.int64,
        ):
            raise ValueError("expected int64 positions and integer token IDs")
        if (
            len({hidden.device, ids.device, positions.device, cache.swa.data.device})
            != 1
        ):
            raise ValueError("block inputs and cache must be on the same GPU")
        if cache.layer != self.layer or cache.length + len(hidden) > cache.capacity:
            raise ValueError("wrong layer or insufficient request cache capacity")
        if (
            hidden.ndim != 3
            or hidden.shape[1:] != (self.c["hc_mult"], self.c["hidden_size"])
            or hidden.dtype != torch.bfloat16
        ):
            raise ValueError(
                "hidden must be a BF16 [tokens, hc_mult, hidden_size] tensor"
            )
        if (
            ids.shape != (len(hidden),)
            or positions.shape != ids.shape
            or not len(hidden)
        ):
            raise ValueError("expected one token ID and position for every valid row")
        if not torch.equal(
            positions,
            torch.arange(
                cache.length, cache.length + len(hidden), device=hidden.device
            ),
        ):
            raise ValueError("positions must append contiguously to this request")
        if trace is None:
            trace = {}
        # A contiguous slice can still start eight bytes into an allocation.
        # The CuTe compressor kernels require aligned position vectors.
        if not positions.is_contiguous() or positions.data_ptr() % 64:
            positions = positions.clone(memory_format=torch.contiguous_format)
        if not ids.is_contiguous() or ids.data_ptr() % 64:
            ids = ids.clone(memory_format=torch.contiguous_format)
        post, mix, x = self.pre(hidden, "attn")
        trace["attention_in"] = x
        attention = self.attn(x, positions, cache, trace)
        c, w = self.c, self.w
        residual, post, mix, x = mhc_fused_post_pre_tilelang(
            attention,
            hidden,
            post,
            mix,
            w["hc_ffn_fn"],
            w["hc_ffn_scale"],
            w["hc_ffn_base"],
            c["rms_norm_eps"],
            c["hc_eps"],
            c["hc_eps"],
            2.0,
            c["hc_sinkhorn_iters"],
            n_splits=1,
            tile_n=1,
            norm_weight=w["ffn_norm.weight"],
            norm_eps=c["rms_norm_eps"],
        )
        weights, chosen = self.route(x, ids)
        routed = self.experts(x, weights, chosen)
        limit = self.c["swiglu_limit"]
        gate, up = self.w.projection("ffn.shared_experts.gate_up", x).chunk(2, -1)
        act = torch.empty_like(gate, memory_format=torch.contiguous_format)
        torch.ops._C.silu_and_mul_with_clamp(
            act, torch.cat((gate, up), -1), limit, 1.0, 0.0
        )
        shared = self.w.projection("ffn.shared_experts.w2", act)
        ffn = routed + shared
        out = mhc_post_tilelang(ffn, residual, post, mix)
        cache.length += len(hidden)
        trace.update(
            attention=attention,
            ffn_in=x,
            routing_weights=weights,
            expert_ids=chosen,
            routed=routed,
            shared=shared,
            ffn=ffn,
            out=out,
        )
        return out

    @torch.inference_mode()
    def forward_batch(self, hidden, ids, positions, lengths, caches):
        """Eager ragged harness. Padding rows never reach kernels or write a KV slot."""
        if (
            hidden.ndim != 4
            or ids.shape != hidden.shape[:2]
            or positions.shape != ids.shape
        ):
            raise ValueError(
                "expected [batch,tokens,streams,hidden] plus aligned IDs and positions"
            )
        if (
            len(caches) != len(hidden)
            or len(lengths) != len(hidden)
            or len({id(c) for c in caches}) != len(caches)
        ):
            raise ValueError("each request requires a distinct cache and length")
        for row, (n, state) in enumerate(zip(lengths, caches)):
            if (
                type(n) is not int
                or not 0 <= n <= hidden.shape[1]
                or state.length + n > state.capacity
            ):
                raise ValueError("invalid valid-token count or request capacity")
            if state.layer != self.layer or not torch.equal(
                positions[row, :n],
                torch.arange(state.length, state.length + n, device=positions.device),
            ):
                raise ValueError("invalid request cache or positions")
        out = torch.zeros_like(hidden)
        for row, (n, state) in enumerate(zip(lengths, caches)):
            if n:
                out[row, :n] = self.forward(
                    hidden[row, :n], ids[row, :n], positions[row, :n], state
                )
        return out
