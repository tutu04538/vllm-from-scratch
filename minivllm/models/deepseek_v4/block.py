"""Standalone TP1 eager DeepSeek-V4-Flash-0731 decoder block. No LM head."""

import torch
import torch.nn.functional as F

from .attention import Attention
from .cache import RequestCache
from .kernels import experts
from .kernels.mhc import (
    mhc_fused_post_pre_tilelang,
    mhc_post_tilelang,
    mhc_pre_tilelang,
)
from .kernels.native import native_ops
from .parallel import LayerParallel
from .weights import LayerWeights


class DeepSeekV4Block:
    def __init__(self, model, layer, capacity=2304, device="cuda:0", parallel=None):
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
        self.parallel = parallel or LayerParallel()
        self.w = LayerWeights(model, layer, device, self.parallel)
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
        self.workspace = torch.zeros(
            torch.cuda.get_device_properties(device).multi_processor_count * 4,
            dtype=torch.int32,
            device=device,
        )
        self.ownership = None
        if self.parallel.world > 1:
            count = self.c["n_routed_experts"]
            owned = self.w.local_experts
            self.ownership = torch.full((count,), -1, device=device, dtype=torch.int32)
            self.ownership[owned.start : owned.stop] = torch.arange(
                len(owned), device=device, dtype=torch.int32
            )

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
        return experts.route(
            logits,
            ids,
            self.hash_table,
            self.w.tensors.get("ffn.gate.bias"),
            self.c["num_experts_per_tok"],
            self.c["routed_scaling_factor"],
        )

    def experts(self, x, weights, ids):
        return experts.run(
            x,
            self.packed,
            weights,
            ids,
            self.c["n_routed_experts"],
            self.ownership,
            self.workspace,
            self.c["swiglu_limit"],
        )

    def bridge(self, branch, hidden, post, mix, name):
        c, w = self.c, self.w
        return mhc_fused_post_pre_tilelang(
            branch,
            hidden,
            post,
            mix,
            w[f"hc_{name}_fn"],
            w[f"hc_{name}_scale"],
            w[f"hc_{name}_base"],
            c["rms_norm_eps"],
            c["hc_eps"],
            c["hc_eps"],
            2.0,
            c["hc_sinkhorn_iters"],
            n_splits=1,
            tile_n=1,
            norm_weight=w[f"{name}_norm.weight"],
            norm_eps=c["rms_norm_eps"],
        )

    def shared_partial(self, x):
        limit = self.c["swiglu_limit"]
        gate, up = self.w.projection("ffn.shared_experts.gate_up", x).chunk(2, -1)
        act = torch.empty_like(gate, memory_format=torch.contiguous_format)
        native_ops().silu_and_mul_with_clamp(
            act, torch.cat((gate, up), -1), limit, 1.0, 0.0
        )
        return self.w.projection("ffn.shared_experts.w2", act)

    def _participate_empty(self, hidden, profile=None):
        x = hidden.new_empty((0, self.c["hidden_size"]))
        shape = (0, self.c["num_experts_per_tok"])
        self.parallel.routed(
            x,
            x.new_empty(shape, dtype=torch.float32),
            x.new_empty(shape, dtype=torch.int32),
            self.experts,
            profile,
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
        if ids.shape != (len(hidden),) or positions.shape != ids.shape:
            raise ValueError("expected one token ID and position for every valid row")
        if not len(hidden):
            if self.parallel.world > 1:
                self._participate_empty(
                    hidden, None if trace is None else trace.get("ep_profile")
                )
            return hidden.clone()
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
        residual, post, mix, x = self.bridge(attention, hidden, post, mix, "ffn")
        weights, chosen = self.route(x, ids)
        routed = self.parallel.routed(
            x, weights, chosen, self.experts, trace.get("ep_profile")
        )
        shared = self.parallel.sum_tp(self.shared_partial(x))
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
        if self.parallel.world > 1:
            # All replicas schedule the same number of slots; lengths may be zero.
            count = torch.tensor([len(caches)], device=hidden.device)
            import torch.distributed as dist

            maximum = count.clone()
            dist.all_reduce(maximum, op=dist.ReduceOp.MAX)
            planned = int(maximum)
        else:
            planned = len(caches)
        out = torch.zeros_like(hidden)
        for row, (n, state) in enumerate(zip(lengths, caches)):
            if n or self.parallel.world > 1:
                out[row, :n] = self.forward(
                    hidden[row, :n], ids[row, :n], positions[row, :n], state
                )
        for _ in range(len(caches), planned):
            self._participate_empty(hidden)
        return out
