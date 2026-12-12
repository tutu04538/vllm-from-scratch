"""Standalone TP1 eager DeepSeek-V4-Flash-0731 decoder block. No LM head."""

import torch
import torch.nn.functional as F

from .attention import Attention
from .kernels import experts, mhc_triton
from .kernels.native import native_ops
from .weights import LayerWeights


class DeepSeekV4Block:
    def __init__(self, model, layer, capacity, device, parallel, *, draft=False):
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
        self.parallel = parallel
        self.w = LayerWeights(model, layer, device, self.parallel, draft=draft)
        if not draft:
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
        count = self.c["n_routed_experts"]
        owned = self.w.local_experts
        self.ownership = torch.full((count,), -1, device=device, dtype=torch.int32)
        self.ownership[owned.start : owned.stop] = torch.arange(
            len(owned), device=device, dtype=torch.int32
        )

    def pre(self, x, name):
        w, c = self.w, self.c
        return mhc_triton.pre(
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

    def bridge(self, branch, hidden, post, mix, name):
        c, w = self.c, self.w
        return mhc_triton.bridge(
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
