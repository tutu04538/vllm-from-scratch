"""DeepseekV4MLP, DeepseekV4MoE, and DeepseekV4DecoderLayer.

Mirrors `vllm/models/deepseek_v4/nvidia/model.py` lines 89-990 cleanly with
pluggable `FusedMoE` (Marlin / DeepGEMM / hybrid) and `HyperConnectionLayer`
(Triton / TileLang).
"""

from __future__ import annotations

import torch
import torch.nn as nn

from ....config.vllm import VllmConfig
from ....distributed.parallel_state import (
    get_dp_group,
    get_ep_group,
    get_tp_group,
    is_sequence_parallel,
)
from ...layers.fused_moe import (
    DeepseekV4Router,
    FusedMoE,
    FusedMoEConfig,
    FusedMoEParallelConfig,
)
from ...layers.linear import FP8BlockLinear
from ...layers.mhc import HyperConnectionLayer
from .attention import DeepseekV4Attention
from ....kernels.native import native_ops
from .kv_cache import AttentionMetadata, LayerKVCache


class DeepseekV4MLP(nn.Module):
    """Shared expert SwiGLU MLP mirroring `vllm/.../model.py::DeepseekV4MLP`."""

    def __init__(
        self,
        hidden_size: int,
        intermediate_size: int,
        swiglu_limit: float,
        *,
        reduce_results: bool,
        device: torch.device,
    ) -> None:
        super().__init__()
        self.swiglu_limit = swiglu_limit
        self.gate_up_proj = FP8BlockLinear(
            hidden_size, 2 * intermediate_size, device=device
        )
        self.down_proj = FP8BlockLinear(
            intermediate_size,
            hidden_size,
            reduce_results=reduce_results,
            device=device,
        )

    def load_layer_tensors(self, tensors: dict[str, torch.Tensor]) -> None:
        w13 = torch.cat(
            (
                tensors["ffn.shared_experts.w1.weight"],
                tensors["ffn.shared_experts.w3.weight"],
            ),
            dim=0,
        )
        s13 = torch.cat(
            (
                tensors["ffn.shared_experts.w1.scale"],
                tensors["ffn.shared_experts.w3.scale"],
            ),
            dim=0,
        )
        self.gate_up_proj.load_fp8_weight(w13, s13)
        self.down_proj.load_fp8_weight(
            tensors["ffn.shared_experts.w2.weight"],
            tensors["ffn.shared_experts.w2.scale"],
        )

    def forward(
        self,
        x: torch.Tensor,
        *,
        fp8_input: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> torch.Tensor:
        gate_up = self.gate_up_proj(x, fp8_input=fp8_input)
        inter = gate_up.size(-1) // 2
        act = x.new_empty((x.size(0), inter))
        native_ops().silu_and_mul_with_clamp(
            act, gate_up, self.swiglu_limit, 1.0, 0.0
        )
        return self.down_proj(act)


class DeepseekV4MoE(nn.Module):
    """Router + FusedMoE (routed experts) + Shared Experts with stream overlap.

    Mirrors `vllm/models/deepseek_v4/nvidia/model.py::DeepseekV4MoE`.
    """

    def __init__(self, vllm_config: VllmConfig, device: torch.device) -> None:
        super().__init__()
        mc = vllm_config.model_config
        pc = vllm_config.parallel_config
        kc = vllm_config.kernel_config
        tp = get_tp_group()
        dp = get_dp_group()
        ep = get_ep_group()
        use_sp = is_sequence_parallel()
        local_range = ep.local_expert_range(mc.n_routed_experts)

        self.router = DeepseekV4Router(
            hidden_size=mc.hidden_size,
            num_experts=mc.n_routed_experts,
            top_k=mc.num_experts_per_tok,
            routed_scaling_factor=mc.routed_scaling_factor,
        )
        moe_cfg = FusedMoEConfig(
            num_experts=mc.n_routed_experts,
            num_local_experts=len(local_range),
            first_local_expert=local_range.start,
            top_k=mc.num_experts_per_tok,
            hidden_dim=mc.hidden_size,
            intermediate_size=mc.moe_intermediate_size,
            swiglu_limit=mc.swiglu_limit,
            routed_scaling_factor=mc.routed_scaling_factor,
            moe_backend=kc.moe_backend,
            parallel_config=FusedMoEParallelConfig(
                tp_size=tp.world_size,
                dp_size=dp.world_size,
                ep_size=ep.world_size,
                ep_rank=ep.rank_in_group,
                use_sequence_parallel=use_sp,
                ep_reduce_dtype=pc.ep_reduce_dtype,
            ),
            hybrid_tokens_per_expert_threshold=kc.moe_hybrid_tokens_per_expert_threshold,
            marlin_5090_tuned=kc.marlin_5090_tuned,
        )
        self.experts = FusedMoE(moe_cfg, device)
        self.enable_fp8_comm = pc.enable_fp8_comm
        self.enable_prefill_a2a = pc.enable_prefill_a2a
        self.prefill_a2a_min_rows = pc.prefill_a2a_min_rows

        # In SP mode each TP rank runs replicated shared experts on its token shard;
        # without SP, shared experts are TP-sharded and reduced across TP.
        shared_inter = mc.moe_intermediate_size if use_sp else (
            mc.moe_intermediate_size // tp.world_size
        )
        self.shared_experts = DeepseekV4MLP(
            hidden_size=mc.hidden_size,
            intermediate_size=shared_inter,
            swiglu_limit=mc.swiglu_limit,
            reduce_results=not use_sp,
            device=device,
        )

    def load_layer_tensors(
        self, tensors: dict[str, torch.Tensor], local_experts: range
    ) -> None:
        self.router.load_tensors(
            gate_weight=tensors["ffn.gate.weight"],
            bias=tensors.get("ffn.gate.bias"),
            hash_table=tensors.get("ffn.gate.tid2eid"),
        )
        self.shared_experts.load_layer_tensors(tensors)
        w1s, w3s, w2s, s1s, s3s, s2s = [], [], [], [], [], []
        for e in local_experts:
            w1s.append(tensors.pop(f"ffn.experts.{e}.w1.weight"))
            w3s.append(tensors.pop(f"ffn.experts.{e}.w3.weight"))
            w2s.append(tensors.pop(f"ffn.experts.{e}.w2.weight"))
            s1s.append(tensors.pop(f"ffn.experts.{e}.w1.scale"))
            s3s.append(tensors.pop(f"ffn.experts.{e}.w3.scale"))
            s2s.append(tensors.pop(f"ffn.experts.{e}.w2.scale"))
        self.experts.experts.load_local_experts(w1s, w3s, w2s, s1s, s3s, s2s)

    def forward(
        self,
        x: torch.Tensor,
        token_ids: torch.Tensor,
        *,
        not_sp_padding: torch.Tensor | None = None,
        shared_expert_stream: torch.cuda.Stream | None = None,
        group_ep_all_gather: bool = False,
        fp8_input: tuple[torch.Tensor, torch.Tensor] | None = None,
        force_prefill_a2a: bool = False,
    ) -> torch.Tensor:
        weights, selected = self.router(x, token_ids)
        if not_sp_padding is not None:
            weights = weights.masked_fill(~not_sp_padding[:, None], 0)
            selected = selected.masked_fill(~not_sp_padding[:, None], 0)
            x = x.masked_fill(~not_sp_padding[:, None], 0)
            fp8_input = None

        if shared_expert_stream is not None:
            main = torch.cuda.current_stream(x.device)
            shared_expert_stream.wait_stream(main)
            with torch.cuda.stream(shared_expert_stream):
                shared = self.shared_experts(x, fp8_input=fp8_input)
        routed = self.experts(
            x,
            weights,
            selected,
            group_ep_all_gather=group_ep_all_gather,
            fp8_input=fp8_input,
            enable_fp8_comm=self.enable_fp8_comm,
            enable_prefill_a2a=self.enable_prefill_a2a,
            prefill_a2a_min_rows=self.prefill_a2a_min_rows,
            force_prefill_a2a=force_prefill_a2a,
        )
        if shared_expert_stream is None:
            shared = self.shared_experts(x, fp8_input=fp8_input)
        else:
            main.wait_stream(shared_expert_stream)
            shared.record_stream(main)
        return routed + shared


class DeepseekV4DecoderLayer(nn.Module):
    """Single DeepSeek-V4 decoder layer mirroring `vllm/.../model.py::DeepseekV4DecoderLayer`."""

    def __init__(
        self,
        vllm_config: VllmConfig,
        layer_idx: int,
        device: torch.device,
    ) -> None:
        super().__init__()
        mc = vllm_config.model_config
        mhc_backend = vllm_config.kernel_config.mhc_backend
        self.layer_idx = layer_idx
        self.enable_fp8_comm = vllm_config.parallel_config.enable_fp8_comm
        self.fuse_mhc_fp8 = vllm_config.kernel_config.fuse_mhc_fp8

        self.attn_hc = HyperConnectionLayer(
            mc.hidden_size,
            mc.hc_mult,
            mc.rms_norm_eps,
            mc.hc_eps,
            mc.hc_sinkhorn_iters,
            backend=mhc_backend,
        )
        self.self_attn = DeepseekV4Attention(vllm_config, layer_idx, device)
        self.ffn_hc = HyperConnectionLayer(
            mc.hidden_size,
            mc.hc_mult,
            mc.rms_norm_eps,
            mc.hc_eps,
            mc.hc_sinkhorn_iters,
            backend=mhc_backend,
        )
        self.mlp = DeepseekV4MoE(vllm_config, device)

    def load_layer_tensors(
        self, tensors: dict[str, torch.Tensor], local_experts: range
    ) -> None:
        self.attn_hc.load_tensors(
            tensors["hc_attn_fn"],
            tensors["hc_attn_scale"],
            tensors["hc_attn_base"],
            tensors["attn_norm.weight"],
        )
        self.ffn_hc.load_tensors(
            tensors["hc_ffn_fn"],
            tensors["hc_ffn_scale"],
            tensors["hc_ffn_base"],
            tensors["ffn_norm.weight"],
        )
        self.self_attn.load_layer_tensors(tensors)
        self.mlp.load_layer_tensors(tensors, local_experts)

    def forward_attn(
        self,
        residual: torch.Tensor,
        prev_ffn: torch.Tensor | None,
        prev_post: torch.Tensor | None,
        prev_mix: torch.Tensor | None,
        attn_meta: AttentionMetadata,
        kv_cache: LayerKVCache,
        total_rows: int,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        tp = get_tp_group()
        use_sp = is_sequence_parallel()

        attn_fp8: tuple[torch.Tensor, torch.Tensor] | None = None
        swa_only = self.self_attn.compress_ratio == 0
        use_tp_fp8_comm = self.enable_fp8_comm and swa_only and total_rows >= 32
        want_attn_fp8 = use_tp_fp8_comm or (self.fuse_mhc_fp8 and not use_sp)

        if want_attn_fp8:
            if prev_ffn is None:
                post, mix, x, local_fp8 = self.attn_hc.pre_with_fp8(residual)
            else:
                assert prev_post is not None and prev_mix is not None
                residual, post, mix, x, local_fp8 = self.attn_hc.bridge_with_fp8(
                    prev_ffn, residual, prev_post, prev_mix
                )
            if use_sp:
                if use_tp_fp8_comm:
                    # Pure FP8 Quant-Before-Comm: ZERO BF16 all_gather over PCIe (-49.6% traffic)!
                    attn_fp8 = tp.gather_fp8_tokens(local_fp8[0], local_fp8[1], total_rows)
                    attn_in = None
                else:
                    attn_in = tp.gather_tokens(x, total_rows)
                    attn_fp8 = None
            else:
                attn_in = None if swa_only else x
                attn_fp8 = local_fp8
        else:
            if prev_ffn is None:
                post, mix, x = self.attn_hc.pre(residual)
            else:
                assert prev_post is not None and prev_mix is not None
                residual, post, mix, x = self.attn_hc.bridge(
                    prev_ffn, residual, prev_post, prev_mix
                )
            attn_in = tp.gather_tokens(x, total_rows) if use_sp else x

        attn_out = self.self_attn(
            attn_in, attn_meta, kv_cache, partial_output=use_sp, fp8_input=attn_fp8
        )
        if use_sp:
            attn_out = tp.reduce_scatter_tokens(attn_out)
        return residual, post, mix, attn_out

    def forward_mlp(
        self,
        attn_out: torch.Tensor,
        residual: torch.Tensor,
        post: torch.Tensor,
        mix: torch.Tensor,
        token_ids: torch.Tensor,
        attn_meta: AttentionMetadata,
        *,
        not_sp_padding: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        ffn_fp8: tuple[torch.Tensor, torch.Tensor] | None = None
        if self.fuse_mhc_fp8:
            residual, post, mix, x, ffn_fp8 = self.ffn_hc.bridge_with_fp8(
                attn_out, residual, post, mix
            )
        else:
            residual, post, mix, x = self.ffn_hc.bridge(attn_out, residual, post, mix)
        ffn_out = self.mlp(
            x,
            token_ids,
            not_sp_padding=not_sp_padding,
            shared_expert_stream=attn_meta.shared_expert_stream,
            group_ep_all_gather=attn_meta.group_ep_all_gather,
            fp8_input=ffn_fp8,
            force_prefill_a2a=attn_meta.force_prefill_a2a,
        )
        return residual, ffn_out, post, mix

    def forward(
        self,
        residual: torch.Tensor,
        prev_ffn: torch.Tensor | None,
        prev_post: torch.Tensor | None,
        prev_mix: torch.Tensor | None,
        token_ids: torch.Tensor,
        attn_meta: AttentionMetadata,
        kv_cache: LayerKVCache,
        total_rows: int,
        not_sp_padding: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        residual, post, mix, attn_out = self.forward_attn(
            residual, prev_ffn, prev_post, prev_mix, attn_meta, kv_cache, total_rows
        )
        return self.forward_mlp(
            attn_out,
            residual,
            post,
            mix,
            token_ids,
            attn_meta,
            not_sp_padding=not_sp_padding,
        )
