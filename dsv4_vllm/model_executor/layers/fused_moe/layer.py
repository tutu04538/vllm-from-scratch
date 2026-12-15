"""FusedMoE layer orchestrating EP all-gather -> local experts -> EP reduce-scatter.

Mirrors `vllm/model_executor/layers/fused_moe/layer.py` +
`DeepseekV4MoE` EP dispatch in `vllm/models/deepseek_v4/nvidia/model.py`.
"""

from __future__ import annotations

import torch
import torch.nn as nn

from ....distributed.parallel_state import get_ep_group, get_tp_group
from .config import FusedMoEConfig
from .oracle import select_mxfp4_experts


class FusedMoE(nn.Module):
    """Expert-parallel MoE execution wrapper over a pluggable `FusedMoEExperts` backend."""

    def __init__(self, moe_config: FusedMoEConfig, device: torch.device) -> None:
        super().__init__()
        self.moe_config = moe_config
        self.experts = select_mxfp4_experts(moe_config, device)

    def forward(
        self,
        x: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
        *,
        group_ep_all_gather: bool = False,
        fp8_input: tuple[torch.Tensor, torch.Tensor] | None = None,
        enable_fp8_comm: bool = False,
    ) -> torch.Tensor:
        ep = get_ep_group()
        tp = get_tp_group()
        use_sp = self.moe_config.parallel_config.use_sequence_parallel
        has_apply_fp8 = hasattr(self.experts, "apply_fp8")

        if ep.world_size == 1:
            if has_apply_fp8 and fp8_input is not None:
                return self.experts.apply_fp8(
                    fp8_input[0], fp8_input[1], topk_weights, topk_ids, out_dtype=x.dtype
                )
            return self.experts.apply(x, topk_weights, topk_ids)

        rows = x.size(0)
        chunk = rows if use_sp else (rows + tp.world_size - 1) // tp.world_size

        def _slice_for_ep(t: torch.Tensor) -> torch.Tensor:
            if use_sp:
                return t.contiguous()
            padded = t.new_zeros((chunk * tp.world_size, *t.shape[1:]))
            padded[:rows].copy_(t)
            return padded.narrow(0, tp.rank_in_group * chunk, chunk).contiguous()

        # Single-Shot EP8 FP8+Routing Comm:
        # Packs [FP8 (4096B) | SF (32B) | topk_weights (24B) | topk_ids (24B)] = 4176 B/row
        # into ONE single `ep.all_gather_single` (-49.3% PCIe/UPI bytes AND -66.7% cross-NUMA
        # NCCL collective launches: 129 -> 43 per decode step across all 43 MoE layers!).
        if enable_fp8_comm and has_apply_fp8 and use_sp:
            from ....kernels.fp8 import activate as fp8_activate
            from ....kernels.sm120_fp4_ops import sm120_fp4_ops

            ops = sm120_fp4_ops()
            q_loc, sf_loc = fp8_activate(x) if fp8_input is None else fp8_input
            packed_loc = ops.pack_fp8_routing_comm(
                q_loc.contiguous(),
                sf_loc,
                topk_weights.contiguous(),
                topk_ids.contiguous(),
            )
            gathered = ep.all_gather_single(packed_loc)
            all_q, all_sf, all_weights, all_ids = ops.unpack_fp8_routing_comm(
                gathered, x.size(1), topk_ids.size(1)
            )
            local_out = self.experts.apply_fp8(
                all_q, all_sf, all_weights, all_ids, out_dtype=x.dtype
            )
        else:
            if group_ep_all_gather and use_sp:
                all_x, all_weights, all_ids = ep.coalesced_all_gather(
                    [x, topk_weights, topk_ids]
                )
            else:
                all_x = ep.all_gather_single(_slice_for_ep(x))
                all_weights = ep.all_gather_single(_slice_for_ep(topk_weights))
                all_ids = ep.all_gather_single(_slice_for_ep(topk_ids))
            local_out = self.experts.apply(all_x, all_weights, all_ids)
        own = ep.reduce_scatter_single(
            local_out, reduce_dtype=self.moe_config.parallel_config.ep_reduce_dtype
        )
        return own if use_sp else tp.gather_tokens(own, rows)
