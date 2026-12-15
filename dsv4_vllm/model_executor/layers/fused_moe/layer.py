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

        # Phase 4 + SM120-FP4 synergy: EP Quant-Before-Comm (-49.6% PCIe all_gather!)
        # Only engage when total EP rows >= 32 (bandwidth-bound) and pack into ONE coalesced NCCL group!
        ep_total_rows = rows * ep.world_size
        if enable_fp8_comm and has_apply_fp8 and use_sp and ep_total_rows >= 32:
            from ....kernels.fp8 import activate as fp8_activate
            from ....kernels.mhc_fp8_quant import (
                pack_fp8_comm_triton,
                unpack_fp8_comm_triton,
            )

            q_loc, sf_loc = fp8_activate(x) if fp8_input is None else fp8_input
            packed_loc = pack_fp8_comm_triton(q_loc, sf_loc)
            if group_ep_all_gather:
                gathered, all_weights, all_ids = ep.coalesced_all_gather(
                    [packed_loc, topk_weights.contiguous(), topk_ids.contiguous()]
                )
            else:
                gathered = ep.all_gather_single(packed_loc)
                all_weights = ep.all_gather_single(topk_weights.contiguous())
                all_ids = ep.all_gather_single(topk_ids.contiguous())
            all_q, all_sf = unpack_fp8_comm_triton(
                gathered, ep_total_rows, hidden_size=x.size(1)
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
