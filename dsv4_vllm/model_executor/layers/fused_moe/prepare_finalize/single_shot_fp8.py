"""Single-Shot Packed FP8+Routing AllGather + ReduceScatter prepare/finalize (Decode/CUDA-Graph)."""

from __future__ import annotations

from typing import Any

import torch

from .....distributed.parallel_state import get_ep_group
from .....kernels.fp8 import activate as fp8_activate
from .....kernels.sm120_fp4_ops import sm120_fp4_ops
from ..config import FusedMoEConfig
from .base import FusedMoEPrepareAndFinalize, PrepareResult


class SingleShotFP8AgRsPrepareFinalize(FusedMoEPrepareAndFinalize):
    """Packs [FP8 (4096B) | SF (32B) | topk_weights (24B) | topk_ids (24B)] = 4176 B/row
    into ONE contiguous `ncclAllGather` (100% static shape & CUDA-Graph compatible)."""

    def __init__(self, moe_config: FusedMoEConfig) -> None:
        self.moe_config = moe_config

    def prepare(
        self,
        x: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
        *,
        fp8_input: tuple[torch.Tensor, torch.Tensor] | None = None,
        group_ep_all_gather: bool = False,
    ) -> PrepareResult:
        del group_ep_all_gather
        ep = get_ep_group()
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
        return PrepareResult(
            hidden_states=None,
            fp8_input=(all_q, all_sf),
            topk_weights=all_weights,
            topk_ids=all_ids,
            out_dtype=x.dtype,
            combine_ctx=None,
        )

    def finalize(self, local_out: torch.Tensor, combine_ctx: Any) -> torch.Tensor:
        del combine_ctx
        ep = get_ep_group()
        return ep.reduce_scatter_single(
            local_out, reduce_dtype=self.moe_config.parallel_config.ep_reduce_dtype
        )
