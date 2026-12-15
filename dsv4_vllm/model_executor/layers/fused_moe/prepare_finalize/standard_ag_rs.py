"""Standard BF16 AllGather + ReduceScatter prepare/finalize (Marlin / fallback / EP1)."""

from __future__ import annotations

from typing import Any

import torch

from .....distributed.parallel_state import get_ep_group, get_tp_group
from ..config import FusedMoEConfig
from .base import FusedMoEPrepareAndFinalize, PrepareResult


class StandardAgRsPrepareFinalize(FusedMoEPrepareAndFinalize):
    """Mirrors vLLM `MoEPrepareAndFinalizeNaiveDPEPModular` for BF16/Marlin or EP=1."""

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
        ep = get_ep_group()
        tp = get_tp_group()
        use_sp = self.moe_config.parallel_config.use_sequence_parallel
        rows = x.size(0)

        if ep.world_size == 1:
            return PrepareResult(
                hidden_states=x,
                fp8_input=fp8_input,
                topk_weights=topk_weights,
                topk_ids=topk_ids,
                out_dtype=x.dtype,
                combine_ctx=("ep1", rows, use_sp),
            )

        chunk = rows if use_sp else (rows + tp.world_size - 1) // tp.world_size

        def _slice_for_ep(t: torch.Tensor) -> torch.Tensor:
            if use_sp:
                return t.contiguous()
            padded = t.new_zeros((chunk * tp.world_size, *t.shape[1:]))
            padded[:rows].copy_(t)
            return padded.narrow(0, tp.rank_in_group * chunk, chunk).contiguous()

        if group_ep_all_gather and use_sp:
            all_x, all_weights, all_ids = ep.coalesced_all_gather(
                [x, topk_weights, topk_ids]
            )
        else:
            all_x = ep.all_gather_single(_slice_for_ep(x))
            all_weights = ep.all_gather_single(_slice_for_ep(topk_weights))
            all_ids = ep.all_gather_single(_slice_for_ep(topk_ids))

        return PrepareResult(
            hidden_states=all_x,
            fp8_input=None,
            topk_weights=all_weights,
            topk_ids=all_ids,
            out_dtype=x.dtype,
            combine_ctx=("ag_rs", rows, use_sp),
        )

    def finalize(self, local_out: torch.Tensor, combine_ctx: Any) -> torch.Tensor:
        mode, rows, use_sp = combine_ctx
        if mode == "ep1":
            return local_out
        ep = get_ep_group()
        tp = get_tp_group()
        own = ep.reduce_scatter_single(
            local_out, reduce_dtype=self.moe_config.parallel_config.ep_reduce_dtype
        )
        return own if use_sp else tp.gather_tokens(own, rows)
