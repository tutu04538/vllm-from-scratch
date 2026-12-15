"""Deduplicated Pure-NCCL Prefill FP8 All-to-All prepare/finalize (Large Prefill Eager)."""

from __future__ import annotations

from typing import Any

import torch
import torch.distributed as dist

from .....distributed.parallel_state import get_ep_group
from .....kernels.fp8 import activate as fp8_activate
from .....kernels.sm120_fp4_ops import sm120_fp4_ops
from ..config import FusedMoEConfig
from .base import FusedMoEPrepareAndFinalize, PrepareResult


class PrefillFP8All2AllPrepareFinalize(FusedMoEPrepareAndFinalize):
    """Deduplicated FP8+Routing `all_to_all_single` dispatch + BF16 `all_to_all_single` combine.

    Sends each token only to EP ranks owning >= 1 of its top-k experts (-34% to -50%
    cross-NUMA PCIe bytes on both dispatch and combine, zero zero-padded reduction slots).
    """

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
        m_loc, h = x.shape
        k = topk_ids.size(1)
        ep_size = ep.world_size
        experts_per_rank = self.moe_config.num_local_experts
        device = x.device

        dst_ranks = topk_ids.to(torch.long) // experts_per_rank
        hit = torch.zeros((m_loc, ep_size), dtype=torch.bool, device=device)
        hit.scatter_(1, dst_ranks, True)
        hit_t = hit.t().contiguous()
        send_counts = hit_t.sum(dim=1)
        send_tok_idx = torch.nonzero(hit_t, as_tuple=False)[:, 1]

        recv_counts = torch.empty_like(send_counts)
        dist.all_to_all_single(recv_counts, send_counts, group=ep.device_group)
        counts_host = torch.cat((send_counts, recv_counts)).tolist()
        send_splits = counts_host[:ep_size]
        recv_splits = counts_host[ep_size:]
        s_tot = sum(send_splits)
        r_tot = sum(recv_splits)

        q_loc, sf_loc = fp8_activate(x) if fp8_input is None else fp8_input
        packed_loc = ops.pack_fp8_routing_comm(
            q_loc.contiguous(),
            sf_loc,
            topk_weights.contiguous(),
            topk_ids.contiguous(),
        )
        send_buf = packed_loc.index_select(0, send_tok_idx)
        recv_buf = torch.empty((r_tot, packed_loc.size(1)), dtype=torch.uint8, device=device)
        dist.all_to_all_single(
            recv_buf,
            send_buf,
            output_split_sizes=recv_splits,
            input_split_sizes=send_splits,
            group=ep.device_group,
        )

        if r_tot > 0:
            recv_q, recv_sf, recv_weights, recv_ids = ops.unpack_fp8_routing_comm(
                recv_buf, h, k
            )
        else:
            recv_q = torch.empty((0, h), dtype=q_loc.dtype, device=device)
            recv_sf = torch.empty((0, sf_loc.size(1)), dtype=sf_loc.dtype, device=device)
            recv_weights = torch.empty((0, k), dtype=topk_weights.dtype, device=device)
            recv_ids = torch.empty((0, k), dtype=topk_ids.dtype, device=device)

        return PrepareResult(
            hidden_states=None,
            fp8_input=(recv_q, recv_sf),
            topk_weights=recv_weights,
            topk_ids=recv_ids,
            out_dtype=x.dtype,
            combine_ctx=(m_loc, h, s_tot, send_splits, recv_splits, send_tok_idx, x.dtype),
        )

    def finalize(self, local_out: torch.Tensor, combine_ctx: Any) -> torch.Tensor:
        m_loc, h, s_tot, send_splits, recv_splits, send_tok_idx, out_dtype = combine_ctx
        ep = get_ep_group()
        device = local_out.device
        recv_back = torch.empty((s_tot, h), dtype=out_dtype, device=device)
        dist.all_to_all_single(
            recv_back,
            local_out,
            output_split_sizes=send_splits,
            input_split_sizes=recv_splits,
            group=ep.device_group,
        )
        out = torch.zeros((m_loc, h), dtype=out_dtype, device=device)
        if s_tot > 0:
            out.index_add_(0, send_tok_idx, recv_back)
        return out
