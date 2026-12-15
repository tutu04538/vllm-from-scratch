"""FusedMoE layer orchestrating EP dispatch -> local experts -> EP combine.

Mirrors `vllm/model_executor/layers/fused_moe/layer.py` +
`DeepseekV4MoE` EP dispatch in `vllm/models/deepseek_v4/nvidia/model.py`.

Supports two complementary EP8 communication paths on non-NVLink PCIe 8x5090:
- Decode / small M: Single-Shot `FP8 + Routing` `all_gather_single` + `reduce_scatter_single`
  (static shape, zero CPU sync, 100% CUDA-Graph compatible).
- Large Prefill (M_total > prefill_a2a_min_rows, Eager mode, `--enable-prefill-a2a`):
  Deduplicated pure-NCCL `FP8 + Routing` `all_to_all_single` dispatch + BF16 `all_to_all_single`
  combine, sending each token only to ranks owning at least one of its top-k experts (~34%
  fewer cross-NUMA PCIe bytes on both dispatch and combine, and zero zero-padded reduction slots).
"""

from __future__ import annotations

import torch
import torch.distributed as dist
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

    def _forward_prefill_fp8_a2a(
        self,
        x: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
        fp8_input: tuple[torch.Tensor, torch.Tensor] | None,
        ep,
    ) -> torch.Tensor:
        """Deduplicated pure-NCCL FP8 All-to-All dispatch + BF16 All-to-All combine."""
        from ....kernels.fp8 import activate as fp8_activate
        from ....kernels.sm120_fp4_ops import sm120_fp4_ops

        ops = sm120_fp4_ops()
        m_loc, h = x.shape
        k = topk_ids.size(1)
        ep_size = ep.world_size
        experts_per_rank = self.moe_config.num_local_experts
        device = x.device

        # 1) Deduplicated per-(token, dst_rank) routing mask on GPU:
        #    if multiple top-k experts of token i live on rank p, send token i to rank p ONCE.
        dst_ranks = topk_ids.to(torch.long) // experts_per_rank
        hit = torch.zeros((m_loc, ep_size), dtype=torch.bool, device=device)
        hit.scatter_(1, dst_ranks, True)
        hit_t = hit.t().contiguous()  # [ep_size, m_loc]
        send_counts = hit_t.sum(dim=1)  # [ep_size] int64
        send_tok_idx = torch.nonzero(hit_t, as_tuple=False)[:, 1]  # [s_tot] grouped by dst_rank

        # 2) Exchange 64-byte split counts across EP ranks.
        recv_counts = torch.empty_like(send_counts)
        dist.all_to_all_single(recv_counts, send_counts, group=ep.device_group)
        counts_host = torch.cat((send_counts, recv_counts)).tolist()
        send_splits = counts_host[:ep_size]
        recv_splits = counts_host[ep_size:]
        s_tot = sum(send_splits)
        r_tot = sum(recv_splits)

        # 3) Pack local rows ONCE -> index_select by dst_rank -> single FP8+Routing all_to_all_single.
        q_loc, sf_loc = fp8_activate(x) if fp8_input is None else fp8_input
        packed_loc = ops.pack_fp8_routing_comm(
            q_loc.contiguous(),
            sf_loc,
            topk_weights.contiguous(),
            topk_ids.contiguous(),
        )
        packed_cols = packed_loc.size(1)
        send_buf = packed_loc.index_select(0, send_tok_idx)
        recv_buf = torch.empty((r_tot, packed_cols), dtype=torch.uint8, device=device)
        dist.all_to_all_single(
            recv_buf,
            send_buf,
            output_split_sizes=recv_splits,
            input_split_sizes=send_splits,
            group=ep.device_group,
        )

        # 4) Unpack & run local experts (apply_fp8 filters global topk_ids to local rank range).
        if r_tot > 0:
            recv_q, recv_sf, recv_weights, recv_ids = ops.unpack_fp8_routing_comm(
                recv_buf, h, k
            )
            local_out = self.experts.apply_fp8(
                recv_q, recv_sf, recv_weights, recv_ids, out_dtype=x.dtype
            )
        else:
            local_out = torch.empty((0, h), dtype=x.dtype, device=device)

        # 5) BF16 All-to-All combine (only active rows, zero zero-padded reduction slots) + scatter-add.
        recv_back = torch.empty((s_tot, h), dtype=x.dtype, device=device)
        dist.all_to_all_single(
            recv_back,
            local_out,
            output_split_sizes=send_splits,
            input_split_sizes=recv_splits,
            group=ep.device_group,
        )
        out = torch.zeros((m_loc, h), dtype=x.dtype, device=device)
        if s_tot > 0:
            out.index_add_(0, send_tok_idx, recv_back)
        return out

    def forward(
        self,
        x: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
        *,
        group_ep_all_gather: bool = False,
        fp8_input: tuple[torch.Tensor, torch.Tensor] | None = None,
        enable_fp8_comm: bool = False,
        enable_prefill_a2a: bool = False,
        prefill_a2a_min_rows: int = 1536,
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

        # Large-Prefill FP8 All-to-All path (Eager mode only, outside CUDA Graph capture).
        if (
            enable_prefill_a2a
            and enable_fp8_comm
            and has_apply_fp8
            and use_sp
            and rows * ep.world_size > prefill_a2a_min_rows
            and not torch.cuda.is_current_stream_capturing()
        ):
            return self._forward_prefill_fp8_a2a(x, topk_weights, topk_ids, fp8_input, ep)

        def _slice_for_ep(t: torch.Tensor) -> torch.Tensor:
            if use_sp:
                return t.contiguous()
            padded = t.new_zeros((chunk * tp.world_size, *t.shape[1:]))
            padded[:rows].copy_(t)
            return padded.narrow(0, tp.rank_in_group * chunk, chunk).contiguous()

        # Single-Shot EP8 FP8+Routing Comm:
        # Packs [FP8 (4096B) | SF (32B) | topk_weights (24B) | topk_ids (24B)] = 4176 B/row
        # into ONE single `ep.all_gather_single`.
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
