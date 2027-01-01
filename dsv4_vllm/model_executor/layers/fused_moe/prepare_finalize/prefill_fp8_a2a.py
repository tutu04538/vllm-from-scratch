"""1-Sync Deduplicated Pure-NCCL Prefill FP8 All-to-All prepare/finalize (Large Prefill Eager).

Eliminates BOTH redundant GPU->CPU syncs per layer (86 stalls/step saved across 43 layers):
- Replaces `scatter_/t/sum/torch.nonzero` (Sync #1) with 1 single 4-us CUDA kernel (`ep_dedup_meta`).
- Piggybacks the 256-expert histogram onto the single NCCL split-exchange (`send_meta [EP, 1+E_local]`),
  computing the exact 128-aligned `total_padded` on CPU inside Sync #2 -> eliminates `num_padded_t.item()`
  (Sync #3) inside `Sm120Mxfp4W4A8Experts._apply_prefill_deepgemm`!
- Fuses `pack_fp8_routing_comm` + `index_select(send_tok_idx)` into `pack_fp8_routing_gather` (0 extra copy).
"""

from __future__ import annotations

from typing import Any

import torch
import torch.distributed as dist

from .....distributed.parallel_state import get_ep_group
from .....kernels.fp8 import activate as fp8_activate
from .....kernels.sm120_fp4_ops import sm120_fp4_ops
from ..config import FusedMoEConfig
from .base import FusedMoEPrepareAndFinalize, PrepareResult

_A2A_SCRATCH: dict[torch.device, dict[str, Any]] = {}


def _get_a2a_scratch(
    device: torch.device, ep_size: int, experts_per_rank: int, max_send: int
) -> dict[str, Any]:
    buf = _A2A_SCRATCH.get(device)
    meta_cols = 1 + experts_per_rank
    if (
        buf is None
        or buf["ep_size"] != ep_size
        or buf["meta_cols"] != meta_cols
        or max_send > buf["cap_send"]
    ):
        cap = max(max_send, 16384)
        buf = {
            "ep_size": ep_size,
            "meta_cols": meta_cols,
            "cap_send": cap,
            "send_meta": torch.empty((ep_size, meta_cols), dtype=torch.int32, device=device),
            "recv_meta": torch.empty((ep_size, meta_cols), dtype=torch.int32, device=device),
            "send_tok_idx": torch.empty(cap, dtype=torch.int64, device=device),
        }
        _A2A_SCRATCH[device] = buf
    return buf


class PrefillFP8All2AllPrepareFinalize(FusedMoEPrepareAndFinalize):
    """1-Sync Deduplicated FP8+Routing `all_to_all_single` dispatch + BF16 `all_to_all_single` combine."""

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
        meta_cols = 1 + experts_per_rank

        sbuf = _get_a2a_scratch(device, ep_size, experts_per_rank, m_loc * ep_size)
        send_meta = sbuf["send_meta"]
        recv_meta = sbuf["recv_meta"]
        send_tok_idx_full = sbuf["send_tok_idx"]

        # 1) Single 4-us CUDA kernel: deduplicated send_counts + per-expert histogram + send_tok_idx (0 sync!)
        # Own this map until finalize. The next dispatch can reuse the send
        # scratch even when the first half of a TBO batch is still in flight.
        return_rows = torch.empty((m_loc, ep_size), dtype=torch.int32, device=device)
        ops.ep_dedup_meta(
            topk_ids.contiguous(), send_meta, send_tok_idx_full, ep_size, experts_per_rank,
            return_rows,
        )

        # 2) Single tiny metadata exchange ([EP, 1 + E_local] int32 = 1,056 B for EP8) + ONE CPU sync!
        dist.all_to_all_single(recv_meta, send_meta, group=ep.device_group)
        meta_host = torch.cat((send_meta[:, 0], recv_meta.reshape(-1))).tolist()

        send_splits = meta_host[:ep_size]
        recv_flat = meta_host[ep_size:]
        recv_splits = [recv_flat[r * meta_cols] for r in range(ep_size)]
        s_tot = sum(send_splits)
        r_tot = sum(recv_splits)

        # Exact 128-aligned total_padded & valid local_pairs for DeepGEMM precomputed on CPU
        # -> eliminates num_padded_t.item() AND enables exact fill-efficiency kernel dispatch!
        total_padded = 0
        local_pairs = 0
        for le in range(experts_per_rank):
            c_e = 0
            off = 1 + le
            for r in range(ep_size):
                c_e += recv_flat[r * meta_cols + off]
            if c_e > 0:
                local_pairs += c_e
                total_padded += ((c_e + 127) // 128) * 128

        # 3) Fused gather-pack directly into send_buf (eliminates intermediate packed_loc copy!)
        q_loc, sf_loc = fp8_activate(x) if fp8_input is None else fp8_input
        send_tok_idx = send_tok_idx_full[:s_tot]
        send_buf = ops.pack_fp8_routing_gather(
            q_loc.contiguous(),
            sf_loc,
            topk_weights.contiguous(),
            topk_ids.contiguous(),
            send_tok_idx,
            s_tot,
        )
        row_bytes = send_buf.size(1)
        recv_buf = torch.empty((r_tot, row_bytes), dtype=torch.uint8, device=device)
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
            combine_ctx=(m_loc, h, s_tot, send_splits, recv_splits, return_rows, x.dtype),
            precomputed_total_padded=total_padded,
            precomputed_local_pairs=local_pairs,
        )

    def finalize(self, local_out: torch.Tensor, combine_ctx: Any) -> torch.Tensor:
        m_loc, h, s_tot, send_splits, recv_splits, return_rows, out_dtype = combine_ctx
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
        # A token has at most one contribution per rank after deduplication.
        # Always participate in the collective, even with no local sends.
        out = torch.empty((m_loc, h), dtype=out_dtype, device=device)
        sm120_fp4_ops().ordered_rank_sum(recv_back, return_rows, out)
        return out
