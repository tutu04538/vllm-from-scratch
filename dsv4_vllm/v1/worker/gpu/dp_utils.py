"""Data-Parallel batch descriptor & CG/Eager/TBO/DSpark sync.

1:1 mirror of `vllm/v1/worker/gpu/dp_utils.py`, extended with our SM120
5090 optimizations:
- Single 2-rank CPU Gloo `all_reduce` on `get_dp_group().cpu_group` per step
  (pairs `(0,4)`, `(1,5)`, `(2,6)`, `(3,7)` — zero 8-rank Gloo broadcasts!).
- Universal Eager Bucketing across pre-warmed DeepGEMM buckets to eliminate
  runtime JIT stalls on uneven remainder chunks.
- Asymmetric DP2 FP8-A2A trigger (`global_rows > 512`) + Prefill TBO trigger
  (`global_rows >= 1024`, guaranteed divisible by `2 * tp_size`).
- Piggybacked DSpark `draft_width` & `draft_k_next` agreement so even an idle
  or mid-prefill DP rank participates in EP8 `draft.propose()` without deadlock.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.distributed as dist

from ....distributed.parallel_state import get_dp_group, get_tp_group
from .cudagraph_utils import CUDAGraphManager

EAGER_BUCKETS = (16, 32, 64, 128, 256, 384, 512, 640, 768, 1024, 1280, 1536, 1792, 2048)


@dataclass
class BatchExecutionDescriptor:
    """DP-synchronized execution plan for one model forward + draft step."""

    use_cudagraph: bool
    graph_bucket: int | None
    num_tokens: int          # Padded rows executed by THIS DP rank (0 => skip forward)
    global_rows: int         # Max active tokens across DP ranks
    decode_mode: bool        # True iff all DP ranks are pure-decode (or idle)
    unequal_dp_eager: bool   # True => asymmetric A2A with local bucketed rows
    use_prefill_tbo: bool    # True => Prefill Dual-Batch Overlap (two halves)
    dspark_active: bool      # True iff DSpark hook/verify/propose active
    draft_width: int         # DP-max number of reqs proposing drafts (0 => skip propose)
    draft_k_next: int        # DP-synced candidate count for next step


def _round_eager_bucket(
    raw_rows: int,
    *,
    max_tokens: int,
    tp_size: int,
    unequal_dp_eager: bool,
    global_rows: int,
) -> int:
    # When global_rows >= 1024 (Prefill TBO eligible), guarantee step_rows >= 16
    # and divisible by 2 * tp_size so every DP rank agrees on TBO cleanly!
    if raw_rows <= 16:
        if unequal_dp_eager or global_rows >= 1024 or raw_rows > 8:
            step_rows = 16
        else:
            step_rows = max(tp_size, ((max(1, raw_rows) + tp_size - 1) // tp_size) * tp_size)
    else:
        step_rows = next(
            (b for b in EAGER_BUCKETS if b >= raw_rows and b <= max_tokens),
            min(max_tokens, max(tp_size, ((raw_rows + 255) // 256) * 256)),
        )
        step_rows = max(tp_size, ((step_rows + tp_size - 1) // tp_size) * tp_size)
    return step_rows


def dispatch_cg_and_sync_dp(
    cudagraph: CUDAGraphManager,
    *,
    num_tokens: int,
    is_decode: bool,
    allow_graph: bool,
    dspark_active: bool,
    dspark_draft_reqs: int,
    dspark_k_next: int,
    max_tokens: int,
    supports_unequal_dp_eager: bool,
    has_tbo_stream: bool,
) -> BatchExecutionDescriptor:
    """Coordinate batch shape, CUDA Graph bucket, A2A/TBO, and DSpark across DP ranks."""
    dp = get_dp_group()
    dp_size = dp.world_size
    dp_rank = dp.rank_in_group
    tp_size = max(1, get_tp_group().world_size)

    if dp_size > 1:
        assert dp.cpu_group is not None, "DP cpu_group (Gloo) must be initialized"
        # Single 6 x DP_SIZE int32 CPU allreduce (mirroring vLLM dp_utils.py).
        tensor = torch.zeros((6, dp_size), dtype=torch.int32, device="cpu")
        tensor[0, dp_rank] = int(num_tokens)
        tensor[1, dp_rank] = int(is_decode)
        tensor[2, dp_rank] = int(allow_graph)
        tensor[3, dp_rank] = int(dspark_active)
        tensor[4, dp_rank] = int(dspark_draft_reqs)
        tensor[5, dp_rank] = int(dspark_k_next)
        dist.all_reduce(tensor, group=dp.cpu_group)

        global_rows = int(tensor[0].max().item())
        decode_mode = bool(tensor[1].min().item() == 1)
        synced_allow_graph = bool(tensor[2].min().item() == 1)
        synced_dspark_active = bool(tensor[3].max().item() == 1)
        draft_width = int(tensor[4].max().item())
        draft_k_next = int(tensor[5].max().item())
    else:
        global_rows = int(num_tokens)
        decode_mode = bool(is_decode)
        synced_allow_graph = bool(allow_graph)
        synced_dspark_active = bool(dspark_active)
        draft_width = int(dspark_draft_reqs)
        draft_k_next = int(dspark_k_next)

    if global_rows == 0:
        return BatchExecutionDescriptor(
            use_cudagraph=False,
            graph_bucket=None,
            num_tokens=0,
            global_rows=0,
            decode_mode=True,
            unequal_dp_eager=False,
            use_prefill_tbo=False,
            dspark_active=synced_dspark_active,
            draft_width=0,
            draft_k_next=0,
        )

    if decode_mode:
        chosen = cudagraph.match_bucket(
            global_rows, decode=True, allow_graph=synced_allow_graph
        )
        step_rows = chosen if chosen is not None else global_rows
        return BatchExecutionDescriptor(
            use_cudagraph=(chosen is not None),
            graph_bucket=chosen,
            num_tokens=step_rows,
            global_rows=global_rows,
            decode_mode=True,
            unequal_dp_eager=False,
            use_prefill_tbo=False,
            dspark_active=synced_dspark_active,
            draft_width=draft_width,
            draft_k_next=draft_k_next,
        )

    # Prefill or Mixed batch (Eager mode).
    unequal_dp_eager = (
        dp_size > 1 and global_rows > 512 and supports_unequal_dp_eager
    )
    raw_rows = num_tokens if unequal_dp_eager else global_rows
    step_rows = _round_eager_bucket(
        raw_rows,
        max_tokens=max_tokens,
        tp_size=tp_size,
        unequal_dp_eager=unequal_dp_eager,
        global_rows=global_rows,
    )
    use_prefill_tbo = (
        has_tbo_stream
        and global_rows >= 1024
        and step_rows >= 16
        and (step_rows % (2 * tp_size) == 0)
    )
    return BatchExecutionDescriptor(
        use_cudagraph=False,
        graph_bucket=None,
        num_tokens=step_rows,
        global_rows=global_rows,
        decode_mode=False,
        unequal_dp_eager=unequal_dp_eager,
        use_prefill_tbo=use_prefill_tbo,
        dspark_active=synced_dspark_active,
        draft_width=draft_width,
        draft_k_next=draft_k_next,
    )
