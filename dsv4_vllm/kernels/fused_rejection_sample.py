"""TP-sharded Online-LSE Gumbel-Max and one-hot speculative sampling.

BF16 Top-P selects a logit and an inclusive local tie cutoff using two
radix passes. Only the final candidate gather is seven FP32 values/row.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl

from ..distributed.parallel_state import GroupCoordinator
from .bf16_radix_top_p import sampling_thresholds


@triton.jit
def _eligible(x, column, row, cut_ptr, last_ptr, minimum_ptr):
    # Same predicate for LSE, winners and the draft acceptance probability.
    cut = tl.load(cut_ptr + row)
    last = tl.load(last_ptr + row)
    minimum = tl.load(minimum_ptr + row)
    return (x >= minimum) & ((x > cut) | ((x == cut) & (column <= last)))


@triton.jit
def _tp_shard_lse_gumbel_stage1(
    logits_ptr,
    logits_stride,
    draft_mat_ptr,
    draft_stride,
    cut_ptr,
    last_ptr,
    minimum_ptr,
    maximum_ptr,
    b_max_ptr,
    b_sumexp_ptr,
    b_gmax_all_ptr,
    b_gid_all_ptr,
    b_gmax_res_ptr,
    b_gid_res_ptr,
    num_blocks_v,
    vocab_shard_size,
    shard_start,
    vocab_size,
    stride_s,
    k_spec,
    inv_temp,
    seed,
    BLOCK_V: tl.constexpr,
    USE_TAU: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    blk = tl.program_id(1).to(tl.int64)
    offs = blk * BLOCK_V + tl.arange(0, BLOCK_V)
    mask = offs < vocab_shard_size
    global_v = shard_start + offs

    x = tl.load(
        logits_ptr + row * logits_stride + offs, mask=mask, other=float("-inf")
    ).to(tl.float32)
    keep = mask & (x > float("-inf"))
    if USE_TAU:
        keep = keep & _eligible(x, offs, row, cut_ptr, last_ptr, minimum_ptr)
        # Center before temperature scaling to preserve Gumbel noise and
        # log-sum-exp precision even for large, equal BF16 scores.
        x = x - tl.load(maximum_ptr + row)
    z = tl.where(keep, x * inv_temp, float("-inf"))

    b_max = tl.max(z, axis=0)
    b_sumexp = tl.where(
        b_max > float("-inf"),
        tl.sum(tl.where(keep, tl.exp(z - b_max), 0.0), axis=0),
        0.0,
    )

    rng_off = row * vocab_size + global_v
    u = tl.rand(seed, rng_off)
    u = tl.maximum(tl.minimum(u, 1.0 - 1e-7), 1e-7)
    gumbel = -tl.log(-tl.log(u))
    g_score = tl.where(keep, z + gumbel, float("-inf"))

    gmax_all, idx_all = tl.max(g_score, axis=0, return_indices=True)
    gid_all = shard_start + blk * BLOCK_V + idx_all

    req_b = row // stride_s
    pos_j = row % stride_s
    has_draft = pos_j < k_spec
    draft_id = tl.load(
        draft_mat_ptr + req_b * draft_stride + pos_j,
        mask=has_draft,
        other=-1,
    ).to(tl.int64)
    g_score_res = tl.where(has_draft & (global_v == draft_id), float("-inf"), g_score)
    gmax_res, idx_res = tl.max(g_score_res, axis=0, return_indices=True)
    gid_res = shard_start + blk * BLOCK_V + idx_res

    out_idx = row * num_blocks_v + blk
    tl.store(b_max_ptr + out_idx, b_max)
    tl.store(b_sumexp_ptr + out_idx, b_sumexp)
    tl.store(b_gmax_all_ptr + out_idx, gmax_all)
    tl.store(b_gid_all_ptr + out_idx, gid_all.to(tl.float32))
    tl.store(b_gmax_res_ptr + out_idx, gmax_res)
    tl.store(b_gid_res_ptr + out_idx, gid_res.to(tl.float32))


@triton.jit
def _tp_shard_lse_gumbel_stage2(
    logits_ptr,
    logits_stride,
    draft_mat_ptr,
    draft_stride,
    cut_ptr,
    last_ptr,
    minimum_ptr,
    maximum_ptr,
    b_max_ptr,
    b_sumexp_ptr,
    b_gmax_all_ptr,
    b_gid_all_ptr,
    b_gmax_res_ptr,
    b_gid_res_ptr,
    out_stats_ptr,
    num_blocks_v,
    vocab_shard_size,
    shard_start,
    stride_s,
    k_spec,
    inv_temp,
    PADDED_BLOCKS: tl.constexpr,
    USE_TAU: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    blks = tl.arange(0, PADDED_BLOCKS)
    bmask = blks < num_blocks_v
    base = row * num_blocks_v + blks

    b_max = tl.load(b_max_ptr + base, mask=bmask, other=float("-inf"))
    b_sumexp = tl.load(b_sumexp_ptr + base, mask=bmask, other=0.0)
    s_max = tl.max(b_max, axis=0)
    s_sumexp = tl.where(
        s_max > float("-inf"),
        tl.sum(tl.where(bmask, b_sumexp * tl.exp(b_max - s_max), 0.0), axis=0),
        0.0,
    )

    g_all = tl.load(b_gmax_all_ptr + base, mask=bmask, other=float("-inf"))
    g_all = tl.where(g_all != g_all, float("-inf"), g_all)
    s_gmax_all, best_all = tl.max(g_all, axis=0, return_indices=True)
    s_gid_all = tl.load(b_gid_all_ptr + row * num_blocks_v + best_all)

    g_res = tl.load(b_gmax_res_ptr + base, mask=bmask, other=float("-inf"))
    g_res = tl.where(g_res != g_res, float("-inf"), g_res)
    s_gmax_res, best_res = tl.max(g_res, axis=0, return_indices=True)
    s_gid_res = tl.load(b_gid_res_ptr + row * num_blocks_v + best_res)

    req_b = row // stride_s
    pos_j = row % stride_s
    has_draft = pos_j < k_spec
    draft_id = tl.load(
        draft_mat_ptr + req_b * draft_stride + pos_j,
        mask=has_draft,
        other=-1,
    ).to(tl.int64)
    in_shard = has_draft & (draft_id >= shard_start) & (draft_id < shard_start + vocab_shard_size)
    local_col = tl.where(in_shard, draft_id - shard_start, 0)
    draft_x = tl.load(
        logits_ptr + row * logits_stride + local_col, mask=in_shard, other=float("-inf")
    ).to(tl.float32)
    if USE_TAU:
        keep_d = _eligible(draft_x, local_col, row, cut_ptr, last_ptr, minimum_ptr)
        draft_x = tl.where(keep_d, draft_x - tl.load(maximum_ptr + row), float("-inf"))
    draft_z = draft_x * inv_temp

    dst = out_stats_ptr + row * 7
    tl.store(dst + 0, s_max)
    tl.store(dst + 1, s_sumexp)
    tl.store(dst + 2, draft_z)
    tl.store(dst + 3, s_gmax_all)
    tl.store(dst + 4, s_gid_all)
    tl.store(dst + 5, s_gmax_res)
    tl.store(dst + 6, s_gid_res)


@triton.jit
def _tp_finalize_onehot_rejection_kernel(
    # [TP, rows, 7] flattened (row_stride = 7, tp_stride = rows * 7)
    gathered_ptr,
    draft_mat_ptr,
    draft_stride,
    n_emit_ptr,
    emitted_ptr,
    emitted_stride,
    rows,
    k_spec,
    seed_acc,
    TP_WORLD: tl.constexpr,
):
    """Fused 1-CTA-per-request TP reduction + exact one-hot rejection + emitted fill."""
    req_b = tl.program_id(0).to(tl.int64)
    stride_s = k_spec + 1
    tp_stride = rows * 7
    base_row = req_b * stride_s

    rejected = False
    n_acc = 0

    for j in range(k_spec):
        row = base_row + j
        d_tok = tl.load(draft_mat_ptr + req_b * draft_stride + j).to(tl.int64)
        if not rejected:
            g_max = float("-inf")
            draft_z = float("-inf")
            best_all_val = float("-inf")
            best_all_id = 0.0
            best_res_val = float("-inf")
            best_res_id = 0.0
            for r in tl.static_range(TP_WORLD):
                p = gathered_ptr + r * tp_stride + row * 7
                rm = tl.load(p + 0)
                rdz = tl.load(p + 2)
                rga = tl.load(p + 3)
                ria = tl.load(p + 4)
                rgr = tl.load(p + 5)
                rir = tl.load(p + 6)
                g_max = tl.maximum(g_max, rm)
                draft_z = tl.maximum(draft_z, rdz)
                take_a = rga > best_all_val
                best_all_val = tl.where(take_a, rga, best_all_val)
                best_all_id = tl.where(take_a, ria, best_all_id)
                take_r = rgr > best_res_val
                best_res_val = tl.where(take_r, rgr, best_res_val)
                best_res_id = tl.where(take_r, rir, best_res_id)

            g_sumexp = 0.0
            for r in tl.static_range(TP_WORLD):
                p = gathered_ptr + r * tp_stride + row * 7
                rm = tl.load(p + 0)
                rse = tl.load(p + 1)
                g_sumexp += rse * tl.exp(rm - g_max)
            g_lse = g_max + tl.log(tl.maximum(g_sumexp, 1e-30))
            p_tok = tl.where(
                draft_z > -1e30,
                tl.exp(tl.minimum(draft_z - g_lse, 0.0)),
                0.0,
            )

            u = tl.rand(seed_acc, (req_b * k_spec + j).to(tl.int32))
            if u < p_tok:
                tl.store(emitted_ptr + req_b * emitted_stride + j, d_tok)
                n_acc += 1
            else:
                res_id = tl.where(best_res_val > -1e30, best_res_id, best_all_id).to(tl.int64)
                tl.store(emitted_ptr + req_b * emitted_stride + j, res_id)
                rejected = True

    if not rejected:
        row = base_row + k_spec
        best_all_val = float("-inf")
        best_all_id = 0.0
        for r in tl.static_range(TP_WORLD):
            p = gathered_ptr + r * tp_stride + row * 7
            rga = tl.load(p + 3)
            ria = tl.load(p + 4)
            take_a = rga > best_all_val
            best_all_val = tl.where(take_a, rga, best_all_val)
            best_all_id = tl.where(take_a, ria, best_all_id)
        tl.store(emitted_ptr + req_b * emitted_stride + k_spec, best_all_id.to(tl.int64))

    tl.store(n_emit_ptr + req_b, n_acc + 1)


@triton.jit
def _tp_finalize_sample_kernel(
    gathered_ptr,
    out_tok_ptr,
    rows,
    TP_WORLD: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    tp_stride = rows * 7
    best_val = float("-inf")
    best_id = 0.0
    for r in tl.static_range(TP_WORLD):
        p = gathered_ptr + r * tp_stride + row * 7
        rga = tl.load(p + 3)
        ria = tl.load(p + 4)
        take = rga > best_val
        best_val = tl.where(take, rga, best_val)
        best_id = tl.where(take, ria, best_id)
    tl.store(out_tok_ptr + row, best_id.to(tl.int64))


_SCRATCH_CACHE: dict[torch.device, dict] = {}


def _get_scratch(device: torch.device, rows: int, num_blocks_v: int) -> dict[str, torch.Tensor]:
    buf = _SCRATCH_CACHE.get(device)
    if buf is None or rows > buf["cap_rows"] or num_blocks_v > buf["cap_blocks"]:
        cap_r = max(rows, 128)
        cap_b = max(num_blocks_v, 64)
        buf = {
            "cap_rows": cap_r,
            "cap_blocks": cap_b,
            "b_max": torch.empty((cap_r, cap_b), dtype=torch.float32, device=device),
            "b_sumexp": torch.empty((cap_r, cap_b), dtype=torch.float32, device=device),
            "b_gmax_all": torch.empty((cap_r, cap_b), dtype=torch.float32, device=device),
            "b_gid_all": torch.empty((cap_r, cap_b), dtype=torch.float32, device=device),
            "b_gmax_res": torch.empty((cap_r, cap_b), dtype=torch.float32, device=device),
            "b_gid_res": torch.empty((cap_r, cap_b), dtype=torch.float32, device=device),
            "out_stats": torch.empty((cap_r, 7), dtype=torch.float32, device=device),
            "dummy_draft": torch.full((cap_r, 1), -1, dtype=torch.long, device=device),
        }
        _SCRATCH_CACHE[device] = buf
    return buf


def _philox_seed(step: int, stream: int, tp_group: GroupCoordinator | None) -> int:
    """Keep all step bits; separate replicas and the three Philox streams.

    Layout: fixed signature bit, TP leader (12 bits), step (48 bits), stream (2 bits).
    The leader rank is the same on every shard of one replica. The high bit
    keeps the Triton argument int64 even during warmup.
    """
    leader = getattr(tp_group, "first_rank", 0)
    if not (0 <= leader < 4096 and 0 <= step < (1 << 48) and 1 <= stream <= 3):
        raise ValueError("Philox leader, step or stream is outside the supported range")
    return (1 << 62) | (leader << 50) | (int(step) << 2) | stream


def _compute_shard_stats(
    local_logits: torch.Tensor,
    draft_mat: torch.Tensor,
    *,
    stride_s: int,
    k_spec: int,
    temperature: float,
    shard_start: int,
    vocab_size: int,
    seed: int,
    thresholds: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor] | None,
) -> torch.Tensor:
    if local_logits.stride(1) != 1 or draft_mat.stride(1) != 1:
        raise ValueError("Logit and draft columns must be contiguous")
    assert vocab_size < (1 << 24), "float32 exact token-id packing requires vocab_size < 2^24"
    rows, v_shard = local_logits.shape
    device = local_logits.device
    block_v = 2048
    num_blocks_v = (v_shard + block_v - 1) // block_v
    padded_blocks = 1 << (num_blocks_v - 1).bit_length()
    buf = _get_scratch(device, rows, num_blocks_v)
    inv_temp = 1.0 / float(temperature)

    use_tau = thresholds is not None
    # Disabled loads are compiled out. Pass valid pointers in both specializations.
    cut, last, minimum, maximum = (
        thresholds if use_tau else (local_logits, draft_mat, local_logits, local_logits)
    )

    b_max = buf["b_max"][:rows, :num_blocks_v]
    b_sumexp = buf["b_sumexp"][:rows, :num_blocks_v]
    b_gmax_all = buf["b_gmax_all"][:rows, :num_blocks_v]
    b_gid_all = buf["b_gid_all"][:rows, :num_blocks_v]
    b_gmax_res = buf["b_gmax_res"][:rows, :num_blocks_v]
    b_gid_res = buf["b_gid_res"][:rows, :num_blocks_v]
    out_stats = buf["out_stats"][:rows]

    _tp_shard_lse_gumbel_stage1[(rows, num_blocks_v)](
        local_logits,
        local_logits.stride(0),
        draft_mat,
        draft_mat.stride(0),
        cut,
        last,
        minimum,
        maximum,
        b_max,
        b_sumexp,
        b_gmax_all,
        b_gid_all,
        b_gmax_res,
        b_gid_res,
        num_blocks_v,
        v_shard,
        shard_start,
        vocab_size,
        stride_s,
        k_spec,
        inv_temp,
        seed,
        BLOCK_V=block_v,
        USE_TAU=use_tau,
        num_warps=8,
    )
    _tp_shard_lse_gumbel_stage2[(rows,)](
        local_logits,
        local_logits.stride(0),
        draft_mat,
        draft_mat.stride(0),
        cut,
        last,
        minimum,
        maximum,
        b_max,
        b_sumexp,
        b_gmax_all,
        b_gid_all,
        b_gmax_res,
        b_gid_res,
        out_stats,
        num_blocks_v,
        v_shard,
        shard_start,
        stride_s,
        k_spec,
        inv_temp,
        PADDED_BLOCKS=padded_blocks,
        USE_TAU=use_tau,
        num_warps=4,
    )
    return out_stats


def tp_gumbel_sample_from_local_logits(
    local_logits: torch.Tensor,
    *,
    temperature: float,
    shard_start: int,
    vocab_size: int,
    seed: int,
    tp_group: GroupCoordinator | None = None,
    top_p: float = 1.0,
    min_p: float = 0.0,
) -> torch.Tensor:
    """TP-distributed Gumbel-Max sampling supporting temperature, top_p, and min_p."""
    rows = local_logits.size(0)
    device = local_logits.device
    buf = _get_scratch(device, rows, 1)
    thresholds = None
    if top_p < 1.0 or min_p > 0.0:
        thresholds = sampling_thresholds(local_logits, temperature, top_p, min_p, tp_group)

    local_stats = _compute_shard_stats(
        local_logits,
        buf["dummy_draft"][:rows],
        stride_s=1,
        k_spec=0,
        temperature=temperature,
        shard_start=shard_start,
        vocab_size=vocab_size,
        seed=_philox_seed(seed, 1, tp_group),
        thresholds=thresholds,
    )
    tp_w = 1 if (tp_group is None or tp_group.world_size <= 1) else tp_group.world_size
    gathered = (
        tp_group.all_gather_single(local_stats) if tp_w > 1 else local_stats
    )
    # AsyncOutput may still be reading the preceding step on its D2H stream.
    out = torch.empty(rows, dtype=torch.long, device=device)
    _tp_finalize_sample_kernel[(rows,)](gathered, out, rows, TP_WORLD=tp_w, num_warps=1)
    return out


def tp_gumbel_onehot_rejection_from_local_logits(
    local_logits: torch.Tensor,
    draft_mat: torch.Tensor,
    *,
    temperature: float,
    shard_start: int,
    vocab_size: int,
    seed: int,
    tp_group: GroupCoordinator | None = None,
    top_p: float = 1.0,
    min_p: float = 0.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """TP-distributed one-hot rejection sampling for T, top_p, and min_p."""
    b, k = draft_mat.shape
    s = k + 1
    rows = b * s
    if local_logits.size(0) != rows:
        raise ValueError("Expected one target logit row per draft position plus a bonus row")
    device = local_logits.device
    buf = _get_scratch(device, max(rows, b), 1)
    dm = draft_mat if k > 0 else buf["dummy_draft"][:b]

    thresholds = None
    if top_p < 1.0 or min_p > 0.0:
        thresholds = sampling_thresholds(local_logits, temperature, top_p, min_p, tp_group)

    local_stats = _compute_shard_stats(
        local_logits,
        dm,
        stride_s=s,
        k_spec=k,
        temperature=temperature,
        shard_start=shard_start,
        vocab_size=vocab_size,
        seed=_philox_seed(seed, 2, tp_group),
        thresholds=thresholds,
    )
    tp_w = 1 if (tp_group is None or tp_group.world_size <= 1) else tp_group.world_size
    gathered = (
        tp_group.all_gather_single(local_stats) if tp_w > 1 else local_stats
    )

    # Return owned tensors; record_stream cannot prevent writes into live scratch.
    n_emit = torch.empty(b, dtype=torch.long, device=device)
    emitted = torch.empty((b, s), dtype=torch.long, device=device)
    seed_acc = _philox_seed(seed, 3, tp_group)
    _tp_finalize_onehot_rejection_kernel[(b,)](
        gathered,
        dm,
        dm.stride(0),
        n_emit,
        emitted,
        emitted.stride(0),
        rows,
        k,
        seed_acc,
        TP_WORLD=tp_w,
        num_warps=1,
    )
    return n_emit, emitted
