"""Fused Triton TP-Distributed Online-LSE + Dual-Histogram Top-P/Min-P + Gumbel-Max Sampler.

Supports:
- Pure temperature (`top_p >= 1.0, min_p <= 0.0`): single-pass Online-LSE + Gumbel-Max,
  gathering only `[TP, rows, 7]` FP32 scalars (4,600x smaller than full-vocab gather).
- `min_p > 0.0` (with `top_p >= 1.0`): 2-pass exact logit threshold `tau = g_max + log(min_p)`
  using only `[TP, rows, 2]` + `[TP, rows, 7]` FP32 scalar gathers.
- `top_p < 1.0` (with optional `min_p >= 0.0`): zero-CPU-sync 2-round distributed 256x256
  (65,536-bin, 1/2048 = 0.000488 logit resolution, finer than BF16 ULP) probability histogram
  over `[g_max - 32, g_max]`, followed by masked Online-LSE + Gumbel-Max one-hot rejection.

Eliminates:
1. Duplicate `lm_head` GEMM (operates directly on sharded `local_logits` from decode CUDA Graph).
2. Full-vocab TP `all_gather` (e.g. 8.3 MB at B=8, K=3 -> 64 KB histogram + 1.8 KB stats).
3. FP32 full-vocab softmax materialization & FlashInfer sort (`prepare_probs`).
4. Extra TP broadcast of verified tokens (every TP rank runs the identical deterministic
   Triton finalizer on synchronized Philox seeds and identical gathered stats).
"""

from __future__ import annotations

import math

import torch
import torch.distributed as dist
import triton
import triton.language as tl

from ..distributed.parallel_state import GroupCoordinator


@triton.jit
def _tp_shard_max_sumexp_stage1(
    logits_ptr,
    logits_stride,
    b_max_ptr,
    b_sumexp_ptr,
    num_blocks_v,
    vocab_shard_size,
    inv_temp,
    BLOCK_V: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    blk = tl.program_id(1).to(tl.int64)
    offs = blk * BLOCK_V + tl.arange(0, BLOCK_V)
    mask = offs < vocab_shard_size

    z = (
        tl.load(
            logits_ptr + row * logits_stride + offs,
            mask=mask,
            other=float("-inf"),
        ).to(tl.float32)
        * inv_temp
    )
    b_max = tl.max(z, axis=0)
    b_sumexp = tl.where(
        b_max > float("-inf"),
        tl.sum(tl.where(mask, tl.exp(z - b_max), 0.0), axis=0),
        0.0,
    )
    out_idx = row * num_blocks_v + blk
    tl.store(b_max_ptr + out_idx, b_max)
    tl.store(b_sumexp_ptr + out_idx, b_sumexp)


@triton.jit
def _tp_shard_max_sumexp_stage2(
    b_max_ptr,
    b_sumexp_ptr,
    out_ms_ptr,
    num_blocks_v,
    PADDED_BLOCKS: tl.constexpr,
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
    dst = out_ms_ptr + row * 2
    tl.store(dst + 0, s_max)
    tl.store(dst + 1, s_sumexp)


@triton.jit
def _tp_reduce_global_ms_kernel(
    gathered_ms_ptr,
    g_max_ptr,
    g_inv_z_ptr,
    tau_topp_ptr,
    tau_minp_ptr,
    rows,
    log_min_p,
    HAS_MIN_P: tl.constexpr,
    TP_WORLD: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    tp_stride = rows * 2
    g_max = float("-inf")
    for r in tl.static_range(TP_WORLD):
        rm = tl.load(gathered_ms_ptr + r * tp_stride + row * 2 + 0)
        g_max = tl.maximum(g_max, rm)

    g_sumexp = 0.0
    for r in tl.static_range(TP_WORLD):
        p = gathered_ms_ptr + r * tp_stride + row * 2
        rm = tl.load(p + 0)
        rse = tl.load(p + 1)
        g_sumexp += rse * tl.exp(rm - g_max)

    tl.store(g_max_ptr + row, g_max)
    tl.store(g_inv_z_ptr + row, 1.0 / tl.maximum(g_sumexp, 1e-30))
    tl.store(tau_topp_ptr + row, float("-inf"))
    if HAS_MIN_P:
        tl.store(tau_minp_ptr + row, g_max + log_min_p)
    else:
        tl.store(tau_minp_ptr + row, float("-inf"))


@triton.jit
def _tp_hist_coarse_kernel(
    logits_ptr,
    logits_stride,
    g_max_ptr,
    g_inv_z_ptr,
    hist1_ptr,
    vocab_shard_size,
    inv_temp,
    BLOCK_V: tl.constexpr,
):
    """Accumulate 256-bin coarse probability histogram over delta = g_max - z in [0, 32.0)."""
    row = tl.program_id(0).to(tl.int64)
    blk = tl.program_id(1).to(tl.int64)
    offs = blk * BLOCK_V + tl.arange(0, BLOCK_V)
    mask = offs < vocab_shard_size

    g_max = tl.load(g_max_ptr + row)
    inv_z = tl.load(g_inv_z_ptr + row)
    z = (
        tl.load(
            logits_ptr + row * logits_stride + offs,
            mask=mask,
            other=float("-inf"),
        ).to(tl.float32)
        * inv_temp
    )
    delta = g_max - z
    active = mask & (delta < 32.0)
    # Exact power-of-2 scale (8.0 = 256 / 32.0) -> zero mantissa rounding!
    bin1 = tl.minimum(tl.maximum(tl.floor(delta * 8.0).to(tl.int32), 0), 255)
    p = tl.where(active, tl.exp(-delta) * inv_z, 0.0)
    tl.atomic_add(hist1_ptr + row * 256 + bin1, p, mask=active)


@triton.jit
def _tp_hist_select_coarse_kernel(
    hist1_ptr,
    coarse_bin_ptr,
    prefix_mass_ptr,
    top_p,
):
    row = tl.program_id(0).to(tl.int64)
    offs = tl.arange(0, 256)
    h = tl.load(hist1_ptr + row * 256 + offs)
    cs = tl.cumsum(h, axis=0)
    b1 = tl.min(tl.where(cs >= top_p, offs, 256), axis=0)
    pm = tl.sum(tl.where(offs < b1, h, 0.0), axis=0)
    tl.store(coarse_bin_ptr + row, b1.to(tl.int32))
    tl.store(prefix_mass_ptr + row, pm)


@triton.jit
def _tp_hist_fine_kernel(
    logits_ptr,
    logits_stride,
    g_max_ptr,
    g_inv_z_ptr,
    coarse_bin_ptr,
    hist2_ptr,
    vocab_shard_size,
    inv_temp,
    BLOCK_V: tl.constexpr,
):
    """Zoom into coarse bin b1 with 256 sub-bins (width = 1/2048 = 0.000488 < BF16 ULP)."""
    row = tl.program_id(0).to(tl.int64)
    b1 = tl.load(coarse_bin_ptr + row)
    if b1 >= 256:
        return
    blk = tl.program_id(1).to(tl.int64)
    offs = blk * BLOCK_V + tl.arange(0, BLOCK_V)
    mask = offs < vocab_shard_size

    g_max = tl.load(g_max_ptr + row)
    inv_z = tl.load(g_inv_z_ptr + row)
    z = (
        tl.load(
            logits_ptr + row * logits_stride + offs,
            mask=mask,
            other=float("-inf"),
        ).to(tl.float32)
        * inv_temp
    )
    delta = g_max - z
    scaled = delta * 8.0
    b = tl.minimum(tl.maximum(tl.floor(scaled).to(tl.int32), 0), 255)
    in_bin = mask & (delta < 32.0) & (b == b1)
    rem = scaled - b1.to(tl.float32)
    bin2 = tl.minimum(tl.maximum(tl.floor(rem * 256.0).to(tl.int32), 0), 255)
    p = tl.where(in_bin, tl.exp(-delta) * inv_z, 0.0)
    tl.atomic_add(hist2_ptr + row * 256 + bin2, p, mask=in_bin)


@triton.jit
def _tp_hist_select_fine_kernel(
    hist2_ptr,
    coarse_bin_ptr,
    prefix_mass_ptr,
    g_max_ptr,
    tau_topp_ptr,
    top_p,
):
    row = tl.program_id(0).to(tl.int64)
    b1 = tl.load(coarse_bin_ptr + row)
    if b1 >= 256:
        tl.store(tau_topp_ptr + row, float("-inf"))
        return
    pm = tl.load(prefix_mass_ptr + row)
    g_max = tl.load(g_max_ptr + row)
    offs = tl.arange(0, 256)
    h2 = tl.load(hist2_ptr + row * 256 + offs)
    cs2 = pm + tl.cumsum(h2, axis=0)
    b2 = tl.min(tl.where(cs2 >= top_p, offs, 255), axis=0)
    # Exact binary denominator 2048: floor((g_max - z) * 2048) <= b1*256 + b2
    # iff z > g_max - (b1*256 + b2 + 1) / 2048.0!
    k_cut = (b1 * 256 + b2 + 1).to(tl.float32)
    tau_topp = g_max - k_cut * (1.0 / 2048.0)
    tl.store(tau_topp_ptr + row, tau_topp)


@triton.jit
def _tp_shard_lse_gumbel_stage1(
    logits_ptr,
    logits_stride,
    draft_mat_ptr,
    draft_stride,
    g_max_ptr,
    tau_topp_ptr,
    tau_minp_ptr,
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

    z = (
        tl.load(
            logits_ptr + row * logits_stride + offs,
            mask=mask,
            other=float("-inf"),
        ).to(tl.float32)
        * inv_temp
    )
    if USE_TAU:
        gm = tl.load(g_max_ptr + row)
        tt = tl.load(tau_topp_ptr + row)
        tm = tl.load(tau_minp_ptr + row)
        keep = mask & ((z == gm) | ((z > tt) & (z >= tm)))
        z = tl.where(keep, z, float("-inf"))
    else:
        keep = mask

    b_max = tl.max(z, axis=0)
    b_sumexp = tl.where(
        b_max > float("-inf"),
        tl.sum(tl.where(keep, tl.exp(z - b_max), 0.0), axis=0),
        0.0,
    )

    rng_off = (row * vocab_size + global_v).to(tl.int32)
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
    g_max_ptr,
    tau_topp_ptr,
    tau_minp_ptr,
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
    draft_z = (
        tl.load(
            logits_ptr + row * logits_stride + local_col,
            mask=in_shard,
            other=float("-inf"),
        ).to(tl.float32)
        * inv_temp
    )
    if USE_TAU:
        gm = tl.load(g_max_ptr + row)
        tt = tl.load(tau_topp_ptr + row)
        tm = tl.load(tau_minp_ptr + row)
        keep_d = in_shard & ((draft_z == gm) | ((draft_z > tt) & (draft_z >= tm)))
        draft_z = tl.where(keep_d, draft_z, float("-inf"))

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
    """Fused 1-CTA-per-request TP reduction + exact one-hot rejection + emitted fill (~8 us!)."""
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
            "local_ms": torch.empty((cap_r, 2), dtype=torch.float32, device=device),
            "g_max": torch.empty(cap_r, dtype=torch.float32, device=device),
            "g_inv_z": torch.empty(cap_r, dtype=torch.float32, device=device),
            "tau_topp": torch.empty(cap_r, dtype=torch.float32, device=device),
            "tau_minp": torch.empty(cap_r, dtype=torch.float32, device=device),
            "hist1": torch.empty((cap_r, 256), dtype=torch.float32, device=device),
            "hist2": torch.empty((cap_r, 256), dtype=torch.float32, device=device),
            "coarse_bin": torch.empty(cap_r, dtype=torch.int32, device=device),
            "prefix_mass": torch.empty(cap_r, dtype=torch.float32, device=device),
            "out_stats": torch.empty((cap_r, 7), dtype=torch.float32, device=device),
            "dummy_draft": torch.full((cap_r, 1), -1, dtype=torch.long, device=device),
            "n_emit": torch.empty(cap_r, dtype=torch.long, device=device),
            "emitted": torch.empty((cap_r, 8), dtype=torch.long, device=device),
            "sampled": torch.empty(cap_r, dtype=torch.long, device=device),
        }
        _SCRATCH_CACHE[device] = buf
    return buf


def _compute_distributed_thresholds(
    local_logits: torch.Tensor,
    *,
    temperature: float,
    top_p: float,
    min_p: float,
    tp_group: GroupCoordinator | None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute exact global (g_max, tau_topp, tau_minp) across TP with ZERO CPU sync."""
    rows, v_shard = local_logits.shape
    device = local_logits.device
    block_v = 2048
    num_blocks_v = (v_shard + block_v - 1) // block_v
    padded_blocks = 1 << (num_blocks_v - 1).bit_length()
    buf = _get_scratch(device, rows, num_blocks_v)
    inv_temp = 1.0 / float(temperature)
    tp_w = 1 if (tp_group is None or tp_group.world_size <= 1) else tp_group.world_size

    b_max = buf["b_max"][:rows, :num_blocks_v]
    b_sumexp = buf["b_sumexp"][:rows, :num_blocks_v]
    local_ms = buf["local_ms"][:rows]
    g_max = buf["g_max"][:rows]
    g_inv_z = buf["g_inv_z"][:rows]
    tau_topp = buf["tau_topp"][:rows]
    tau_minp = buf["tau_minp"][:rows]

    # Pass 1: Global (g_max, g_inv_z) via [TP, rows, 2] scalar gather
    _tp_shard_max_sumexp_stage1[(rows, num_blocks_v)](
        local_logits,
        local_logits.stride(0),
        b_max,
        b_sumexp,
        num_blocks_v,
        v_shard,
        inv_temp,
        BLOCK_V=block_v,
        num_warps=8,
    )
    _tp_shard_max_sumexp_stage2[(rows,)](
        b_max,
        b_sumexp,
        local_ms,
        num_blocks_v,
        PADDED_BLOCKS=padded_blocks,
        num_warps=4,
    )
    gathered_ms = tp_group.all_gather_single(local_ms) if tp_w > 1 else local_ms
    has_min_p = min_p > 0.0
    log_min_p = math.log(float(min_p)) if has_min_p else 0.0
    _tp_reduce_global_ms_kernel[(rows,)](
        gathered_ms,
        g_max,
        g_inv_z,
        tau_topp,
        tau_minp,
        rows,
        log_min_p,
        HAS_MIN_P=has_min_p,
        TP_WORLD=tp_w,
        num_warps=1,
    )

    if top_p < 1.0:
        # Pass 2A: Coarse 256-bin probability histogram over [g_max - 32, g_max]
        hist1 = buf["hist1"][:rows]
        hist1.zero_()
        _tp_hist_coarse_kernel[(rows, num_blocks_v)](
            local_logits,
            local_logits.stride(0),
            g_max,
            g_inv_z,
            hist1,
            v_shard,
            inv_temp,
            BLOCK_V=block_v,
            num_warps=8,
        )
        if tp_w > 1:
            assert tp_group is not None
            dist.all_reduce(hist1, op=dist.ReduceOp.SUM, group=tp_group.device_group)

        coarse_bin = buf["coarse_bin"][:rows]
        prefix_mass = buf["prefix_mass"][:rows]
        _tp_hist_select_coarse_kernel[(rows,)](
            hist1,
            coarse_bin,
            prefix_mass,
            float(top_p),
            num_warps=4,
        )

        # Pass 2B: Fine 256-bin zoom into coarse bin b1 (1/2048 = 0.000488 logit resolution)
        hist2 = buf["hist2"][:rows]
        hist2.zero_()
        _tp_hist_fine_kernel[(rows, num_blocks_v)](
            local_logits,
            local_logits.stride(0),
            g_max,
            g_inv_z,
            coarse_bin,
            hist2,
            v_shard,
            inv_temp,
            BLOCK_V=block_v,
            num_warps=8,
        )
        if tp_w > 1:
            assert tp_group is not None
            dist.all_reduce(hist2, op=dist.ReduceOp.SUM, group=tp_group.device_group)

        _tp_hist_select_fine_kernel[(rows,)](
            hist2,
            coarse_bin,
            prefix_mass,
            g_max,
            tau_topp,
            float(top_p),
            num_warps=4,
        )

    return g_max, tau_topp, tau_minp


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
    g_max: torch.Tensor | None = None,
    tau_topp: torch.Tensor | None = None,
    tau_minp: torch.Tensor | None = None,
) -> torch.Tensor:
    assert vocab_size < (1 << 24), "float32 exact token-id packing requires vocab_size < 2^24"
    rows, v_shard = local_logits.shape
    device = local_logits.device
    block_v = 2048
    num_blocks_v = (v_shard + block_v - 1) // block_v
    padded_blocks = 1 << (num_blocks_v - 1).bit_length()
    buf = _get_scratch(device, rows, num_blocks_v)
    inv_temp = 1.0 / float(temperature)
    # Keep seed odd so Triton never re-specializes on divisibility by 16!
    seed32 = (int(seed) & 0x7FFFFFFC) | 3

    use_tau = g_max is not None and tau_topp is not None and tau_minp is not None
    gm_t = g_max if use_tau else buf["g_max"][:rows]
    tt_t = tau_topp if use_tau else buf["tau_topp"][:rows]
    tm_t = tau_minp if use_tau else buf["tau_minp"][:rows]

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
        gm_t,
        tt_t,
        tm_t,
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
        seed32,
        BLOCK_V=block_v,
        USE_TAU=use_tau,
        num_warps=8,
    )
    _tp_shard_lse_gumbel_stage2[(rows,)](
        local_logits,
        local_logits.stride(0),
        draft_mat,
        draft_mat.stride(0),
        gm_t,
        tt_t,
        tm_t,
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
    """Exact TP-distributed Gumbel-Max sampling supporting temperature, top_p, and min_p."""
    rows = local_logits.size(0)
    device = local_logits.device
    buf = _get_scratch(device, rows, 1)
    if top_p < 1.0 or min_p > 0.0:
        g_max, tau_topp, tau_minp = _compute_distributed_thresholds(
            local_logits,
            temperature=temperature,
            top_p=top_p,
            min_p=min_p,
            tp_group=tp_group,
        )
    else:
        g_max = tau_topp = tau_minp = None

    local_stats = _compute_shard_stats(
        local_logits,
        buf["dummy_draft"][:rows],
        stride_s=1,
        k_spec=0,
        temperature=temperature,
        shard_start=shard_start,
        vocab_size=vocab_size,
        seed=seed,
        g_max=g_max,
        tau_topp=tau_topp,
        tau_minp=tau_minp,
    )
    tp_w = 1 if (tp_group is None or tp_group.world_size <= 1) else tp_group.world_size
    gathered = (
        tp_group.all_gather_single(local_stats) if tp_w > 1 else local_stats
    )
    out = buf["sampled"][:rows]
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
    """Exact lossless TP-distributed one-hot rejection sampling for T, top_p, and min_p."""
    b, k = draft_mat.shape
    s = k + 1
    rows = b * s
    device = local_logits.device
    buf = _get_scratch(device, max(rows, b), 1)
    dm = draft_mat if k > 0 else buf["dummy_draft"][:b]

    if top_p < 1.0 or min_p > 0.0:
        g_max, tau_topp, tau_minp = _compute_distributed_thresholds(
            local_logits,
            temperature=temperature,
            top_p=top_p,
            min_p=min_p,
            tp_group=tp_group,
        )
    else:
        g_max = tau_topp = tau_minp = None

    local_stats = _compute_shard_stats(
        local_logits,
        dm,
        stride_s=s,
        k_spec=k,
        temperature=temperature,
        shard_start=shard_start,
        vocab_size=vocab_size,
        seed=seed,
        g_max=g_max,
        tau_topp=tau_topp,
        tau_minp=tau_minp,
    )
    tp_w = 1 if (tp_group is None or tp_group.world_size <= 1) else tp_group.world_size
    gathered = (
        tp_group.all_gather_single(local_stats) if tp_w > 1 else local_stats
    )

    n_emit = buf["n_emit"][:b]
    emitted = buf["emitted"][:b, :s]
    seed_acc = ((int(seed) ^ 0x5BD1E995) & 0x7FFFFFFC) | 3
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
