"""TP-sharded Online-LSE Gumbel-Max and one-hot speculative sampling.

BF16 Top-P selects a logit and an inclusive local tie cutoff using two
radix passes. Only the final candidate gather is seven FP32 values/row.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import triton
import triton.language as tl

from ..distributed.parallel_state import GroupCoordinator
from .bf16_radix_top_p import row_thresholds


@dataclass
class SamplingRows:
    """Contiguous per-logit-row descriptors, expanded once per batch."""

    drafts: torch.Tensor  # global draft ID, -1 for normal/bonus rows
    positions: torch.Tensor
    seeds: torch.Tensor
    temperatures: torch.Tensor  # zero means greedy
    top_p: torch.Tensor
    min_p: torch.Tensor
    top_k: torch.Tensor
    use_top_p: bool
    use_min_p: bool
    max_top_k: int


@triton.jit
def _counter(position, stream, token):
    # 64-bit Philox offset: absolute position | stream (2) | global token (24).
    # No batch row, slot, rank or speculative length enters the counter.
    return (position.to(tl.int64) << 26) + (stream << 24) + token


@triton.jit
def _filter_score(x, column, row, cut_ptr, last_ptr, minimum_ptr, maximum_ptr):
    # Same predicate for LSE, winners and the draft acceptance probability.
    cut = tl.load(cut_ptr + row)
    last = tl.load(last_ptr + row)
    minimum = tl.load(minimum_ptr + row)
    keep = (x >= minimum) & ((x > cut) | ((x == cut) & (column <= last)))
    # Match the arithmetic of a standalone draw on unfiltered rows.
    filtered = (cut > float("-inf")) | (minimum > float("-inf"))
    center = tl.where(filtered, tl.load(maximum_ptr + row), 0.0)
    return tl.where(keep, x - center, float("-inf"))


@triton.jit
def _tp_shard_lse_gumbel_stage1(
    logits_ptr,
    logits_stride,
    drafts,
    temperatures,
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
    positions,
    seeds,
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
    if USE_TAU:
        x = _filter_score(x, offs, row, cut_ptr, last_ptr, minimum_ptr, maximum_ptr)
    keep = mask & (x > float("-inf"))
    temp = tl.load(temperatures + row).to(tl.float32)
    inv_temp = 1.0 / tl.where(temp > 0, temp, 1.0)
    z = tl.where(keep, x * inv_temp, float("-inf"))

    b_max = tl.max(z, axis=0)
    b_sumexp = tl.where(
        b_max > float("-inf"),
        tl.sum(tl.where(keep, tl.exp(z - b_max), 0.0), axis=0),
        0.0,
    )

    draft_id = tl.load(drafts + row)
    has_draft = draft_id >= 0
    if temp > 0:
        # Stream 0: normal/bonus. Stream 1: residual. Stream 2: acceptance.
        seed = tl.load(seeds + row)
        pos = tl.load(positions + row)
        rng_off = _counter(pos, has_draft.to(tl.int32), global_v)
        u = tl.rand(seed, rng_off)
        u = tl.maximum(tl.minimum(u, 1.0 - 1e-7), 1e-7)
        g_score = tl.where(keep, z - tl.log(-tl.log(u)), float("-inf"))
    else:
        g_score = z

    gmax_all, idx_all = tl.max(g_score, axis=0, return_indices=True)
    gid_all = shard_start + blk * BLOCK_V + idx_all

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
    drafts,
    temperatures,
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

    draft_id = tl.load(drafts + row)
    has_draft = draft_id >= 0
    temp = tl.load(temperatures + row).to(tl.float32)
    inv_temp = 1.0 / tl.where(temp > 0, temp, 1.0)
    in_shard = has_draft & (draft_id >= shard_start) & (draft_id < shard_start + vocab_shard_size)
    local_col = tl.where(in_shard, draft_id - shard_start, 0)
    draft_x = tl.load(
        logits_ptr + row * logits_stride + local_col, mask=in_shard, other=float("-inf")
    ).to(tl.float32)
    if USE_TAU:
        draft_x = _filter_score(
            draft_x, local_col, row, cut_ptr, last_ptr, minimum_ptr, maximum_ptr
        )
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
    cu,
    drafts,
    temperatures,
    positions,
    seeds,
    n_emit_ptr,
    emitted_ptr,
    emitted_stride,
    rows,
    TP_WORLD: tl.constexpr,
):
    """Fused 1-CTA-per-request TP reduction + exact one-hot rejection + emitted fill."""
    req_b = tl.program_id(0).to(tl.int64)
    tp_stride = rows * 7
    base_row = tl.load(cu + req_b).to(tl.int64)
    k_spec = tl.load(cu + req_b + 1) - base_row - 1
    greedy = tl.load(temperatures + base_row) == 0.0
    seed = tl.load(seeds + base_row)

    rejected = False
    n_acc = 0

    for j in range(k_spec):
        row = base_row + j
        d_tok = tl.load(drafts + row).to(tl.int64)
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
            # Stay centered even if the logits have a large common shift.
            p_tok = tl.where(
                draft_z > float("-inf"),
                tl.exp(tl.minimum(draft_z - g_max, 0.0)) / tl.maximum(g_sumexp, 1.0),
                0.0,
            )

            pos = tl.load(positions + row)
            u = tl.rand(seed, _counter(pos, 2, 0))
            accept = tl.where(greedy, best_all_id == d_tok, u < p_tok)
            if accept:
                tl.store(emitted_ptr + req_b * emitted_stride + j, d_tok)
                n_acc += 1
            else:
                res_id = tl.where(
                    greedy | (best_res_val == float("-inf")), best_all_id, best_res_id
                ).to(tl.int64)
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
def _greedy_prefix(target, ids, indices, cu, emitted, width, counts, BLOCK: tl.constexpr):
    req = tl.program_id(0)
    start = tl.load(cu + req)
    size = tl.load(cu + req + 1) - start
    j = tl.arange(0, BLOCK)
    y = tl.load(target + start + j, j < size, 0)
    src = tl.load(indices + start + j + 1, j + 1 < size, 0)
    d = tl.load(ids + src, j + 1 < size, -1)
    stop = tl.min(tl.where((j < size) & (y != d), j, BLOCK), 0)
    tl.store(emitted + req * width + j, y, j <= stop)
    tl.store(counts + req, stop + 1)


def greedy_prefix(target, ids, indices, cu, width):
    b = cu.numel() - 1
    emitted = target.new_empty((b, width))
    counts = target.new_empty(b)
    _greedy_prefix[(b,)](
        target, ids, indices, cu, emitted, width, counts,
        BLOCK=triton.next_power_of_2(width), num_warps=1,
    )
    return counts, emitted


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
        }
        _SCRATCH_CACHE[device] = buf
    return buf


def _philox_seed(step: int, stream: int, tp_group: GroupCoordinator | None) -> int:
    """Legacy uniform adapter only. Packed requests carry their own keys.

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
    data: SamplingRows,
    shard_start: int,
    thresholds: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor] | None,
) -> torch.Tensor:
    rows, v_shard = local_logits.shape
    device = local_logits.device
    block_v = 2048
    num_blocks_v = (v_shard + block_v - 1) // block_v
    padded_blocks = 1 << (num_blocks_v - 1).bit_length()
    buf = _get_scratch(device, rows, num_blocks_v)

    use_tau = thresholds is not None
    # Disabled loads are compiled out. Pass valid pointers in both specializations.
    cut, last, minimum, maximum = (
        thresholds if use_tau else (local_logits, data.drafts, local_logits, local_logits)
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
        data.drafts,
        data.temperatures,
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
        data.positions,
        data.seeds,
        BLOCK_V=block_v,
        USE_TAU=use_tau,
        num_warps=8,
    )
    _tp_shard_lse_gumbel_stage2[(rows,)](
        local_logits,
        local_logits.stride(0),
        data.drafts,
        data.temperatures,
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
        PADDED_BLOCKS=padded_blocks,
        USE_TAU=use_tau,
        num_warps=4,
    )
    return out_stats


def _gather_columns(local, tp):
    if tp is None or tp.world_size == 1:
        return local
    parts = tp.all_gather_single(local.contiguous())
    return parts.view(tp.world_size, len(local), -1).transpose(0, 1).reshape(len(local), -1)


def _filter_top_k(logits, data, tp):
    """Global kth score is among the top k of its shard. Keep boundary ties."""
    k = data.max_top_k
    candidates = logits.topk(min(k, logits.size(1)), sorted=False).values
    merged = _gather_columns(candidates, tp)
    ranked = merged.topk(min(k, merged.size(1))).values
    index = (data.top_k - 1).clamp(0, ranked.size(1) - 1)
    floor = ranked.gather(1, index[:, None])
    return logits.masked_fill((data.top_k[:, None] > 0) & (logits < floor), -torch.inf)


def _sorted_thresholds(logits, data, start, tp):
    """Compatibility path for non-BF16 Top-P. Bound sort workspace by row chunks."""
    world = tp.world_size if tp is not None else 1
    chunk = max(1, (1 << 20) // (world * logits.size(1)))
    maxima, cuts, lasts = [], [], []
    temp = torch.where(data.temperatures > 0, data.temperatures, 1.0)
    for i in range(0, len(logits), chunk):
        sl = slice(i, i + chunk)
        x = _gather_columns(logits[sl], tp)
        scores, ids = x.float().sort(dim=1, descending=True, stable=True)
        maxima.append(scores[:, 0].clone())
        mass = ((scores.double() - scores[:, :1].double()) / temp[sl, None]).exp()
        cdf = mass.cumsum(1)
        p = data.top_p[sl, None]
        col = (cdf < p * cdf[:, -1:]).sum(1, keepdim=True)
        cuts.append(scores.gather(1, col).masked_fill(p == 1, -torch.inf).flatten())
        lasts.append(ids.gather(1, col).flatten().int() - start)
    maximum = torch.cat(maxima)
    minimum = (maximum + temp * data.min_p.log()).float()
    return torch.cat(cuts), torch.cat(lasts), minimum, maximum


def tp_sample_packed(
    local_logits: torch.Tensor,
    data: SamplingRows,
    cu: torch.Tensor,
    width: int,
    shard_start: int,
    vocab_size: int,
    tp_group: GroupCoordinator | None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Explicit one-hot verification. A one-row segment is ordinary sampling."""
    rows = len(local_logits)
    if rows != data.drafts.numel() or local_logits.stride(1) != 1:
        raise ValueError("Expected one contiguous logit row per packed descriptor")
    if not 0 < vocab_size < 1 << 24:
        raise ValueError("Token IDs must fit in the FP32 candidate and 24-bit RNG field")
    if data.max_top_k > 0:
        local_logits = _filter_top_k(local_logits, data, tp_group)
    thresholds = None
    if data.use_top_p and local_logits.dtype != torch.bfloat16:
        thresholds = _sorted_thresholds(local_logits, data, shard_start, tp_group)
    elif data.use_top_p or data.use_min_p:
        thresholds = row_thresholds(
            local_logits, data.temperatures, data.top_p, data.min_p, tp_group,
            use_top_p=data.use_top_p, use_min_p=data.use_min_p,
        )

    stats = _compute_shard_stats(local_logits, data, shard_start, thresholds)
    world = tp_group.world_size if tp_group is not None else 1
    gathered = tp_group.all_gather_single(stats) if world > 1 else stats
    # AsyncOutput can still be reading the previous step. Never return scratch.
    b = cu.numel() - 1
    counts = torch.empty(b, dtype=torch.long, device=local_logits.device)
    emitted = counts.new_empty((b, width))
    _tp_finalize_onehot_rejection_kernel[(b,)](
        gathered, cu, data.drafts, data.temperatures, data.positions, data.seeds,
        counts, emitted, width, rows, TP_WORLD=world, num_warps=1,
    )
    return counts, emitted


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
    """Uniform-input adapter for warmup and standalone kernel callers."""
    b, k = draft_mat.shape
    n = b * (k + 1)
    if len(local_logits) != n:
        raise ValueError("Expected one target logit row per draft position plus a bonus row")
    if not (0 < temperature < float("inf") and 0 < top_p <= 1 and 0 <= min_p <= 1):
        raise ValueError("Invalid sampling parameters")
    device = local_logits.device
    cu = torch.arange(0, n + 1, k + 1, device=device, dtype=torch.int32)
    drafts = torch.full((b, k + 1), -1, device=device, dtype=torch.long)
    drafts[:, :k] = draft_mat
    key = _philox_seed(seed, 2 if k else 1, tp_group)

    def expand(value):
        return torch.full((n,), value, device=device, dtype=torch.float64)

    data = SamplingRows(
        drafts.flatten(), torch.arange(n, device=device),
        torch.full((n,), key, device=device, dtype=torch.long),
        expand(temperature), expand(top_p), expand(min_p),
        torch.full((n,), -1, device=device, dtype=torch.long),
        top_p < 1, min_p > 0, 0,
    )
    return tp_sample_packed(local_logits, data, cu, k + 1, shard_start, vocab_size, tp_group)


def tp_gumbel_sample_from_local_logits(local_logits: torch.Tensor, **kwargs) -> torch.Tensor:
    """Uniform ordinary sampling is the K=0 case of packed verification."""
    empty = torch.empty((len(local_logits), 0), device=local_logits.device, dtype=torch.long)
    _, tokens = tp_gumbel_onehot_rejection_from_local_logits(local_logits, empty, **kwargs)
    return tokens[:, 0]
