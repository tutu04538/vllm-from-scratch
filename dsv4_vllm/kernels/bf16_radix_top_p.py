"""Two-byte, TP-sharded radix selection on *unscaled* BF16 scores.

For each row return the boundary logit and the last local column allowed
at equality. The Gumbel and draft-probability kernels use the same test.
Ties are resolved by increasing global token ID (contiguous TP shards).
No full-vocabulary permutation, probability tensor or mask is materialized.
"""

from __future__ import annotations

import math
import struct

import torch
import torch.distributed as dist
import triton
import triton.language as tl

from ..distributed.parallel_state import GroupCoordinator


@triton.jit
def _key(x):
    # Map descending BF16 order to ascending unsigned keys, merging +/-0.
    bits = x.to(tl.uint16, bitcast=True).to(tl.int32)
    bits = tl.where(x.to(tl.float32) == 0.0, 0, bits)
    return tl.where(bits >= 32768, bits, 32767 - bits)


@triton.jit
def _value(key):
    bits = tl.where(key >= 32768, key, 32767 - key)
    return bits.to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)


@triton.jit
def _mass(x, maximum, temp_bits):
    # Use the same arithmetic for both passes. Avoid rounding the Python
    # float arguments to float32 (e.g. p=0.8 with 5 equiprobable tokens).
    t = temp_bits.to(tl.float64, bitcast=True)
    return tl.exp((x.to(tl.float64) - maximum.to(tl.float64)) / t)


@triton.jit
def _coarse(x_ptr, stride, width, max_ptr, hist_ptr, temp_bits, BLOCK: tl.constexpr):
    r = tl.program_id(0)
    col = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    x = tl.load(x_ptr + r * stride + col, col < width, other=float("-inf"))
    maximum = tl.load(max_ptr + r)
    weight = _mass(x, maximum, temp_bits)
    hi = _key(x) >> 8
    tl.atomic_add(hist_ptr + r * 256 + hi, weight, mask=weight > 0.0, sem="relaxed")


@triton.jit
def _crossing(mass, cdf, target):
    bins = tl.arange(0, 256)
    first = tl.min(tl.where((cdf >= target) & (mass > 0.0), bins, 256), 0)
    # Guard against rounding near p=1 between the two reductions.
    last = tl.max(tl.where(mass > 0.0, bins, 0), 0)
    cut = tl.minimum(first, last)
    before = tl.max(tl.where(bins < cut, cdf, 0.0), 0)
    return cut, target - before


@triton.jit
def _select_coarse(hist_ptr, high_ptr, remaining_ptr, p_bits):
    r = tl.program_id(0)
    mass = tl.load(hist_ptr + r * 256 + tl.arange(0, 256))
    cdf = tl.cumsum(mass, 0)
    target = tl.max(cdf, 0) * p_bits.to(tl.float64, bitcast=True)
    hi, remaining = _crossing(mass, cdf, target)
    tl.store(high_ptr + r, hi)
    tl.store(remaining_ptr + r, remaining)


@triton.jit
def _fine(x_ptr, stride, width, high_ptr, block_counts_ptr, BLOCK: tl.constexpr):
    r, b = tl.program_id(0), tl.program_id(1)
    col = b * BLOCK + tl.arange(0, BLOCK)
    x = tl.load(x_ptr + r * stride + col, col < width, other=float("-inf"))
    key = _key(x)
    high = tl.load(high_ptr + r)
    valid = (col < width) & ((key >> 8) == high)
    counts = tl.histogram(key & 255, 256, mask=valid)
    base = (r * tl.num_programs(1) + b) * 256
    tl.store(block_counts_ptr + base + tl.arange(0, 256), counts)


@triton.jit
def _select_fine(
    counts_ptr,
    max_ptr,
    high_ptr,
    remaining_ptr,
    cut_ptr,
    quota_ptr,
    low_ptr,
    rows,
    rank,
    temp_bits,
    WORLD: tl.constexpr,
):
    r = tl.program_id(0)
    bins = tl.arange(0, 256)
    total = tl.full((256,), 0, tl.int32)
    earlier = tl.full((256,), 0, tl.int32)
    for peer in tl.static_range(WORLD):
        counts = tl.load(counts_ptr + (peer * rows + r) * 256 + bins)
        total += counts
        earlier += tl.where(peer < rank, counts, 0)

    hi = tl.load(high_ptr + r)
    maximum = tl.load(max_ptr + r)
    # Empty bins may encode NaN or infinity.
    values = tl.where(total > 0, _value((hi << 8) + bins), maximum)
    units = _mass(values, maximum, temp_bits)
    mass = total.to(tl.float64) * units
    target = tl.load(remaining_ptr + r)
    lo, residual = _crossing(mass, tl.cumsum(mass, 0), target)
    unit = tl.sum(tl.where(bins == lo, units, 0.0), 0)
    num_equal = tl.sum(tl.where(bins == lo, total, 0), 0)
    skip = tl.sum(tl.where(bins == lo, earlier, 0), 0)
    # Smallest number of boundary tokens reaching p, across all ranks.
    take = tl.ceil(residual / unit).to(tl.int32)
    take = tl.maximum(1, tl.minimum(take, num_equal))
    tl.store(cut_ptr + r, _value((hi << 8) + lo))
    tl.store(quota_ptr + r, take - skip)
    tl.store(low_ptr + r, lo)


@triton.jit
def _last_equal_id(
    x_ptr,
    stride,
    width,
    block_counts_ptr,
    cut_ptr,
    quota_ptr,
    low_ptr,
    last_ptr,
    blocks,
    PAD: tl.constexpr,
    BLOCK: tl.constexpr,
):
    r = tl.program_id(0)
    quota = tl.load(quota_ptr + r)
    if quota <= 0:
        tl.store(last_ptr + r, -1)
        return
    low = tl.load(low_ptr + r)
    bids = tl.arange(0, PAD)
    counts = tl.load(block_counts_ptr + (r * blocks + bids) * 256 + low, bids < blocks, other=0)
    prefix = tl.cumsum(counts, 0)
    if quota >= tl.max(prefix, 0):
        tl.store(last_ptr + r, width - 1)
        return
    # Only the rank with a partial tie needs to revisit one block.
    b = tl.min(tl.where(prefix >= quota, bids, blocks), 0)
    before = tl.max(tl.where(bids < b, prefix, 0), 0)
    col = b * BLOCK + tl.arange(0, BLOCK)
    x = tl.load(x_ptr + r * stride + col, col < width, other=float("-inf"))
    same = x.to(tl.float32) == tl.load(cut_ptr + r)
    seen = tl.cumsum(same.to(tl.int32), 0) + before
    last = tl.min(tl.where(same & (seen == quota), col, width), 0)
    tl.store(last_ptr + r, last)


def _bits(value: float) -> int:
    return struct.unpack("q", struct.pack("d", value))[0]


def sampling_thresholds(
    logits: torch.Tensor,
    temperature: float,
    top_p: float,
    min_p: float,
    tp_group: GroupCoordinator | None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Pre-temperature cutoff, local tie limit, Min-P lower bound and global max.

    Requires at least one finite logit per global row. -inf masks are OK.
    All ranks must use identical parameters and rows in identical order.
    """
    if not (0.0 < temperature < float("inf") and 0.0 < top_p <= 1.0 and 0.0 <= min_p <= 1.0):
        raise ValueError("Invalid sampling temperature, top_p or min_p")
    if top_p < 1.0 and logits.dtype != torch.bfloat16:
        raise TypeError("Radix Top-P requires unscaled BF16 logits")
    if logits.stride(1) != 1:
        raise ValueError("Vocabulary dimension must be contiguous")
    rows, width = logits.shape
    device = logits.device
    world = tp_group.world_size if tp_group is not None else 1
    maximum = logits.amax(1).float()
    if world > 1:
        dist.all_reduce(maximum, op=dist.ReduceOp.MAX, group=tp_group.device_group)
    min_score = (
        maximum + temperature * math.log(min_p)
        if min_p > 0.0
        else torch.full_like(maximum, -torch.inf)
    )
    if top_p == 1.0:
        return (
            torch.full_like(maximum, -torch.inf),
            torch.full_like(maximum, width - 1, dtype=torch.int32),
            min_score,
            maximum,
        )

    block = 2048
    blocks = triton.cdiv(width, block)
    grid = (rows, blocks)
    hist = torch.zeros((rows, 256), device=device, dtype=torch.float64)
    high = torch.empty(rows, device=device, dtype=torch.int32)
    remaining = torch.empty(rows, device=device, dtype=torch.float64)
    temp_bits = _bits(temperature)
    _coarse[grid](
        logits, logits.stride(0), width, maximum, hist, temp_bits, BLOCK=block, num_warps=8
    )
    if world > 1:
        dist.all_reduce(hist, group=tp_group.device_group)
    _select_coarse[(rows,)](hist, high, remaining, _bits(top_p))
    per_block = torch.empty((rows, blocks, 256), device=device, dtype=torch.int32)
    _fine[grid](logits, logits.stride(0), width, high, per_block, BLOCK=block, num_warps=8)
    counts = per_block.sum(1, dtype=torch.int32)
    if world > 1:
        counts = tp_group.all_gather_single(counts)
    rank = tp_group.rank_in_group if world > 1 else 0
    cut = torch.empty_like(maximum)
    low, quota, last = (torch.empty_like(high) for _ in range(3))
    _select_fine[(rows,)](
        counts, maximum, high, remaining, cut, quota, low, rows, rank, temp_bits, WORLD=world
    )
    _last_equal_id[(rows,)](
        logits,
        logits.stride(0),
        width,
        per_block,
        cut,
        quota,
        low,
        last,
        blocks,
        PAD=triton.next_power_of_2(blocks),
        BLOCK=block,
    )
    return cut, last, min_score, maximum
