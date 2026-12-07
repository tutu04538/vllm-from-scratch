"""Select C4 entries with stable score ties and return them in logical order."""

import torch
import triton
from triton import language as tl


@triton.jit
def _stable_topk(
    scores,
    lengths,
    result,
    width,
    row_stride,
    col_stride,
    block: tl.constexpr,
    k: tl.constexpr,
):
    row = tl.program_id(0)
    count = tl.minimum(tl.load(lengths + row), width)
    if count <= k:
        pos = tl.arange(0, k)
        tl.store(result + row * k + pos, pos)
    else:
        i = tl.arange(0, block)
        valid = i < count
        vals = tl.load(scores + row * row_stride + i * col_stride, mask=valid, other=0)
        # Preserve score ordering and treat both signed zeros as equal.
        bits = tl.where(vals == 0, 0.0, vals).to(tl.uint32, bitcast=True)
        sortable = tl.where(
            (bits & 0x80000000) != 0, bits ^ 0xFFFFFFFF, bits ^ 0x80000000
        )
        sortable = tl.where(vals != vals, 0xFFFFFFFF, sortable)
        active = valid
        rank = k
        boundary = tl.full((), 0, tl.uint32)
        bins = tl.arange(0, 256)
        # Find the kth key one byte at a time, keeping its rank within the chosen bin.
        for shift in tl.static_range(24, -1, -8):
            byte = ((sortable >> shift) & 255).to(tl.int32)
            hist = tl.histogram(byte, 256, mask=active)
            inclusive = tl.cumsum(hist)
            above = tl.sum(hist) - inclusive
            hit = (above < rank) & (above + hist >= rank)
            chosen = tl.max(tl.where(hit, bins, 0))
            rank -= tl.sum(tl.where(bins == chosen, above, 0))
            boundary |= chosen.to(tl.uint32) << shift
            active &= byte == chosen
        # Use logical index order for both ties and the final output.
        greater = valid & (sortable > boundary)
        tied = valid & (sortable == boundary)
        remaining = k - tl.sum(greater.to(tl.int32))
        keep = greater | (tied & (tl.cumsum(tied.to(tl.int32)) <= remaining))
        out_pos = tl.cumsum(keep.to(tl.int32)) - 1
        tl.store(result + row * k + out_pos, i, mask=keep)


def stable_c4_topk(scores, lengths):
    rows, width = scores.shape
    k = 512
    output = torch.empty((rows, k), device=scores.device, dtype=torch.int32)
    _stable_topk[(rows,)](
        scores,
        lengths,
        output,
        width,
        scores.stride(0),
        scores.stride(1),
        block=triton.next_power_of_2(width),
        k=k,
        num_warps=8,
    )
    return output
