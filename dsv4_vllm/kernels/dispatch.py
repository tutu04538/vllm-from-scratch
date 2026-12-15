"""Stable token ordering within each locally owned Marlin expert."""

import triton
import triton.language as tl


@triton.jit
def _counts(ids, counts, first: tl.constexpr, n: tl.constexpr, B: tl.constexpr):
    e = tl.program_id(0)
    i = tl.arange(0, B)
    hit = tl.load(ids + i, i < n, -1) == first + e
    tl.store(counts + e, tl.sum(hit.to(tl.int32), 0))


@triton.jit
def _layout(
    ids,
    counts,
    order,
    experts,
    total,
    first: tl.constexpr,
    N: tl.constexpr,
    tile: tl.constexpr,
    n: tl.constexpr,
    B: tl.constexpr,
):
    e = tl.program_id(0)
    eids = tl.arange(0, N)
    tiles = tl.cdiv(tl.load(counts + eids), tile)
    base = tl.sum(tl.where(eids < e, tiles, 0), 0)
    count = tl.load(counts + e)
    i = tl.arange(0, B)
    hit = tl.load(ids + i, i < n, -1) == first + e
    local = tl.cumsum(hit.to(tl.int32), 0) - 1
    tl.store(order + base * tile + local, i, hit)
    tl.store(experts + base + i, e, i < tl.cdiv(count, tile))
    if e == 0:
        tl.store(total, tl.sum(tiles, 0) * tile)


def align_local(ids, tile, first, count):
    n = ids.numel()
    size = min(n * tile, n + count * (tile - 1))
    counts = ids.new_empty(count)
    order = ids.new_full((size,), n)
    experts = ids.new_full(((size + tile - 1) // tile,), -1)
    total = ids.new_empty(1)
    b = triton.next_power_of_2(n)
    _counts[(count,)](ids, counts, first, n, b)
    _layout[(count,)](ids, counts, order, experts, total, first, count, tile, n, b)
    return order, experts, total
