"""Final BF16 RMSNorm with the reduction order used by the reference CUDA kernel."""

import torch
import triton
import triton.language as tl


@triton.jit
def _norm(x, weight, out, EPS: tl.constexpr, LANES: tl.constexpr, DIM: tl.constexpr):
    row = tl.program_id(0)
    lane = tl.arange(0, LANES)
    acc = tl.full((LANES,), 0, tl.float32)
    for group in tl.static_range(DIM // (8 * LANES)):
        for j in tl.static_range(8):
            v = tl.load(x + row * DIM + (group * LANES + lane) * 8 + j).to(tl.float32)
            acc = tl.fma(v, v, acc)
    # CUB reduces adjacent lanes in each warp, then sums warp leaders in order.
    for shift in tl.static_range(5):
        acc += tl.gather(acc, lane ^ (1 << shift), 0)
    total = tl.full((1,), 0, tl.float32)
    for warp in tl.static_range(LANES // 32):
        total += tl.gather(acc, tl.full((1,), warp * 32, tl.int32), 0)
    inv = tl.rsqrt(total / DIM + EPS)
    col = tl.arange(0, DIM)
    v = tl.load(x + row * DIM + col).to(tl.float32)
    w = tl.load(weight + col).to(tl.float32)
    tl.store(out + row * DIM + col, v * inv * w)


def rms_norm(x, weight, eps):
    rows, dim = x.shape
    if dim != 4096 or not x.is_contiguous():
        raise ValueError("expected contiguous DeepSeek V4 Flash hidden rows")
    out = torch.empty_like(x)
    _norm[(rows,)](x, weight, out, eps, 512 if rows < 256 else 256, dim)
    return out
