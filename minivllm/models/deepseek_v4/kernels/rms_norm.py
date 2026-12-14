"""Generic FP32-accumulated Triton RMSNorm for arbitrary hidden dimensions."""

import torch
import triton
import triton.language as tl


@triton.jit
def _rms_norm_kernel(
    x_ptr,
    w_ptr,
    out_ptr,
    x_stride,
    out_stride,
    eps,
    DIM: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, BLOCK_SIZE)
    mask = cols < DIM
    x = tl.load(x_ptr + row * x_stride + cols, mask=mask, other=0.0).to(tl.float32)
    variance = tl.sum(x * x, axis=0) / DIM
    rrms = tl.rsqrt(variance + eps)
    w = tl.load(w_ptr + cols, mask=mask, other=0.0).to(tl.float32)
    y = x * rrms * w
    tl.store(out_ptr + row * out_stride + cols, y.to(out_ptr.dtype.element_ty), mask=mask)


def rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    if x.ndim < 2 or weight.ndim != 1 or x.shape[-1] != weight.shape[0]:
        raise ValueError(f"incompatible shapes: x={tuple(x.shape)}, weight={tuple(weight.shape)}")
    x_2d = x.reshape(-1, x.shape[-1]).contiguous()
    w = weight.contiguous()
    rows, dim = x_2d.shape
    out = torch.empty_like(x_2d)
    if rows > 0:
        block_size = triton.next_power_of_2(dim)
        _rms_norm_kernel[(rows,)](
            x_2d, w, out, x_2d.stride(0), out.stride(0), eps, DIM=dim, BLOCK_SIZE=block_size
        )
    return out.reshape(x.shape)
