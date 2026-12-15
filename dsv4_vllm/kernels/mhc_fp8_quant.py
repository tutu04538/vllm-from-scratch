"""Fused mHC + RMSNorm + FP8 1x128 UE8M0 quantization & PCIe FP8 comm packing.

Phase 4A SM120 / 8x RTX 5090 custom Triton kernels:
1. `_pre_parallel_fp8_kernel`: computes mHC pre/post/Sinkhorn + RMSNorm AND
   FP8 E4M3FN + TMA-aligned packed UE8M0 scales in a SINGLE register pass,
   eliminating the intermediate `[M, 4096]` BF16 HBM read + separate quant launch.
2. `pack_fp8_comm_triton` & `unpack_fp8_comm_triton`: pack `(q_fp8, sf_tma)` into
   one contiguous `[M_local, 4128]` uint8 buffer for a single NCCL `all_gather`
   over PCIe (-49.6% PCIe bytes vs BF16 `8192 B/tok`) and unpack back into
   DeepGEMM-ready TMA-aligned column-major UE8M0 scales.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl

from . import mhc_triton


@triton.jit
def _pre_parallel_fp8_kernel(
    R,
    PROJ,
    SQ,
    SCALE,
    BASE,
    NORM,
    POST,
    COMB,
    OUT_BF16,
    OUT_Q,
    OUT_SF,
    SF_STRIDE,
    H: tl.constexpr,
    RMS_EPS: tl.constexpr,
    PRE_EPS: tl.constexpr,
    SINK_EPS: tl.constexpr,
    POST_MULT: tl.constexpr,
    REPEAT: tl.constexpr,
    NORM_EPS: tl.constexpr,
    B: tl.constexpr,
    G: tl.constexpr,
    SPLITS: tl.constexpr,
):
    t = tl.program_id(0)
    a = tl.arange(0, 4)
    ss = tl.arange(0, triton.next_power_of_2(SPLITS))
    sq = tl.sum(tl.load(SQ + t * SPLITS + ss, ss < SPLITS, 0.0), 0)
    inv = tl.rsqrt(sq / (4 * H) + RMS_EPS)
    if tl.program_id(1) == 0:
        post_p = tl.sum(
            tl.load(
                PROJ + (t * SPLITS + ss[:, None]) * 24 + 4 + a[None, :],
                ss[:, None] < SPLITS,
                0.0,
            ),
            0,
        )
        post = (
            tl.sigmoid(post_p * inv * tl.load(SCALE + 1) + tl.load(BASE + 4 + a))
            * POST_MULT
        )
        tl.store(POST + t * 4 + a, post)
        ix = a[:, None] * 4 + a[None, :]
        n = tl.arange(0, 16)
        cp = tl.sum(
            tl.load(
                PROJ + (t * SPLITS + ss[:, None]) * 24 + 8 + n[None, :],
                ss[:, None] < SPLITS,
                0.0,
            ),
            0,
        )
        c = tl.reshape(cp, (4, 4)) * inv * tl.load(SCALE + 2) + tl.load(BASE + 8 + ix)
        c = tl.exp(c - tl.max(c, 1)[:, None])
        c = c / tl.sum(c, 1)[:, None] + SINK_EPS
        c = c / (tl.sum(c, 0)[None, :] + SINK_EPS)
        for _ in tl.static_range(REPEAT - 1):
            c = c / (tl.sum(c, 1)[:, None] + SINK_EPS)
            c = c / (tl.sum(c, 0)[None, :] + SINK_EPS)
        tl.store(COMB + t * 16 + ix, c)
    else:
        h = tl.arange(0, B)
        p = (
            tl.sum(
                tl.load(
                    PROJ + (t * SPLITS + ss[:, None]) * 24 + a[None, :],
                    ss[:, None] < SPLITS,
                    0.0,
                ),
                0,
            )
            * inv
        )
        pre = tl.sigmoid(p * tl.load(SCALE) + tl.load(BASE + a)) + PRE_EPS
        v = tl.full((B,), 0.0, tl.float32)
        for j in tl.static_range(4):
            r = tl.load(R + (t * 4 + j) * H + h, h < H, 0.0).to(tl.float32)
            pj = tl.sum(tl.where(a == j, pre, 0.0), 0)
            v += pj * r
        inv2 = tl.rsqrt(tl.sum(v * v, 0) / H + NORM_EPS)
        v = v.to(tl.bfloat16).to(tl.float32) * inv2
        v *= tl.load(NORM + h, h < H, 0.0).to(tl.float32)
        v_bf16 = v.to(tl.bfloat16)
        tl.store(OUT_BF16 + t * H + h, v_bf16, h < H)

        # Register-resident 1x128 FP8 E4M3FN + UE8M0 scale quantization (matches csrc).
        vf = tl.reshape(v_bf16.to(tl.float32), (G, 128))
        amax = tl.max(tl.abs(vf), axis=1)
        raw = tl.maximum(amax, 1e-10) / 448.0
        bits = raw.to(tl.uint32, bitcast=True)
        ue8m0 = ((bits >> 23) & 0xFF) + ((bits & 0x7FFFFF) != 0).to(tl.uint32)
        ue8m0 = tl.minimum(tl.maximum(ue8m0, 1), 254)
        scale_f32 = (ue8m0 << 23).to(tl.float32, bitcast=True)
        q = tl.clamp(vf / scale_f32[:, None], -448.0, 448.0).to(tl.float8e4nv)
        tl.store(OUT_Q + t * H + h, tl.reshape(q, (B,)), h < H)

        # Pack 4 consecutive UE8M0 bytes into int32 and write TMA column-major layout.
        u4 = tl.reshape(ue8m0, (G // 4, 4))
        shifts = (tl.arange(0, 4) * 8).to(tl.uint32)
        packed = tl.sum(u4 << shifts[None, :], axis=1).to(tl.int32)
        sf_col = tl.arange(0, G // 4)
        tl.store(OUT_SF + sf_col * SF_STRIDE + t, packed)


def _pre_finish_fp8(
    residual: torch.Tensor,
    proj: torch.Tensor,
    sq: torch.Tensor,
    splits: int,
    scale: torch.Tensor,
    base: torch.Tensor,
    rms_eps: float,
    pre_eps: float,
    sink_eps: float,
    post_mult: float,
    repeat: int,
    norm_weight: torch.Tensor,
    norm_eps: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
    m, _, h = residual.shape
    assert h % 512 == 0 and (h & (h - 1)) == 0, f"fused mHC+FP8 requires power-of-2 H % 512 == 0, got {h}"
    post_mix = torch.empty((m, 4, 1), dtype=torch.float32, device=residual.device)
    comb = torch.empty((m, 4, 4), dtype=torch.float32, device=residual.device)
    out_bf16 = torch.empty((m, h), dtype=torch.bfloat16, device=residual.device)
    out_q = torch.empty((m, h), dtype=torch.float8_e4m3fn, device=residual.device)
    sf_cols = h // 512
    sf_stride = ((m + 3) // 4) * 4
    out_sf = torch.empty_strided(
        (m, sf_cols), (1, sf_stride), device=residual.device, dtype=torch.int32
    )
    if m:
        _pre_parallel_fp8_kernel[(m, 2)](
            residual,
            proj,
            sq,
            scale,
            base,
            norm_weight,
            post_mix,
            comb,
            out_bf16,
            out_q,
            out_sf,
            sf_stride,
            H=h,
            RMS_EPS=rms_eps,
            PRE_EPS=pre_eps,
            SINK_EPS=sink_eps,
            POST_MULT=post_mult,
            REPEAT=repeat,
            NORM_EPS=norm_eps,
            B=h,
            G=h // 128,
            SPLITS=splits,
            num_warps=4,
            enable_fp_fusion=False,
        )
    return post_mix, comb, out_bf16, (out_q, out_sf)


def pre_with_fp8(
    residual: torch.Tensor,
    fn: torch.Tensor,
    scale: torch.Tensor,
    base: torch.Tensor,
    rms_eps: float,
    pre_eps: float,
    sink_eps: float,
    post_mult: float,
    repeat: int,
    *,
    norm_weight: torch.Tensor,
    norm_eps: float = 1e-6,
):
    mhc_triton._check(residual)
    proj, sq, splits = mhc_triton._project(residual, fn)
    return _pre_finish_fp8(
        residual, proj, sq, splits, scale, base, rms_eps, pre_eps, sink_eps, post_mult, repeat, norm_weight, norm_eps
    )


def bridge_with_fp8(
    x: torch.Tensor,
    residual: torch.Tensor,
    post_mix: torch.Tensor,
    comb: torch.Tensor,
    fn: torch.Tensor,
    scale: torch.Tensor,
    base: torch.Tensor,
    rms_eps: float,
    pre_eps: float,
    sink_eps: float,
    post_mult: float,
    repeat: int,
    *,
    norm_weight: torch.Tensor,
    norm_eps: float = 1e-6,
):
    mhc_triton._check(residual)
    m, _, h = residual.shape
    if 0 < m < 8 and h % 32 == 0 and (h // 32) & (h // 32 - 1) == 0:
        splits = 32
        new_residual = torch.empty_like(residual)
        proj = torch.empty((m, splits, 24), dtype=torch.float32, device=residual.device)
        sq = torch.empty((m, splits), dtype=torch.float32, device=residual.device)
        bp = 1 if m == 1 else 2
        mhc_triton._bridge_project_kernel[(m, splits, triton.cdiv(24, bp))](
            x, residual, post_mix, comb, fn, new_residual, proj, sq, h, splits, h // splits, bp, num_warps=4
        )
        post_new, comb_new, out_bf16, fp8_pair = _pre_finish_fp8(
            new_residual, proj, sq, splits, scale, base, rms_eps, pre_eps, sink_eps, post_mult, repeat, norm_weight, norm_eps
        )
        return new_residual, post_new, comb_new, out_bf16, fp8_pair
    new_residual = mhc_triton.post(x, residual, post_mix, comb)
    post_new, comb_new, out_bf16, fp8_pair = pre_with_fp8(
        new_residual, fn, scale, base, rms_eps, pre_eps, sink_eps, post_mult, repeat, norm_weight=norm_weight, norm_eps=norm_eps
    )
    return new_residual, post_new, comb_new, out_bf16, fp8_pair


@triton.jit
def _pack_fp8_comm_kernel(
    Q_U8,
    SF_I32,
    OUT_U8,
    SF_STRIDE,
    K: tl.constexpr,
    SF_COLS: tl.constexpr,
    PACKED_ROW: tl.constexpr,
):
    row = tl.program_id(0)
    k = tl.arange(0, K)
    q_vals = tl.load(Q_U8 + row * K + k)
    tl.store(OUT_U8 + row * PACKED_ROW + k, q_vals)

    c = tl.arange(0, SF_COLS)
    sf_i32 = tl.load(SF_I32 + c * SF_STRIDE + row).to(tl.uint32)
    b0 = (sf_i32 & 0xFF).to(tl.uint8)
    b1 = ((sf_i32 >> 8) & 0xFF).to(tl.uint8)
    b2 = ((sf_i32 >> 16) & 0xFF).to(tl.uint8)
    b3 = ((sf_i32 >> 24) & 0xFF).to(tl.uint8)
    base = OUT_U8 + row * PACKED_ROW + K + c * 4
    tl.store(base + 0, b0)
    tl.store(base + 1, b1)
    tl.store(base + 2, b2)
    tl.store(base + 3, b3)


@triton.jit
def _unpack_fp8_comm_kernel(
    IN_U8,
    Q_U8,
    SF_I32,
    SF_STRIDE,
    K: tl.constexpr,
    SF_COLS: tl.constexpr,
    PACKED_ROW: tl.constexpr,
):
    row = tl.program_id(0)
    k = tl.arange(0, K)
    q_vals = tl.load(IN_U8 + row * PACKED_ROW + k)
    tl.store(Q_U8 + row * K + k, q_vals)

    c = tl.arange(0, SF_COLS)
    base = IN_U8 + row * PACKED_ROW + K + c * 4
    b0 = tl.load(base + 0).to(tl.uint32)
    b1 = tl.load(base + 1).to(tl.uint32)
    b2 = tl.load(base + 2).to(tl.uint32)
    b3 = tl.load(base + 3).to(tl.uint32)
    sf_i32 = (b0 | (b1 << 8) | (b2 << 16) | (b3 << 24)).to(tl.int32)
    tl.store(SF_I32 + c * SF_STRIDE + row, sf_i32)


def pack_fp8_comm_triton(q: torch.Tensor, scales: torch.Tensor) -> torch.Tensor:
    """Pack `(q [m, K] fp8, scales [m, K//512] col-major int32)` into `[m, K + K//128]` uint8."""
    m, k = q.shape
    sf_cols = scales.size(1)
    packed_row = k + sf_cols * 4
    out = torch.empty((m, packed_row), dtype=torch.uint8, device=q.device)
    if m:
        _pack_fp8_comm_kernel[(m,)](
            q.view(torch.uint8),
            scales,
            out,
            scales.stride(1),
            K=k,
            SF_COLS=sf_cols,
            PACKED_ROW=packed_row,
            num_warps=4,
        )
    return out


def unpack_fp8_comm_triton(
    packed: torch.Tensor, total_rows: int, hidden_size: int = 4096
) -> tuple[torch.Tensor, torch.Tensor]:
    """Unpack `[>=total_rows, K + K//128]` uint8 into `(q [total_rows, K] fp8, sf_tma [total_rows, K//512])`."""
    sf_cols = hidden_size // 512
    packed_row = hidden_size + sf_cols * 4
    assert packed.size(1) == packed_row
    q_u8 = torch.empty((total_rows, hidden_size), dtype=torch.uint8, device=packed.device)
    sf_stride = ((total_rows + 3) // 4) * 4
    sf = torch.empty_strided(
        (total_rows, sf_cols), (1, sf_stride), dtype=torch.int32, device=packed.device
    )
    if total_rows:
        _unpack_fp8_comm_kernel[(total_rows,)](
            packed,
            q_u8,
            sf,
            sf_stride,
            K=hidden_size,
            SF_COLS=sf_cols,
            PACKED_ROW=packed_row,
            num_warps=4,
        )
    return q_u8.view(torch.float8_e4m3fn), sf
