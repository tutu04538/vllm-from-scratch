"""Experimental Triton implementation of DeepSeek V4 mHC (HC=4)."""
import torch
import triton
import triton.language as tl


@triton.jit
def _post_reuse_kernel(X, R, P, C, O, H: tl.constexpr, B: tl.constexpr):
    t = tl.program_id(0)
    h = tl.program_id(1) * B + tl.arange(0, B)
    mask = h < H
    x = tl.load(X + t * H + h, mask, 0).to(tl.float32)
    r0 = tl.load(R + (t * 4) * H + h, mask, 0).to(tl.float32)
    r1 = tl.load(R + (t * 4 + 1) * H + h, mask, 0).to(tl.float32)
    r2 = tl.load(R + (t * 4 + 2) * H + h, mask, 0).to(tl.float32)
    r3 = tl.load(R + (t * 4 + 3) * H + h, mask, 0).to(tl.float32)
    for j in tl.static_range(4):
        v = tl.load(P + t * 4 + j) * x
        v += tl.load(C + t * 16 + j) * r0
        v += tl.load(C + t * 16 + 4 + j) * r1
        v += tl.load(C + t * 16 + 8 + j) * r2
        v += tl.load(C + t * 16 + 12 + j) * r3
        tl.store(O + (t * 4 + j) * H + h, v, mask)


@triton.jit
def _projection_kernel(R, FN, PROJ, SQ, H: tl.constexpr, P: tl.constexpr, B: tl.constexpr):
    t = tl.program_id(0)
    p = tl.program_id(1)
    i = tl.arange(0, B)
    mask = i < 4 * H
    x = tl.load(R + t * 4 * H + i, mask, 0).to(tl.float32)
    w = tl.load(FN + p * 4 * H + i, mask, 0).to(tl.float32)
    tl.store(PROJ + t * P + p, tl.sum(x * w, 0))
    if p == 0:
        tl.store(SQ + t, tl.sum(x * x, 0))


@triton.jit
def _bridge_project_kernel(X, R, PM, CM, FN, RES, PROJ, SQ,
                           H: tl.constexpr, SPLITS: tl.constexpr, BH: tl.constexpr,
                           BP: tl.constexpr):
    t = tl.program_id(0)
    split = tl.program_id(1)
    pg = tl.program_id(2)
    h = split * BH + tl.arange(0, BH)
    row = tl.arange(0, 4)
    p = pg * BP + tl.arange(0, BP)
    x = tl.load(X + t * H + h, h < H, 0).to(tl.float32)
    r0 = tl.load(R + (t * 4) * H + h, h < H, 0).to(tl.float32)
    r1 = tl.load(R + (t * 4 + 1) * H + h, h < H, 0).to(tl.float32)
    r2 = tl.load(R + (t * 4 + 2) * H + h, h < H, 0).to(tl.float32)
    r3 = tl.load(R + (t * 4 + 3) * H + h, h < H, 0).to(tl.float32)
    pp = tl.load(PM + t * 4 + row)
    c0 = tl.load(CM + t * 16 + row)
    c1 = tl.load(CM + t * 16 + 4 + row)
    c2 = tl.load(CM + t * 16 + 8 + row)
    c3 = tl.load(CM + t * 16 + 12 + row)
    nr = pp[:, None] * x[None, :] + c0[:, None] * r0[None, :]
    nr += c1[:, None] * r1[None, :] + c2[:, None] * r2[None, :] + c3[:, None] * r3[None, :]
    if pg == 0:
        tl.store(RES + (t * 4 + row[:, None]) * H + h[None, :], nr, h[None, :] < H)
        # Small-M TileLang computes projection and norm from the fp32 post values.
        s = tl.sum(tl.sum(nr * nr, axis=1), axis=0)
        tl.store(SQ + t * SPLITS + split, s)
    for j in tl.static_range(BP):
        w = tl.load(FN + (pg * BP + j) * 4 * H + row[:, None] * H + h[None, :],
                    (pg * BP + j < 24) & (h[None, :] < H), 0)
        val = tl.sum(tl.sum(w * nr, axis=1), axis=0)
        if pg * BP + j < 24:
            tl.store(PROJ + (t * SPLITS + split) * 24 + pg * BP + j, val)


@triton.jit
def _dot_project_kernel(R, FN, PROJ, SQ, M: tl.constexpr, H: tl.constexpr,
                        SPLITS: tl.constexpr, BM: tl.constexpr, BK: tl.constexpr,
                        KS: tl.constexpr):
    mb = tl.program_id(0)
    sp = tl.program_id(1)
    m = mb * BM + tl.arange(0, BM)
    n = tl.arange(0, 32)
    k = tl.arange(0, BK)
    acc = tl.full((BM, 32), 0, tl.float32)
    ss = tl.full((BM, BK), 0, tl.float32)
    for kb in range(KS // BK):
        col = sp * KS + kb * BK + k
        a = tl.load(R + m[:, None] * (4 * H) + col[None, :],
                    (m[:, None] < M) & (col[None, :] < 4 * H), 0).to(tl.float32)
        b = tl.load(FN + n[None, :] * (4 * H) + col[:, None],
                    (n[None, :] < 24) & (col[:, None] < 4 * H), 0)
        acc = tl.dot(a, b, acc, input_precision='tf32')
        ss += a * a
    tl.store(PROJ + (m[:, None] * SPLITS + sp) * 24 + n[None, :], acc,
             (m[:, None] < M) & (n[None, :] < 24))
    tl.store(SQ + m * SPLITS + sp, tl.sum(ss, 1), m < M)


@triton.jit
def _pre_parallel_kernel(R, PROJ, SQ, SCALE, BASE, NORM, POST, COMB, OUT,
                H: tl.constexpr, RMS_EPS: tl.constexpr, PRE_EPS: tl.constexpr,
                SINK_EPS: tl.constexpr, POST_MULT: tl.constexpr,
                REPEAT: tl.constexpr, HAS_NORM: tl.constexpr, NORM_EPS: tl.constexpr,
                B: tl.constexpr, SPLITS: tl.constexpr):
    t = tl.program_id(0)
    a = tl.arange(0, 4)
    h = tl.arange(0, B)
    ss = tl.arange(0, triton.next_power_of_2(SPLITS))
    sq = tl.sum(tl.load(SQ + t * SPLITS + ss, ss < SPLITS, 0), 0)
    inv = tl.rsqrt(sq / (4 * H) + RMS_EPS)
    if tl.program_id(1) == 0:
        post_p = tl.sum(tl.load(PROJ + (t * SPLITS + ss[:, None]) * 24 + 4 + a[None, :], ss[:, None] < SPLITS, 0), 0)
        post = tl.sigmoid(post_p * inv * tl.load(SCALE + 1)
                          + tl.load(BASE + 4 + a)) * POST_MULT
        tl.store(POST + t * 4 + a, post)
        ix = a[:, None] * 4 + a[None, :]
        n = tl.arange(0, 16)
        cp = tl.sum(tl.load(PROJ + (t * SPLITS + ss[:, None]) * 24 + 8 + n[None, :], ss[:, None] < SPLITS, 0), 0)
        c = tl.reshape(cp, (4, 4)) * inv * tl.load(SCALE + 2) + tl.load(BASE + 8 + ix)
        c = tl.exp(c - tl.max(c, 1)[:, None])
        c = c / tl.sum(c, 1)[:, None] + SINK_EPS
        c = c / (tl.sum(c, 0)[None, :] + SINK_EPS)
        for _ in tl.static_range(REPEAT - 1):
            c = c / (tl.sum(c, 1)[:, None] + SINK_EPS)
            c = c / (tl.sum(c, 0)[None, :] + SINK_EPS)
        tl.store(COMB + t * 16 + ix, c)
    else:
        p = tl.sum(tl.load(PROJ + (t * SPLITS + ss[:, None]) * 24 + a[None, :], ss[:, None] < SPLITS, 0), 0) * inv
        pre = tl.sigmoid(p * tl.load(SCALE) + tl.load(BASE + a)) + PRE_EPS
        v = tl.full((B,), 0, tl.float32)
        for j in tl.static_range(4):
            r = tl.load(R + (t * 4 + j) * H + h, h < H, 0).to(tl.float32)
            pj = tl.sum(tl.where(a == j, pre, 0), 0)
            v += pj * r
        if HAS_NORM:
            inv2 = tl.rsqrt(tl.sum(v * v, 0) / H + NORM_EPS)
            # Match the TileLang path: RMS statistic uses fp32 v; its input is bf16-rounded.
            v = v.to(tl.bfloat16).to(tl.float32) * inv2
            v *= tl.load(NORM + h, h < H, 0).to(tl.float32)
        tl.store(OUT + t * H + h, v, h < H)



@triton.jit
def _head_one_kernel(R, FN, SCALE, BASE, OUT, H: tl.constexpr, RMS_EPS: tl.constexpr, HC_EPS: tl.constexpr, B: tl.constexpr):
    t = tl.program_id(0)
    i = tl.arange(0, 4 * B)
    h = tl.arange(0, B)
    r = tl.load(R + t * 4 * H + i, i < 4 * H, 0).to(tl.float32)
    inv = tl.rsqrt(tl.sum(r * r, 0) / (4 * H) + RMS_EPS)
    v = tl.full((B,), 0, tl.float32)
    for j in tl.static_range(4):
        w = tl.load(FN + j * 4 * H + i, i < 4 * H, 0)
        p = tl.sum(w * r, 0) * inv
        alpha = tl.sigmoid(p * tl.load(SCALE) + tl.load(BASE + j)) + HC_EPS
        rj = tl.load(R + (t * 4 + j) * H + h, h < H, 0).to(tl.float32)
        v += alpha * rj
    tl.store(OUT + t * H + h, v, h < H)


@triton.jit
def _head_kernel(R, PROJ, SQ, SCALE, BASE, OUT, H: tl.constexpr,
                 RMS_EPS: tl.constexpr, HC_EPS: tl.constexpr, B: tl.constexpr):
    t = tl.program_id(0)
    a = tl.arange(0, 4)
    h = tl.arange(0, B)
    inv = tl.rsqrt(tl.load(SQ + t) / (4 * H) + RMS_EPS)
    w = tl.sigmoid(tl.load(PROJ + t * 4 + a) * inv * tl.load(SCALE)
                   + tl.load(BASE + a)) + HC_EPS
    v = tl.full((B,), 0, tl.float32)
    for j in tl.static_range(4):
        r = tl.load(R + (t * 4 + j) * H + h, h < H, 0).to(tl.float32)
        v += tl.sum(tl.where(a == j, w, 0), 0) * r
    tl.store(OUT + t * H + h, v, h < H)


def _check(residual):
    if residual.dtype != torch.bfloat16 or residual.ndim != 3 or residual.shape[1] != 4 or not residual.is_contiguous():
        raise ValueError('Triton mHC requires contiguous BF16 [M,4,H] residual')


def post(x, residual, post_mix, comb):
    _check(residual)
    m, _, h = residual.shape
    out = torch.empty_like(residual)
    if m:
        b = 1024 if m >= 512 else 512
        _post_reuse_kernel[(m, triton.cdiv(h, b))](x, residual, post_mix, comb, out, h, b, num_warps=8 if m >= 512 else 4, enable_fp_fusion=False)
    return out


def _project(residual, fn):
    m, _, h = residual.shape
    p = fn.shape[0]
    if p == 24 and m >= 8 and (4 * h) % 4096 == 0:
        splits = 64
        part = torch.empty((m, splits, 24), dtype=torch.float32, device=residual.device)
        sq = torch.empty((m, splits), dtype=torch.float32, device=residual.device)
        bm = 64 if m >= 512 else (32 if m >= 128 else 16)
        _dot_project_kernel[(triton.cdiv(m, bm), splits)](residual, fn, part, sq, m, h, splits,
                                                          bm, 32 if m >= 512 else 64, (4 * h) // splits, num_warps=4)
        return part, sq, splits
    proj = torch.empty((m, p), dtype=torch.float32, device=residual.device)
    sq = torch.empty((m,), dtype=torch.float32, device=residual.device)
    if m:
        _projection_kernel[(m, p)](residual, fn, proj, sq, h, p, triton.next_power_of_2(4 * h), num_warps=8, enable_fp_fusion=False)
    return proj, sq, 1


def _pre_finish(residual, proj, sq, splits, scale, base, rms_eps, pre_eps, sink_eps, post_mult, repeat, norm_weight, norm_eps):
    m, _, h = residual.shape
    post_mix = torch.empty((m, 4, 1), dtype=torch.float32, device=residual.device)
    comb = torch.empty((m, 4, 4), dtype=torch.float32, device=residual.device)
    out = torch.empty((m, h), dtype=torch.bfloat16, device=residual.device)
    if m:
        _pre_parallel_kernel[(m, 2)](residual, proj, sq, scale, base, norm_weight if norm_weight is not None else residual,
                          post_mix, comb, out, h, rms_eps, pre_eps, sink_eps, post_mult,
                          repeat, norm_weight is not None, norm_eps, triton.next_power_of_2(h), splits, num_warps=4, enable_fp_fusion=False)
    return post_mix, comb, out


def pre(residual, fn, scale, base, rms_eps, pre_eps, sink_eps, post_mult, repeat, n_splits=1, norm_weight=None, norm_eps=1e-6):
    _check(residual)
    m, _, h = residual.shape
    if fn.shape != (24, 4 * h) or scale.shape != (3,) or base.shape != (24,):
        raise ValueError('unexpected mHC pre weight shapes')
    proj, sq, splits = _project(residual, fn)
    return _pre_finish(residual, proj, sq, splits, scale, base, rms_eps, pre_eps, sink_eps, post_mult, repeat, norm_weight, norm_eps)


def bridge(x, residual, post_mix, comb, fn, scale, base, rms_eps, pre_eps, sink_eps, post_mult, repeat, n_splits=1, tile_n=1, norm_weight=None, norm_eps=1e-6):
    _check(residual)
    m, _, h = residual.shape
    if 0 < m < 8 and h % 32 == 0 and (h // 32) & (h // 32 - 1) == 0:
        splits = 32
        new_residual = torch.empty_like(residual)
        proj = torch.empty((m, splits, 24), dtype=torch.float32, device=residual.device)
        sq = torch.empty((m, splits), dtype=torch.float32, device=residual.device)
        bp = 1 if m == 1 else 2
        _bridge_project_kernel[(m, splits, triton.cdiv(24, bp))](x, residual, post_mix, comb, fn, new_residual, proj, sq,
                                                h, splits, h // splits, bp, num_warps=4)
        post_new, comb_new, out = _pre_finish(new_residual, proj, sq, splits, scale, base, rms_eps, pre_eps, sink_eps, post_mult, repeat, norm_weight, norm_eps)
        return new_residual, post_new, comb_new, out
    new_residual = post(x, residual, post_mix, comb)
    post_new, comb_new, out = pre(new_residual, fn, scale, base, rms_eps, pre_eps, sink_eps, post_mult, repeat, norm_weight=norm_weight, norm_eps=norm_eps)
    return new_residual, post_new, comb_new, out


def head(residual, fn, scale, base, out, hidden_size, rms_eps, hc_eps, hc_mult=4):
    _check(residual)
    m, _, h = residual.shape
    if h != hidden_size or hc_mult != 4 or fn.shape != (4, 4 * h):
        raise ValueError('unexpected mHC head shapes')
    if m and m < 128:
        proj, sq, _ = _project(residual, fn)
        _head_kernel[(m,)](residual, proj, sq, scale, base, out, h, rms_eps, hc_eps, triton.next_power_of_2(h), num_warps=8, enable_fp_fusion=False)
    elif m:
        _head_one_kernel[(m,)](residual, fn, scale, base, out, h, rms_eps, hc_eps, triton.next_power_of_2(h), num_warps=8, enable_fp_fusion=False)
