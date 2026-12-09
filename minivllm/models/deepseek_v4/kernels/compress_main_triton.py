"""Triton implementation of DeepSeek V4's paged 512-dimensional compressor.

C4 combines compression and cache insertion; C128 uses a 32-column split and
a second normalization/store kernel.  The cache ABI matches compress_cute.py.
"""
import triton
import triton.language as tl
import torch


@triton.jit
def _store(x, token, position, slot, out, w, eps, cs, CS_STRIDE: tl.constexpr,
           PAGE: tl.constexpr, PAGE_STRIDE: tl.constexpr, R: tl.constexpr):
    d = tl.arange(0, 512)
    rms = tl.rsqrt(tl.sum(x * x, 0) / 512.0 + eps)
    x = x * rms * tl.load(w + d).to(tl.float32)
    page = slot // PAGE
    off = slot % PAGE
    data = out + page.to(tl.int64) * PAGE_STRIDE + off * 576
    scales = out + page.to(tl.int64) * PAGE_STRIDE + PAGE * 576 + off * 8

    # Non-RoPE values are rounded to BF16 before block-wise FP8 quantization.
    y = x.to(tl.bfloat16).to(tl.float32)
    blocks = tl.reshape(y, (8, 64))
    maximum = tl.max(tl.abs(blocks), 1)
    raw = tl.maximum(maximum / 448.0, 1.0e-4)
    bits = raw.to(tl.uint32, bitcast=True)
    exp = ((bits + 0x7fffff) >> 23) & 255
    inv = ((254 - exp) << 23).to(tl.float32, bitcast=True)
    quant = (blocks * inv[:, None]).to(tl.float8e4nv).to(tl.uint8, bitcast=True)
    quant = tl.reshape(quant, (512,))
    tl.store(data + d, quant, d < 448)
    g = tl.arange(0, 8)
    tl.store(scales + g, tl.where(g == 7, 0, exp).to(tl.uint8))

    # RoPE uses the FP32 normalized values, stored as BF16 pairs.
    pairs = tl.arange(0, 32)
    ev = tl.gather(x, 448 + 2 * pairs, axis=0)
    od = tl.gather(x, 449 + 2 * pairs, axis=0)
    pos = (position // R) * R
    cosine = tl.load(cs + pos * CS_STRIDE + pairs)
    sine = tl.load(cs + pos * CS_STRIDE + 32 + pairs)
    real = (ev * cosine - od * sine).to(tl.bfloat16)
    imag = (od * cosine + ev * sine).to(tl.bfloat16)
    rope = (data + 448).to(tl.pointer_type(tl.bfloat16))
    tl.store(rope + pairs * 2, real)
    tl.store(rope + pairs * 2 + 1, imag)


@triton.jit
def _c4(state, S0: tl.constexpr, S1: tl.constexpr, rows, pos, slots, table,
        TABLE_STRIDE: tl.constexpr, STATE_PAGE: tl.constexpr, w, eps, cs,
        CS_STRIDE: tl.constexpr, out, out_slots, PAGE: tl.constexpr,
        PAGE_STRIDE: tl.constexpr):
    t = tl.program_id(0)
    position = tl.load(pos + t)
    slot = tl.load(slots + t)
    dest = tl.load(out_slots + t)
    if slot < 0 or dest < 0 or (position + 1) % 4 != 0:
        return
    row = tl.load(rows + t)
    r = tl.arange(0, 8)
    d = tl.arange(0, 512)
    p = position - 7 + r
    page = tl.load(table + row * TABLE_STRIDE + p // STATE_PAGE, p >= 0, 0)
    base = (page.to(tl.int64) * S0 + (p % STATE_PAGE) * S1
            + (r // 4) * 512)
    score = tl.load(state + base[:, None] + 1024 + d[None, :],
                    p[:, None] >= 0, -float('inf'))
    kv = tl.load(state + base[:, None] + d[None, :], p[:, None] >= 0, 0)
    weights = tl.softmax(score, 0)
    x = tl.sum(weights * kv, 0)
    _store(x, t, position, dest, out, w, eps, cs, CS_STRIDE, PAGE, PAGE_STRIDE, 4)


@triton.jit
def _c128_compress(state, S0: tl.constexpr, S1: tl.constexpr, rows, pos, slots,
                   table, TABLE_STRIDE: tl.constexpr, STATE_PAGE: tl.constexpr,
                   scratch):
    t = tl.program_id(0)
    split = tl.program_id(1)
    position = tl.load(pos + t)
    slot = tl.load(slots + t)
    if slot < 0 or (position + 1) % 128 != 0:
        return
    row = tl.load(rows + t)
    r = tl.arange(0, 128)
    d = split * 32 + tl.arange(0, 32)
    p = position - 127 + r
    page = tl.load(table + row * TABLE_STRIDE + p // STATE_PAGE)
    base = page.to(tl.int64) * S0 + (p % STATE_PAGE) * S1
    score = tl.load(state + base[:, None] + 512 + d[None, :])
    kv = tl.load(state + base[:, None] + d[None, :])
    x = tl.sum(tl.softmax(score, 0) * kv, 0)
    tl.store(scratch + t * 512 + d, x)


@triton.jit
def _c128_store(scratch, pos, slots, out_slots, out, w, eps, cs,
                CS_STRIDE: tl.constexpr, PAGE: tl.constexpr, PAGE_STRIDE: tl.constexpr):
    t = tl.program_id(0)
    position = tl.load(pos + t)
    slot = tl.load(slots + t)
    dest = tl.load(out_slots + t)
    if slot < 0 or dest < 0 or (position + 1) % 128 != 0:
        return
    d = tl.arange(0, 512)
    x = tl.load(scratch + t * 512 + d)
    _store(x, t, position, dest, out, w, eps, cs, CS_STRIDE, PAGE, PAGE_STRIDE, 128)


def compress_norm_rope_store_triton_main(
    state_cache, num_actual, token_to_req_indices, positions, slot_mapping,
    block_table, block_size, state_width, cos_sin_cache, kv_cache,
    k_cache_metadata, pdl_kwargs, head_dim, rope_head_dim, compress_ratio,
    overlap, use_fp4_cache, rms_norm_weight, rms_norm_eps, quant_block,
    token_stride, scale_dim, compress_scratch=None,
):
    if (head_dim, rope_head_dim, quant_block, token_stride, scale_dim) != (512, 64, 64, 576, 8):
        raise ValueError('unsupported main attention cache layout')
    if use_fp4_cache or compress_ratio not in (4, 128) or overlap != (compress_ratio == 4):
        raise ValueError('unsupported compressor configuration')
    if state_width != (1024 if compress_ratio == 4 else 512):
        raise ValueError('unsupported compressor state width')
    if num_actual == 0:
        return
    common = (state_cache, state_cache.stride(0), state_cache.stride(1),
              token_to_req_indices, positions, slot_mapping, block_table,
              block_table.stride(0), block_size)
    if compress_ratio == 4:
        _c4[(num_actual,)](*common, rms_norm_weight, rms_norm_eps, cos_sin_cache,
                            cos_sin_cache.stride(0), kv_cache, k_cache_metadata.slot_mapping,
                            kv_cache.shape[1], kv_cache.stride(0), num_warps=8,
                            enable_fp_fusion=False)
    else:
        if compress_scratch is None:
            compress_scratch = torch.empty((num_actual, 512), dtype=torch.float32,
                                           device=state_cache.device)
        elif compress_scratch.shape != (num_actual, 512):
            raise ValueError('C128 scratch must have shape [num_actual, 512]')
        _c128_compress[(num_actual, 16)](*common, compress_scratch, num_warps=4,
                                        enable_fp_fusion=False)
        _c128_store[(num_actual,)](compress_scratch, positions, slot_mapping,
                                    k_cache_metadata.slot_mapping, kv_cache, rms_norm_weight,
                                    rms_norm_eps, cos_sin_cache, cos_sin_cache.stride(0),
                                    kv_cache.shape[1], kv_cache.stride(0), num_warps=1,
                                    enable_fp_fusion=False)
