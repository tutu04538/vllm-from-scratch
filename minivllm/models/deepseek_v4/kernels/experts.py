"""MXFP4 group-32 repack, grouped Marlin and FP32 sqrt-softplus routing."""

import torch

from .native import native_ops

# Exponent=2, mantissa=1, signed, finite-only, no NaN (see core/scalar_type.hpp).
MXFP4 = 2 | (1 << 8) | (1 << 16) | (1 << 49)


def pack(matrix, scales):
    n, half_k = matrix.shape
    perm = torch.empty(0, dtype=torch.int32, device=matrix.device)
    packed = native_ops().gptq_marlin_repack(
        matrix.view(torch.int32).T.contiguous(), perm, half_k * 2, n, 4, False
    )
    byte = scales.view(torch.uint8).T.contiguous()
    perm64 = [i + 8 * j for i in range(8) for j in range(8)]
    byte = byte.reshape(-1, 64)[:, perm64].reshape(-1, 4)[:, [0, 2, 1, 3]]
    return packed, byte.reshape(-1, n).contiguous().view(torch.float8_e8m0fnu)


def route(logits, ids, table, bias, k, factor):
    weights = torch.empty((len(logits), k), device=logits.device, dtype=torch.float32)
    selected = torch.empty_like(weights, dtype=torch.int32)
    native_ops().topk_softplus_sqrt(
        weights,
        selected,
        torch.empty_like(selected),
        logits,
        True,
        factor,
        bias,
        ids.to(table.dtype) if table is not None else None,
        table,
        None,
    )
    return weights, selected


def gemm(x, weight, scale, workspace, alignment, gates, block_size, topk, weighted, n):
    ids, experts, padded = alignment
    return native_ops().moe_wna16_marlin_gemm(
        x,
        None,
        weight,
        None,
        scale,
        None,
        None,
        None,
        None,
        None,
        workspace,
        ids,
        experts,
        padded,
        gates,
        block_size,
        topk,
        weighted,
        MXFP4,
        x.size(0),
        n,
        x.size(1),
        True,
        False,
        True,
        False,
        -1,
        -1,
        -1,
    )


def align(ids, count, tile, ownership):
    size = ids.numel() + count * (tile - 1)
    size = min(size, ids.numel() * tile)

    def buf(n):
        return torch.empty(n, device=ids.device, dtype=torch.int32)

    indices, experts, padded = buf(size), buf((size + tile - 1) // tile), buf(1)
    native_ops().moe_align_block_size(
        ids, count, tile, indices, experts, padded, ownership
    )
    return indices, experts, padded


def run(x, packed, gates, ids, count, ownership, workspace, limit, first_expert=None):
    if not len(x):
        return torch.empty_like(x)
    w13, w2, s13, s2 = packed
    k = ids.size(1)
    tile = next((t for t in (8, 16, 32, 48) if ids.numel() / count < t * 0.9), 64)
    if first_expert is None:
        alignment = align(ids, count, tile, ownership)
    else:
        from .dispatch import align_local

        alignment = align_local(ids, tile, first_expert, len(w13))
    width = w2.size(1) * 16
    gate_up = gemm(x, w13, s13, workspace, alignment, gates, tile, k, False, 2 * width)
    activation = x.new_empty((len(x) * k, width))
    native_ops().silu_and_mul_with_clamp(activation, gate_up, limit, 1.0, 0.0)
    products = gemm(
        activation, w2, s2, workspace, alignment, gates, tile, 1, True, x.size(1)
    ).view(len(x), k, -1)
    if ownership is None:
        return products.sum(1)
    output = torch.empty_like(x)
    native_ops().moe_sum(products, output, ids, ownership)
    return output
