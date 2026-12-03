"""UE8M0 layouts and DeepGEMM calls for block-quantized SM120 projections."""

import math

import deep_gemm
import torch

from .native import native_ops


def get_tma_aligned_size(n, element_size):
    align = 16 // element_size
    return (n + align - 1) // align * align


def weight_layout(weight, scales, groups=None):
    group_count = groups or 1
    w = weight.reshape(group_count, -1, weight.shape[-1])
    g, n, k = w.shape
    scale = scales.view(torch.float8_e8m0fnu).float().reshape(g, n // 128, k // 128)
    packed = deep_gemm.transform_sf_into_required_layout(
        scale, n, k, (1, 128, 128), g, False
    )
    return (w, packed) if groups else (w[0], packed[0])


def activate(x):
    x = x.contiguous()
    m, k = x.shape
    q = torch.empty_like(x, dtype=torch.float8_e4m3fn)
    scales = torch.empty_strided(
        (m, (k // 128 + 3) // 4),
        (1, (m + 3) // 4 * 4),
        device=x.device,
        dtype=torch.int32,
    )
    native_ops().per_token_group_fp8_quant_packed(
        x, q, scales, 128, 1e-10, -448.0, 448.0
    )
    return q, scales


def rope_cache(config, ratio, capacity, device):
    dim = config["qk_rope_head_dim"]
    base = config["compress_rope_theta"] if ratio else config["rope_theta"]
    yarn = config["rope_scaling"]
    original = yarn["original_max_position_embeddings"]

    def correction(rotations):
        return (
            dim * math.log(original / (rotations * 2 * math.pi)) / (2 * math.log(base))
        )

    low = max(0, math.floor(correction(yarn["beta_fast"])))
    high = min(dim - 1, math.ceil(correction(yarn["beta_slow"])))
    idx = torch.arange(dim // 2, device=device, dtype=torch.float32)
    ramp = ((idx - low) / (high - low if low != high else 0.001)).clamp(0, 1)
    freq = base ** (2 * idx / dim)
    inv = (1 / (yarn["factor"] * freq)) * ramp + (1 / freq) * (1 - ramp)
    phase = torch.outer(torch.arange(capacity, device=device, dtype=torch.float32), inv)
    return torch.cat((phase.cos(), phase.sin()), -1)
