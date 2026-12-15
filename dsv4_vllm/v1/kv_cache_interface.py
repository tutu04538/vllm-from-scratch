"""KVCacheSpec & KVCacheGroupSpec mirroring `vllm/v1/kv_cache_interface.py`.

Every hybrid cache component in DeepSeek-V4 (SWA-128, C4/C128 compressed MLA KV + Indexer,
and C4/C128 compressor sliding-window states) declares a `KVCacheSpec`, enabling all 5
hybrid groups to share a single unified physical `BlockPool` via equal-byte page aliasing.
"""

from __future__ import annotations

from dataclasses import dataclass

SWA_BLOCK_SIZE = 64
SWA_WINDOW = 128
FULL_HISTORY_BLOCK_SIZE = 256
C4_STATE_BLOCK_SIZE = 4
C4_STATE_WINDOW = 8
C128_STATE_BLOCK_SIZE = 8
C128_STATE_WINDOW = 128

MAIN_PAGE_BYTES = SWA_BLOCK_SIZE * 584  # 37,376 B (exact [64, 584] fp8_ds_mla page)
AUX_PAGE_BYTES = 64 * 132               #  8,448 B (exact [64, 132] indexer page)
C128_KV_PAGE_BYTES = 2 * 584            #  1,168 B (exact [2, 584] C128 KV page)


@dataclass(frozen=True)
class KVCacheSpec:
    """Base KV cache specification for a single attention or state layer."""

    block_size: int
    page_size_bytes: int


@dataclass(frozen=True)
class FullAttentionSpec(KVCacheSpec):
    """Full-history attention KV specification (no sliding-window eviction)."""

    num_kv_heads: int = 1
    head_size: int = 512


@dataclass(frozen=True)
class MLAAttentionSpec(FullAttentionSpec):
    """DeepSeek-V4 compressed MLA + Indexer KV cache spec."""

    compress_ratio: int = 4
    state_content_bytes: int = 584


@dataclass(frozen=True)
class SlidingWindowSpec(KVCacheSpec):
    """Sliding-window KV or compressor-state cache spec."""

    sliding_window: int = SWA_WINDOW
    num_kv_heads: int = 1
    head_size: int = 512


@dataclass(frozen=True)
class SlidingWindowMLASpec(SlidingWindowSpec):
    """DeepSeek-V4 SWA / Compressor sliding-window spec (mirrors vLLM `SlidingWindowMLASpec`)."""

    compress_ratio: int = 0


@dataclass(frozen=True)
class KVCacheGroupSpec:
    """Group of layers sharing one `SingleTypeKVCacheManager` and block table."""

    name: str
    layer_names: tuple[str, ...]
    kv_cache_spec: KVCacheSpec


@dataclass(frozen=True)
class KVCacheConfig:
    """Unified physical KV pool configuration across all hybrid KV cache groups."""

    num_blocks: int
    kv_cache_groups: tuple[KVCacheGroupSpec, ...]
    bytes_per_block: int
    n_main_planes: int
    n_aux_planes: int
    n_c128_kv_planes: int
    swa_split_idx: int


def build_deepseek_v4_kv_cache_groups(
    compress_ratios: list[int],
) -> tuple[tuple[KVCacheGroupSpec, ...], int, int, int, int, int]:
    """Construct the 5 hybrid `KVCacheGroupSpec`s sharing one unified `BlockPool`."""
    num_layers = len(compress_ratios)
    split_idx = (num_layers + 1) // 2
    swa_lo_names = tuple(f"layers.{i}.swa" for i in range(split_idx))
    swa_hi_names = tuple(f"layers.{i}.swa" for i in range(split_idx, num_layers))
    c4_names = tuple(f"layers.{i}.c4" for i, r in enumerate(compress_ratios) if r == 4)
    c128_names = tuple(f"layers.{i}.c128" for i, r in enumerate(compress_ratios) if r == 128)
    history_names = c4_names + c128_names

    n_main = max(len(swa_lo_names), len(swa_hi_names), len(c4_names), len(c128_names), 1)
    n_aux = len(c4_names)
    n_c128_kv = len(c128_names)
    bytes_per_block = (
        n_main * MAIN_PAGE_BYTES
        + n_aux * AUX_PAGE_BYTES
        + n_c128_kv * C128_KV_PAGE_BYTES
    )

    groups = (
        KVCacheGroupSpec(
            name="swa_lo",
            layer_names=swa_lo_names,
            kv_cache_spec=SlidingWindowMLASpec(
                block_size=SWA_BLOCK_SIZE,
                page_size_bytes=MAIN_PAGE_BYTES,
                sliding_window=SWA_WINDOW,
                compress_ratio=0,
            ),
        ),
        KVCacheGroupSpec(
            name="swa_hi",
            layer_names=swa_hi_names,
            kv_cache_spec=SlidingWindowMLASpec(
                block_size=SWA_BLOCK_SIZE,
                page_size_bytes=MAIN_PAGE_BYTES,
                sliding_window=SWA_WINDOW,
                compress_ratio=0,
            ),
        ),
        KVCacheGroupSpec(
            name="full_history",
            layer_names=history_names,
            kv_cache_spec=MLAAttentionSpec(
                block_size=FULL_HISTORY_BLOCK_SIZE,
                page_size_bytes=MAIN_PAGE_BYTES,
                compress_ratio=4,
            ),
        ),
        KVCacheGroupSpec(
            name="c4_state",
            layer_names=c4_names,
            kv_cache_spec=SlidingWindowMLASpec(
                block_size=C4_STATE_BLOCK_SIZE,
                page_size_bytes=MAIN_PAGE_BYTES,
                sliding_window=C4_STATE_WINDOW,
                compress_ratio=4,
            ),
        ),
        KVCacheGroupSpec(
            name="c128_state",
            layer_names=c128_names,
            kv_cache_spec=SlidingWindowMLASpec(
                block_size=C128_STATE_BLOCK_SIZE,
                page_size_bytes=MAIN_PAGE_BYTES,
                sliding_window=C128_STATE_WINDOW,
                compress_ratio=128,
            ),
        ),
    )
    return groups, bytes_per_block, n_main, n_aux, n_c128_kv, split_idx
