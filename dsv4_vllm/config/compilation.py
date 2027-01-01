"""CompilationConfig mirroring `vllm/config/compilation.py` (CUDA Graph buckets & overlap)."""

from __future__ import annotations

from dataclasses import dataclass

DEFAULT_CAPTURE_SIZES: tuple[int, ...] = (
    1,
    2,
    4,
    8,
    16,
    24,
    32,
    40,
    48,
    56,
    64,
    72,
    80,
    88,
    96,
    104,
    112,
    120,
    128,
)


def decode_capture_sizes(
    capture_sizes: tuple[int, ...], max_requests: int, max_tokens: int,
    dspark_candidates: int, dspark_max_batch: int,
) -> tuple[int, ...]:
    """Plan the same verification buckets on the CPU scheduler and GPU runner."""
    sizes = set(capture_sizes)
    limit = min(max_requests, max_tokens)
    if dspark_candidates > 0 and dspark_max_batch > 0:
        stride = dspark_candidates + 1
        sizes.update(stride * b for b in (1, 2, 4, 8, 16, dspark_max_batch)
                     if b <= dspark_max_batch)
    return tuple(sorted(s for s in sizes if 1 <= s <= limit)) or (1,)


@dataclass
class CompilationConfig:
    """Decode CUDA Graph capture sizes and stream-overlap thresholds."""

    use_cudagraph: bool = True
    cudagraph_capture_sizes: tuple[int, ...] = DEFAULT_CAPTURE_SIZES
    c4_aux_streams: bool = True
    c4_aux_max_rows: int = 1024
    parallel_shared_experts: bool = True
    shared_max_rows: int = 256
    fuse_c4_page_indices: bool = True
    c4_max_rows: int = 128
    group_ep_all_gather: bool = True
    ep_gather_max_rows: int = 256
