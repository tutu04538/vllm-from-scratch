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
