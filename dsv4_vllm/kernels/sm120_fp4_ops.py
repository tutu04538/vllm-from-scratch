"""Build/load SM120 native FP8 x MXFP4 W4A8 MoE CUDA extension (`sm_120a`)."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from torch.utils.cpp_extension import load


@lru_cache(None)
def sm120_fp4_ops():
    src = Path(__file__).resolve().parents[1] / "csrc_sm120_w4a8" / "sm120_mxfp4_w4a8.cu"
    return load(
        name="dsv4_sm120_w4a8_ops",
        sources=[str(src)],
        extra_cflags=["-O3"],
        extra_cuda_cflags=[
            "-O3",
            "-gencode=arch=compute_120a,code=sm_120a",
            "--use_fast_math",
        ],
        with_cuda=True,
        verbose=False,
    )
