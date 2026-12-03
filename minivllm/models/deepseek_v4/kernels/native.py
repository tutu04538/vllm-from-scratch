"""Build the repository-owned SM120 operators in a private torch namespace."""

from functools import lru_cache
from pathlib import Path

import torch
from torch.utils.cpp_extension import load


@lru_cache(None)
def native_ops():
    root = Path(__file__).resolve().parents[3] / "csrc" / "dsv4"
    sources = [root / "bindings.cpp", *sorted(root.rglob("*.cu"))]
    defines = ["-DUSE_CUDA", "-DTORCH_TARGET_VERSION=0x020B000000000000ULL"]
    load(
        name="minivllm_dsv4_sm120",
        sources=[str(p) for p in sources],
        extra_include_paths=[str(root), str(root / "libtorch_stable")],
        extra_cflags=["-O2", *defines],
        extra_cuda_cflags=[
            "-O2",
            "-static-global-template-stub=false",
            "--expt-relaxed-constexpr",
            "--extended-lambda",
            "-gencode=arch=compute_120,code=sm_120",
            *defines,
        ],
        with_cuda=True,
        is_python_module=False,
    )
    return torch.ops.minivllm_dsv4
