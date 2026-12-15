"""Build/load the repository-owned SM120 CUDA operators in a private torch namespace.

Source lives under `dsv4_vllm/csrc/` (Marlin MXFP4 repack & grouped GEMM,
topk_softplus_sqrt router, moe_align_block_size, moe_sum, silu_and_mul_with_clamp,
per_token_group_fp8_quant_packed, fused_deepseek_v4_qnorm_rope_kv_rope_quant_insert).
"""

from functools import lru_cache
from pathlib import Path

import torch
from torch.utils.cpp_extension import load


@lru_cache(None)
def native_ops():
    # dsv4_vllm/model_executor/models/deepseek_v4/kernels/native.py -> parents[4] == dsv4_vllm/
    root = Path(__file__).resolve().parents[1] / "csrc"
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
