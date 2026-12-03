"""Standalone DeepSeek V4 block and kernels for the 0731 checkpoint."""

import os

# Let PyTorch own cuBLASLt through CUDA teardown. DeepGEMM 2.6.1's
# static DeviceRuntime destructor can otherwise free a shutdown handle.
os.environ.setdefault("DG_USE_PYTORCH_CUBLASLT_HANDLE", "1")

from .block import DeepSeekV4Block

__all__ = ["DeepSeekV4Block"]
