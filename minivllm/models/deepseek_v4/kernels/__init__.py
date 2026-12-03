"""Standalone DeepSeek V4 SM120 kernels."""

import os

# Let PyTorch own cuBLASLt through CUDA teardown. DeepGEMM 2.6.1's
# static DeviceRuntime destructor can otherwise free a shutdown handle.
os.environ.setdefault("DG_USE_PYTORCH_CUBLASLT_HANDLE", "1")
