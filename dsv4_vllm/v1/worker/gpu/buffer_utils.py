"""Pure MRV2 UVA buffers & StagedWriteTensor mirroring `vllm/v1/worker/gpu/buffer_utils.py` 1:1.

Eliminates ALL single-buffered pinned staging races under async pipelining:
- `get_accelerator_view_from_cpu_tensor`: zero-copy UVA GPU view of pinned host memory
  via `cudaHostGetDevicePointer` + DLPack (multi-GPU device-index aware, zero C++ compile).
- `UvaBufferPool`: round-robin multi-buffered UVA pool (`max_concurrency >= batch_queue_size`)
  so step T+1 CPU writes NEVER clobber in-flight step T GPU reads.
- `StagedWriteTensor` & `FusedStagedWriter`: batches scattered CPU->GPU updates (for both
  UVA-backed `all_token_ids` and 5-group hybrid `BlockTables`) into a single Triton
  `_apply_write_kernel` launch!
"""

from __future__ import annotations

import ctypes
from pathlib import Path
from collections.abc import Iterable, Sequence
from functools import partial

import numpy as np
import torch
import triton
import triton.language as tl

# Round-robin pool depth (must be >= engine batch_queue_size; 4 gives 2x margin).
_DEFAULT_MAX_CONCURRENCY = 4

# --- Zero-copy UVA view (cudaHostGetDevicePointer + DLPack, zero vllm imports) ---

_CUDART_LIB: ctypes.CDLL | None = None
_DLPACK_KEEPALIVE: list[tuple] = []


def _load_cudart() -> ctypes.CDLL:
    global _CUDART_LIB
    if _CUDART_LIB is not None:
        return _CUDART_LIB
    for name in ("libcudart.so", "libcudart.so.12", "libcudart.so.13"):
        try:
            _CUDART_LIB = ctypes.CDLL(name)
            return _CUDART_LIB
        except OSError:
            continue
    # Fallback to torch's bundled libcudart
    torch_lib_dir = Path(torch.__file__).resolve().parent / "lib"
    for p in sorted(torch_lib_dir.glob("libcudart*.so*")):
        try:
            _CUDART_LIB = ctypes.CDLL(str(p))
            return _CUDART_LIB
        except OSError:
            continue
    raise RuntimeError("Could not load libcudart for UVA mapping")


class _DLDevice(ctypes.Structure):
    _fields_ = [("device_type", ctypes.c_int), ("device_id", ctypes.c_int)]


class _DLDataType(ctypes.Structure):
    _fields_ = [("code", ctypes.c_uint8), ("bits", ctypes.c_uint8), ("lanes", ctypes.c_uint16)]


class _DLTensor(ctypes.Structure):
    _fields_ = [
        ("data", ctypes.c_void_p),
        ("device", _DLDevice),
        ("ndim", ctypes.c_int),
        ("dtype", _DLDataType),
        ("shape", ctypes.POINTER(ctypes.c_int64)),
        ("strides", ctypes.POINTER(ctypes.c_int64)),
        ("byte_offset", ctypes.c_uint64),
    ]


_DL_DELETER_TYPE = ctypes.CFUNCTYPE(None, ctypes.c_void_p)


class _DLManagedTensor(ctypes.Structure):
    _fields_ = [
        ("dl_tensor", _DLTensor),
        ("manager_ctx", ctypes.c_void_p),
        ("deleter", _DL_DELETER_TYPE),
    ]


_DL_DELETER = _DL_DELETER_TYPE(lambda _ptr: None)
_PyCapsule_New = ctypes.pythonapi.PyCapsule_New
_PyCapsule_New.restype = ctypes.py_object
_PyCapsule_New.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_void_p]

# DLPack dtype codes: 0=int, 1=uint, 2=float
_DL_CODES = {
    torch.int32: (0, 32),
    torch.int64: (0, 64),
    torch.uint8: (1, 8),
    torch.float32: (2, 32),
    torch.float64: (2, 64),
}


def get_accelerator_view_from_cpu_tensor(
    cpu_tensor: torch.Tensor, device: torch.device | None = None
) -> torch.Tensor:
    """Return a zero-copy CUDA UVA tensor aliasing pinned `cpu_tensor` on `device`."""
    assert cpu_tensor.is_pinned(), "UVA view requires a pinned CPU tensor"
    assert cpu_tensor.is_contiguous(), "UVA view requires a contiguous CPU tensor"
    dev_idx = (
        int(device.index)
        if (device is not None and device.index is not None)
        else int(torch.cuda.current_device())
    )
    torch.cuda.set_device(dev_idx)
    lib = _load_cudart()
    lib.cudaHostGetDevicePointer.argtypes = [
        ctypes.POINTER(ctypes.c_void_p),
        ctypes.c_void_p,
        ctypes.c_uint,
    ]
    lib.cudaHostGetDevicePointer.restype = ctypes.c_int
    dev_ptr = ctypes.c_void_p()
    err = lib.cudaHostGetDevicePointer(
        ctypes.byref(dev_ptr), ctypes.c_void_p(cpu_tensor.data_ptr()), 0
    )
    if err != 0:
        raise RuntimeError(f"cudaHostGetDevicePointer failed: cudaError={err}")

    code, bits = _DL_CODES[cpu_tensor.dtype]
    shape = (ctypes.c_int64 * cpu_tensor.dim())(*cpu_tensor.shape)
    mt = _DLManagedTensor()
    mt.dl_tensor = _DLTensor(
        ctypes.c_void_p(int(dev_ptr.value)),
        _DLDevice(2, dev_idx),  # kDLCUDA on exact current GPU!
        cpu_tensor.dim(),
        _DLDataType(code, bits, 1),
        shape,
        None,
        0,
    )
    mt.manager_ctx = None
    mt.deleter = _DL_DELETER
    capsule = _PyCapsule_New(
        ctypes.cast(ctypes.pointer(mt), ctypes.c_void_p), b"dltensor", None
    )

    class _UvaHolder:
        def __dlpack__(self, stream=None):
            return capsule

        def __dlpack_device__(self):
            return (2, dev_idx)

    holder = _UvaHolder()
    _DLPACK_KEEPALIVE.append((shape, mt, holder, capsule, cpu_tensor))
    return torch.from_dlpack(holder)


def async_tensor_h2d(
    data: Sequence[int] | Sequence[float], device: torch.device, dtype: torch.dtype
) -> torch.Tensor:
    """Stream-safe non-blocking H2D copy backed by PyTorch CachingHostAllocator."""
    return torch.tensor(data, dtype=dtype, device="cpu", pin_memory=True).to(
        device, non_blocking=True
    )


def async_copy_to_gpu(
    x: torch.Tensor | np.ndarray,
    out: torch.Tensor | None = None,
    device: torch.device | None = None,
) -> torch.Tensor:
    """Mirror of `vllm/v1/worker/gpu/buffer_utils.py:async_copy_to_gpu`."""
    if isinstance(x, np.ndarray):
        x = torch.from_numpy(x)
    assert x.is_cpu
    if out is None:
        assert device is not None
        out = torch.empty_like(x, device=device)
    pinned = x.pin_memory()
    return out.copy_(pinned, non_blocking=True)


class UvaBuffer:
    """Pinned CPU buffer with a zero-copy GPU UVA alias (vLLM MRV2 mirror)."""

    def __init__(
        self, size: int | Sequence[int], dtype: torch.dtype, device: torch.device
    ) -> None:
        self.cpu = torch.zeros(size, dtype=dtype, device="cpu", pin_memory=True)
        self.np = self.cpu.numpy()
        self.uva = get_accelerator_view_from_cpu_tensor(self.cpu, device=device)


class UvaBufferPool:
    """Round-robin multi-buffered UVA pool (safe for concurrent async steps)."""

    def __init__(
        self,
        size: int | Sequence[int],
        dtype: torch.dtype,
        device: torch.device,
        max_concurrency: int | None = None,
    ) -> None:
        if max_concurrency is None:
            max_concurrency = _DEFAULT_MAX_CONCURRENCY
        self.size = size
        self.dtype = dtype
        self.device = device
        self.max_concurrency = max_concurrency
        self._uva_bufs = [UvaBuffer(size, dtype, device) for _ in range(max_concurrency)]
        self._curr = 0

    def copy_to_uva(self, x: torch.Tensor | np.ndarray | Sequence) -> torch.Tensor:
        self._curr = (self._curr + 1) % self.max_concurrency
        buf = self._uva_bufs[self._curr]
        n = len(x)
        if n > 0:
            if isinstance(x, torch.Tensor):
                buf.cpu[:n].copy_(x)
            else:
                buf.np[:n] = x
        return buf.uva[:n]

    def copy_to_gpu(
        self,
        x: torch.Tensor | np.ndarray | Sequence,
        out: torch.Tensor | None = None,
    ) -> torch.Tensor:
        uva = self.copy_to_uva(x)
        return uva.clone() if out is None else out.copy_(uva, non_blocking=True)


class UvaBackedTensor:
    """CPU source-of-truth backed by a multi-buffered `UvaBufferPool`."""

    def __init__(
        self,
        size: int | Sequence[int],
        dtype: torch.dtype,
        device: torch.device,
        max_concurrency: int | None = None,
    ) -> None:
        self.dtype = dtype
        self.cpu = torch.zeros(size, dtype=dtype, device="cpu", pin_memory=False)
        self.np = self.cpu.numpy()
        self.pool = UvaBufferPool(size, dtype, device, max_concurrency=max_concurrency)
        self.gpu = self.pool.copy_to_uva(self.np)

    def copy_to_uva(self, n: int | None = None) -> torch.Tensor:
        self.gpu = self.pool.copy_to_uva(self.np[:n] if n is not None else self.np)
        return self.gpu


@triton.jit
def _load_ptr(ptr_to_ptr, elem_dtype):
    ptr = tl.load(ptr_to_ptr)
    ptr = tl.cast(ptr, tl.pointer_type(elem_dtype))
    return tl.multiple_of(ptr, 16)


@triton.jit
def _apply_write_kernel(
    output_ptr,
    output_stride,
    write_indices_ptr,
    write_starts_ptr,
    write_contents_ptr,
    write_cu_lens_ptr,
    write_group_ids_ptr,
    BLOCK_SIZE: tl.constexpr,
    MULTI_GROUP: tl.constexpr,
):
    pid = tl.program_id(0)
    row_idx = tl.load(write_indices_ptr + pid)
    start_idx = tl.load(write_starts_ptr + pid)

    cu_start = tl.load(write_cu_lens_ptr + pid - 1) if pid > 0 else 0
    cu_end = tl.load(write_cu_lens_ptr + pid)
    content_len = cu_end - cu_start

    if MULTI_GROUP:
        group_id = tl.load(write_group_ids_ptr + pid)
        row_ptr = _load_ptr(output_ptr + group_id, tl.int32)
        row_stride = tl.load(output_stride + group_id)
    else:
        row_ptr = output_ptr
        row_stride = output_stride
    row_ptr += row_idx * row_stride + start_idx

    for i in range(0, content_len, BLOCK_SIZE):
        block = i + tl.arange(0, BLOCK_SIZE)
        mask = block < content_len
        content = tl.load(write_contents_ptr + cu_start + block, mask=mask)
        tl.store(row_ptr + block, content, mask=mask)


class StagedWriteTensor:
    """MRV2 StagedWriteTensor mirroring `vllm/v1/worker/gpu/buffer_utils.py` 1:1.

    Supports both GPU-backed tensors (`BlockTables`) and UVA-backed tensors
    (`all_token_ids` with `uva_instead_of_gpu=True`, zero GPU VRAM).
    """

    def __init__(
        self,
        size: int | Sequence[int],
        dtype: torch.dtype,
        device: torch.device,
        max_concurrency: int | None = None,
        uva_instead_of_gpu: bool = False,
    ) -> None:
        if max_concurrency is None:
            max_concurrency = _DEFAULT_MAX_CONCURRENCY
        self.num_rows = size if isinstance(size, int) else size[0]
        self.dtype = dtype
        self.device = device
        self.max_concurrency = max_concurrency
        self.uva_instead_of_gpu = uva_instead_of_gpu

        if not uva_instead_of_gpu:
            self.gpu = torch.zeros(size, dtype=dtype, device=device)
            self._uva_buf: UvaBuffer | None = None
        else:
            self._uva_buf = UvaBuffer(size, dtype, device)
            self.gpu = self._uva_buf.uva

        self._staged_write_indices: list[int] = []
        self._staged_write_starts: list[int] = []
        self._staged_write_contents: list[int | float] = []
        self._staged_write_cu_lens: list[int] = []

        # Allow multiple writes per row in a single step by sizing pools to 4 * num_rows.
        pool_cap = max(64, self.num_rows * 4)
        new_pool = partial(UvaBufferPool, dtype=torch.int32, device=device, max_concurrency=max_concurrency)
        self.write_indices = new_pool(pool_cap)
        self.write_starts = new_pool(pool_cap)
        self.write_cu_lens = new_pool(pool_cap)

    def stage_write(
        self, index: int, start: int, values: Iterable[int] | Iterable[float]
    ) -> None:
        vals = list(values)
        if not vals:
            return
        self._staged_write_indices.append(index)
        self._staged_write_starts.append(start)
        self._staged_write_contents.extend(vals)
        self._staged_write_cu_lens.append(len(self._staged_write_contents))

    def stage_write_elem(self, index: int, value: int | float) -> None:
        self._staged_write_indices.append(index)
        self._staged_write_starts.append(0)
        self._staged_write_contents.append(value)
        self._staged_write_cu_lens.append(len(self._staged_write_contents))

    def apply_write(self) -> None:
        n = len(self._staged_write_indices)
        if n == 0:
            return
        indices_uva = self.write_indices.copy_to_uva(self._staged_write_indices)
        starts_uva = self.write_starts.copy_to_uva(self._staged_write_starts)
        cu_lens_uva = self.write_cu_lens.copy_to_uva(self._staged_write_cu_lens)
        write_contents = async_tensor_h2d(
            self._staged_write_contents, device=self.device, dtype=self.dtype
        )
        row_stride = self.gpu.stride(0) if self.gpu.dim() > 1 else 1
        _apply_write_kernel[(n,)](
            self.gpu,
            row_stride,
            indices_uva,
            starts_uva,
            write_contents,
            cu_lens_uva,
            None,
            BLOCK_SIZE=1024,
            MULTI_GROUP=False,
        )
        self.clear_staged_writes()

    def clear_staged_writes(self) -> None:
        self._staged_write_indices.clear()
        self._staged_write_starts.clear()
        self._staged_write_contents.clear()
        self._staged_write_cu_lens.clear()


class FusedStagedWriter:
    """Applies staged writes across all 5 hybrid KV `BlockTables` in ONE Triton kernel."""

    def __init__(
        self,
        device: torch.device,
        max_writes: int,
        max_concurrency: int | None = None,
    ) -> None:
        new_pool = partial(
            UvaBufferPool,
            dtype=torch.int32,
            device=device,
            max_concurrency=max_concurrency,
        )
        self.group_ids = new_pool(max_writes)
        self.indices = new_pool(max_writes)
        self.starts = new_pool(max_writes)
        self.cu_lens = new_pool(max_writes)
        self.device = device

    def apply(
        self,
        tensors: Sequence[StagedWriteTensor],
        output_ptrs: torch.Tensor,
        output_strides: torch.Tensor,
    ) -> None:
        group_ids: list[int] = []
        indices: list[int] = []
        starts: list[int] = []
        contents: list[int | float] = []
        cu_lens: list[int] = []

        for group_id, t in enumerate(tensors):
            n = len(t._staged_write_indices)
            if n == 0:
                continue
            group_ids.extend([group_id] * n)
            indices.extend(t._staged_write_indices)
            starts.extend(t._staged_write_starts)
            base = len(contents)
            contents.extend(t._staged_write_contents)
            cu_lens.extend(base + c for c in t._staged_write_cu_lens)

        if not group_ids:
            return

        group_ids_uva = self.group_ids.copy_to_uva(group_ids)
        indices_uva = self.indices.copy_to_uva(indices)
        starts_uva = self.starts.copy_to_uva(starts)
        cu_lens_uva = self.cu_lens.copy_to_uva(cu_lens)
        contents_gpu = async_tensor_h2d(contents, device=self.device, dtype=torch.int32)

        _apply_write_kernel[(len(group_ids),)](
            output_ptrs,
            output_strides,
            indices_uva,
            starts_uva,
            contents_gpu,
            cu_lens_uva,
            group_ids_uva,
            BLOCK_SIZE=1024,
            MULTI_GROUP=True,
        )
        for t in tensors:
            t.clear_staged_writes()
