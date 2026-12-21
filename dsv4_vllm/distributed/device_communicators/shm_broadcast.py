"""Lock-free POSIX Shared Memory ring-buffer broadcast queue.

1:1 architectural mirror of `vllm/distributed/device_communicators/shm_broadcast.py`:
- `ShmRingBuffer`: single-writer, multi-reader ring buffer over `multiprocessing.shared_memory`.
  Metadata layout per slot: `[written_flag, reader0_flag, ..., readerN_flag]`.
  State transitions use acquire/release `memory_fence()` so readers never observe partial writes.
- `SpinCondition`: busy-spins with `os.sched_yield()` for `busy_loop_s` after recent traffic
  (~15-40 us latency), then parks on a ZMQ `CONFLATE` SUB socket + inproc cancel socket so idle
  workers use 0% CPU and shut down cleanly.
- `MessageQueue`: combines `ShmRingBuffer` (fast path for payloads < `max_chunk_bytes`) with
  a ZMQ XPUB/SUB overflow path for oversized objects, and exports a picklable `Handle`.
"""

from __future__ import annotations

import os
import pickle
import shutil
import tempfile
import threading
import time
import uuid
from contextlib import contextmanager
from dataclasses import dataclass, field
from multiprocessing import resource_tracker, shared_memory
from unittest.mock import patch
from typing import Any

import zmq

_memory_fence_lock = threading.Lock()
SHM_READER_RECHECK_INTERVAL_MS = 5000


def memory_fence() -> None:
    """Sequentially consistent memory barrier for lock-free SHM flags."""
    with _memory_fence_lock:
        pass


def _sched_yield() -> None:
    if hasattr(os, "sched_yield"):
        os.sched_yield()
    else:
        time.sleep(0)


def _get_open_zmq_ipc_path() -> str:
    return f"ipc://{tempfile.gettempdir()}/dsv4_vllm_mq_{uuid.uuid4().hex}"


def _get_open_zmq_inproc_path() -> str:
    return f"inproc://dsv4_vllm_cancel_{uuid.uuid4().hex}"


def _check_shm_free_space(required_bytes: int) -> None:
    shm_path = "/dev/shm"
    if not os.path.isdir(shm_path):
        return
    free_bytes = shutil.disk_usage(shm_path).free
    if required_bytes > free_bytes:
        mib = 1 << 20
        raise RuntimeError(
            f"Insufficient space in {shm_path}: {required_bytes / mib:.0f} MiB "
            f"required, {free_bytes / mib:.0f} MiB free."
        )


class SpinCondition:
    """Hybrid spin-then-park wakeup primitive (mirroring vLLM `SpinCondition`)."""

    def __init__(
        self,
        is_reader: bool,
        context: zmq.Context,
        notify_address: str,
        busy_loop_s: float = 1.0,
    ) -> None:
        self.is_reader = is_reader
        if is_reader:
            self.last_read = time.monotonic()
            self.busy_loop_s = busy_loop_s

            self.local_notify_socket: zmq.Socket | None = context.socket(zmq.SUB)
            self.local_notify_socket.setsockopt(zmq.CONFLATE, 1)
            self.local_notify_socket.setsockopt(zmq.LINGER, 0)
            self.local_notify_socket.setsockopt_string(zmq.SUBSCRIBE, "")
            self.local_notify_socket.connect(notify_address)

            cancel_path = _get_open_zmq_inproc_path()
            self.write_cancel_socket: zmq.Socket | None = context.socket(zmq.PAIR)
            self.write_cancel_socket.setsockopt(zmq.LINGER, 0)
            self.write_cancel_socket.bind(cancel_path)
            self.read_cancel_socket: zmq.Socket | None = context.socket(zmq.PAIR)
            self.read_cancel_socket.setsockopt(zmq.LINGER, 0)
            self.read_cancel_socket.connect(cancel_path)

            self.poller: zmq.Poller | None = zmq.Poller()
            self.poller.register(self.read_cancel_socket, zmq.POLLIN)
            self.poller.register(self.local_notify_socket, zmq.POLLIN)
        else:
            self.local_notify_socket = context.socket(zmq.PUB)
            self.local_notify_socket.setsockopt(zmq.SNDHWM, 1)
            self.local_notify_socket.setsockopt(zmq.LINGER, 0)
            self.local_notify_socket.bind(notify_address)
            self.last_read = 0.0
            self.busy_loop_s = 0.0
            self.write_cancel_socket = None
            self.read_cancel_socket = None
            self.poller = None

    def record_read(self) -> None:
        self.last_read = time.monotonic()

    def cancel(self) -> None:
        if self.is_reader and self.write_cancel_socket is not None:
            try:
                self.write_cancel_socket.send(b"\x00", flags=zmq.NOBLOCK)
            except zmq.ZMQError:
                pass

    def wait(self, timeout_ms: int | None = None) -> None:
        assert self.is_reader
        if time.monotonic() <= self.last_read + self.busy_loop_s:
            _sched_yield()
            return
        assert self.poller is not None and self.local_notify_socket is not None
        events = dict(self.poller.poll(timeout=timeout_ms))
        if self.local_notify_socket in events:
            try:
                self.local_notify_socket.recv(flags=zmq.NOBLOCK, copy=False)
            except zmq.Again:
                pass

    def notify(self) -> None:
        assert not self.is_reader
        if self.local_notify_socket is not None:
            try:
                self.local_notify_socket.send(b"\x00", flags=zmq.NOBLOCK)
            except zmq.Again:
                pass

    def close(self) -> None:
        for sock in (
            self.local_notify_socket,
            self.read_cancel_socket,
            self.write_cancel_socket,
        ):
            if sock is not None:
                try:
                    sock.close(linger=0)
                except Exception:
                    pass
        self.local_notify_socket = None
        self.read_cancel_socket = None
        self.write_cancel_socket = None


class ShmRingBuffer:
    """Single-writer, N-reader lock-free shared memory ring buffer."""

    def __init__(
        self,
        n_reader: int,
        max_chunk_bytes: int,
        max_chunks: int,
        name: str | None = None,
    ) -> None:
        self.n_reader = n_reader
        self.metadata_size = 1 + n_reader
        self.max_chunk_bytes = max_chunk_bytes
        self.max_chunks = max_chunks
        self.total_bytes_of_buffer = (
            self.max_chunk_bytes + self.metadata_size
        ) * self.max_chunks
        self.data_offset = 0
        self.metadata_offset = self.max_chunk_bytes * self.max_chunks
        self._closed = False

        if name is None:
            self.is_creator = True
            _check_shm_free_space(self.total_bytes_of_buffer)
            self.shared_memory = shared_memory.SharedMemory(
                create=True, size=self.total_bytes_of_buffer
            )
            assert self.shared_memory.buf is not None
            self.shared_memory.buf[self.metadata_offset :] = bytes(
                self.metadata_size * self.max_chunks
            )
        else:
            self.is_creator = False
            # Avoid registering non-owned SHM with resource_tracker (vLLM pattern).
            with patch.object(resource_tracker, "register", lambda *a, **kw: None):
                self.shared_memory = shared_memory.SharedMemory(name=name)

    def handle(self) -> tuple[int, int, int, str]:
        return (
            self.n_reader,
            self.max_chunk_bytes,
            self.max_chunks,
            self.shared_memory.name,
        )

    def get_metadata(self, current_idx: int) -> memoryview:
        assert self.shared_memory.buf is not None
        start = self.metadata_offset + current_idx * self.metadata_size
        return self.shared_memory.buf[start : start + self.metadata_size]

    def get_data(self, current_idx: int) -> memoryview:
        assert self.shared_memory.buf is not None
        start = self.data_offset + current_idx * self.max_chunk_bytes
        return self.shared_memory.buf[start : start + self.max_chunk_bytes]

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        try:
            self.shared_memory.close()
        except Exception:
            pass
        if self.is_creator:
            try:
                self.shared_memory.unlink()
            except FileNotFoundError:
                pass
            except Exception:
                pass

    def __del__(self) -> None:
        self.close()


@dataclass
class Handle:
    local_reader_ranks: list[int] = field(default_factory=list)
    buffer_handle: tuple[int, int, int, str] | None = None
    local_subscribe_addr: str | None = None
    local_notify_addr: str | None = None


class MessageQueue:
    """Single-writer, multi-reader IPC broadcast queue over POSIX SHM + ZMQ overflow."""

    def __init__(
        self,
        n_reader: int,
        n_local_reader: int,
        local_reader_ranks: list[int] | None = None,
        max_chunk_bytes: int = 1024 * 1024 * 8,
        max_chunks: int = 16,
    ) -> None:
        if local_reader_ranks is None:
            local_reader_ranks = list(range(n_local_reader))
        else:
            assert len(local_reader_ranks) == n_local_reader
        assert n_reader == n_local_reader, "Only local SHM readers supported"

        self.n_local_reader = n_local_reader
        self.shutting_down = False
        self._shutdown_lock = threading.Lock()
        self._context = zmq.Context()

        if n_local_reader > 0:
            self.buffer: ShmRingBuffer | None = ShmRingBuffer(
                n_local_reader, max_chunk_bytes, max_chunks
            )
            self.local_socket: zmq.Socket | None = self._context.socket(zmq.XPUB)
            self.local_socket.setsockopt(zmq.XPUB_VERBOSE, True)
            self.local_socket.setsockopt(zmq.LINGER, 0)
            local_subscribe_addr = _get_open_zmq_ipc_path()
            self.local_socket.bind(local_subscribe_addr)

            self.current_idx = 0
            local_notify_addr = _get_open_zmq_ipc_path()
            self._spin_condition: SpinCondition | None = SpinCondition(
                is_reader=False,
                context=self._context,
                notify_address=local_notify_addr,
            )
        else:
            self.buffer = None
            local_subscribe_addr = None
            self.local_socket = None
            self.current_idx = -1
            local_notify_addr = None
            self._spin_condition = None

        self._is_writer = True
        self._is_local_reader = False
        self.local_reader_rank = -1
        self._ipc_paths = [
            p[len("ipc://") :]
            for p in (local_subscribe_addr, local_notify_addr)
            if p is not None and p.startswith("ipc://")
        ]
        self.handle = Handle(
            local_reader_ranks=local_reader_ranks,
            buffer_handle=self.buffer.handle() if self.buffer is not None else None,
            local_subscribe_addr=local_subscribe_addr,
            local_notify_addr=local_notify_addr,
        )

    def export_handle(self) -> Handle:
        return self.handle

    @staticmethod
    def create_from_handle(handle: Handle, rank: int) -> "MessageQueue":
        self = MessageQueue.__new__(MessageQueue)
        self.handle = handle
        self._is_writer = False
        self.shutting_down = False
        self._shutdown_lock = threading.Lock()
        self._context = zmq.Context()
        self._ipc_paths = []
        self.n_local_reader = len(handle.local_reader_ranks)

        assert rank in handle.local_reader_ranks, (
            f"rank {rank} not in local_reader_ranks {handle.local_reader_ranks}"
        )
        self._is_local_reader = True
        self.local_reader_rank = handle.local_reader_ranks.index(rank)
        assert handle.buffer_handle is not None
        self.buffer = ShmRingBuffer(*handle.buffer_handle)
        self.current_idx = 0

        self.local_socket = self._context.socket(zmq.SUB)
        self.local_socket.setsockopt(zmq.LINGER, 0)
        self.local_socket.setsockopt_string(zmq.SUBSCRIBE, "")
        assert handle.local_subscribe_addr is not None
        self.local_socket.connect(handle.local_subscribe_addr)

        assert handle.local_notify_addr is not None
        self._spin_condition = SpinCondition(
            is_reader=True,
            context=self._context,
            notify_address=handle.local_notify_addr,
        )
        return self

    def wait_until_ready(self) -> None:
        if self._is_writer:
            assert self.local_socket is not None
            for _ in range(self.n_local_reader):
                self.local_socket.recv()
            self.local_socket.send(b"READY")
        else:
            assert self.local_socket is not None
            msg = self.local_socket.recv()
            assert msg == b"READY", f"Unexpected handshake payload: {msg!r}"

    @contextmanager
    def acquire_write(self, timeout: float | None = None):
        assert self._is_writer and self.buffer is not None
        start_time = time.monotonic()
        while True:
            if self.shutting_down:
                raise RuntimeError("MessageQueue is shutting down")
            with self.buffer.get_metadata(self.current_idx) as meta:
                memory_fence()
                written = meta[0]
                all_read = all(meta[1:])
                if not written or all_read:
                    meta[0] = 0
                    memory_fence()
                    break
            elapsed = time.monotonic() - start_time
            if timeout is not None and elapsed > timeout:
                raise TimeoutError("Timed out acquiring SHM write slot")
            _sched_yield()

        with self.buffer.get_data(self.current_idx) as buf:
            yield buf

        with self.buffer.get_metadata(self.current_idx) as meta:
            for i in range(1, self.buffer.metadata_size):
                meta[i] = 0
            memory_fence()
            meta[0] = 1
            memory_fence()

        self.current_idx = (self.current_idx + 1) % self.buffer.max_chunks
        if self._spin_condition is not None:
            self._spin_condition.notify()

    @contextmanager
    def acquire_read(
        self, timeout: float | None = None, cancel: threading.Event | None = None
    ):
        assert self._is_local_reader and self.buffer is not None
        start_time = time.monotonic()
        reader_slot = self.local_reader_rank + 1
        while True:
            if self.shutting_down or (cancel is not None and cancel.is_set()):
                raise RuntimeError("MessageQueue read cancelled/shutting down")
            with self.buffer.get_metadata(self.current_idx) as meta:
                memory_fence()
                if meta[0] == 1 and meta[reader_slot] == 0:
                    break
            elapsed = time.monotonic() - start_time
            if timeout is not None and elapsed > timeout:
                raise TimeoutError("Timed out acquiring SHM read slot")
            wait_ms = SHM_READER_RECHECK_INTERVAL_MS
            if timeout is not None:
                rem_ms = max(1, int((timeout - elapsed) * 1000))
                wait_ms = min(wait_ms, rem_ms)
            if self._spin_condition is not None:
                self._spin_condition.wait(timeout_ms=wait_ms)
            else:
                _sched_yield()

        if self._spin_condition is not None:
            self._spin_condition.record_read()
        with self.buffer.get_data(self.current_idx) as buf:
            yield buf

        with self.buffer.get_metadata(self.current_idx) as meta:
            memory_fence()
            meta[reader_slot] = 1
            memory_fence()
        self.current_idx = (self.current_idx + 1) % self.buffer.max_chunks

    def enqueue(self, obj: Any, timeout: float | None = None) -> None:
        assert self._is_writer and self.buffer is not None
        serialized = pickle.dumps(obj, protocol=pickle.HIGHEST_PROTOCOL)
        payload_len = len(serialized)
        if payload_len + 9 <= self.buffer.max_chunk_bytes:
            with self.acquire_write(timeout=timeout) as buf:
                buf[0] = 0
                buf[1:9] = payload_len.to_bytes(8, "big")
                buf[9 : 9 + payload_len] = serialized
        else:
            with self.acquire_write(timeout=timeout) as buf:
                buf[0] = 1
            assert self.local_socket is not None
            self.local_socket.send(serialized)

    def dequeue(
        self,
        timeout: float | None = None,
        cancel: threading.Event | None = None,
        indefinite: bool = False,
    ) -> Any:
        assert self._is_local_reader
        effective_timeout = None if indefinite else timeout
        with self.acquire_read(timeout=effective_timeout, cancel=cancel) as buf:
            overflow = buf[0]
            if not overflow:
                payload_len = int.from_bytes(buf[1:9], "big")
                data = bytes(buf[9 : 9 + payload_len])
            else:
                data = None
        if data is None:
            assert self.local_socket is not None
            data = self.local_socket.recv()
        return pickle.loads(data)

    def shutdown(self) -> None:
        with self._shutdown_lock:
            if self.shutting_down:
                return
            self.shutting_down = True
            sc = self._spin_condition
            self._spin_condition = None
            if sc is not None:
                if self._is_local_reader:
                    sc.cancel()
                sc.close()
            sock = self.local_socket
            self.local_socket = None
            if sock is not None:
                try:
                    sock.close(linger=0)
                except Exception:
                    pass
            buf = self.buffer
            self.buffer = None
            if buf is not None:
                buf.close()
            if self._is_writer:
                for path in self._ipc_paths:
                    try:
                        os.unlink(path)
                    except FileNotFoundError:
                        pass
                    except Exception:
                        pass
            try:
                self._context.term()
            except Exception:
                pass
