"""Multiprocess Master-Worker Executor mirroring `vllm/v1/executor/multiproc_executor.py`.

Architecture (1:1 with vLLM 0.28.0):
- Each `DPEngineCoreProc` owns one `MultiprocExecutor` managing its `tp_size` local GPU `WorkerProc`s.
- RPC broadcast (`EngineCoreProc -> 4 TP WorkerProcs`) uses a lock-free POSIX shared memory ring
  buffer (`MessageQueue`).
- Output reply (`WorkerProc[output_rank] -> EngineCoreProc`) uses a 1-to-1 SHM `MessageQueue`.
- With `async_scheduling=True`, each `WorkerProc` spawns a background `WorkerAsyncOutputCopy`
  thread that resolves `AsyncModelRunnerOutput.get_output()` (blocking CUDA event wait + D2H
  conversion) concurrently while the `WorkerProc` main loop immediately dequeues and launches
  step N+1 on GPU!
- A death pipe guarantees worker teardown if the parent `EngineCoreProc` crashes.
"""

from __future__ import annotations

import multiprocessing
import os
import queue
import signal
import sys
import threading
import time
import traceback
from collections import deque
from concurrent.futures import Future
from dataclasses import dataclass
from enum import Enum, auto
from multiprocessing.connection import Connection
from multiprocessing.process import BaseProcess
from typing import Any, Callable, Sequence

from ...config.vllm import VllmConfig
from ...distributed.device_communicators.shm_broadcast import Handle, MessageQueue
from ..worker.gpu.async_utils import AsyncModelRunnerOutput
from .abstract import Executor


def _maybe_install_isolation_hook() -> None:
    """Propagate `benchmarks/isolated.py` `vllm` import blocking into spawned child processes."""
    if os.environ.get("DSV4_ISOLATED") != "1":
        return
    import importlib.abc

    for finder in sys.meta_path:
        if type(finder).__name__ == "NoUpstream":
            return

    class NoUpstream(importlib.abc.MetaPathFinder):
        def find_spec(self, fullname, path=None, target=None):
            if fullname.split(".", 1)[0] == "vllm":
                raise ModuleNotFoundError(
                    f"independent block validation blocked {fullname}", name=fullname
                )

    sys.meta_path.insert(0, NoUpstream())


class FutureWrapper(Future):
    """FIFO-ordered Future over SHM response queues (mirrors vLLM `FutureWrapper`)."""

    def __init__(
        self,
        futures_queue: deque["FutureWrapper"],
        get_response: Callable[[], Any],
    ) -> None:
        super().__init__()
        self._futures_queue = futures_queue
        self._get_response = get_response
        self._futures_queue.append(self)

    def _resolve_self(self) -> None:
        if self.done():
            return
        try:
            self.set_result(self._get_response())
        except BaseException as exc:
            self.set_exception(exc)

    def result(self, timeout: float | None = None) -> Any:
        while not self.done():
            head = self._futures_queue.popleft()
            head._resolve_self()
        return super().result(timeout=timeout)


@dataclass
class UnreadyWorkerProcHandle:
    proc: BaseProcess
    rank: int
    local_tp_rank: int
    ready_pipe: Connection
    death_writer: Connection


@dataclass
class WorkerProcHandle:
    proc: BaseProcess
    rank: int
    local_tp_rank: int
    death_writer: Connection
    worker_response_mq: MessageQueue

    @classmethod
    def from_unready(
        cls,
        unready: UnreadyWorkerProcHandle,
        worker_response_mq: MessageQueue,
    ) -> "WorkerProcHandle":
        return cls(
            proc=unready.proc,
            rank=unready.rank,
            local_tp_rank=unready.local_tp_rank,
            death_writer=unready.death_writer,
            worker_response_mq=worker_response_mq,
        )


class WorkerProc:
    """Isolated GPU Worker process driven by SHM `MessageQueue` RPCs."""

    READY_STR = "READY"

    class ResponseStatus(Enum):
        SUCCESS = auto()
        FAILURE = auto()

    def __init__(
        self,
        vllm_config: VllmConfig,
        *,
        local_tp_rank: int,
        global_rank: int,
        world_size: int,
        local_gpu_id: int,
        distributed_init_method: str,
        input_shm_handle: Handle,
        numa_affinity: bool = True,
        worker_cls: Any = None,
    ) -> None:
        self.local_tp_rank = local_tp_rank
        self.rank = global_rank
        self.world_size = world_size
        self.local_gpu_id = local_gpu_id

        if numa_affinity:
            from ...distributed.numa import bind_rank_to_gpu_numa
            bind_rank_to_gpu_numa(local_gpu_id)

        if worker_cls is None:
            from ..worker.gpu.worker import GPUWorker

            worker_cls = GPUWorker

        self.worker = worker_cls(
            vllm_config,
            local_rank=local_gpu_id,
            global_rank=global_rank,
            world_size=world_size,
            distributed_init_method=distributed_init_method,
            distributed=(world_size > 1),
        )
        self.worker.init_device()
        self.worker.load_model()

        self.use_async_scheduling = bool(vllm_config.scheduler_config.async_scheduling)
        self.async_output_queue: queue.Queue[Any] = queue.Queue()
        if self.use_async_scheduling:
            self._async_output_thread = threading.Thread(
                target=self.async_output_busy_loop,
                daemon=True,
                name=f"WorkerAsyncOutputCopy-{global_rank}",
            )
            self._async_output_thread.start()

        self.rpc_broadcast_mq: MessageQueue | None = MessageQueue.create_from_handle(
            input_shm_handle, local_tp_rank
        )
        self.worker_response_mq: MessageQueue | None = MessageQueue(
            1, 1, max_chunk_bytes=1024 * 1024 * 4, max_chunks=16
        )

    def enqueue_output(self, output: Any) -> None:
        if isinstance(output, AsyncModelRunnerOutput):
            try:
                output = output.get_output()
            except Exception as exc:
                traceback.print_exc()
                output = exc
        if isinstance(output, BaseException):
            payload = (WorkerProc.ResponseStatus.FAILURE, f"{type(output).__name__}: {output}")
        else:
            payload = (WorkerProc.ResponseStatus.SUCCESS, output)
        mq = self.worker_response_mq
        if mq is not None and not mq.shutting_down:
            try:
                mq.enqueue(payload)
            except (RuntimeError, AssertionError):
                pass

    def handle_output(self, output: Any) -> None:
        if self.use_async_scheduling:
            self.async_output_queue.put(output)
        else:
            self.enqueue_output(output)

    def async_output_busy_loop(self) -> None:
        """Background thread resolving `AsyncModelRunnerOutput.get_output()` off the main loop."""
        import torch

        if hasattr(self.worker, "device") and torch.cuda.is_available():
            torch.cuda.set_device(self.worker.device)
        while True:
            output = self.async_output_queue.get()
            if output is None and self.rpc_broadcast_mq is None:
                break
            self.enqueue_output(output)

    def worker_busy_loop(self) -> None:
        assert self.rpc_broadcast_mq is not None
        while True:
            method, args, kwargs, output_rank = self.rpc_broadcast_mq.dequeue(
                indefinite=True
            )
            try:
                if method == "__shutdown__":
                    if output_rank is None or self.local_tp_rank == output_rank:
                        self.handle_output(True)
                    break
                func = getattr(self.worker, method)
                output = func(*args, **kwargs)
                if output_rank is None or self.local_tp_rank == output_rank:
                    self.handle_output(output)
            except Exception as exc:
                traceback.print_exc()
                if output_rank is None or self.local_tp_rank == output_rank:
                    self.handle_output(exc)

    def monitor_death_pipe(
        self, death_pipe: Connection | None, shutdown_requested: threading.Event
    ) -> None:
        if death_pipe is None:
            return

        def _watch(queues: list[MessageQueue | None]) -> None:
            try:
                death_pipe.recv()
            except EOFError:
                shutdown_requested.set()
                for mq in queues:
                    if mq is not None:
                        mq.shutdown()
            except Exception:
                pass

        threading.Thread(
            target=_watch,
            args=([self.rpc_broadcast_mq, self.worker_response_mq],),
            daemon=True,
            name=f"DeathPipeMonitor-{self.rank}",
        ).start()

    def shutdown(self) -> None:
        import torch.distributed as dist

        if self.rpc_broadcast_mq is not None:
            self.rpc_broadcast_mq.shutdown()
            self.rpc_broadcast_mq = None
        if self.worker_response_mq is not None:
            self.worker_response_mq.shutdown()
            self.worker_response_mq = None
        try:
            self.worker.close()
        except Exception:
            pass
        try:
            from ...distributed.parallel_state import destroy_model_parallel
            destroy_model_parallel()
            if dist.is_initialized():
                dist.destroy_process_group()
        except Exception:
            pass

    @staticmethod
    def worker_main(
        vllm_config: VllmConfig,
        *,
        local_tp_rank: int,
        global_rank: int,
        world_size: int,
        local_gpu_id: int,
        distributed_init_method: str,
        input_shm_handle: Handle,
        ready_pipe: Connection,
        death_pipe: Connection,
        numa_affinity: bool = True,
        worker_cls: Any = None,
    ) -> None:
        _maybe_install_isolation_hook()
        shutdown_requested = threading.Event()

        def _sig_handler(_signum, _frame):
            if not shutdown_requested.is_set():
                shutdown_requested.set()
                raise SystemExit()

        signal.signal(signal.SIGTERM, _sig_handler)
        signal.signal(signal.SIGINT, _sig_handler)

        worker_proc: WorkerProc | None = None
        try:
            worker_proc = WorkerProc(
                vllm_config,
                local_tp_rank=local_tp_rank,
                global_rank=global_rank,
                world_size=world_size,
                local_gpu_id=local_gpu_id,
                distributed_init_method=distributed_init_method,
                input_shm_handle=input_shm_handle,
                numa_affinity=numa_affinity,
                worker_cls=worker_cls,
            )
            assert worker_proc.worker_response_mq is not None
            worker_proc.monitor_death_pipe(death_pipe, shutdown_requested)

            ready_pipe.send(
                {
                    "status": WorkerProc.READY_STR,
                    "handle": worker_proc.worker_response_mq.export_handle(),
                }
            )
            if worker_proc.rpc_broadcast_mq is not None:
                worker_proc.rpc_broadcast_mq.wait_until_ready()
            worker_proc.worker_response_mq.wait_until_ready()
            ready_pipe.close()

            worker_proc.worker_busy_loop()
        except SystemExit:
            raise
        except Exception:
            if not shutdown_requested.is_set():
                traceback.print_exc()
            try:
                ready_pipe.send({"status": "ERROR"})
            except Exception:
                pass
        finally:
            try:
                ready_pipe.close()
            except Exception:
                pass
            try:
                death_pipe.close()
            except Exception:
                pass
            if worker_proc is not None:
                worker_proc.shutdown()

    @staticmethod
    def make_worker_process(
        vllm_config: VllmConfig,
        *,
        local_tp_rank: int,
        global_rank: int,
        world_size: int,
        local_gpu_id: int,
        distributed_init_method: str,
        input_shm_handle: Handle,
        numa_affinity: bool = True,
        worker_cls: Any = None,
    ) -> UnreadyWorkerProcHandle:
        ctx = multiprocessing.get_context("spawn")
        ready_reader, ready_writer = ctx.Pipe(duplex=False)
        death_reader, death_writer = ctx.Pipe(duplex=False)
        proc = ctx.Process(
            target=WorkerProc.worker_main,
            kwargs=dict(
                vllm_config=vllm_config,
                local_tp_rank=local_tp_rank,
                global_rank=global_rank,
                world_size=world_size,
                local_gpu_id=local_gpu_id,
                distributed_init_method=distributed_init_method,
                input_shm_handle=input_shm_handle,
                ready_pipe=ready_writer,
                death_pipe=death_reader,
                numa_affinity=numa_affinity,
                worker_cls=worker_cls,
            ),
            name=f"Dsv4Worker-{global_rank}",
            daemon=True,
        )
        proc.start()
        ready_writer.close()
        death_reader.close()
        return UnreadyWorkerProcHandle(
            proc=proc,
            rank=global_rank,
            local_tp_rank=local_tp_rank,
            ready_pipe=ready_reader,
            death_writer=death_writer,
        )

    @staticmethod
    def wait_for_ready(
        unready_handles: list[UnreadyWorkerProcHandle],
    ) -> list[WorkerProcHandle]:
        pipes = {h.ready_pipe: h for h in unready_handles}
        ready_handles: list[WorkerProcHandle | None] = [None] * len(unready_handles)
        while pipes:
            ready_list = multiprocessing.connection.wait(pipes.keys())
            for pipe in ready_list:
                assert isinstance(pipe, Connection)
                handle = pipes.pop(pipe)
                try:
                    msg = pipe.recv()
                    if msg.get("status") != WorkerProc.READY_STR:
                        raise RuntimeError(
                            f"WorkerProc rank={handle.rank} failed during startup."
                        )
                    resp_mq = MessageQueue.create_from_handle(msg["handle"], 0)
                    ready_handles[handle.local_tp_rank] = WorkerProcHandle.from_unready(
                        handle, resp_mq
                    )
                except EOFError as exc:
                    raise RuntimeError(
                        f"WorkerProc rank={handle.rank} exited unexpectedly during startup."
                    ) from exc
                finally:
                    pipe.close()
        return [h for h in ready_handles if h is not None]


class MultiprocExecutor(Executor):
    """Master-Worker Executor managing `tp_size` local `WorkerProc`s via SHM `MessageQueue`."""

    def __init__(
        self,
        vllm_config: VllmConfig,
        *,
        dp_rank: int = 0,
        distributed_init_method: str = "tcp://127.0.0.1:29500",
        numa_affinity: bool = True,
        worker_cls: Any = None,
    ) -> None:
        self.dp_rank = dp_rank
        self.distributed_init_method = distributed_init_method
        self.numa_affinity = numa_affinity
        self.worker_cls = worker_cls
        self.output_rank = 0
        self.is_failed = False
        self.shutting_down = False
        self.futures_queue: deque[FutureWrapper] = deque()
        self.workers: list[WorkerProcHandle] = []
        self.rpc_broadcast_mq: MessageQueue | None = None
        self.response_mqs: list[MessageQueue] = []
        super().__init__(vllm_config)

    def _init_executor(self) -> None:
        pc = self.vllm_config.parallel_config
        tp_size = pc.tensor_parallel_size
        world_size = pc.world_size
        rank_offset = self.dp_rank * tp_size

        self.rpc_broadcast_mq = MessageQueue(
            n_reader=tp_size,
            n_local_reader=tp_size,
            local_reader_ranks=list(range(tp_size)),
            max_chunk_bytes=1024 * 1024 * 8,
            max_chunks=16,
        )
        broadcast_handle = self.rpc_broadcast_mq.export_handle()

        unready: list[UnreadyWorkerProcHandle] = []
        try:
            for local_tp in range(tp_size):
                global_rank = rank_offset + local_tp
                unready.append(
                    WorkerProc.make_worker_process(
                        self.vllm_config,
                        local_tp_rank=local_tp,
                        global_rank=global_rank,
                        world_size=world_size,
                        local_gpu_id=global_rank,
                        distributed_init_method=self.distributed_init_method,
                        input_shm_handle=broadcast_handle,
                        numa_affinity=self.numa_affinity,
                        worker_cls=self.worker_cls,
                    )
                )
            self.workers = WorkerProc.wait_for_ready(unready)
        except BaseException:
            for h in unready:
                if h.proc.is_alive():
                    h.proc.terminate()
            self.shutdown()
            raise

        self.response_mqs = [w.worker_response_mq for w in self.workers]
        self.rpc_broadcast_mq.wait_until_ready()
        for mq in self.response_mqs:
            mq.wait_until_ready()

    def collective_rpc(
        self,
        method: str | Callable,
        timeout: float | None = None,
        args: tuple = (),
        kwargs: dict | None = None,
        non_block: bool = False,
        unique_reply_rank: int | None = None,
    ) -> Any:
        assert self.rpc_broadcast_mq is not None
        assert isinstance(method, str), "Only string worker method names supported"
        if self.is_failed:
            raise RuntimeError("MultiprocExecutor has failed.")

        kwargs = kwargs or {}
        deadline = None if timeout is None else time.monotonic() + timeout
        self.rpc_broadcast_mq.enqueue((method, args, kwargs, unique_reply_rank))

        target_mqs: Sequence[MessageQueue] = (
            (self.response_mqs[unique_reply_rank],)
            if unique_reply_rank is not None
            else self.response_mqs
        )

        def get_response() -> Any:
            responses = []
            for mq in target_mqs:
                rem = None if deadline is None else max(0.0, deadline - time.monotonic())
                status, result = mq.dequeue(timeout=rem)
                if status != WorkerProc.ResponseStatus.SUCCESS:
                    self.is_failed = True
                    raise RuntimeError(f"Worker RPC {method!r} failed: {result}")
                responses.append(result)
            return responses[0] if unique_reply_rank is not None else responses

        future = FutureWrapper(self.futures_queue, get_response)
        return future if non_block else future.result()

    def shutdown(self) -> None:
        if self.shutting_down:
            return
        self.shutting_down = True
        if self.rpc_broadcast_mq is not None and self.workers and not self.is_failed:
            try:
                self.rpc_broadcast_mq.enqueue(("__shutdown__", (), {}, None), timeout=2.0)
            except Exception:
                pass
        for w in self.workers:
            try:
                w.death_writer.close()
            except Exception:
                pass
        deadline = time.monotonic() + 5.0
        for w in self.workers:
            rem = max(0.0, deadline - time.monotonic())
            w.proc.join(timeout=rem)
            if w.proc.is_alive():
                w.proc.terminate()
        for w in self.workers:
            if w.proc.is_alive():
                w.proc.join(timeout=2.0)
            if w.proc.is_alive():
                w.proc.kill()
        for mq in self.response_mqs:
            mq.shutdown()
        self.response_mqs.clear()
        if self.rpc_broadcast_mq is not None:
            self.rpc_broadcast_mq.shutdown()
            self.rpc_broadcast_mq = None
