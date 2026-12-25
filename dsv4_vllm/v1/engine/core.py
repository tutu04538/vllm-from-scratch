"""EngineCore, EngineCoreProc & DPEngineCoreProc mirroring `vllm/v1/engine/core.py` 1:1.

Architecture:
- `EngineCore`: pure CPU scheduler/orchestrator (~180 lines). ZERO GPU tensors,
  ZERO slot/block_table manipulation! Owns `KVCacheManager`, `Scheduler`/`AsyncScheduler`,
  and `Executor` (`UniProcExecutor` or `MultiprocExecutor`). Implements vLLM's exact
  `step()` (sync) and `step_with_batch_queue()` (async overlap with `batch_queue_size=2`).
- `EngineCoreProc(EngineCore)`: runs in its own dedicated CPU process, receiving client
  commands via ZMQ `PULL` (on a background reader thread into `queue.Queue`) and pushing
  token deltas via ZMQ `PUSH` back to `DPCoordinator`.
- `DPEngineCoreProc(EngineCoreProc)`: adds vLLM's exact Data-Parallel wave synchronization
  (`_has_global_unfinished_reqs` every 32 steps over a 2-rank CPU Gloo group, `execute_dummy_batch`
  for idle DP replicas, dynamic DSpark load gating, and DP2 Wave-2 anti-stagger prefill coalescing).
"""

from __future__ import annotations

import gc
import os
import pickle
import queue
import signal
import sys
import threading
import time
import traceback
from collections import deque
from concurrent.futures import Future
from typing import Any

import zmq

from ...config.vllm import VllmConfig
from ...sampling_params import SamplingParams
from ..core.kv_cache_coordinator import KVCacheManager
from ..core.sched import AsyncScheduler, RequestOutputDelta, Scheduler, SchedulerOutput
from ..executor import Executor, MultiprocExecutor, UniProcExecutor
from ..kv_cache_interface import KVCacheConfig, build_deepseek_v4_kv_cache_groups
from ..request import Request, RequestStatus


def _maybe_install_isolation_hook() -> None:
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


def _select_dspark_k(active_reqs: int, max_candidates: int, adaptive_k: bool) -> int:
    """Exact adaptive-K policy matching `DSparkProposer.select_num_candidates` (<=2 -> K=4, else K=3)."""
    if max_candidates <= 0:
        return 0
    if not adaptive_k:
        return max_candidates
    if active_reqs <= 2:
        return min(max_candidates, 4)
    return min(max_candidates, 3)


class _WorkerGC:
    """Freezes cyclic GC during steady-state decode to eliminate Python stop-the-world spikes."""

    def __init__(self, enabled: bool) -> None:
        self.enabled = enabled
        self._was_enabled = False

    def freeze(self) -> None:
        if not self.enabled:
            return
        self._was_enabled = gc.isenabled()
        gc.collect()
        gc.freeze()
        gc.disable()

    def restore(self) -> None:
        if not self.enabled:
            return
        gc.unfreeze()
        if self._was_enabled:
            gc.enable()


class EngineCore:
    """Single-replica vLLM V1 EngineCore (zero GPU state; talks only via `Executor`)."""

    def __init__(
        self,
        vllm_config: VllmConfig,
        executor_or_worker: Executor | Any,
        *,
        num_gpu_blocks: int | None = None,
        freeze_gc: bool = True,
    ) -> None:
        self.vllm_config = vllm_config
        mc = vllm_config.model_config
        sc = vllm_config.scheduler_config
        spec_cfg = vllm_config.speculative_config

        if isinstance(executor_or_worker, Executor):
            self.model_executor: Executor = executor_or_worker
            already_initialized = False
        else:
            # Convenience compatibility for single-GPU / Phase 3 tests passing a ready GPUWorker.
            self.model_executor = UniProcExecutor(vllm_config, worker=executor_or_worker)
            already_initialized = getattr(executor_or_worker, "model_runner", None) is not None
            if num_gpu_blocks is None and already_initialized:
                num_gpu_blocks = int(executor_or_worker.num_blocks)

        if num_gpu_blocks is None:
            avail = self.model_executor.determine_available_memory()
            num_gpu_blocks = int(min(avail))
        self.num_gpu_blocks = int(num_gpu_blocks)

        if not already_initialized:
            self.model_executor.initialize_from_config(self.num_gpu_blocks)

        # Build pure-CPU Hybrid KVCacheConfig & KVCacheManager (Single Source of Truth).
        groups, bpb, n_main, n_aux, n_c128, split_idx = build_deepseek_v4_kv_cache_groups(
            mc.compress_ratios
        )
        self.kv_cache_config = KVCacheConfig(
            self.num_gpu_blocks, groups, bpb, n_main, n_aux, n_c128, split_idx
        )
        self.kv_manager = KVCacheManager(
            self.num_gpu_blocks,
            self.kv_cache_config,
            enable_caching=vllm_config.cache_config.enable_prefix_caching,
        )

        self.max_len = mc.max_model_len
        self.async_scheduling = bool(sc.async_scheduling)
        self.scheduler: Scheduler = (
            AsyncScheduler(sc, self.kv_manager, self.max_len)
            if self.async_scheduling
            else Scheduler(sc, self.kv_manager, self.max_len)
        )

        self.dspark_configured = spec_cfg.method == "dspark"
        self.dspark_max_candidates = (
            max(4, spec_cfg.num_speculative_tokens)
            if (self.dspark_configured and spec_cfg.adaptive_k)
            else (spec_cfg.num_speculative_tokens if self.dspark_configured else 0)
        )
        self.dspark_max_batch = (
            spec_cfg.max_batch_per_replica if self.dspark_configured else 0
        )
        self.dspark_adaptive_k = bool(spec_cfg.adaptive_k)
        self._dspark_active = self.dspark_configured
        if self._dspark_active:
            self.scheduler.num_spec_tokens = self.dspark_max_candidates

        self.batch_queue_size = 2 if self.async_scheduling else 1
        self.batch_queue: deque[tuple[Future, SchedulerOutput, Future]] = deque(
            maxlen=self.batch_queue_size
        )
        self.step_fn = (
            self.step_with_batch_queue if self.async_scheduling else self.step_sync
        )
        self.overlapped_steps = 0

        self._gc = _WorkerGC(freeze_gc)
        self._gc.freeze()

    @property
    def active_count(self) -> int:
        return len(self.scheduler.requests)

    def has_work(self) -> bool:
        return self.scheduler.has_requests() or bool(self.batch_queue)

    def add_request(
        self,
        req_id: str,
        prompt_token_ids: list[int],
        sampling_params: SamplingParams,
    ) -> None:
        if not prompt_token_ids:
            raise ValueError("Empty prompt")
        if len(prompt_token_ids) >= self.max_len:
            raise ValueError(
                f"Prompt length {len(prompt_token_ids)} exceeds max_model_len {self.max_len - 1}"
            )
        req = Request(req_id, prompt_token_ids, sampling_params)
        self.scheduler.add_request(req)

    def abort_request(self, req_id: str) -> None:
        self.scheduler.finish_requests(
            [req_id],
            RequestStatus.FINISHED_ABORTED,
            defer_kv_free=bool(self.batch_queue),
        )

    def _deltas_to_events(
        self, deltas: list[RequestOutputDelta]
    ) -> list[tuple[str, list[int], str | None]]:
        return [(d.request_id, d.new_token_ids, d.finish_reason) for d in deltas]

    # ------------------------------------------------------------------
    # Synchronous step (exact vLLM 0.28.0 `EngineCore.step`)
    # ------------------------------------------------------------------

    def step_sync(
        self,
        *,
        admit_waiting: bool = True,
        num_spec_tokens_to_schedule: int | None = None,
        dspark_active: bool | None = None,
    ) -> tuple[list[tuple[str, list[int], str | None]], bool]:
        if not self.scheduler.has_requests():
            return [], False
        ds_active = self._dspark_active if dspark_active is None else dspark_active
        k_next = (
            _select_dspark_k(
                len(self.scheduler.requests),
                self.dspark_max_candidates,
                self.dspark_adaptive_k,
            )
            if (ds_active and num_spec_tokens_to_schedule is None)
            else (num_spec_tokens_to_schedule or 0)
        )
        scheduler_output = self.scheduler.schedule(
            admit_waiting=admit_waiting,
            num_spec_tokens_to_schedule=k_next if ds_active else 0,
            dspark_active=ds_active,
        )
        future = self.model_executor.execute_model(scheduler_output, non_block=True)
        model_output = future.result()
        if model_output is None:
            model_output = self.model_executor.sample_tokens(None)
        if hasattr(model_output, "get_output"):
            model_output = model_output.get_output()
        deltas = self.scheduler.update_from_output(scheduler_output, model_output)
        return self._deltas_to_events(deltas), True

    # ------------------------------------------------------------------
    # Asynchronous step (exact vLLM 0.28.0 `EngineCore.step_with_batch_queue`)
    # ------------------------------------------------------------------

    def step_with_batch_queue(
        self,
        *,
        admit_waiting: bool = True,
        num_spec_tokens_to_schedule: int | None = None,
        dspark_active: bool | None = None,
    ) -> tuple[list[tuple[str, list[int], str | None]], bool]:
        batch_queue = self.batch_queue
        assert len(batch_queue) < self.batch_queue_size

        worker_synced = False
        model_executed = False
        if self.scheduler.has_requests():
            ds_active = self._dspark_active if dspark_active is None else dspark_active
            k_next = (
                _select_dspark_k(
                    len(self.scheduler.requests),
                    self.dspark_max_candidates,
                    self.dspark_adaptive_k,
                )
                if (ds_active and num_spec_tokens_to_schedule is None)
                else (num_spec_tokens_to_schedule or 0)
            )
            scheduler_output = self.scheduler.schedule(
                admit_waiting=admit_waiting,
                num_spec_tokens_to_schedule=k_next if ds_active else 0,
                dspark_active=ds_active,
            )
            exec_future = self.model_executor.execute_model(
                scheduler_output, non_block=True
            )
            worker_synced = True
            model_executed = scheduler_output.total_num_scheduled_tokens > 0
            if model_executed:
                future = self.model_executor.sample_tokens(None, non_block=True)
            else:
                future = exec_future
            batch_queue.appendleft((future, scheduler_output, exec_future))
            if len(batch_queue) < self.batch_queue_size and (
                model_executed or self.scheduler.has_requests()
            ):
                return [], worker_synced
            if len(batch_queue) == self.batch_queue_size and model_executed:
                self.overlapped_steps += 1
        elif not batch_queue:
            return [], False

        future, scheduler_output, exec_future = batch_queue.pop()
        model_output = future.result()
        if model_output is None:
            exec_future.result()
            raise RuntimeError("sample_tokens returned None after execute_model")
        if hasattr(model_output, "get_output"):
            model_output = model_output.get_output()

        # Any deferred KV frees from the prior step are now safe to release,
        # while newly finished reqs defer KV free by 1 step if another batch is in flight.
        self.scheduler.flush_deferred_kv_free()
        deltas = self.scheduler.update_from_output(
            scheduler_output, model_output, defer_kv_free=bool(batch_queue)
        )
        if not batch_queue:
            self.scheduler.flush_deferred_kv_free()
        return self._deltas_to_events(deltas), worker_synced

    def step(
        self,
        *,
        admit_waiting: bool = True,
        num_spec_tokens_to_schedule: int | None = None,
        dspark_active: bool | None = None,
    ) -> tuple[list[tuple[str, list[int], str | None]], dict[str, Any]]:
        """Public single-step helper (used by single-GPU mode & Phase 3 tests)."""
        events, executed = self.step_fn(
            admit_waiting=admit_waiting,
            num_spec_tokens_to_schedule=num_spec_tokens_to_schedule,
            dspark_active=dspark_active,
        )
        return events, {"executed": executed, "overlapped": self.overlapped_steps}

    def drain_batch_queue(self) -> list[tuple[str, list[int], str | None]]:
        """Drain all in-flight batches without launching new GPU forwards."""
        events: list[tuple[str, list[int], str | None]] = []
        while self.batch_queue:
            future, scheduler_output, exec_future = self.batch_queue.pop()
            model_output = future.result()
            if model_output is None:
                exec_future.result()
                raise RuntimeError("sample_tokens returned None during drain")
            if hasattr(model_output, "get_output"):
                model_output = model_output.get_output()
            self.scheduler.flush_deferred_kv_free()
            deltas = self.scheduler.update_from_output(
                scheduler_output, model_output, defer_kv_free=bool(self.batch_queue)
            )
            events.extend(self._deltas_to_events(deltas))
        self.scheduler.flush_deferred_kv_free()
        return events

    def execute_dummy_batch(self, non_block: bool = False) -> Any:
        return self.model_executor.execute_dummy_batch(non_block=non_block)

    def close(self) -> None:
        try:
            self.drain_batch_queue()
        except Exception:
            pass
        self._gc.restore()
        self.model_executor.shutdown()


# ---------------------------------------------------------------------------
# Dedicated CPU EngineCoreProc & DPEngineCoreProc (vLLM 0.28.0 Master-Worker)
# ---------------------------------------------------------------------------


class EngineCoreProc(EngineCore):
    """Dedicated CPU process running `EngineCore` + ZMQ I/O threads."""

    def __init__(
        self,
        vllm_config: VllmConfig,
        *,
        dp_rank: int,
        input_addr: str,
        output_addr: str,
        distributed_init_method: str,
        dp_coord_init_method: str | None = None,
        numa_affinity: bool = True,
        freeze_gc: bool = True,
    ) -> None:
        self.dp_rank = dp_rank
        self.input_addr = input_addr
        self.output_addr = output_addr
        self.stop_requested = False

        if numa_affinity and hasattr(os, "sched_setaffinity"):
            from ...distributed.numa import numa_node_cpulist

            cpus = numa_node_cpulist(dp_rank)
            if cpus:
                try:
                    os.sched_setaffinity(0, set(cpus))
                except OSError:
                    pass

        self._init_dp_coord_group(vllm_config, dp_rank, dp_coord_init_method)

        executor = MultiprocExecutor(
            vllm_config,
            dp_rank=dp_rank,
            distributed_init_method=distributed_init_method,
            numa_affinity=numa_affinity,
        )
        avail = executor.determine_available_memory()
        local_blocks = int(min(avail))
        num_blocks = self._sync_num_blocks(local_blocks)

        super().__init__(
            vllm_config,
            executor,
            num_gpu_blocks=num_blocks,
            freeze_gc=freeze_gc,
        )

        # Fetch memory ledger from TP rank 0 worker for startup logging.
        self.memory_ledger: dict[str, Any] = executor.collective_rpc(
            "get_memory_ledger", unique_reply_rank=0
        )

        self.input_queue: queue.Queue[tuple] = queue.Queue()
        self._zmq_ctx = zmq.Context()
        self._in_sock = self._zmq_ctx.socket(zmq.PULL)
        self._in_sock.setsockopt(zmq.RCVHWM, 0)
        self._in_sock.setsockopt(zmq.LINGER, 0)
        self._in_sock.connect(input_addr)

        self._out_sock = self._zmq_ctx.socket(zmq.PUSH)
        self._out_sock.setsockopt(zmq.SNDHWM, 0)
        self._out_sock.setsockopt(zmq.LINGER, 0)
        self._out_sock.connect(output_addr)

        self._io_stop = threading.Event()
        self._input_thread = threading.Thread(
            target=self._input_loop,
            daemon=True,
            name=f"EngineCoreInput-DP{dp_rank}",
        )
        self._input_thread.start()

    def _init_dp_coord_group(
        self, vllm_config: VllmConfig, dp_rank: int, init_method: str | None
    ) -> None:
        self.dp_size = vllm_config.parallel_config.data_parallel_size
        self.dp_coord_group = None

    def _sync_num_blocks(self, local_blocks: int) -> int:
        return local_blocks

    def _input_loop(self) -> None:
        poller = zmq.Poller()
        poller.register(self._in_sock, zmq.POLLIN)
        while not self._io_stop.is_set():
            events = dict(poller.poll(timeout=50))
            if self._in_sock in events:
                while True:
                    try:
                        raw = self._in_sock.recv(flags=zmq.NOBLOCK)
                    except zmq.Again:
                        break
                    msg = pickle.loads(raw)
                    self.input_queue.put(msg)

    def _send_output(self, payload: tuple) -> None:
        self._out_sock.send(pickle.dumps(payload, protocol=pickle.HIGHEST_PROTOCOL))

    def _handle_command(self, cmd: tuple) -> None:
        kind = cmd[0]
        if kind == "add":
            _, req_id, token_ids, max_tokens, skw = cmd[:5]
            sp = SamplingParams(max_tokens=max_tokens, **skw)
            self.add_request(req_id, token_ids, sp)
        elif kind == "cancel":
            _, req_id = cmd[:2]
            self.abort_request(req_id)
        elif kind == "stop":
            self.stop_requested = True

    def _process_input_queue(self, block: bool) -> None:
        if block:
            while not self.stop_requested:
                try:
                    cmd = self.input_queue.get(timeout=0.1)
                except queue.Empty:
                    continue
                self._handle_command(cmd)
                break
        while True:
            try:
                cmd = self.input_queue.get_nowait()
            except queue.Empty:
                break
            self._handle_command(cmd)

    def run_busy_loop(self) -> None:
        self._send_output(("ready", self.dp_rank, self.num_gpu_blocks, self.memory_ledger))
        while not self.stop_requested:
            self._process_input_queue(block=not self.has_work())
            if self.stop_requested:
                break
            if not self.has_work():
                continue
            events, _executed = self.step_fn()
            if events:
                self._send_output(("events", self.dp_rank, events))

    def close(self) -> None:
        self._io_stop.set()
        super().close()
        for sock in (self._in_sock, self._out_sock):
            try:
                sock.close(linger=0)
            except Exception:
                pass
        try:
            self._zmq_ctx.term()
        except Exception:
            pass

    @staticmethod
    def run_engine_core(cls_name: str, **kwargs: Any) -> None:
        _maybe_install_isolation_hook()
        proc: EngineCoreProc | None = None

        def _sig(_signum, _frame):
            if proc is not None:
                proc.stop_requested = True
            else:
                raise SystemExit(0)

        signal.signal(signal.SIGTERM, _sig)
        signal.signal(signal.SIGINT, _sig)

        target_cls = DPEngineCoreProc if cls_name == "DPEngineCoreProc" else EngineCoreProc
        try:
            proc = target_cls(**kwargs)
            proc.run_busy_loop()
        except SystemExit:
            raise
        except Exception:
            traceback.print_exc()
        finally:
            if proc is not None:
                proc.close()


class DPEngineCoreProc(EngineCoreProc):
    """Data-Parallel EngineCoreProc mirroring `vllm/v1/engine/core.py` `DPEngineCoreProc`.

    Coordinates DP0 <-> DP1 over a dedicated 2-rank CPU Gloo group:
    - Wave completion sync every 32 steps (`_has_global_unfinished_reqs`)
    - `execute_dummy_batch()` when local DP rank is idle while peer DP rank is active
    - Dynamic DSpark load threshold (`max_load <= dspark_max_batch`) & DP2 Wave-2
      anti-stagger long-prefill coalescing (`admit_waiting`).
    """

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        self.engines_running = False
        self.current_wave = 0
        self.step_counter = 0
        self._prefill_defer_steps = 0
        self._pending_dummy: Future | None = None
        super().__init__(*args, **kwargs)

    def _init_dp_coord_group(
        self, vllm_config: VllmConfig, dp_rank: int, init_method: str | None
    ) -> None:
        import torch.distributed as dist

        self.dp_size = vllm_config.parallel_config.data_parallel_size
        if self.dp_size > 1:
            assert init_method is not None
            dist.init_process_group(
                backend="gloo",
                init_method=init_method,
                world_size=self.dp_size,
                rank=dp_rank,
            )
            self.dp_coord_group = dist.group.WORLD
        else:
            self.dp_coord_group = None

    def _sync_num_blocks(self, local_blocks: int) -> int:
        if self.dp_coord_group is None:
            return local_blocks
        import torch
        import torch.distributed as dist

        t = torch.tensor([local_blocks], dtype=torch.int64)
        dist.all_reduce(t, op=dist.ReduceOp.MIN, group=self.dp_coord_group)
        return int(t.item())

    def _sync_int_max(self, values: list[int]) -> list[int]:
        if self.dp_coord_group is None:
            return values
        import torch
        import torch.distributed as dist

        t = torch.tensor(values, dtype=torch.int64)
        dist.all_reduce(t, op=dist.ReduceOp.MAX, group=self.dp_coord_group)
        return [int(x) for x in t.tolist()]

    def _handle_command(self, cmd: tuple) -> None:
        kind = cmd[0]
        if kind == "start_wave":
            wave_id = int(cmd[1])
            if wave_id >= self.current_wave:
                self.engines_running = True
            return
        if kind == "add":
            self.engines_running = True
        super()._handle_command(cmd)

    def _has_global_unfinished_reqs(self, local_unfinished: bool) -> bool:
        self.step_counter += 1
        if self.step_counter % 32 != 0:
            return True
        if self.dp_coord_group is None:
            return local_unfinished
        return bool(self._sync_int_max([int(local_unfinished)])[0])

    def _coordinate_dp_dspark_and_prefill(self) -> tuple[bool, int, bool]:
        """Coordinate global DSpark toggle, shared adaptive K, and Wave-2 prefill coalescing."""
        if not self.dspark_configured:
            return False, 0, True

        local_load = len(self.scheduler.requests)
        inprog_rem = sum(
            max(0, r.num_prompt_tokens - r.num_computed_tokens)
            for r in self.scheduler.running
        )
        wait_rem = sum(r.num_prompt_tokens for r in self.scheduler.waiting)
        has_heavy_pf = int((inprog_rem + wait_rem) >= 1024)
        local_busy_decode = int(len(self.scheduler.running) >= 8 and inprog_rem < 1024)
        local_long_wait = int(
            bool(self.scheduler.waiting)
            and inprog_rem == 0
            and self.scheduler.waiting[0].num_prompt_tokens >= 2048
        )
        max_load, max_pf, max_lw, neg_min_pf, neg_min_busy = self._sync_int_max(
            [local_load, has_heavy_pf, local_long_wait, -has_heavy_pf, -local_busy_decode]
        )

        want_dspark = max_load <= self.dspark_max_batch
        if want_dspark != self._dspark_active:
            if self._pending_dummy is not None:
                self._pending_dummy.result()
                self._pending_dummy = None
            ev = self.drain_batch_queue()
            if ev:
                self._send_output(("events", self.dp_rank, ev))
            self._dspark_active = want_dspark
            self.scheduler.num_spec_tokens = (
                self.dspark_max_candidates if want_dspark else 0
            )
            if not want_dspark:
                for req in self.scheduler.requests.values():
                    req.spec_token_ids = []

        admit_waiting = True
        if (
            self._dspark_active
            and self.dp_size > 1
            and max_pf == 1
            and (-neg_min_pf) == 0
            and max_lw == 1
            and (-neg_min_busy) == 1
            and self._prefill_defer_steps < 14
        ):
            admit_waiting = False
            self._prefill_defer_steps += 1
        else:
            self._prefill_defer_steps = 0

        k_next = (
            _select_dspark_k(max_load, self.dspark_max_candidates, self.dspark_adaptive_k)
            if self._dspark_active
            else 0
        )
        return self._dspark_active, k_next, admit_waiting

    def run_busy_loop(self) -> None:
        self._send_output(("ready", self.dp_rank, self.num_gpu_blocks, self.memory_ledger))
        while not self.stop_requested:
            idle = not self.engines_running and not self.has_work()
            self._process_input_queue(block=idle)
            if self.stop_requested:
                break
            if not self.engines_running and not self.has_work():
                continue

            self.engines_running = True
            dspark_active, k_next, admit_waiting = self._coordinate_dp_dspark_and_prefill()

            events, worker_synced = self.step_fn(
                admit_waiting=admit_waiting,
                num_spec_tokens_to_schedule=k_next,
                dspark_active=dspark_active,
            )
            if events:
                self._send_output(("events", self.dp_rank, events))

            local_unfinished = self.scheduler.has_unfinished_requests() or bool(self.batch_queue)
            if not worker_synced:
                if not local_unfinished and not self.engines_running:
                    continue
                if self.async_scheduling:
                    # Keep 1 dummy step pipelined in flight so idle DP rank matches
                    # busy DP rank's batch_queue_size=2 with zero c=1 bubble!
                    prev_dummy = self._pending_dummy
                    self._pending_dummy = self.execute_dummy_batch(non_block=True)
                    if prev_dummy is not None:
                        prev_dummy.result()
                else:
                    self.execute_dummy_batch(non_block=False)
            elif self._pending_dummy is not None:
                # Switched from idle dummy -> real request: resolve prior dummy future.
                self._pending_dummy.result()
                self._pending_dummy = None

            self.engines_running = self._has_global_unfinished_reqs(local_unfinished)
            if not self.engines_running:
                if self._pending_dummy is not None:
                    self._pending_dummy.result()
                    self._pending_dummy = None
                self.scheduler.flush_deferred_kv_free()
                if self.dp_rank == 0:
                    self._send_output(("wave_complete", self.current_wave))
                self.current_wave += 1
                self.step_counter = 0

    def close(self) -> None:
        super().close()
        if self.dp_coord_group is not None:
            import torch.distributed as dist

            try:
                if dist.is_initialized():
                    dist.destroy_process_group()
            except Exception:
                pass
