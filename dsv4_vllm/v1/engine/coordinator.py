"""DPCoordinator & ZMQ IPC Master-Worker backend mirroring `vllm/v1/engine/coordinator.py`.

Process Topology (8x5090 TP4 x DP2 + EP8 — 1:1 with real vLLM 0.28.0):
  AsyncLLM (FastAPI) <--ZMQ req.ipc/res.ipc--> DPCoordinator (this process)
      |-- ZMQ dp_in_0 / dp_out --> DPEngineCoreProc(DP0) --SHM MessageQueue--> WorkerProc(GPU 0..3)
      `-- ZMQ dp_in_1 / dp_out --> DPEngineCoreProc(DP1) --SHM MessageQueue--> WorkerProc(GPU 4..7)

Key features:
- Zero per-step 8-rank Gloo TCP `broadcast_object_list` / `gather_object`!
- Dedicated CPU `DPEngineCoreProc` processes overlap `AsyncScheduler` with GPU `WorkerProc`s.
- Load-balanced routing (`_pick_replica` using `active` + `prefill_rem`) + DP2 long-prompt
  idle-start coalescing (`<=15ms`) + race-free wave wakeup (`start_wave` / `wave_complete`).
- Single-GPU (`--single-gpu`) mode runs `EngineCore` + `UniProcExecutor` in-process.
"""

from __future__ import annotations

from collections import OrderedDict

import argparse
import json
import multiprocessing
import os
import pickle
import signal
import sys
import time
from pathlib import Path
from typing import Any

import zmq

from dsv4_vllm.config import (
    CacheConfig,
    CompilationConfig,
    KernelConfig,
    ModelConfig,
    ParallelConfig,
    SchedulerConfig,
    SpeculativeConfig,
    VllmConfig,
)
from dsv4_vllm.sampling_params import SamplingParams
from dsv4_vllm.v1.engine.core import EngineCore, EngineCoreProc
from dsv4_vllm.v1.request import extend_prefix_hashes
from dsv4_vllm.v1.kv_cache_interface import FULL_HISTORY_BLOCK_SIZE


class ZmqEndpoint:
    """ZMQ PULL/PUSH IPC bridge to `AsyncLLM` / `MPClient`."""

    def __init__(self, ipc_dir: Path) -> None:
        self.ipc_dir = ipc_dir
        self.ipc_dir.mkdir(parents=True, exist_ok=True)
        self.req_path = ipc_dir / "req.ipc"
        self.res_path = ipc_dir / "res.ipc"
        self.ready_path = ipc_dir / "ready.json"
        for p in (self.req_path, self.res_path, self.ready_path):
            if p.exists():
                p.unlink()

        self.ctx = zmq.Context()
        self.req_sock = self.ctx.socket(zmq.PULL)
        self.req_sock.setsockopt(zmq.RCVHWM, 0)
        self.req_sock.setsockopt(zmq.LINGER, 0)
        self.req_sock.bind(f"ipc://{self.req_path}")

        self.res_sock = self.ctx.socket(zmq.PUSH)
        self.res_sock.setsockopt(zmq.SNDHWM, 0)
        self.res_sock.setsockopt(zmq.LINGER, 0)
        self.res_sock.bind(f"ipc://{self.res_path}")
        self.poller = zmq.Poller()
        self.poller.register(self.req_sock, zmq.POLLIN)
        self.stop_requested = False

    def mark_ready(self, metadata: dict[str, Any]) -> None:
        tmp = self.ipc_dir / "ready.json.tmp"
        tmp.write_text(json.dumps(metadata, indent=2))
        tmp.replace(self.ready_path)
        try:
            self.res_sock.send(
                pickle.dumps(("ready", metadata), protocol=pickle.HIGHEST_PROTOCOL),
                flags=zmq.NOBLOCK,
            )
        except zmq.Again:
            pass

    def poll(self, block: bool) -> list[tuple]:
        cmds: list[tuple] = []
        if block:
            while not self.stop_requested:
                if self.poller.poll(timeout=50):
                    break
            if self.stop_requested:
                return [("stop",)]
        while True:
            try:
                raw = self.req_sock.recv(flags=zmq.NOBLOCK)
            except zmq.Again:
                break
            cmds.append(pickle.loads(raw))
        return cmds

    def publish_events(self, events: list[tuple]) -> None:
        if events:
            self.publish_raw(("events", events))

    def publish_raw(self, payload: tuple) -> None:
        self.res_sock.send(pickle.dumps(payload, protocol=pickle.HIGHEST_PROTOCOL))

    def close(self) -> None:
        self.req_sock.close(linger=0)
        self.res_sock.close(linger=0)
        self.ctx.term()
        for p in (self.req_path, self.res_path, self.ready_path):
            try:
                p.unlink()
            except OSError:
                pass


class _PrefixAffinity:
    """Bounded routing hints. A queued prompt does not establish cache residency."""

    def __init__(self, min_uncached: int, capacity: int = 4096):
        self.min_uncached = min_uncached
        self.capacity = capacity
        self.resident: OrderedDict[bytes, set[int]] = OrderedDict()
        self.pending: dict[str, list[bytes]] = {}

    def lookup(self, req_id: str, tokens: list[int]) -> tuple[set[int] | None, int]:
        hashes: list[bytes] = []
        size = FULL_HISTORY_BLOCK_SIZE
        extend_prefix_hashes(hashes, tokens, size, len(tokens))
        if hashes:
            self.pending[req_id] = hashes
        # DSpark needs a fresh history tail even when the prefix is cached.
        for blocks in range((len(tokens) - self.min_uncached) // size, 0, -1):
            key = hashes[blocks - 1]
            if key in self.resident:
                self.resident.move_to_end(key)
                return self.resident[key], blocks * size
        return None, 0

    def complete_prefill(self, req_id: str, rank: int) -> None:
        for key in self.pending.pop(req_id, ()):
            self.resident.setdefault(key, set()).add(rank)
            self.resident.move_to_end(key)
            if len(self.resident) > self.capacity:
                self.resident.popitem(last=False)


def _pick_replica(
    counts: list[int],
    serial: int,
    prefill_rem: list[int] | None = None,
    *,
    warm_ranks: set[int] | None = None,
    max_imbalance: int = 4,
    dspark_max_batch: int = 0,
    cached_tokens: int | None = None,
    pair_lengths: tuple[int, int] | None = None,
) -> int:
    if len(counts) == 1:
        return 0
    lo_count = min(counts)
    if warm_ranks:
        eligible = [
            r for r in warm_ranks
            if 0 <= r < len(counts)
            and counts[r] + 1 <= lo_count + max_imbalance
            and (
                cached_tokens is None
                or prefill_rem is None
                or prefill_rem[r] <= min(prefill_rem) + cached_tokens
            )
            and not (
                dspark_max_batch > 0
                and counts[r] >= dspark_max_batch
                and lo_count < dspark_max_batch
            )
        ]
        if eligible:
            if prefill_rem is not None:
                return min(eligible, key=lambda r: (counts[r], prefill_rem[r], r))
            return min(eligible, key=lambda r: (counts[r], r))
    if prefill_rem is not None:
        # With tied counts the next add must go to the other replica.
        # Pair already-queued prompts without waiting or changing FIFO order.
        if (pair_lengths is not None and len(counts) == 2 and counts[0] == counts[1]
                and prefill_rem[0] != prefill_rem[1] and pair_lengths[0] < pair_lengths[1]):
            return int(prefill_rem[1] > prefill_rem[0])
        best_score = min((counts[i], prefill_rem[i]) for i in range(len(counts)))
        cands = [
            i for i in range(len(counts)) if (counts[i], prefill_rem[i]) == best_score
        ]
        if len(cands) == 1:
            return cands[0]
        return cands[serial % len(cands)]
    cands = [i for i, c in enumerate(counts) if c == lo_count]
    return cands[serial % len(cands)]


def _ranks_to_wake_after_batch(
    dp_size: int,
    added_ranks: set[int],
    wave_active: bool,
    r0_active: list[int],
) -> tuple[bool, list[int]]:
    """Return `(new_wave_active, wake_ranks)` after dispatching all `add`s in a batch.

    Calling this AFTER the `for cmd in raw_cmds:` loop guarantees that coalesced Step-0
    requests (e.g. `[req0 -> DP0, req1 -> DP1]`) wake both replicas via real `add`
    commands instead of racing a `start_wave` ahead of `req1`.
    """
    if not added_ranks:
        return wave_active, []
    if not wave_active or any(c == 0 for c in r0_active):
        return True, [r for r in range(dp_size) if r not in added_ranks]
    return wave_active, []


def build_vllm_config(args: argparse.Namespace) -> VllmConfig:
    single = args.single_gpu
    tp = 1 if single else 4
    dp = 1 if single else 2
    ep = not single
    mc = ModelConfig(args.model, max_model_len=args.max_model_len)
    pc = ParallelConfig(
        tensor_parallel_size=tp,
        data_parallel_size=dp,
        enable_expert_parallel=ep,
        sequence_parallel=(not single and args.sequence_parallel),
        enable_fp8_comm=args.enable_fp8_comm,
        enable_prefill_a2a=args.enable_prefill_a2a,
        enable_prefill_tbo=args.enable_prefill_tbo,
        ep_reduce_dtype=args.ep_reduce_dtype,
        tp_reduce_dtype=args.tp_reduce_dtype,
    )
    cc = CacheConfig(
        gpu_memory_utilization=args.gpu_memory_utilization,
        num_gpu_blocks=args.blocks,
        enable_prefix_caching=args.enable_prefix_caching,
    )
    sc = SchedulerConfig(
        max_num_seqs=args.max_requests,
        max_num_batched_tokens=args.prefill_token_budget,
        dp_coalesce_ms=args.dp_coalesce_ms,
        dp_prefill_defer_steps=args.dp_prefill_defer_steps,
        async_scheduling=args.async_scheduling,
    )
    spec = SpeculativeConfig(
        method="dspark" if args.dspark else None,
        num_speculative_tokens=args.dspark_tokens,
        verifier=args.dspark_verifier,
        max_batch_per_replica=args.dspark_max_batch,
        adaptive_k=args.adaptive_k,
    )
    comp = CompilationConfig(use_cudagraph=not args.enforce_eager)
    kc = KernelConfig(
        moe_backend=args.moe_backend,
        mhc_backend=args.mhc_backend,
        compress_backend=args.compress_backend,
        marlin_5090_tuned=args.marlin_5090_tuned,
        fuse_mhc_fp8=args.fuse_mhc_fp8,
    )
    return VllmConfig(
        model_config=mc,
        parallel_config=pc,
        cache_config=cc,
        scheduler_config=sc,
        speculative_config=spec,
        compilation_config=comp,
        kernel_config=kc,
    )


def _ready_metadata(args: argparse.Namespace, vllm_cfg: VllmConfig, num_blocks: int) -> dict[str, Any]:
    return {
        "status": "ready",
        "max_model_len": vllm_cfg.model_config.max_model_len,
        "vocab_size": vllm_cfg.model_config.vocab_size,
        "blocks": num_blocks,
        "dspark": args.dspark,
        "adaptive_k": args.adaptive_k,
        "moe_backend": args.moe_backend,
        "mhc_backend": args.mhc_backend,
        "compress_backend": args.compress_backend,
        "enable_fp8_comm": args.enable_fp8_comm,
        "enable_prefill_a2a": args.enable_prefill_a2a,
        "marlin_5090_tuned": args.marlin_5090_tuned,
        "fuse_mhc_fp8": args.fuse_mhc_fp8,
    }


def _run_single_gpu(args: argparse.Namespace, vllm_cfg: VllmConfig) -> None:
    from dsv4_vllm.v1.executor import UniProcExecutor

    executor = UniProcExecutor(vllm_cfg, local_rank=0, distributed=False)
    engine = EngineCore(vllm_cfg, executor, freeze_gc=args.freeze_gc)
    bridge = ZmqEndpoint(args.ipc_dir)

    def _handle_sig(_signum, _frame):
        bridge.stop_requested = True

    signal.signal(signal.SIGTERM, _handle_sig)
    signal.signal(signal.SIGINT, _handle_sig)
    bridge.mark_ready(_ready_metadata(args, vllm_cfg, engine.num_gpu_blocks))

    stop = False
    try:
        while True:
            cmds = bridge.poll(block=(not engine.has_work() and not stop))
            for cmd in cmds:
                kind = cmd[0]
                if kind == "add":
                    _, req_id, token_ids, max_tokens, skw = cmd
                    engine.add_request(req_id, token_ids, SamplingParams(max_tokens=max_tokens, **skw))
                elif kind == "cancel":
                    _, req_id = cmd
                    engine.abort_request(req_id)
                elif kind == "stop":
                    stop = True
            if not engine.has_work():
                if stop:
                    break
                continue
            events, _stats = engine.step()
            bridge.publish_events(events)
    finally:
        bridge.close()
        engine.close()


def _run_dp_coordinator(args: argparse.Namespace, vllm_cfg: VllmConfig) -> None:
    """Spawn DP=2 `DPEngineCoreProc`s (each managing TP=4 `WorkerProc`s via SHM) and route ZMQ."""
    # Propagate isolated mode into spawned DPEngineCoreProc and WorkerProc children.
    for finder in sys.meta_path:
        if type(finder).__name__ == "NoUpstream":
            os.environ["DSV4_ISOLATED"] = "1"
            break

    dp_size = vllm_cfg.parallel_config.data_parallel_size
    ipc_dir = args.ipc_dir
    ipc_dir.mkdir(parents=True, exist_ok=True)

    ctx = zmq.Context()
    dp_in_addrs = [f"ipc://{ipc_dir / f'dp_in_{r}.ipc'}" for r in range(dp_size)]
    dp_out_addr = f"ipc://{ipc_dir / 'dp_out.ipc'}"

    for p in [ipc_dir / f"dp_in_{r}.ipc" for r in range(dp_size)] + [ipc_dir / "dp_out.ipc"]:
        if p.exists():
            p.unlink()

    dp_in_socks = []
    for addr in dp_in_addrs:
        s = ctx.socket(zmq.PUSH)
        s.setsockopt(zmq.SNDHWM, 0)
        s.setsockopt(zmq.LINGER, 0)
        s.bind(addr)
        dp_in_socks.append(s)

    dp_out_sock = ctx.socket(zmq.PULL)
    dp_out_sock.setsockopt(zmq.RCVHWM, 0)
    dp_out_sock.setsockopt(zmq.LINGER, 0)
    dp_out_sock.bind(dp_out_addr)

    bridge = ZmqEndpoint(ipc_dir)
    stop = False

    def _handle_sig(_signum, _frame):
        nonlocal stop
        stop = True
        bridge.stop_requested = True

    signal.signal(signal.SIGTERM, _handle_sig)
    signal.signal(signal.SIGINT, _handle_sig)

    master_port = int(args.master_port)
    dist_init = f"tcp://127.0.0.1:{master_port}"
    dp_coord_init = f"tcp://127.0.0.1:{master_port + 1}"

    mp_ctx = multiprocessing.get_context("spawn")
    procs: list[multiprocessing.Process] = []
    try:
        for dp_rank in range(dp_size):
            p = mp_ctx.Process(
                target=EngineCoreProc.run_engine_core,
                kwargs=dict(
                    cls_name="DPEngineCoreProc",
                    vllm_config=vllm_cfg,
                    dp_rank=dp_rank,
                    input_addr=dp_in_addrs[dp_rank],
                    output_addr=dp_out_addr,
                    distributed_init_method=dist_init,
                    dp_coord_init_method=dp_coord_init,
                    numa_affinity=args.numa_affinity,
                    freeze_gc=args.freeze_gc,
                ),
                name=f"EngineCore_DP{dp_rank}",
            )
            p.start()
            procs.append(p)

        # Wait until all DPEngineCoreProcs report READY.
        ready_ranks: dict[int, tuple[int, dict[str, Any]]] = {}
        ready_poller = zmq.Poller()
        ready_poller.register(dp_out_sock, zmq.POLLIN)
        while len(ready_ranks) < dp_size and not stop:
            if not all(p.is_alive() for p in procs):
                raise RuntimeError("A DPEngineCoreProc exited prematurely during startup!")
            if ready_poller.poll(timeout=200):
                msg = pickle.loads(dp_out_sock.recv())
                if msg[0] == "ready":
                    _, r_idx, n_blks, ledger = msg
                    ready_ranks[r_idx] = (n_blks, ledger)

        if stop:
            return

        num_blocks, ledger0 = ready_ranks[0]
        print(
            f"[dsv4_vllm] Master-Worker ready (DP={dp_size}xTP={vllm_cfg.parallel_config.tensor_parallel_size}, "
            f"blocks={num_blocks}, peak_act={ledger0.get('peak_activation_gib', 0):.2f}GiB, "
            f"kv={ledger0.get('available_kv_gib', 0):.2f}GiB)",
            flush=True,
        )
        bridge.mark_ready(_ready_metadata(args, vllm_cfg, num_blocks))

        # Main ZMQ event loop (0% CPU when idle, <10 us wakeup!).
        poller = zmq.Poller()
        poller.register(bridge.req_sock, zmq.POLLIN)
        poller.register(dp_out_sock, zmq.POLLIN)

        r0_active = [0] * dp_size
        r0_prefill_rem = [0] * dp_size
        dspark_mb = (
            vllm_cfg.speculative_config.max_batch_per_replica
            if vllm_cfg.speculative_config.method == "dspark"
            else 0
        )
        affinity = (
            _PrefixAffinity(min_uncached=128 if dspark_mb else 1)
            if vllm_cfg.cache_config.enable_prefix_caching and dp_size > 1
            else None
        )
        r0_req_prefill: dict[str, int] = {}
        r0_owners: dict[str, int] = {}
        serial = 0
        wave_active = False
        current_wave = 0

        def _send_dp(rank: int, payload: tuple) -> None:
            dp_in_socks[rank].send(pickle.dumps(payload, protocol=pickle.HIGHEST_PROTOCOL))

        while not stop:
            if not all(p.is_alive() for p in procs):
                raise RuntimeError("A DPEngineCoreProc exited unexpectedly!")
            polled = dict(poller.poll(timeout=50))

            # 1) Drain incoming client commands from AsyncLLM.
            if bridge.req_sock in polled:
                raw_cmds = bridge.poll(block=False)
                # Bounded DP2 long-prompt idle-start coalescing so Wave 1
                # starts in symmetric lockstep (2048, 2048) instead of step-0 solo.
                if (
                    dp_size > 1
                    and not wave_active
                    and len(raw_cmds) == 1
                    and raw_cmds[0][0] == "add"
                    and len(raw_cmds[0][2]) >= 1024
                ):
                    deadline = time.perf_counter() + vllm_cfg.scheduler_config.dp_coalesce_ms / 1000
                    while len(raw_cmds) < dp_size and time.perf_counter() < deadline:
                        time.sleep(0.0005)
                        more = bridge.poll(block=False)
                        if more:
                            raw_cmds.extend(more)

                added_ranks: set[int] = set()
                for idx, cmd in enumerate(raw_cmds):
                    kind = cmd[0]
                    if kind == "add":
                        _, req_id, token_ids, max_tokens, skw = cmd
                        warm_ranks, cached = (
                            affinity.lookup(req_id, token_ids) if affinity else (None, 0)
                        )
                        pair = None
                        if affinity is None and idx + 1 < len(raw_cmds):
                            following = raw_cmds[idx + 1]
                            if following[0] == "add":
                                pair = (len(token_ids), len(following[2]))
                        target_rep = _pick_replica(
                            r0_active,
                            serial,
                            r0_prefill_rem,
                            warm_ranks=warm_ranks,
                            dspark_max_batch=dspark_mb,
                            cached_tokens=cached,
                            pair_lengths=pair,
                        )
                        serial += 1
                        r0_active[target_rep] += 1
                        plen = len(token_ids)
                        predicted = plen - cached if warm_ranks and target_rep in warm_ranks else plen
                        r0_prefill_rem[target_rep] += predicted
                        r0_req_prefill[req_id] = predicted
                        r0_owners[req_id] = target_rep
                        _send_dp(target_rep, ("add", req_id, token_ids, max_tokens, skw))
                        added_ranks.add(target_rep)
                    elif kind == "cancel":
                        _, req_id = cmd
                        if affinity:
                            affinity.pending.pop(req_id, None)
                        target_rep = r0_owners.pop(req_id, None)
                        if target_rep is not None:
                            r0_active[target_rep] = max(0, r0_active[target_rep] - 1)
                            rem_p = r0_req_prefill.pop(req_id, 0)
                            if rem_p:
                                r0_prefill_rem[target_rep] = max(0, r0_prefill_rem[target_rep] - rem_p)
                            _send_dp(target_rep, ("cancel", req_id))
                    elif kind == "stop":
                        stop = True

                # Wake still-idle peer DP replicas AFTER dispatching all `add` commands
                # in this batch so Step 0 never races `start_wave` ahead of a coalesced `add`.
                wave_active, wake_ranks = _ranks_to_wake_after_batch(
                    dp_size, added_ranks, wave_active, r0_active
                )
                for other in wake_ranks:
                    _send_dp(other, ("start_wave", current_wave))

            # 2) Drain token events & wave completions from DPEngineCoreProcs.
            if dp_out_sock in polled:
                while True:
                    try:
                        raw = dp_out_sock.recv(flags=zmq.NOBLOCK)
                    except zmq.Again:
                        break
                    msg = pickle.loads(raw)
                    kind = msg[0]
                    if kind == "events":
                        _, _rep, events = msg
                        for req_id, _toks, reason in events:
                            rem_p = r0_req_prefill.pop(req_id, 0)
                            if rem_p:
                                rep_p = r0_owners.get(req_id)
                                if rep_p is not None:
                                    if affinity:
                                        affinity.complete_prefill(req_id, rep_p)
                                    r0_prefill_rem[rep_p] = max(0, r0_prefill_rem[rep_p] - rem_p)
                            if reason is not None:
                                rep = r0_owners.pop(req_id, None)
                                if rep is not None:
                                    r0_active[rep] = max(0, r0_active[rep] - 1)
                        bridge.publish_events(events)
                    elif kind == "wave_complete":
                        _, w_id = msg
                        if w_id == current_wave:
                            current_wave += 1
                            if sum(r0_active) > 0:
                                # Race guard: a request arrived just before wave_complete!
                                # Immediately start the next wave on all DP ranks.
                                wave_active = True
                                for r in range(dp_size):
                                    _send_dp(r, ("start_wave", current_wave))
                            else:
                                wave_active = False
    finally:
        for s in dp_in_socks:
            try:
                s.send(pickle.dumps(("stop",), protocol=pickle.HIGHEST_PROTOCOL), flags=zmq.NOBLOCK)
            except Exception:
                pass
        for p in procs:
            p.join(timeout=10.0)
            if p.is_alive():
                p.terminate()
        for p in procs:
            if p.is_alive():
                p.join(timeout=3.0)
            if p.is_alive():
                p.kill()
        bridge.close()
        for s in dp_in_socks:
            s.close(linger=0)
        dp_out_sock.close(linger=0)
        ctx.term()
        for p in [ipc_dir / f"dp_in_{r}.ipc" for r in range(dp_size)] + [ipc_dir / "dp_out.ipc"]:
            try:
                p.unlink()
            except OSError:
                pass


def main(args: argparse.Namespace) -> None:
    vllm_cfg = build_vllm_config(args)
    if args.single_gpu:
        _run_single_gpu(args, vllm_cfg)
    else:
        _run_dp_coordinator(args, vllm_cfg)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="dsv4_vllm vLLM-V1 Master-Worker DPCoordinator")
    p.add_argument("model", type=Path)
    p.add_argument("--ipc-dir", type=Path, required=True)
    p.add_argument("--served-model-name", type=str, default="dsv4")
    p.add_argument("--master-port", type=int, default=29500)
    p.add_argument("--single-gpu", action="store_true")
    p.add_argument("--max-model-len", type=int, default=9216)
    p.add_argument("--max-requests", type=int, default=128)
    p.add_argument("--prefill-token-budget", type=int, default=2048)
    p.add_argument("--dp-coalesce-ms", type=int, default=15,
                   help="Idle DP long-prompt pairing window in ms, 0 disables waiting")
    p.add_argument("--dp-prefill-defer-steps", type=int, default=14,
                   help="Maximum busy decode steps to defer a lone long prefill, 0 disables")
    p.add_argument("--blocks", type=int, default=None)
    p.add_argument("--gpu-memory-utilization", type=float, default=0.94)
    p.add_argument("--enable-prefix-caching", action=argparse.BooleanOptionalAction, default=False)
    p.add_argument("--enforce-eager", action="store_true")
    p.add_argument("--dspark", action="store_true")
    p.add_argument("--dspark-verifier", choices=("block", "serial"), default="block")
    p.add_argument("--dspark-tokens", type=int, default=3)
    p.add_argument("--dspark-max-batch", type=int, default=16)
    p.add_argument("--adaptive-k", action="store_true")
    p.add_argument(
        "--moe-backend",
        choices=("marlin", "deep_gemm", "deep_gemm_masked", "hybrid", "sm120_fp4"),
        default="marlin",
    )
    p.add_argument("--mhc-backend", choices=("triton", "tilelang"), default="triton")
    p.add_argument("--compress-backend", choices=("triton", "cute"), default="triton")
    p.add_argument("--marlin-5090-tuned", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--fuse-mhc-fp8", action=argparse.BooleanOptionalAction, default=False)
    p.add_argument("--enable-fp8-comm", action=argparse.BooleanOptionalAction, default=False)
    p.add_argument("--enable-prefill-a2a", action=argparse.BooleanOptionalAction, default=False)
    p.add_argument("--enable-prefill-tbo", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--sequence-parallel", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--ep-reduce-dtype", choices=("fp32", "bf16"), default="fp32")
    p.add_argument("--tp-reduce-dtype", choices=("fp32", "bf16"), default="fp32")
    p.add_argument("--async-scheduling", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--freeze-gc", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--numa-affinity", action=argparse.BooleanOptionalAction, default=True)
    return p


if __name__ == "__main__":
    main(build_parser().parse_args())
