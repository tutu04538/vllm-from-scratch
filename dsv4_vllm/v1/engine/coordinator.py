"""DPCoordinator & ZMQ IPC 8-GPU EngineCore backend server.

Mirrors vLLM V1's `DPCoordinator` + ZMQ `EngineCoreProc`:
- Runs under `torchrun --nproc_per_node=8` (TP4 x DP2, EP8) or `--single-gpu`
  for single-GPU debugging, completely isolated from upstream `vllm`.
- Rank 0 binds `ipc://<ipc_dir>/req.ipc` (PULL) and `ipc://<ipc_dir>/res.ipc` (PUSH).
- Least-loaded DP2 routing assigns incoming requests to replica 0 (ranks 0..3)
  or replica 1 (ranks 4..7); rank 4 forwards token events to rank 0 via P2P
  `send_object_list`/`recv_object_list`.
- Once weights load and CUDA graphs finish capturing, rank 0 atomically writes
  `<ipc_dir>/ready.json` and emits `("ready", metadata)` on `res.ipc`.
"""

from __future__ import annotations

import argparse
import json
import os
import pickle
import signal
import time
from datetime import timedelta
from pathlib import Path
from typing import Any

import torch
import torch.distributed as dist
import zmq

from dsv4_vllm.config.cache import CacheConfig
from dsv4_vllm.config.compilation import CompilationConfig
from dsv4_vllm.config.kernel import KernelConfig
from dsv4_vllm.config.model import ModelConfig
from dsv4_vllm.config.parallel import ParallelConfig
from dsv4_vllm.config.scheduler import SchedulerConfig
from dsv4_vllm.config.speculative import SpeculativeConfig
from dsv4_vllm.config.vllm import VllmConfig
from dsv4_vllm.distributed.numa import bind_rank_to_gpu_numa
from dsv4_vllm.distributed.parallel_state import (
    destroy_model_parallel,
    get_dp_group,
    get_tp_group,
    init_distributed_environment,
    init_single_gpu_parallel,
    initialize_model_parallel,
)
from dsv4_vllm.sampling_params import SamplingParams
from dsv4_vllm.v1.spec_decode.dspark_model import DSparkDraftModel
from dsv4_vllm.v1.spec_decode.dspark_proposer import DSparkProposer
from dsv4_vllm.v1.worker.gpu.memory_profiler import memory_snapshot
from dsv4_vllm.v1.worker.gpu.worker import GPUWorker
from dsv4_vllm.v1.engine.core import EngineCore


class ZmqEndpoint:
    """Rank-0 IPC bridge using ZMQ PULL (requests) and PUSH (responses)."""

    def __init__(self, ipc_dir: Path) -> None:
        self.ipc_dir = ipc_dir
        self.ipc_dir.mkdir(parents=True, exist_ok=True)
        self.req_path = self.ipc_dir / "req.ipc"
        self.res_path = self.ipc_dir / "res.ipc"
        self.ready_path = self.ipc_dir / "ready.json"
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
        out: list[tuple] = []
        if block:
            while not self.stop_requested:
                ready = dict(self.poller.poll(timeout=100))
                if self.req_sock in ready:
                    break
            if self.stop_requested:
                out.append(("stop",))
        while True:
            try:
                raw = self.req_sock.recv(flags=zmq.NOBLOCK)
            except zmq.Again:
                break
            out.append(pickle.loads(raw))
        return out

    def publish_events(self, events: list[tuple]) -> None:
        if events:
            self.publish_raw(("events", events))

    def publish_raw(self, payload: tuple) -> None:
        self.res_sock.send(pickle.dumps(payload, protocol=pickle.HIGHEST_PROTOCOL))

    def close(self) -> None:
        try:
            self.req_sock.close(linger=0)
            self.res_sock.close(linger=0)
            self.ctx.term()
        finally:
            for p in (self.req_path, self.res_path, self.ready_path):
                try:
                    if p.exists():
                        p.unlink()
                except OSError:
                    pass


def _pick_replica(
    active_counts: list[int],
    serial: int,
    prefill_rem: list[int] | None = None,
) -> int:
    if len(active_counts) == 1:
        return 0
    if active_counts[0] < active_counts[1]:
        return 0
    if active_counts[1] < active_counts[0]:
        return 1
    if prefill_rem is not None:
        if prefill_rem[0] < prefill_rem[1]:
            return 0
        if prefill_rem[1] < prefill_rem[0]:
            return 1
    return serial % len(active_counts)


def build_vllm_config(args: argparse.Namespace) -> VllmConfig:
    model_cfg = ModelConfig(
        model=str(args.model),
        max_model_len=args.max_model_len,
        served_model_name=args.served_model_name,
    )
    parallel_cfg = ParallelConfig(
        tensor_parallel_size=1 if args.single_gpu else 4,
        data_parallel_size=1 if args.single_gpu else 2,
        enable_expert_parallel=not args.single_gpu,
        sequence_parallel=False if args.single_gpu else args.sequence_parallel,
        ep_reduce_dtype=args.ep_reduce_dtype,
        tp_reduce_dtype=args.tp_reduce_dtype,
        enable_tbo=args.enable_tbo,
        tbo_decode_token_threshold=args.tbo_threshold,
        enable_fp8_comm=args.enable_fp8_comm,
        enable_prefill_a2a=args.enable_prefill_a2a,
    )
    cache_cfg = CacheConfig(
        gpu_memory_utilization=args.gpu_memory_utilization,
        num_gpu_blocks=args.blocks,
        memory_budget_gib=args.memory_budget_gib,
    )
    sched_cfg = SchedulerConfig(
        max_num_seqs=args.max_requests,
        max_num_batched_tokens=args.prefill_token_budget,
        async_scheduling=args.async_scheduling,
        reserve_full_isl=args.reserve_full_isl,
    )
    comp_cfg = CompilationConfig(
        use_cudagraph=not args.enforce_eager,
        c4_aux_streams=args.c4_aux_streams,
    )
    spec_cfg = SpeculativeConfig(
        method="dspark" if args.dspark else None,
        num_speculative_tokens=args.dspark_tokens,
        max_batch_per_replica=args.dspark_max_batch,
        verifier=args.dspark_verifier,
        adaptive_k=args.adaptive_k,
    )
    kernel_cfg = KernelConfig(
        moe_backend=args.moe_backend,
        mhc_backend=args.mhc_backend,
        compress_backend=args.compress_backend,
        marlin_5090_tuned=args.marlin_5090_tuned,
        fuse_mhc_fp8=args.fuse_mhc_fp8,
    )
    return VllmConfig(
        model_config=model_cfg,
        parallel_config=parallel_cfg,
        cache_config=cache_cfg,
        scheduler_config=sched_cfg,
        compilation_config=comp_cfg,
        speculative_config=spec_cfg,
        kernel_config=kernel_cfg,
    )


@torch.inference_mode()
def main(args: argparse.Namespace) -> None:
    single = args.single_gpu
    local = 0 if single else int(os.environ.get("LOCAL_RANK", "0"))
    device = torch.device("cuda", local)
    torch.cuda.set_device(device)
    numa_info = bind_rank_to_gpu_numa(local) if args.numa_affinity else {"bound": False, "numa_node": -1}
    initial_mem = memory_snapshot(device)

    if not single:
        init_distributed_environment(
            world_size=int(os.environ.get("WORLD_SIZE", "8")),
            rank=int(os.environ.get("RANK", str(local))),
            local_rank=local,
            backend="nccl",
            timeout_minutes=10,
        )

    bridge: ZmqEndpoint | None = None
    engine: EngineCore | None = None
    control_group = None
    coord_gloo = None
    try:
        vllm_cfg = build_vllm_config(args)
        if single:
            init_single_gpu_parallel(
                ep_reduce_dtype=args.ep_reduce_dtype,
                tp_reduce_dtype=args.tp_reduce_dtype,
            )
            world_rank = 0
            dp_size = 1
            replica = 0
            tp_shard = 0
        else:
            initialize_model_parallel(
                tensor_model_parallel_size=4,
                data_parallel_size=2,
                enable_expert_parallel=True,
                sequence_parallel=args.sequence_parallel,
                ep_reduce_dtype=args.ep_reduce_dtype,
                tp_reduce_dtype=args.tp_reduce_dtype,
            )
            world_rank = dist.get_rank()
            dp_size = get_dp_group().world_size
            replica = get_dp_group().rank_in_group
            tp_shard = get_tp_group().rank_in_group
            # Dedicated Gloo groups for coordinator control-plane & rank 0<->4 P2P events
            # (strictly isolated from NCCL WORLD data-plane so P2P never collides with all_reduce!).
            coord_gloo = dist.new_group(backend="gloo")
            # Always use CPU Gloo for scalar control-plane sync (zero GPU NCCL stalls for both decode & DSpark!).
            control_group = coord_gloo

        worker = GPUWorker(vllm_cfg, local, distributed=not single)
        worker.initial_memory = initial_mem
        if world_rank == 0:
            print(f"[dsv4_vllm] loading weights (moe={args.moe_backend}, tbo={args.enable_tbo}, fp8_comm={args.enable_fp8_comm}, dspark={args.dspark}, numa={numa_info.get('numa_node')})...", flush=True)
        worker.load_model()
        if world_rank == 0:
            print("[dsv4_vllm] weights loaded", flush=True)

        proposer: DSparkProposer | None = None
        if args.dspark:
            draft = DSparkDraftModel(
                worker.model,
                vllm_cfg,
                candidates=args.dspark_tokens,
                max_batch=args.dspark_max_batch,
                verifier=args.dspark_verifier,
            )
            draft.bind(vllm_cfg.scheduler_config.max_num_batched_tokens)
            proposer = DSparkProposer(draft, vllm_cfg.speculative_config)

        num_blocks = worker.determine_num_available_blocks()
        if dp_size > 1:
            blk_t = torch.tensor([num_blocks], dtype=torch.int64, device=device)
            dist.all_reduce(blk_t, op=dist.ReduceOp.MIN)
            num_blocks = int(blk_t.item())
        if world_rank == 0:
            l = worker.memory_ledger; print(f"[dsv4_vllm] Unified KV blocks={num_blocks} (mode={l.get('mode')}, peak_act={l.get('peak_activation_gib', 0):.2f}GiB, kv={l.get('available_kv_gib', 0):.2f}GiB)", flush=True)
        worker.initialize_cache(num_blocks)
        if proposer is not None:
            worker.model_runner.defer_retirement = True
            worker.model_runner.draft_hook = proposer.draft.make_target_hook()
        if world_rank == 0:
            print("[dsv4_vllm] capturing CUDA graphs...", flush=True)
        worker.capture_model()
        if world_rank == 0:
            print("[dsv4_vllm] CUDA graphs ready!", flush=True)
        if proposer is not None and vllm_cfg.compilation_config.use_cudagraph:
            proposer.draft.capture_graphs(
                pool=worker.model_runner.cudagraph.pool,
                shared_expert_stream=worker.model_runner.shared_expert_stream,
            )

        engine = EngineCore(
            vllm_cfg,
            worker,
            proposer=proposer,
            control_group=control_group,
            freeze_gc=args.freeze_gc,
        )

        if world_rank == 0:
            bridge = ZmqEndpoint(args.ipc_dir)

            def _handle_sig(_signum, _frame):
                assert bridge is not None
                bridge.stop_requested = True

            signal.signal(signal.SIGTERM, _handle_sig)
            signal.signal(signal.SIGINT, _handle_sig)
            bridge.mark_ready(
                {
                    "status": "ready",
                    "max_model_len": vllm_cfg.model_config.max_model_len,
                    "vocab_size": vllm_cfg.model_config.vocab_size,
                    "blocks": num_blocks,
                    "dspark": args.dspark,
                    "adaptive_k": args.adaptive_k,
                    "moe_backend": args.moe_backend,
                    "mhc_backend": args.mhc_backend,
                    "compress_backend": args.compress_backend,
                    "enable_tbo": args.enable_tbo,
                    "enable_fp8_comm": args.enable_fp8_comm,
                    "enable_prefill_a2a": args.enable_prefill_a2a,
                    "marlin_5090_tuned": args.marlin_5090_tuned,
                    "fuse_mhc_fp8": args.fuse_mhc_fp8,
                }
            )

        r0_active = [0] * dp_size
        r0_prefill_rem = [0] * dp_size
        r0_req_prefill: dict[str, int] = {}
        r0_owners: dict[str, int] = {}
        serial = 0
        stop = False
        peer_rank = 4  # rank 0 of replica 1 in TP4xDP2

        while True:
            local_has_work = engine.has_work()
            if dp_size > 1:
                work_t = torch.tensor([int(local_has_work)], dtype=torch.int64)
                dist.all_reduce(work_t, op=dist.ReduceOp.MAX, group=coord_gloo)
                any_work = bool(work_t.item())
            else:
                any_work = local_has_work

            cmds: list[tuple] = []
            if world_rank == 0:
                assert bridge is not None
                raw_cmds = bridge.poll(block=(not any_work and not stop))
                if (
                    dp_size > 1
                    and not any_work
                    and not stop
                    and len(raw_cmds) == 1
                    and raw_cmds[0][0] == "add"
                    and len(raw_cmds[0][2]) >= 1024
                ):
                    # Briefly coalesce concurrent long-prompt idle-start bursts (<=15ms) so
                    # DP2 starts Wave 1 in lockstep (2048, 2048) instead of running step 0 solo.
                    # Short prompts (<1024, e.g. c=1 latency tests) bypass with zero delay.
                    deadline = time.perf_counter() + 0.015
                    while len(raw_cmds) < dp_size and time.perf_counter() < deadline:
                        time.sleep(0.0005)
                        more = bridge.poll(block=False)
                        if more:
                            raw_cmds.extend(more)
                for cmd in raw_cmds:
                    kind = cmd[0]
                    if kind == "add":
                        _, req_id, token_ids, max_tokens, sampling_kwargs = cmd
                        target_rep = _pick_replica(r0_active, serial, r0_prefill_rem)
                        serial += 1
                        r0_active[target_rep] += 1
                        plen = len(token_ids)
                        r0_prefill_rem[target_rep] += plen
                        r0_req_prefill[req_id] = plen
                        r0_owners[req_id] = target_rep
                        cmds.append(
                            ("add", target_rep, req_id, token_ids, max_tokens, sampling_kwargs)
                        )
                    elif kind == "cancel":
                        _, req_id = cmd
                        target_rep = r0_owners.pop(req_id, None)
                        if target_rep is not None:
                            r0_active[target_rep] = max(0, r0_active[target_rep] - 1)
                            rem_p = r0_req_prefill.pop(req_id, 0)
                            if rem_p:
                                r0_prefill_rem[target_rep] = max(0, r0_prefill_rem[target_rep] - rem_p)
                            cmds.append(("cancel", target_rep, req_id))
                    elif kind == "stop":
                        stop = True
                        cmds.append(("stop",))

            if dp_size > 1 or (not single):
                box = [cmds]
                dist.broadcast_object_list(box, src=0, group=coord_gloo)
                cmds = box[0]

            for cmd in cmds:
                kind = cmd[0]
                if kind == "add":
                    _, target_rep, req_id, token_ids, max_tokens, skw = cmd
                    if target_rep == replica:
                        sp = SamplingParams(max_tokens=max_tokens, **skw)
                        engine.add_request(req_id, token_ids, sp)
                elif kind == "cancel":
                    _, target_rep, req_id = cmd
                    if target_rep == replica:
                        engine.abort_request(req_id)
                elif kind == "stop":
                    stop = True

            local_has_work = engine.has_work()
            if dp_size > 1:
                work_t = torch.tensor([int(local_has_work)], dtype=torch.int64)
                dist.all_reduce(work_t, op=dist.ReduceOp.MAX, group=coord_gloo)
                any_work = bool(work_t.item())
            else:
                any_work = local_has_work

            if not any_work:
                if stop:
                    break
                continue

            events, _stats = engine.step(allow_graph=not args.enforce_eager)

            if dp_size == 1:
                if world_rank == 0 and events:
                    assert bridge is not None
                    for req_id, _toks, reason in events:
                        rem_p = r0_req_prefill.pop(req_id, 0)
                        if rem_p:
                            rep_p = r0_owners.get(req_id)
                            if rep_p is not None:
                                r0_prefill_rem[rep_p] = max(0, r0_prefill_rem[rep_p] - rem_p)
                        if reason is not None:
                            rep = r0_owners.pop(req_id, None)
                            if rep is not None:
                                r0_active[rep] = max(0, r0_active[rep] - 1)
                    bridge.publish_events(events)
            else:
                gathered = [None] * dist.get_world_size() if world_rank == 0 else None
                dist.gather_object(
                    events if world_rank in (0, peer_rank) else None,
                    gathered,
                    dst=0,
                    group=coord_gloo,
                )
                if world_rank == 0:
                    assert bridge is not None and gathered is not None
                    merged = (gathered[0] or []) + (gathered[peer_rank] or [])
                    for req_id, _toks, reason in merged:
                        rem_p = r0_req_prefill.pop(req_id, 0)
                        if rem_p:
                            rep_p = r0_owners.get(req_id)
                            if rep_p is not None:
                                r0_prefill_rem[rep_p] = max(0, r0_prefill_rem[rep_p] - rem_p)
                        if reason is not None:
                            rep = r0_owners.pop(req_id, None)
                            if rep is not None:
                                r0_active[rep] = max(0, r0_active[rep] - 1)
                    bridge.publish_events(merged)

        if not single:
            dist.barrier()
    finally:
        if bridge is not None:
            bridge.close()
        if engine is not None:
            engine.close()
        if coord_gloo is not None:
            dist.destroy_process_group(coord_gloo)
        if control_group is not None and control_group not in (dist.group.WORLD, coord_gloo):
            dist.destroy_process_group(control_group)
        destroy_model_parallel()
        if dist.is_initialized():
            dist.destroy_process_group()


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="dsv4_vllm ZMQ EngineCore DPCoordinator")
    p.add_argument("model", type=Path)
    p.add_argument("--ipc-dir", type=Path, required=True)
    p.add_argument("--served-model-name", type=str, default="dsv4")
    p.add_argument("--single-gpu", action="store_true")
    p.add_argument("--max-model-len", type=int, default=9216)
    p.add_argument("--max-requests", type=int, default=128)
    p.add_argument("--prefill-token-budget", type=int, default=2048)
    p.add_argument("--blocks", type=int, default=None)
    p.add_argument("--gpu-memory-utilization", type=float, default=0.94)
    p.add_argument("--memory-budget-gib", type=float, default=None)
    p.add_argument("--enforce-eager", action="store_true")
    p.add_argument("--dspark", action="store_true")
    p.add_argument("--dspark-verifier", choices=("block", "serial"), default="block")
    p.add_argument("--dspark-tokens", type=int, default=3)
    p.add_argument("--dspark-max-batch", type=int, default=16)
    p.add_argument("--adaptive-k", action="store_true")
    p.add_argument("--moe-backend", choices=("marlin", "deep_gemm", "deep_gemm_masked", "hybrid", "sm120_fp4"), default="marlin")
    p.add_argument("--mhc-backend", choices=("triton", "tilelang"), default="triton")
    p.add_argument("--compress-backend", choices=("triton", "cute"), default="triton")
    p.add_argument("--marlin-5090-tuned", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--fuse-mhc-fp8", action=argparse.BooleanOptionalAction, default=False)
    p.add_argument("--enable-tbo", action=argparse.BooleanOptionalAction, default=False)
    p.add_argument("--tbo-threshold", type=int, default=16)
    p.add_argument("--enable-fp8-comm", action=argparse.BooleanOptionalAction, default=False)
    p.add_argument("--enable-prefill-a2a", action=argparse.BooleanOptionalAction, default=False)
    p.add_argument("--sequence-parallel", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--ep-reduce-dtype", choices=("fp32", "bf16"), default="fp32")
    p.add_argument("--tp-reduce-dtype", choices=("fp32", "bf16"), default="fp32")
    p.add_argument("--async-scheduling", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--reserve-full-isl", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--c4-aux-streams", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--freeze-gc", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--numa-affinity", action=argparse.BooleanOptionalAction, default=True)
    return p


if __name__ == "__main__":
    main(build_parser().parse_args())
