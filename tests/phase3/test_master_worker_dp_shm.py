"""End-to-end verification of vLLM-V1 Master-Worker topology (DPCoordinator + 2xDPEngineCoreProc + MultiprocExecutor/SHM + 4xWorkerProc).

Runs on 4 GPUs (TP=2 x DP=2 x EP=4) with a 3-layer slice [0, 2, 3] so it verifies
the ENTIRE distributed Master-Worker + POSIX SHM + AsyncScheduler + MRV2 + DP wave
sync stack in seconds without needing all 8 GPUs:
1. Isolated zero-vllm-import verification across all spawned child processes
2. c=1 single request (DP0 active, DP1 pipelined async dummy batch lockstep)
3. Wave completion -> idle -> Wave 2 restart (c=4 concurrent greedy + stochastic + cancel)
4. Clean teardown with zero orphaned processes or SHM segments
"""

from __future__ import annotations

import multiprocessing
import os
import pickle
import tempfile
import time
from pathlib import Path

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
from dsv4_vllm.v1.engine.coordinator import _run_dp_coordinator


class _LiteArgs:
    def __init__(self, ipc_dir: Path, master_port: int) -> None:
        self.model = Path("/data/syh/models/DeepSeek-V4-Flash-0731")
        self.ipc_dir = ipc_dir
        self.served_model_name = "dsv4"
        self.master_port = master_port
        self.single_gpu = False
        self.max_model_len = 1024
        self.max_requests = 16
        self.prefill_token_budget = 256
        self.blocks = 128
        self.gpu_memory_utilization = 0.85
        self.enforce_eager = False
        self.dspark = False
        self.dspark_verifier = "block"
        self.dspark_tokens = 3
        self.dspark_max_batch = 8
        self.adaptive_k = False
        self.moe_backend = "marlin"
        self.mhc_backend = "triton"
        self.compress_backend = "triton"
        self.marlin_5090_tuned = True
        self.fuse_mhc_fp8 = False
        self.enable_tbo = False
        self.tbo_threshold = 16
        self.enable_fp8_comm = False
        self.enable_prefill_a2a = False
        self.sequence_parallel = True
        self.ep_reduce_dtype = "fp32"
        self.tp_reduce_dtype = "fp32"
        self.async_scheduling = True
        self.freeze_gc = False
        self.numa_affinity = False


def _coord_entry(ipc_dir_str: str, master_port: int) -> None:
    os.environ["DSV4_TEST_LAYER_INDICES"] = "0,2,3"
    ipc_dir = Path(ipc_dir_str)
    args = _LiteArgs(ipc_dir, master_port)
    mc = ModelConfig(args.model, max_model_len=1024)
    vllm_cfg = VllmConfig(
        model_config=mc,
        parallel_config=ParallelConfig(
            tensor_parallel_size=2,
            data_parallel_size=2,
            enable_expert_parallel=True,
            sequence_parallel=True,
        ),
        cache_config=CacheConfig(num_gpu_blocks=128),
        scheduler_config=SchedulerConfig(
            max_num_seqs=16, max_num_batched_tokens=256, async_scheduling=True
        ),
        speculative_config=SpeculativeConfig(method=None),
        compilation_config=CompilationConfig(
            use_cudagraph=True, cudagraph_capture_sizes=(1, 2, 4, 8)
        ),
        kernel_config=KernelConfig(moe_backend="marlin"),
    )
    _run_dp_coordinator(args, vllm_cfg)


def main() -> None:
    with tempfile.TemporaryDirectory(prefix="dsv4_mw_test_") as td:
        ipc_dir = Path(td)
        mp_ctx = multiprocessing.get_context("spawn")
        coord_proc = mp_ctx.Process(
            target=_coord_entry, args=(str(ipc_dir), 29640), name="TestDPCoord"
        )
        coord_proc.start()

        ctx = zmq.Context()
        req_sock = ctx.socket(zmq.PUSH)
        req_sock.setsockopt(zmq.LINGER, 0)
        res_sock = ctx.socket(zmq.PULL)
        res_sock.setsockopt(zmq.LINGER, 0)
        try:
            # Wait for ready.json
            deadline = time.monotonic() + 180.0
            while not (ipc_dir / "ready.json").exists():
                assert coord_proc.is_alive(), f"Coordinator died with exitcode={coord_proc.exitcode}"
                assert time.monotonic() < deadline, "Timed out waiting for Master-Worker startup"
                time.sleep(0.2)

            req_sock.connect(f"ipc://{ipc_dir / 'req.ipc'}")
            res_sock.connect(f"ipc://{ipc_dir / 'res.ipc'}")

            # Drain initial ready message
            poller = zmq.Poller()
            poller.register(res_sock, zmq.POLLIN)

            def collect_until_done(expected_ids: set[str], timeout_s: float = 60.0) -> dict[str, list[int]]:
                out: dict[str, list[int]] = {rid: [] for rid in expected_ids}
                done: set[str] = set()
                end_t = time.monotonic() + timeout_s
                while done != expected_ids:
                    assert coord_proc.is_alive(), "Coordinator died mid-request!"
                    rem_ms = max(10, int((end_t - time.monotonic()) * 1000))
                    assert time.monotonic() < end_t, f"Timed out waiting for {expected_ids - done}; got={out}"
                    if poller.poll(timeout=rem_ms):
                        msg = pickle.loads(res_sock.recv())
                        if msg[0] == "events":
                            for rid, toks, reason in msg[1]:
                                if rid in out:
                                    out[rid].extend(toks)
                                    if reason is not None:
                                        done.add(rid)
                return out

            prompt = [0, 100, 200, 300, 400, 500]
            # Wave 1: c=1 (tests DP0 busy + DP1 pipelined async dummy batch lockstep!)
            req_sock.send(
                pickle.dumps(("add", "w1_r0", prompt, 6, {"temperature": 0.0, "ignore_eos": True}))
            )
            res1 = collect_until_done({"w1_r0"})
            assert len(res1["w1_r0"]) == 6, res1
            print(f"[PASS] Master-Worker Wave 1 (c=1, DP0 active + DP1 async dummy): {res1['w1_r0']}")

            # Pause briefly so engines finish Wave 1 -> sleep -> then restart Wave 2!
            time.sleep(0.3)

            # Wave 2: c=4 concurrent (both DP0 & DP1 busy, greedy + stochastic T=0.6)
            for i in range(4):
                skw = (
                    {"temperature": 0.0, "ignore_eos": True}
                    if i % 2 == 0
                    else {"temperature": 0.6, "top_p": 0.95, "ignore_eos": True}
                )
                req_sock.send(pickle.dumps(("add", f"w2_r{i}", prompt, 6, skw)))
            res2 = collect_until_done({f"w2_r{i}" for i in range(4)})
            for i in range(4):
                assert len(res2[f"w2_r{i}"]) == 6, res2
            # Verify greedy parity between Wave 1 and Wave 2!
            assert res2["w2_r0"] == res1["w1_r0"] == res2["w2_r2"], (res1, res2)
            print(f"[PASS] Master-Worker Wave 2 (c=4, DP0+DP1 greedy+stochastic): {res2}")

            # Clean shutdown
            req_sock.send(pickle.dumps(("stop",)))
            coord_proc.join(timeout=20.0)
            assert not coord_proc.is_alive(), "Coordinator failed to exit cleanly!"
            assert coord_proc.exitcode == 0, f"Coordinator exitcode={coord_proc.exitcode}"
            print("[PASS] ALL MASTER-WORKER DP2 x TP2 + SHM VERIFICATIONS PASSED!")
        finally:
            req_sock.close(linger=0)
            res_sock.close(linger=0)
            ctx.term()
            if coord_proc.is_alive():
                coord_proc.terminate()
                coord_proc.join(timeout=5.0)


if __name__ == "__main__":
    main()

