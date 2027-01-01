"""Offline 8 GPU smoke sweep of real worker steps, not an HTTP benchmark.

One EngineCore per rank with identical commands per TP group and explicit seeds.
Keep all requests active for a fixed number of decode steps. All ranks enter
the same collectives. K=0 suppresses speculation with draft weights resident.
"""
import json
import os
import statistics
import time
from pathlib import Path

import torch
import torch.distributed as dist

from dsv4_vllm.distributed.numa import bind_rank_to_gpu_numa
from dsv4_vllm.distributed.parallel_state import destroy_distributed_environment
from dsv4_vllm.sampling_params import SamplingParams
from dsv4_vllm.v1.engine.coordinator import build_parser, build_vllm_config
from dsv4_vllm.v1.engine.core import EngineCore
from dsv4_vllm.v1.worker.gpu.worker import GPUWorker


@torch.inference_mode()
def main():
    rank = int(os.environ["LOCAL_RANK"])
    bind_rank_to_gpu_numa(rank)
    parser = build_parser()
    parser.add_argument("--sweep", choices=("base", "extra", "fixed", "prefill", "context", "tail"), default="base")
    args = parser.parse_args()
    assert args.dspark and args.blocks and args.enable_prefill_a2a and args.enable_prefill_tbo
    if args.sweep == "fixed":
        assert not args.adaptive_k and args.dspark_tokens == 3 and args.dspark_max_batch >= 64
    elif args.sweep != "prefill":
        assert args.adaptive_k and args.dspark_max_batch >= 32
    cfg = build_vllm_config(args)
    if not rank:
        print(f"sweep={args.sweep} dspark_max_batch={args.dspark_max_batch} "
              f"adaptive={args.adaptive_k} tp=4 dp=2 ep=8", flush=True)
    w = GPUWorker(cfg, local_rank=rank, global_rank=rank, world_size=8)
    w.init_device()
    w.load_model()
    if not rank:
        print("loaded", flush=True)
    w.initialize_cache(args.blocks)
    w.capture_model()
    runner = w.model_runner
    eng = EngineCore(cfg, w, freeze_gc=False)
    stream = runner.tbo_stream
    sources = json.loads(Path("benchmarks/data/seed42-256.json").read_text())
    min_prompt = 512 if args.sweep == "context" else 64
    prompts = [x[0] for x in sources if len(x[0]) >= min_prompt]
    assert len(prompts) >= 64
    serial = 0

    def start(b, k, length, temp, offset):
        nonlocal serial
        serial += 1
        eng.scheduler.num_spec_tokens = eng.dspark_max_candidates if k < 0 else k
        for i in range(b):
            idx = offset + 2 * i + rank // 4
            p = prompts[idx % len(prompts)]
            ids = (p * (length // len(p) + 1))[:length]
            eng.add_request(
                f"{serial}-{i}", ids, SamplingParams(
                    max_tokens=256, temperature=temp, top_p=0.95,
                    seed=42 + idx, ignore_eos=True,
                )
            )

    def step(k):
        if k < 0:
            return eng.step()[0]
        return eng.step(dspark_active=k > 0, num_spec_tokens_to_schedule=k)[0]

    def finish():
        result = eng.drain_batch_queue()
        for req in list(eng.scheduler.requests):
            eng.abort_request(req)
        assert eng.scheduler.num_preemptions == 0
        return result

    def begin():
        torch.cuda.synchronize()
        dist.barrier()
        torch.cuda.synchronize()
        return time.perf_counter()

    def elapsed(t):
        torch.cuda.synchronize()
        v = torch.tensor((time.perf_counter() - t) * 1000, device=w.device)
        dist.all_reduce(v, op=dist.ReduceOp.MAX)
        return v.item()

    def decode(b, k, temp, offset, steps):
        length = 512 if args.sweep == "context" else min(64, 2048 // b)
        start(b, k, length, temp, offset)
        for _ in range(4 + (length * b + 2047) // 2048):
            step(k)
        eng.drain_batch_queue()
        assert len(eng.scheduler.running) == b
        replays = sum(runner.cudagraph.replays.values())
        t = begin()
        events = []
        for _ in range(steps):
            events.extend(step(k))
        events.extend(finish())
        ms = elapsed(t)
        if k < 0:
            assert sum(runner.cudagraph.replays.values()) - replays == steps
        assert len(events) == steps * b
        total = torch.tensor(sum(len(e[1]) for e in events), device=w.device)
        dist.all_reduce(total)
        tokens = total.item() // 4
        if not rank:
            chosen = runner.speculator.select_num_candidates(b) if k < 0 else k
            print("decode", b, chosen, temp, offset, round(ms/steps, 3),
                  round(tokens/(2*b*steps), 3), round(tokens*1000/ms, 1), flush=True)

    if args.sweep == "base":
        for temp, offset in [(0.0, 0), (0.6, 64)]:
            for b in (1, 2, 3, 4, 8, 16, 24, 32):
                modes = [3, 4, 0] if b <= 4 else [0, 2, 3]
                for k in modes if not temp else reversed(modes):
                    decode(b, k, temp, offset, 16)
    elif args.sweep == "extra":
        for temp, offset in [(0.6, 130), (0.0, 172)]:
            for b in (1, 2, 3, 4, 6, 8, 12, 16, 24):
                for k in ([3, 4] if temp else [4, 3]):
                    decode(b, k, temp, offset, 32)
    elif args.sweep == "context":
        for temp, offset in [(0.0, 20), (0.6, 90)]:
            for b in (1, 3, 4, 8, 16, 24, 26, 32):
                for k in ([3, 4] if temp else [4, 3]):
                    decode(b, k, temp, offset, 24)
    elif args.sweep == "tail":
        assert args.dspark_max_batch >= 64
        for temp, offset in [(0.0, 40), (0.6, 120)]:
            for b in (33, 40, 48, 64):
                modes = [0, 1, -1] if b <= 40 else [0, -1]
                for k in modes if temp else reversed(modes):
                    decode(b, k, temp, offset, 16)
        w.close()
        destroy_distributed_environment()
        return
    elif args.sweep == "fixed":
        for b in (32, 33, 48, 64):
            for k in (0, 3):
                decode(b, k, 0.6, 30, 16)
        w.close()
        destroy_distributed_environment()
        return
    # Force the compared backends independently of production cutoffs.
    from dsv4_vllm.v1.worker.gpu import dp_utils
    dp_utils.UNEQUAL_DP_MIN_ROWS = 1
    dp_utils.PREFILL_TBO_MIN_ROWS = 1024
    dp_utils.UNEQUAL_TBO_MIN_ROWS = 1024
    # Equal DP lengths, or one short decode-like prompt on the peer.
    for asym in (False, True):
        for length in (128, 256, 384, 512, 640, 768, 1024, 1280, 1536, 1792, 2048):
            if args.sweep == "context" and (not asym or length < 512):
                continue
            modes = ["ag", "a2a"] + (["tbo"] if length >= 1024 else [])
            results = {key: [] for key in modes}
            for i in range(4):
                for key in modes[i % len(modes):] + modes[:i % len(modes)]:
                    runner.tbo_stream = stream if key == "tbo" else None
                    runner.supports_unequal_dp_eager = key != "ag"
                    for layer in w.model.model.layers:
                        layer.mlp.enable_prefill_a2a = key != "ag"
                        layer.mlp.prefill_a2a_min_rows = 0 if key != "ag" else 100000
                    start(1, 0, 16 if rank >= 4 and asym else length, 0, i)
                    t = begin()
                    ev = step(0) + finish()
                    ms = elapsed(t)
                    assert len(ev) == 1
                    if i:
                        results[key].append(round(ms, 2))
            if not rank:
                print("prefill", int(asym), length,
                      {k: statistics.median(v) for k, v in results.items()}, results, flush=True)
    # Exercise a captured decode after workspace growth and changing A2A modes.
    decode(4, 3, 0.0, 0, 16)
    w.close()
    destroy_distributed_environment()


if __name__ == "__main__":
    main()
