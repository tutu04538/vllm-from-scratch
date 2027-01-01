"""Repeat real prefill + graph decode on TP2/4 x DP2 without patching any kernels.

Run with torchrun --standalone --nproc-per-node=4 tests/phase4/test_ordered_worker.py
and the coordinator's model path, IPC directory and SM120 flags. By default only
layers 0, 2 and 3 are loaded. --full-model requires the 8-GPU configuration.
"""
import os

import torch
import torch.distributed as dist

from dsv4_vllm.distributed.parallel_state import destroy_distributed_environment
from dsv4_vllm.sampling_params import SamplingParams
from dsv4_vllm.v1.engine.coordinator import build_parser, build_vllm_config
from dsv4_vllm.v1.engine.core import EngineCore
from dsv4_vllm.v1.worker.gpu.worker import GPUWorker


@torch.inference_mode()
def main():
    parser = build_parser()
    parser.add_argument("--full-model", action="store_true")
    args = parser.parse_args()
    rank = int(os.environ["LOCAL_RANK"])
    world = int(os.environ["WORLD_SIZE"])
    assert world in (4, 8) and (not args.full_model or world == 8)
    assert args.moe_backend == "sm120_fp4" and args.enable_fp8_comm
    assert args.enable_prefill_a2a and args.enable_prefill_tbo and args.sequence_parallel
    assert not args.dspark and not args.enforce_eager and not args.enable_prefix_caching
    assert args.prefill_token_budget >= 2048 and args.max_model_len >= 2050
    cfg = build_vllm_config(args)
    cfg.parallel_config.tensor_parallel_size = world // 2
    worker = GPUWorker(
        cfg, local_rank=rank, global_rank=rank, world_size=world,
        layer_indices=None if args.full_model else [0, 2, 3],
    )
    worker.init_device()
    try:
        worker.load_model()
        worker.initialize_cache(args.blocks)
        worker.capture_model(sizes=(1, 8))
        runner = worker.model_runner
        assert runner.supports_unequal_dp_eager and runner.tbo_stream is not None
        engine = EngineCore(cfg, worker, freeze_gc=False)
        for case, (b, left, right) in enumerate([
            (8, 32, 32), (1, 1024, 1024), (1, 1536, 16),
            (1, 2048, 2048), (1, 2048, 16), (8, 32, 32),
        ]):
            length = left if rank < world // 2 else right
            before = runner.cudagraph.replays[b]
            ref = None
            for trial in range(5):
                for i in range(b):
                    prompt = [(100 + 37*i + j*13) % 10000 for j in range(length)]
                    engine.add_request(
                        f"{case}-{trial}-{i}", prompt,
                        SamplingParams(temperature=0.0, max_tokens=2, ignore_eos=True),
                    )
                tokens, hidden = [], []
                for n in (length*b, b):
                    events = engine.step()[0] + engine.drain_batch_queue()
                    assert len(events) == b
                    tokens.extend(ids for _, ids, _ in events)
                    hidden.append(runner.last_hidden(n)[:n].view(torch.int16).clone())
                if engine.has_work():
                    assert not engine.step()[0] and not engine.drain_batch_queue()
                assert not engine.has_work() and not engine.scheduler.num_preemptions
                if ref is None:
                    ref = tokens, hidden
                else:
                    same = tokens == ref[0] and all(
                        torch.equal(x, y) for x, y in zip(hidden, ref[1])
                    )
                    ok = torch.tensor(int(same), device=worker.device)
                    dist.all_reduce(ok, op=dist.ReduceOp.MIN)
                    assert ok.item(), (case, trial)
            assert runner.cudagraph.replays[b] - before == 5
            if rank == 0:
                print(f"PASS EP{world} B={b} lengths={left}/{right} repeats=5", flush=True)
    finally:
        worker.close()
        destroy_distributed_environment()


if __name__ == "__main__":
    main()
