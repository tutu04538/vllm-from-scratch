"""Check all GC/C4 modes against serial greedy decoding on eight ranks."""

import argparse
import gc
import json
import os
from pathlib import Path

import torch
import torch.distributed as dist

from check_async_decode import exercise
from minivllm.config import ModelConfig
from minivllm.model_loader import get_model
from minivllm.models.deepseek_v4.parallel import LayerParallel
from minivllm.worker.gpu.dsv4_memory import memory_snapshot, size_runner


@torch.inference_mode()
def main(args):
    rank = int(os.environ["LOCAL_RANK"])
    device = torch.device("cuda", rank)
    torch.cuda.set_device(device)
    initial = memory_snapshot(device)
    cases = json.loads(args.workload.read_text())[:32]
    # Cross the first 512 compressed entries on both replicas. This exercises
    # both compressed-cache writers and the long-context index reader.
    for i in (4, 5):
        prompt = cases[i][0]
        cases[i][0] = (prompt * (2304 // len(prompt) + 1))[:2304]

    dist.init_process_group("nccl", device_id=device)
    group = LayerParallel.eight_gpu()
    try:
        config = ModelConfig(
            model=str(args.model), max_model_len=9216,
            hf_config=json.loads((args.model / "config.json").read_text()),
        )
        model = get_model(config, device, layer_parallel=group, num_blocks=0, max_requests=128)
        results = {}
        for streams in (False, True):
            runner, _ = size_runner(model, initial, blocks=10600, prefill_token_budget=512,
                                    c4_aux_streams=streams)
            try:
                if not streams:
                    oracle = exercise(runner, group.replica, cases, 129279, freeze_gc=False)
                    stop = oracle["tokens"]["stop"][2] if group.replica == 1 else None
                for freeze in (False, True):
                    existing = gc.get_freeze_count()
                    result = exercise(runner, group.replica, cases, stop, freeze_gc=freeze)
                    assert gc.get_freeze_count() == existing
                    key = f"gc{int(freeze)}-c4{int(streams)}"
                    results[key] = result
                    (args.output / f"rank-{rank}.json").write_text(json.dumps(results))
                    for field in ("tokens", "reasons", "cancelled"):
                        assert result[field] == results["gc0-c40"][field], (rank, key, field)
                    dist.barrier()
                    if rank == 0:
                        print(key, "passed", flush=True)
            finally:
                runner.close()
                del runner
                model.caches.clear()
                torch.cuda.empty_cache()
    finally:
        dist.destroy_process_group(group.group)
        dist.destroy_process_group()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("workload", type=Path)
    parser.add_argument("output", type=Path)
    main(parser.parse_args())
