"""Compare greedy token histories on both replicas for each one-row decode switch."""

import argparse
import json
import os
from pathlib import Path

import torch
import torch.distributed as dist

from minivllm.config import ModelConfig
from minivllm.model_loader import get_model
from minivllm.models.deepseek_v4.decode_options import DecodeOptions
from minivllm.models.deepseek_v4.parallel import LayerParallel
from minivllm.worker.gpu.dsv4_runner import DeepseekV4Runner


def generate(runner, prompt, active, count):
    device = runner.device
    runner.cache_tables.clear()
    pages = (len(prompt) + count + 63) // 64
    runner.table[1, :pages] = torch.arange(pages, 0, -1, device=device)
    for start in range(0, len(prompt), 256):
        chunk = prompt[start:start + 256]
        n = len(chunk)
        selected, _ = runner.step(
            chunk if active else [], range(start, start + n) if active else [],
            [1] * n if active else [], rows=n, decode=False,
            sample_rows=[n - 1] if active else [],
        )
    tokens = [int(selected[-1])] if active else []
    for j in range(count - 1):
        selected, info = runner.step(
            tokens[-1:], [len(prompt) + j] if active else [], [1] if active else [],
            rows=1, decode=True,
        )
        assert info["bucket"] == 1
        if active:
            tokens.append(int(selected[0]))
    return tokens


@torch.inference_mode()
def main(args):
    device = torch.device("cuda", int(os.environ["LOCAL_RANK"]))
    torch.cuda.set_device(device)
    dist.init_process_group("nccl", device_id=device)
    group = LayerParallel.eight_gpu()
    try:
        config = ModelConfig(model=str(args.model), max_model_len=9216,
                             hf_config=json.loads((args.model / "config.json").read_text()))
        model = get_model(config, device, layer_parallel=group, num_blocks=0, max_requests=2)
        workload = json.loads(args.workload.read_text())
        base = [token for prompt, _ in workload for token in prompt][:4096]
        modes = {
            "off": DecodeOptions(False, False, False),
            "shared": DecodeOptions(True, False, False),
            "c4": DecodeOptions(False, True, False),
            "ep": DecodeOptions(False, False, True),
            "on": DecodeOptions(),
        }
        result = {}
        for name, options in modes.items():
            model.allocate_cache(160, max_batch_tokens=256)
            runner = DeepseekV4Runner(model, max_requests=2, capture_sizes=(1,),
                                      c4_aux_streams=True, decode_options=options)
            try:
                runner.capture()
                histories = {}
                for length, active in ((128, True), (512, group.replica == 0),
                                       (2048, True), (4096, group.replica == 1)):
                    histories[str(length)] = generate(runner, base[:length], active, 128)
                result[name] = histories
                (args.output / f"rank-{group.rank}.json").write_text(json.dumps(result))
                assert histories == result["off"], (group.rank, name)
                dist.barrier()
                if group.rank == 0:
                    print(name, "passed", flush=True)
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
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    main(args)
