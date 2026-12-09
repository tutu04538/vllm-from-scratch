"""Paired CUDA-graph comparison for main attention compressor backends."""
import argparse
import json
import math
from pathlib import Path
from statistics import median
from types import SimpleNamespace

import torch
import triton
from minivllm.models.deepseek_v4.kernels.compress_cute import compress_norm_rope_store_cutedsl
from minivllm.models.deepseek_v4.kernels.compress_main_triton import compress_norm_rope_store_triton_main


def case(ratio, count, pattern):
    torch.manual_seed(142 + ratio + count)
    width = 1024 if ratio == 4 else 512
    if pattern == 'boundary':
        positions = torch.full((count,), 1024 + ratio - 1, device='cuda', dtype=torch.int64)
    elif pattern == 'nonboundary':
        positions = torch.full((count,), 1024, device='cuda', dtype=torch.int64)
    else:
        positions = torch.arange(1024, 1024 + count, device='cuda', dtype=torch.int64)
    rows = torch.arange(count, device='cuda', dtype=torch.int32)
    # Different physical pages per request, reused only across logically independent cases.
    state = torch.randn((512, 8, 2 * width), device='cuda')
    table = torch.randint(1, 512, (count, 256), device='cuda', dtype=torch.int32)
    slots = torch.ones(count, device='cuda', dtype=torch.int64)
    outslots = torch.arange(count, device='cuda', dtype=torch.int64)
    page = 64 if ratio == 4 else 2
    shape = (math.ceil(count / page), page, 584)
    caches = {b: torch.full(shape, 85, device='cuda', dtype=torch.uint8) for b in ('cute', 'triton')}
    scratch = torch.empty((count, 512), device='cuda')
    norm = torch.ones(512, device='cuda', dtype=torch.bfloat16)
    angles = torch.randn((2048, 32), device='cuda')
    trig = torch.cat((angles.cos(), angles.sin()), 1)
    kw = dict(state_cache=state, num_actual=count, token_to_req_indices=rows,
              positions=positions, slot_mapping=slots, block_table=table, block_size=8,
              state_width=width, cos_sin_cache=trig,
              k_cache_metadata=SimpleNamespace(slot_mapping=outslots), pdl_kwargs={},
              head_dim=512, rope_head_dim=64, compress_ratio=ratio,
              overlap=ratio == 4, use_fp4_cache=False, rms_norm_weight=norm,
              rms_norm_eps=1e-6, quant_block=64, token_stride=576, scale_dim=8,
              compress_scratch=scratch if ratio == 128 else None)
    fn = {'cute': compress_norm_rope_store_cutedsl, 'triton': compress_norm_rope_store_triton_main}
    for backend in fn:
        fn[backend](kv_cache=caches[backend], **kw)
    torch.cuda.synchronize()
    # Compare meaningful cache bytes, not unwritten page padding.
    worst, changed, active = 0.0, 0, 0
    a, b = (caches[name].view(shape[0], -1) for name in ('cute', 'triton'))
    for t, pos in enumerate(positions.tolist()):
        pg, off = divmod(t, page)
        da, db = a[pg,off*576:(off+1)*576], b[pg,off*576:(off+1)*576]
        sa, sb = a[pg,page*576+off*8:page*576+(off+1)*8], b[pg,page*576+off*8:page*576+(off+1)*8]
        if (pos + 1) % ratio:
            assert torch.equal(da, db) and torch.equal(sa, sb), ('unexpected write', ratio, t)
            continue
        active += 1
        changed += int(not torch.equal(da, db) or not torch.equal(sa, sb))
        def unpack(data, scales):
            non_rope = data[:448].view(torch.float8_e4m3fn).float().reshape(7,64)
            non_rope = non_rope * torch.exp2(scales[:7].float()[:,None]-127)
            return torch.cat((non_rope.flatten(), data[448:].view(torch.bfloat16).float()))
        x, y = unpack(da, sa), unpack(db, sb)
        error = (x-y).square().mean().sqrt() / x.square().mean().sqrt().clamp_min(1e-12)
        worst = max(worst, error.item())
        assert error.item() < 0.02, (ratio, t, error.item())
    return fn, caches, kw, dict(active=active, changed_records=changed, worst_rel_rms=worst)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('output', type=Path)
    parser.add_argument('--rep-ms', type=int, default=80)
    parser.add_argument('--ratio', type=int, choices=(4, 128), action='append')
    parser.add_argument('--rounds', type=int, default=1)
    args = parser.parse_args()
    results = []
    for ratio in (args.ratio or (4, 128)):
        for count in (1, 32, 128, 256):
            patterns = ('nonboundary', 'boundary') if count == 1 else ('mixed', 'boundary')
            for pattern in patterns:
                fns, caches, kw, correctness = case(ratio, count, pattern)
                times = {'cute': [], 'triton': []}
                for name in ('cute', 'triton', 'triton', 'cute') * args.rounds:
                    fn = fns[name]
                    ms = triton.testing.do_bench_cudagraph(lambda: fn(kv_cache=caches[name], **kw), rep=args.rep_ms)
                    times[name].append(ms * 1000)
                cute, triton_us = median(times['cute']), median(times['triton'])
                row = dict(ratio=ratio, tokens=count, pattern=pattern, **correctness,
                           cute_us=cute, triton_us=triton_us, ratio_triton_over_cute=triton_us/cute,
                           measurements_us=times)
                results.append(row)
                print(json.dumps(row), flush=True)
                args.output.write_text(json.dumps(results, indent=2))


if __name__ == '__main__':
    main()
