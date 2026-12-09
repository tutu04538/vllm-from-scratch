"""Single-GPU synthetic compressor benchmark (not an end-to-end benchmark)."""
import json
import math
from types import SimpleNamespace
import torch
import triton
from minivllm.models.deepseek_v4.kernels.compress_cute import compress_norm_rope_store_cutedsl
from minivllm.models.deepseek_v4.kernels.compress_main_triton import compress_norm_rope_store_triton_main


def main():
    results = []
    for ratio in (4, 128):
        for count in (1, 128, 256):
            torch.manual_seed(ratio + count)
            width = 1024 if ratio == 4 else 512
            positions = torch.arange(1024, 1024 + count, device='cuda', dtype=torch.int64)
            if count == 1:
                positions += ratio - 1
            rows = torch.arange(count, device='cuda', dtype=torch.int32)
            state = torch.randn((256, 8, 2 * width), device='cuda')
            table = torch.randint(1, 256, (count, 256), device='cuda', dtype=torch.int32)
            slots = torch.ones(count, device='cuda', dtype=torch.int64)
            outslots = torch.arange(count, device='cuda', dtype=torch.int64)
            page = 64 if ratio == 4 else 2
            cache = torch.zeros((math.ceil(count / page), page, 584), device='cuda', dtype=torch.uint8)
            scratch = torch.empty((count, 512), device='cuda')
            norm = torch.ones(512, device='cuda', dtype=torch.bfloat16)
            angles = torch.randn((2048, 32), device='cuda')
            trig = torch.cat((angles.cos(), angles.sin()), 1)
            kw = dict(state_cache=state, num_actual=count, token_to_req_indices=rows,
                      positions=positions, slot_mapping=slots, block_table=table, block_size=8,
                      state_width=width, cos_sin_cache=trig, kv_cache=cache,
                      k_cache_metadata=SimpleNamespace(slot_mapping=outslots), pdl_kwargs={},
                      head_dim=512, rope_head_dim=64, compress_ratio=ratio,
                      overlap=ratio == 4, use_fp4_cache=False, rms_norm_weight=norm,
                      rms_norm_eps=1e-6, quant_block=64, token_stride=576, scale_dim=8,
                      compress_scratch=scratch if ratio == 128 else None)
            for name, fn in [('cute', compress_norm_rope_store_cutedsl),
                             ('triton', compress_norm_rope_store_triton_main)]:
                fn(**kw)
                torch.cuda.synchronize()
                ms = triton.testing.do_bench_cudagraph(lambda: fn(**kw), rep=500)
                results.append(dict(ratio=ratio, tokens=count, backend=name, us=ms * 1000))
                print(json.dumps(results[-1]), flush=True)


if __name__ == '__main__':
    main()
