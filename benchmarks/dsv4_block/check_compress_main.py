"""Compare paged main-compressor cache records on a single GPU."""
import math
from types import SimpleNamespace
import torch
from minivllm.models.deepseek_v4.kernels.compress_cute import compress_norm_rope_store_cutedsl
from minivllm.models.deepseek_v4.kernels.compress_main_triton import compress_norm_rope_store_triton_main


def run(ratio, seed):
    torch.manual_seed(400 + ratio + seed)
    dev = 'cuda'
    positions = torch.tensor(list(range(260)) + [383, 511, 767, 1023], device=dev)
    n = len(positions)
    width = 1024 if ratio == 4 else 512
    state = torch.randn((145, 8, 2 * width), device=dev, dtype=torch.float32)
    table = torch.randint(1, 145, (n, 128), device=dev, dtype=torch.int32)
    rows = torch.arange(n, device=dev, dtype=torch.int32)
    slots = torch.arange(1, n + 1, device=dev, dtype=torch.int64)
    slots[5] = -1
    outslots = torch.arange(n, device=dev, dtype=torch.int64)
    page = 64 if ratio == 4 else 2
    pages = math.ceil(n / page)
    norm = torch.randn(512, device=dev, dtype=torch.bfloat16)
    angles = torch.randn((1024, 32), device=dev)
    trig = torch.cat((angles.cos(), angles.sin()), dim=1).contiguous()
    kwargs = dict(state_cache=state, num_actual=n, token_to_req_indices=rows,
                  positions=positions, slot_mapping=slots, block_table=table,
                  block_size=8, state_width=width, cos_sin_cache=trig,
                  k_cache_metadata=SimpleNamespace(slot_mapping=outslots), pdl_kwargs={},
                  head_dim=512, rope_head_dim=64, compress_ratio=ratio,
                  overlap=ratio == 4, use_fp4_cache=False, rms_norm_weight=norm,
                  rms_norm_eps=1e-6, quant_block=64, token_stride=576, scale_dim=8)
    a = torch.full((pages, page, 584), 0x55, device=dev, dtype=torch.uint8)
    b = a.clone()
    compress_norm_rope_store_cutedsl(kv_cache=a, **kwargs)
    compress_norm_rope_store_triton_main(kv_cache=b, **kwargs)
    torch.cuda.synchronize()
    if seed == 0:
        before = b.clone()
        scratch = torch.empty((n, 512), device=dev, dtype=torch.float32) if ratio == 128 else None
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            compress_norm_rope_store_triton_main(kv_cache=b, compress_scratch=scratch, **kwargs)
        graph.replay()
        torch.cuda.synchronize()
        assert torch.equal(before, b), ('graph and eager differ', ratio)
    flat_a, flat_b = a.view(pages, -1), b.view(pages, -1)
    changed, worst = 0, 0.0
    for t, p in enumerate(positions.tolist()):
        pg, idx = divmod(t, page)
        active = slots[t].item() >= 0 and (p + 1) % ratio == 0
        da, db = flat_a[pg, idx*576:(idx+1)*576], flat_b[pg, idx*576:(idx+1)*576]
        sa, sb = flat_a[pg, page*576+idx*8:page*576+(idx+1)*8], flat_b[pg, page*576+idx*8:page*576+(idx+1)*8]
        if active:
            xa = da[:448].view(torch.float8_e4m3fn).float().reshape(7,64) * torch.exp2(sa[:7].float()[:,None]-127)
            xb = db[:448].view(torch.float8_e4m3fn).float().reshape(7,64) * torch.exp2(sb[:7].float()[:,None]-127)
            ra = da[448:].view(torch.bfloat16).float()
            rb = db[448:].view(torch.bfloat16).float()
            err = torch.cat(((xa-xb).flatten(), ra-rb))
            ref = torch.cat((xa.flatten(), ra))
            rel = (err.square().mean().sqrt() / ref.square().mean().sqrt().clamp_min(1e-12)).item()
            changed += int(not torch.equal(da, db) or not torch.equal(sa, sb))
            worst = max(worst, rel)
            assert rel < 0.02
        else:
            assert torch.equal(da, db) and torch.equal(sa, sb), ('unexpected write', ratio, p)
    print('ratio', ratio, 'seed', seed, 'positions', n, 'different_records', changed, 'worst_rel_rms', worst, flush=True)


if __name__ == '__main__':
    for ratio in (4, 128):
        for seed in range(5):
            run(ratio, seed)
