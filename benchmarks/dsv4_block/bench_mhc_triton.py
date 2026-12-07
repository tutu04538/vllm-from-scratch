"""Single-GPU numerical and CUDA-graph benchmark for experimental mHC kernels."""
import argparse
import json
import os
from pathlib import Path

import torch
import triton
from safetensors import safe_open

from minivllm.models.deepseek_v4.kernels import mhc
from minivllm.models.deepseek_v4.kernels import mhc_triton as alt
from minivllm.models.deepseek_v4.kernels.mhc_tiles import hc_head_fuse_tilelang


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', default='/data/syh/models/DeepSeek-V4-Flash-0731')
    parser.add_argument('--sizes', default='1,4,16,32,128,512')
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    torch.cuda.set_device(0)
    torch.manual_seed(124)
    model = Path(args.model)
    idx = json.loads((model / 'model.safetensors.index.json').read_text())['weight_map']
    names = ['layers.0.hc_attn_fn','layers.0.hc_attn_scale','layers.0.hc_attn_base',
             'layers.0.attn_norm.weight','hc_head_fn','hc_head_scale','hc_head_base']
    weights = {}
    for name in names:
        with safe_open(model / idx[name], framework='pt', device='cpu') as f:
            weights[name] = f.get_tensor(name).cuda().contiguous()
    fn, scale, base, norm, hfn, hs, hb = (weights[n] for n in names)
    eps = 1e-6
    result = {'device': torch.cuda.get_device_name(), 'cuda_visible_devices': os.environ.get('CUDA_VISIBLE_DEVICES'),
              'torch': torch.__version__, 'triton': triton.__version__, 'weights': names, 'cases': []}
    for m in map(int, args.sizes.split(',')):
        r = (torch.randn((m, 4, 4096), device='cuda') * .2).bfloat16()
        x = (torch.randn((m, 4096), device='cuda') * .1).bfloat16()
        # Obtain valid post/comb weights from actual checkpoint parameters.
        pp, cc, _ = mhc.mhc_pre_tilelang(r, fn, scale, base, eps, eps, eps, 2., 20, norm_weight=norm)
        def post_ref(): return mhc.mhc_post_tilelang(x, r, pp, cc)
        def post_alt(): return alt.post(x, r, pp, cc)
        def pre_ref(): return mhc.mhc_pre_tilelang(r, fn, scale, base, eps, eps, eps, 2., 20, norm_weight=norm)
        def pre_alt(): return alt.pre(r, fn, scale, base, eps, eps, eps, 2., 20, norm_weight=norm)
        def bridge_ref(): return mhc.mhc_fused_post_pre_tilelang(x, r, pp, cc, fn, scale, base, eps, eps, eps, 2., 20, norm_weight=norm)
        def bridge_alt(): return alt.bridge(x, r, pp, cc, fn, scale, base, eps, eps, eps, 2., 20, norm_weight=norm)
        o1, o2 = torch.empty((m,4096), device='cuda', dtype=torch.bfloat16), torch.empty((m,4096), device='cuda', dtype=torch.bfloat16)
        def head_ref(): hc_head_fuse_tilelang(r, hfn, hs, hb, o1, 4096, eps, eps, 4); return o1
        def head_alt(): alt.head(r, hfn, hs, hb, o2, 4096, eps, eps, 4); return o2
        for name, ref, test, labels in [('post',post_ref,post_alt,['residual']), ('pre',pre_ref,pre_alt,['post','comb','input']), ('bridge',bridge_ref,bridge_alt,['residual','post','comb','input']), ('head',head_ref,head_alt,['out'])]:
            a, b = ref(), test()
            a = (a,) if isinstance(a, torch.Tensor) else a
            b = (b,) if isinstance(b, torch.Tensor) else b
            errors = {}
            for label, av, bv in zip(labels, a, b):
                delta = (av.float() - bv.float()).abs()
                finite = bool(torch.isfinite(av).all() and torch.isfinite(bv).all())
                errors[label] = {'max_abs': delta.max().item(), 'mean_abs': delta.mean().item(),
                                 'rel_rms': (delta.square().mean().sqrt() / av.float().square().mean().sqrt().clamp_min(1e-20)).item(),
                                 'finite': finite, 'bit_equal': bool(torch.equal(av, bv))}
                if not finite or errors[label]['rel_rms'] > 0.02 or errors[label]['max_abs'] > 0.1:
                    raise AssertionError((m, name, label, errors[label]))
            torch.cuda.synchronize()
            t_ref = triton.testing.do_bench_cudagraph(ref, rep=120)
            t_test = triton.testing.do_bench_cudagraph(test, rep=120)
            case = {'m':m, 'component':name, 'tilelang_us':t_ref*1000, 'triton_us':t_test*1000,
                    'speedup':t_ref/t_test, 'errors':errors}
            result['cases'].append(case)
            print(json.dumps(case), flush=True)
    Path(args.output).write_text(json.dumps(result, indent=2))

if __name__ == '__main__':
    import triton.testing
    main()
