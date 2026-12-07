"""Correctness checks for experimental Triton mHC on one GPU."""
import json
import os
from pathlib import Path
import torch
from safetensors import safe_open
from minivllm.models.deepseek_v4.kernels import mhc, mhc_triton

torch.cuda.set_device(0)
torch.manual_seed(5678)
p = Path('/data/syh/models/DeepSeek-V4-Flash-0731')
idx = json.loads((p / 'model.safetensors.index.json').read_text())['weight_map']
def get(name):
    with safe_open(p / idx[name], framework='pt', device='cpu') as f:
        return f.get_tensor(name).cuda().contiguous()
fn, scale, base, norm = [get('layers.0.' + n) for n in ['hc_ffn_fn','hc_ffn_scale','hc_ffn_base','ffn_norm.weight']]
eps = 1e-6
M = int(os.environ.get("MHC_CHECK_TOKENS", "4"))
def compare(a, b, label, max_rel=.02, max_abs=.1):
    for i, (x, y) in enumerate(zip(a, b)):
        assert x.shape == y.shape and x.dtype == y.dtype
        d = (x.float() - y.float()).abs()
        rel = (d.square().mean().sqrt() / x.float().square().mean().sqrt().clamp_min(1e-20)).item()
        maximum = d.max().item()
        assert torch.isfinite(y).all() and rel < max_rel and maximum < max_abs, (label,i,rel,maximum)
        print(label, i, 'rel_rms', rel, 'max_abs', maximum, flush=True)

for mode in ['random', 'zeros']:
    r = ((torch.randn((M,4,4096), device='cuda')*.2) if mode == 'random' else torch.zeros((M,4,4096),device='cuda')).bfloat16()
    x = (torch.randn((M,4096),device='cuda')*.1).bfloat16()
    for weight in [None, norm]:
        ref = mhc.mhc_pre_tilelang(r,fn,scale,base,eps,eps,eps,2.,20,norm_weight=weight)
        got = mhc_triton.pre(r,fn,scale,base,eps,eps,eps,2.,20,norm_weight=weight)
        compare(ref,got,mode + ('_norm' if weight is not None else '_no_norm'))
        ref_b = mhc.mhc_fused_post_pre_tilelang(x,r,ref[0],ref[1],fn,scale,base,eps,eps,eps,2.,20,norm_weight=weight)
        got_b = mhc_triton.bridge(x,r,ref[0],ref[1],fn,scale,base,eps,eps,eps,2.,20,norm_weight=weight)
        compare(ref_b,got_b,mode + '_bridge')

# Exercise repeated post/pre transitions with identical synthetic branch outputs.
r0 = (torch.randn((M,4,4096),device='cuda')*.2).bfloat16()
refp = mhc.mhc_pre_tilelang(r0,fn,scale,base,eps,eps,eps,2.,20,norm_weight=norm)
altp = mhc_triton.pre(r0,fn,scale,base,eps,eps,eps,2.,20,norm_weight=norm)
rr, ar = r0, r0
for step in range(8):
    branch = (torch.randn((M,4096),device='cuda')*.01).bfloat16()
    rr, *refp = mhc.mhc_fused_post_pre_tilelang(branch,rr,refp[0],refp[1],fn,scale,base,eps,eps,eps,2.,20,norm_weight=norm)
    ar, *altp = mhc_triton.bridge(branch,ar,altp[0],altp[1],fn,scale,base,eps,eps,eps,2.,20,norm_weight=norm)
compare((rr,*refp),(ar,*altp),'eight_transitions',max_rel=.05,max_abs=.3)
print('PASS', flush=True)
