"""C128 against independent torch float64 math, including cache decoding."""
import math
from types import SimpleNamespace
import torch
from minivllm.models.deepseek_v4.kernels.compress_cute import compress_norm_rope_store_cutedsl
from minivllm.models.deepseek_v4.kernels.compress_main_triton import compress_norm_rope_store_triton_main


def run(seed, logits_scale):
    torch.manual_seed(seed)
    n = 32
    device = 'cuda'
    positions = torch.tensor(([127, 255, 383, 511, 1023, 1151, 2047, 4095] * 4), device=device)
    state = torch.randn((180, 8,1024),device=device)
    state[:,:,512:] *= logits_scale
    table = torch.randint(1,180,(n,512),device=device,dtype=torch.int32)
    rows = torch.arange(n,device=device,dtype=torch.int32)
    slots = torch.ones(n,device=device,dtype=torch.int64)
    slots[1] = -1
    output_slots = torch.arange(n,device=device,dtype=torch.int64)
    output_slots[2] = -1
    norm = torch.randn(512,device=device,dtype=torch.bfloat16)
    angle = torch.randn((4096,32),device=device)
    trig = torch.cat((angle.cos(),angle.sin()),1)
    scratch = torch.empty((n,512),device=device)
    caches = {name: torch.full((math.ceil(n/2),2,584),85,device=device,dtype=torch.uint8) for name in ('cute','triton')}
    common = dict(state_cache=state,num_actual=n,token_to_req_indices=rows,positions=positions,
                  slot_mapping=slots,block_table=table,block_size=8,state_width=512,
                  cos_sin_cache=trig,k_cache_metadata=SimpleNamespace(slot_mapping=output_slots),
                  pdl_kwargs={},head_dim=512,rope_head_dim=64,compress_ratio=128,overlap=False,
                  use_fp4_cache=False,rms_norm_weight=norm,rms_norm_eps=1e-6,quant_block=64,
                  token_stride=576,scale_dim=8,compress_scratch=scratch)
    for name, fn in [('cute',compress_norm_rope_store_cutedsl),('triton',compress_norm_rope_store_triton_main)]:
        fn(kv_cache=caches[name],**common)
    torch.cuda.synchronize()
    pos = positions[:,None]-127+torch.arange(128,device=device)[None,:]
    blocks = table.gather(1,(pos//8).long()).long()
    st = state[blocks, pos%8].double()
    weighted = (st[:,:,:512]*st[:,:,512:].softmax(dim=1)).sum(dim=1)
    normalized = weighted * torch.rsqrt(weighted.square().mean(dim=1,keepdim=True)+1e-6)*norm.double()
    rope = normalized[:,448:].reshape(n,32,2)
    trig_idx = ((positions//128)*128).long()
    c,s = trig[trig_idx,:32].double(),trig[trig_idx,32:].double()
    expected = torch.cat((normalized[:,:448],torch.stack((rope[:,:,0]*c-rope[:,:,1]*s,rope[:,:,1]*c+rope[:,:,0]*s),2).reshape(n,64)),1)
    decoded = {}
    for name, cache in caches.items():
        flat=cache.view(-1,2*584)
        chunks=[]
        for t in range(n):
            pg,off=divmod(t,2)
            data=flat[pg,off*576:(off+1)*576]
            scales=flat[pg,1152+off*8:1160+off*8]
            if t in (1,2):
                assert (data==85).all() and (scales==85).all(), ('invalid wrote',name,t)
                chunks.append(torch.zeros(512,device=device))
                continue
            nonrope=data[:448].view(torch.float8_e4m3fn).float().reshape(7,64)*torch.exp2(scales[:7].float()[:,None]-127)
            chunks.append(torch.cat((nonrope.flatten(),data[448:].view(torch.bfloat16).float())))
        decoded[name]=torch.stack(chunks).double()
    mask=torch.ones(n,device=device,dtype=torch.bool); mask[[1,2]]=False
    def rrms(a,b):
        return ((a-b).square().mean(1).sqrt()/b.square().mean(1).sqrt().clamp_min(1e-12))[mask].max().item()
    vt=rrms(decoded['triton'],expected); vc=rrms(decoded['cute'],expected); cross=rrms(decoded['triton'],decoded['cute'])
    print(f'seed={seed} logits_scale={logits_scale} triton_vs_fp64={vt:.7g} cute_vs_fp64={vc:.7g} triton_vs_cute={cross:.7g}',flush=True)
    assert vt < 0.06 and vc < 0.06 and cross < 0.02

if __name__=='__main__':
    for seed in range(3):
        for scale in (0.1,1.0,8.0):
            run(seed,scale)
