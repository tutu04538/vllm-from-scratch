# DeepSeek V4 mHC: optimized Triton backend

Measured 2026-12-06 on physical GPU 7, NVIDIA RTX 5090, CUDA_VISIBLE_DEVICES=7. Actual layer-0 attention and head weights with deterministic synthetic BF16 inputs; graph replay via triton.testing.do_bench_cudagraph(rep=120). Values are microseconds per callable, covering all captured GPU kernels but excluding JIT and host overhead. Original pre/bridge also uses DeepGEMM. Single run without fixed clocks; near-ties are within normal measurement variability.

| M | operation | original us | Triton us | original / Triton |
|---:|---|---:|---:|---:|
| 1 | post | 1.75 | 0.93 | 1.891 |
| 1 | pre | 7.90 | 5.27 | 1.500 |
| 1 | bridge | 4.98 | 4.97 | 1.003 |
| 1 | head | 5.73 | 3.73 | 1.536 |
| 4 | post | 1.98 | 1.00 | 1.972 |
| 4 | pre | 7.86 | 5.74 | 1.369 |
| 4 | bridge | 5.76 | 5.77 | 0.998 |
| 4 | head | 5.84 | 3.94 | 1.482 |
| 16 | post | 1.96 | 1.07 | 1.824 |
| 16 | pre | 7.88 | 5.53 | 1.426 |
| 16 | bridge | 9.41 | 6.56 | 1.434 |
| 16 | head | 5.94 | 4.06 | 1.464 |
| 32 | post | 1.99 | 1.24 | 1.604 |
| 32 | pre | 7.84 | 5.65 | 1.388 |
| 32 | bridge | 9.54 | 6.87 | 1.389 |
| 32 | head | 6.27 | 5.01 | 1.252 |
| 128 | post | 2.40 | 2.24 | 1.072 |
| 128 | pre | 8.11 | 7.89 | 1.028 |
| 128 | bridge | 10.18 | 10.22 | 0.996 |
| 128 | head | 9.73 | 9.84 | 0.989 |
| 512 | post | 6.72 | 6.78 | 0.990 |
| 512 | pre | 17.15 | 15.34 | 1.118 |
| 512 | bridge | 23.22 | 22.36 | 1.039 |
| 512 | head | 32.52 | 21.06 | 1.544 |

Triton projection uses TF32 Tensor Core for M >= 8, not bit-identical to the original. With real layer-0 FFN weights, random and zero inputs, with/without RMSNorm, 8 repeated transitions passed the script tolerances for M=4,16,512. For M=16, the final transition output relative RMS difference was 0.1444%; for M=512, 0.0921%. A three-layer forward smoke test uses real layer 0-2 mHC weights with stubbed attention/MoE (relative RMS 0 in that run). The separate TP4 × DP2 end-to-end, logits, and task checks are recorded in the [eight-GPU results](mhc_results/README.md).

Triton is the default mHC backend. Set `MINIVLLM_MHC_BACKEND=tilelang` before starting Python to select the TileLang fallback.

Reproduce on one idle physical GPU:

```bash
cd /data/syh/infra/vllm-from-scratch
source /data/syh/infra/stage1/tp8-sm120-8heads-fi0618/activate.sh
export CUDA_VISIBLE_DEVICES=7 PYTHONPATH="$PWD"
MHC_CHECK_TOKENS=16 python benchmarks/dsv4_block/check_mhc_triton.py
MHC_CHECK_TOKENS=512 python benchmarks/dsv4_block/check_mhc_triton.py
env -u MINIVLLM_MHC_BACKEND python benchmarks/dsv4_block/check_mhc_forward_dispatch.py
MINIVLLM_MHC_BACKEND=tilelang python benchmarks/dsv4_block/check_mhc_forward_dispatch.py --expected-backend tilelang
python benchmarks/dsv4_block/bench_mhc_triton.py --sizes 1,4,16,32,128,512 --output /tmp/mhc-bench.json
```
