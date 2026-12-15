# `dsv4_vllm` — vLLM V1 + MRV2 Aligned DeepSeek-V4-Flash Engine for 8×RTX 5090

`dsv4_vllm` (branch `5090-dsv4-vllm`) is a clean, standalone inference framework for **DeepSeek-V4-Flash-0731** on **8×RTX 5090 (SM120, 32 GiB GDDR7, dual-socket PCIe without NVLink)**, strictly modeled after **vLLM V1 (0.28.0) + Model Runner V2 (MRV2)** with zero runtime `vllm` imports (verified under `benchmarks/isolated.py`).

## Headline 8×RTX 5090 Serving Results (`vllm bench serve`, `TP4×DP2×EP8`, `failed=0`)

Full 4-suite report & root-cause analysis: [docs/benchmark_8x5090_report.md](docs/benchmark_8x5090_report.md)

| Suite / Case | `vllm-dp4-marlin` | `vllm-dp4-deepgemm` | **`dsv4-vllm-sm120fp4`** | Gain vs Marlin / DeepGEMM |
|---|---:|---:|---:|---:|
| **Pareto `c=1`** (`512/256, T=0`) | `87.17` (`10.66ms`) | `77.81` (`11.98ms`) | **`94.38 tok/s` (`8.82ms`)** | **+8.3% / +21.3%** (`-17%/-26% TPOT`) |
| **Pareto `c=16`** (`512/256, T=0`) | `512.43` (`23.37ms`) | `401.89` (`34.70ms`) | **`1018.24 tok/s` (`11.93ms`)** | **+98.7% / +153.4%** (`-49%/-66% TPOT`) |
| **Pareto `c=128`** (`512/256, T=0`) | `2396.98` (`44.35ms`) | `2338.86` (`46.98ms`) | **`2831.74 tok/s` (`35.13ms`)** | **+18.1% / +21.1%** (`-21%/-25% TPOT`) |
| **LongCtx 4K `c=32`** (`4096/256`) | `525.14` (`44.80ms`) | `605.39` (`39.92ms`) | **`599.07 tok/s` (`32.99ms`)** | **+14.1% vs Marlin, `-17%/-26% TPOT`** |
| **ShareGPT `QPS=4`** (`T=0.6`) | `534.69` (`106.0ms`) | `537.76` (`68.9ms`) | **`625.82 tok/s` (`27.76ms`)** | **+17.0% / +16.4%** (`5.7–7.7× TTFT`) |
| **ShareGPT `QPS=8`** (`T=0.6`) | `785.21` (`84.9ms`) | `747.65` (`67.0ms`) | **`882.24 tok/s` (`32.33ms`)** | **+12.4% / +18.0%** (`5.6–8.7× TTFT`) |
| **ShareGPT `QPS=16`** (`T=0.6`) | `862.74` (`97.1ms`) | `945.08` (`66.3ms`) | **`1056.40 tok/s` (`54.82ms`)** | **+22.4% / +11.8%** (`-17%/-44% TPOT`) |
| **Stochastic `c=16`** (`T=0.6`) | `837.89` (`16.21ms`) | `795.57` (`17.52ms`) | **`993.78 tok/s` (`13.22ms`)** | **+18.6% / +24.9%** (`-18%/-25% TPOT`) |

## Architecture & Review Guides

- **Phase 1 — Config, Distributed, Kernels, FusedMoE, & Model** ([docs/phase1_review_guide.md](docs/phase1_review_guide.md))
  - `dsv4_vllm/config/` (`VllmConfig` + 7 sub-configs), `dsv4_vllm/distributed/parallel_state.py` (`GroupCoordinator` TP4×DP2×EP8 + SP)
  - Leaf-level SM120 kernels (`dsv4_vllm/csrc/` + `dsv4_vllm/csrc_sm120_w4a8/` + `dsv4_vllm/kernels/`: CUDA W4A8 V2, Triton, TileLang mHC, CuTe DSL compressor)
  - Pluggable `FusedMoE` (`Sm120Fp4Mxfp4Experts` native W4A8 V2 + buffer-aliased DeepGEMM prefill, `MarlinMxfp4Experts`, `DeepGemmMxfp4Experts`) & `DeepseekV4ForCausalLM`
- **Phase 2 — V1 Core Scheduler, Hybrid KV Manager, MRV2 Runner, & Sampler** ([docs/phase2_review_guide.md](docs/phase2_review_guide.md))
  - `dsv4_vllm/v1/core/` (`BlockPool`, `HybridKVCacheCoordinator`, `Scheduler`, `AsyncScheduler`)
  - `dsv4_vllm/v1/worker/gpu/` (`StagedWriteTensor`, `BlockTables`, `DeepSeekV4WindowTables`, `CUDAGraphManager`, `GPUModelRunner`, `GPUWorker`, exact binary-search `memory_profiler.py`)
  - `dsv4_vllm/v1/sample/` (zero-H2D async FlashInfer `Sampler`, lossless `RejectionSampler`)
- **Phase 3 — DSpark Speculative Decoding, EngineCore + ZMQ DPCoordinator, & OpenAI Server** ([docs/phase3_review_guide.md](docs/phase3_review_guide.md))
  - `dsv4_vllm/v1/spec_decode/` (`DSparkDraftModel`, `DSparkProposer` greedy + vectorized 1-sync stochastic)
  - `dsv4_vllm/v1/engine/` (`EngineCore`, Gloo-isolated `DPCoordinator` ZMQ IPC, `IncrementalDetokenizer`, `AsyncLLM`)
  - `dsv4_vllm/entrypoints/openai/` (decoupled CPU FastAPI/Uvicorn server + unified launcher, `vllm bench serve` verified)
- **Phase 4 & 4++ — 8×RTX 5090 Surpassing Optimizations** ([docs/phase4_review_guide.md](docs/phase4_review_guide.md))
  - Custom SM120 Native W4A8 V2 Tensor Core MoE (`m16n8k32.e4m3`, `ldmatrix.m8n8.x4`, 4-inst `PRMT/SHF/LOP3` FP4 unpack, true double-buffered `cp.async.cg.16`) + buffer-aliased DeepGEMM Prefill (`96 MB` shared scratch)
  - Single-Shot EP8 `FP8 + Routing` Collective (`pack_fp8_routing_comm` / `unpack_fp8_routing_comm`: packs FP8+SF+routing into one `4176 B/row` buffer for 1 `ncclAllGather`/layer vs 4 separate tensors in vLLM `AgRsAll2AllManager`, and `-49.3%` bytes vs Marlin W4A16 BF16)
  - Dynamic PCIe-Topology NUMA CPU Affinity (`dsv4_vllm/distributed/numa.py`, `-16% ~ 4.3×` cross-NUMA `SYS` collectives)
  - Fused `mHC + RMSNorm + FP8 1×128 UE8M0` Triton kernel (`--fuse-mhc-fp8`) & Zero-H2D Async Sampler (`4cbb87c`)

## Quick Verification (Single Idle GPU)

```bash
source /data/syh/infra/stage1/tp8-sm120-8heads-fi0618/activate.sh
PYTHONPATH=. CUDA_VISIBLE_DEVICES=4 OMP_NUM_THREADS=1 python3 benchmarks/isolated.py tests/phase1/test_phase1_single_gpu.py
PYTHONPATH=. CUDA_VISIBLE_DEVICES=4 OMP_NUM_THREADS=1 python3 benchmarks/isolated.py tests/phase2/test_phase2_v1_core_and_mrv2.py
PYTHONPATH=. CUDA_VISIBLE_DEVICES=4 OMP_NUM_THREADS=1 python3 benchmarks/isolated.py tests/phase3/test_phase3_engine_and_openai.py
PYTHONPATH=. CUDA_VISIBLE_DEVICES=4 OMP_NUM_THREADS=1 python3 benchmarks/isolated.py tests/phase4/test_phase4_optimizations.py
```

## Paired 8×RTX 5090 Benchmark vs `vllm 0.28.0`

```bash
python3 benchmarks/run_vllm_compare.py --suite all \
  --targets vllm-dp4-marlin vllm-dp4-deepgemm dsv4-vllm-sm120fp4 \
            vllm-dp4-marlin-dspark vllm-dp4-deepgemm-dspark dsv4-vllm-sm120fp4-dspark \
  --output-dir benchmarks/results/full_8x5090
```
