# `dsv4_vllm` — vLLM V1-Aligned Inference Engine for DeepSeek-V4-Flash-0731 on 8×RTX 5090

Standalone, zero-upstream-dependency (`benchmarks/isolated.py` verified: zero runtime `vllm` imports) inference engine architected after **vLLM V1** (`ModelRunner V2`, unified shared hybrid `BlockPool` + `KVCacheSpec`/`SlidingWindowManager`, real `profile_run()`, modular `FusedMoEModularKernel` + `PrepareAndFinalize`, `AsyncScheduler`, decoupled `FastAPI + ZMQ IPC` OpenAI server) and deeply optimized for **8×RTX 5090 (SM120 / Blackwell, dual-socket PCIe without NVLink)** under `TP4 × DP2 × EP8`.

## 8×RTX 5090 Paired Serving Results vs `vLLM 0.28.0` (`vllm bench serve`, `failed=0`)

Full report & root-cause analysis: [docs/benchmark_8x5090_report.md](docs/benchmark_8x5090_report.md)

### Non-Speculative (`--prefill-token-budget 2048` 1:1 aligned with `vLLM 0.28.0`)

| Suite / Case | `vllm-dp4-marlin` | `vllm-dp4-deepgemm` | **`dsv4-vllm-sm120fp4`** | Gain vs Marlin / DeepGEMM |
|---|---:|---:|---:|---:|
| **Pareto `c=1`** (`512/256, T=0`) | `87.17` (`10.66ms`) | `77.81` (`11.98ms`) | **`92.58 tok/s` (`9.04ms`)** | **+6.2% / +19.0%** (`-15%/-25% TPOT`) |
| **Pareto `c=16`** (`512/256, T=0`) | `512.43` (`23.37ms`) | `401.89` (`34.70ms`) | **`977.84 tok/s` (`12.48ms`)** | **+90.8% / +143.3%** (`-47%/-64% TPOT`) |
| **Pareto `c=128`** (`512/256, T=0`) | `2396.98` (`44.35ms`) | `2338.86` (`46.98ms`) | **`2864.11 tok/s` (`36.10ms`)** | **+19.5% / +22.5%** (`-19%/-23% TPOT`) |
| **LongCtx 4K `c=32`** (`budget=2048`) | `525.14` (`44.80ms`) | `605.39` (`39.92ms`) | `588.74 tok/s` (**`38.21ms`**) | **+12.1%** vs Marlin (`-4.3% TPOT` vs DG) |
| **LongCtx 4K `c=32`** (`budget=4096`) | `525.14` (`44.80ms`) | `605.39` (`39.92ms`) | **`637.09 tok/s` (`31.95ms`)** | **+21.3% / +5.2%** (`-29%/-20% TPOT`) |
| **ShareGPT `QPS=4`** (`T=0.6`) | `534.69` (`106.0ms`) | `537.76` (`68.9ms`) | **`609.83 tok/s` (`29.14ms`)** | **+14.1% / +13.4%** (`4.9–6.7× TTFT`) |
| **ShareGPT `QPS=8`** (`T=0.6`) | `785.21` (`84.9ms`) | `747.65` (`67.0ms`) | **`830.54 tok/s` (`40.74ms`)** | **+5.8% / +11.1%** (`3.7–5.7× TTFT`) |
| **ShareGPT `QPS=16`** (`T=0.6`) | `862.74` (`97.1ms`) | `945.08` (`66.3ms`) | **`1027.17 tok/s` (`57.04ms`)** | **+19.1% / +8.7%** (`-14%/-41% TPOT`) |
| **Stochastic `c=16`** (`T=0.6`) | `837.89` (`16.21ms`) | `795.57` (`17.52ms`) | **`945.34 tok/s` (`15.03ms`)** | **+12.8% / +18.8%** (`-7%/-14% TPOT`) |

### DSpark Speculative Decoding (`--gpu-memory-utilization 0.91`, `3,130` Unified KV Blocks)

| Suite / Case | `vllm-dp4-deepgemm-dspark` | **`dsv4-vllm-sm120fp4-dspark`** | Delta vs vLLM DeepGEMM-DSpark |
|---|---:|---:|---|
| **Pareto `c=1`** (`512/256, T=0`) | `171.07 tok/s` (`4.98ms`) | **`198.85 tok/s` (`3.58ms`)** | **+16.2% out / -28.1% TPOT** |
| **Pareto `c=4`** (`512/256, T=0`) | `454.70 tok/s` (`7.40ms`) | **`491.36 tok/s` (`6.04ms`)** | **+8.1% out / -18.4% TPOT** |
| **Pareto `c=64`** (`512/256, T=0`) | `1980.71 tok/s` (`1118ms TTFT`) | `1974.64 tok/s` (**`1013ms TTFT`**) | `-0.3%` out / **-9.4% TTFT** |
| **Pareto `c=128`** (`512/256, T=0`) | `1583.17 tok/s` (`63.91ms`) | **`2873.65 tok/s` (`36.30ms`)** | **+81.5% (`1.82×`) out / -43.2% TPOT / 5.7× P99 ITL** |
| **ShareGPT `QPS=4`** (`T=0.6`) | `673.74 tok/s` (`278.8ms TTFT`) | `671.10 tok/s` (**`179.4ms TTFT`**) | `-0.4%` out / **-35.6% TTFT / -8.9% TPOT** |
| **ShareGPT `QPS=8`** (`T=0.6`) | `1003.81 tok/s` (`340.1ms TTFT`) | `967.68 tok/s` (**`246.1ms TTFT`**) | `-3.6%` out / **-27.6% TTFT / -2.5% TPOT** |
| **ShareGPT `QPS=16`** (`T=0.6`) | `1217.40 tok/s` (`429.4ms TTFT`) | `1155.56 tok/s` (**`363.3ms TTFT`**) | `-5.1%` out / **-15.4% TTFT** |

## Architecture & Review Guides

- **Phase 1 — Config, Distributed, Kernels, Modular `FusedMoE`, & Model** ([docs/phase1_review_guide.md](docs/phase1_review_guide.md))
  - `dsv4_vllm/config/` (`VllmConfig` + 7 sub-configs), `dsv4_vllm/distributed/parallel_state.py` (`GroupCoordinator` TP4×DP2×EP8 + SP)
  - Leaf-level SM120 kernels (`dsv4_vllm/csrc/` + `dsv4_vllm/csrc_sm120_w4a8/` + `dsv4_vllm/kernels/`: CUDA W4A8 V2, Triton, TileLang mHC, CuTe DSL compressor)
  - Modular `FusedMoE` (`FusedMoEModularKernel` + `prepare_finalize/` [`StandardAgRs`, `SingleShotFP8AgRs`, `PrefillFP8All2All`] decoupled from `FusedMoEExperts` [`Sm120Fp4Mxfp4Experts`, `MarlinMxfp4Experts`, `DeepGemmMxfp4Experts`]) & `DeepseekV4ForCausalLM`
- **Phase 2 — V1 Core Scheduler, Unified Shared Hybrid KV Pool, MRV2 Runner, & Sampler** ([docs/phase2_review_guide.md](docs/phase2_review_guide.md))
  - `dsv4_vllm/v1/kv_cache_interface.py` (`KVCacheSpec`, `SlidingWindowSpec`, `KVCacheGroupSpec`, `KVCacheConfig`)
  - `dsv4_vllm/v1/core/` (`BlockPool`, `SingleTypeKVCacheManager` [`FullAttentionManager`, `SlidingWindowManager`], `HybridKVCacheCoordinator`, `Scheduler`, `AsyncScheduler`)
  - `dsv4_vllm/v1/worker/gpu/` (`StagedWriteTensor`, passive 5-group MRV2 `BlockTables`, `CUDAGraphManager`, `GPUModelRunner`, `GPUWorker`, real `profile_run()` `memory_profiler.py`)
  - `dsv4_vllm/v1/sample/` (zero-H2D async FlashInfer `Sampler`, lossless `RejectionSampler`)
- **Phase 3 — Async DSpark Speculative Decoding, EngineCore + ZMQ DPCoordinator, & OpenAI Server** ([docs/phase3_review_guide.md](docs/phase3_review_guide.md))
  - `dsv4_vllm/v1/spec_decode/` (`DSparkDraftModel` with fused `mHC+FP8`, `DSparkProposer` async non-blocking greedy/stochastic `pending_proposal` + adaptive-K + 1-sync vectorized rejection)
  - `dsv4_vllm/v1/engine/` (`EngineCore`, Gloo-isolated `DPCoordinator` ZMQ IPC, `IncrementalDetokenizer`, `AsyncLLM`)
  - `dsv4_vllm/entrypoints/openai/` (decoupled CPU FastAPI/Uvicorn server + unified launcher, `vllm bench serve` verified)
- **Phase 4 & 4++ — 8×RTX 5090 Surpassing Optimizations** ([docs/phase4_review_guide.md](docs/phase4_review_guide.md))
  - Custom SM120 Native W4A8 V2 Tensor Core MoE (`m16n8k32.e4m3`, `ldmatrix.m8n8.x4`, 4-inst `PRMT/SHF/LOP3` FP4 unpack, double-buffered `cp.async.cg.16`) + buffer-aliased DeepGEMM Prefill
  - Single-Shot EP8 `FP8 + Routing` Collective (`4,176 B/row`, 1 `ncclAllGather`/layer vs 4 separate tensors in vLLM `AgRsAll2AllManager`, `-49.3%` bytes vs Marlin BF16) + Deduplicated Pure-NCCL Prefill `FP8 All-to-All` (`M > 1536`)
  - Dynamic PCIe-Topology NUMA CPU Affinity (`dsv4_vllm/distributed/numa.py`, `-16% ~ 4.3×` cross-NUMA `SYS` collectives)
  - Fused `mHC + RMSNorm + FP8 1×128 UE8M0` Triton kernel (`--fuse-mhc-fp8`) & Zero-H2D Async Sampler (`4cbb87c`)

## Quick Verification (Single Idle GPU)

```bash
source /data/syh/infra/stage1/tp8-sm120-8heads-fi0618/activate.sh
PYTHONPATH=. CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=1 python3 benchmarks/isolated.py tests/phase1/test_phase1_single_gpu.py
PYTHONPATH=. CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=1 python3 benchmarks/isolated.py tests/phase2/test_phase2_v1_core_and_mrv2.py
PYTHONPATH=. CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=1 python3 benchmarks/isolated.py tests/phase3/test_phase3_engine_and_openai.py
PYTHONPATH=. CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=1 python3 benchmarks/isolated.py tests/phase4/test_phase4_optimizations.py
```

## Paired 8×RTX 5090 Benchmark vs `vllm 0.28.0`

```bash
source /data/syh/infra/stage1/tp8-sm120-8heads-fi0618/activate.sh
PYTHONPATH=. python3 benchmarks/run_vllm_compare.py --suite all \
  --targets vllm-dp4-marlin vllm-dp4-deepgemm dsv4-vllm-sm120fp4 \
            vllm-dp4-deepgemm-dspark dsv4-vllm-sm120fp4-dspark \
  --output-dir benchmarks/results/full_8x5090_v1_aligned
```
