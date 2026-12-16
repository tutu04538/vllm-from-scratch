# `dsv4_vllm` — vLLM V1-Aligned Inference Engine for DeepSeek-V4-Flash-0731 on 8×RTX 5090

Standalone, zero-upstream-dependency (`benchmarks/isolated.py` verified: zero runtime `vllm` imports) inference engine architected after **vLLM V1** (`ModelRunner V2`, unified shared hybrid `BlockPool` + `KVCacheSpec`/`SlidingWindowManager`, real `profile_run()`, modular `FusedMoEModularKernel` + `PrepareAndFinalize`, Unequal-DP2 Eager Prefill, unified single-graph GPU-Async DSpark with exact one-hot rejection sampling, `AsyncScheduler`, decoupled `FastAPI + ZMQ IPC` OpenAI server) and deeply optimized for **8×RTX 5090 (SM120 / Blackwell, dual-socket PCIe without NVLink)** under `TP4 × DP2 × EP8`.

## 8×RTX 5090 Paired Serving Results vs `vLLM 0.28.0` (`vllm bench serve`, `failed=0`)

Full report & root-cause analysis: [docs/benchmark_8x5090_report.md](docs/benchmark_8x5090_report.md)

### Non-Speculative (`--prefill-token-budget 2048` 1:1 aligned — 4/4 Suite Clean Sweep!)

| Suite / Case | `vllm-dp4-marlin` | `vllm-dp4-deepgemm` | **`dsv4-vllm-sm120fp4`** | Gain vs Marlin / DeepGEMM |
|---|---:|---:|---:|---|
| **Pareto `c=1`** (`512/256, T=0`) | `87.17` (`10.66ms`) | `77.81` (`11.98ms`) | **`91.89 tok/s` (`9.06ms`)** | **+5.4% / +18.1%** (`-15%/-24% TPOT`) |
| **Pareto `c=16`** (`512/256, T=0`) | `512.43` (`23.37ms`) | `401.89` (`34.70ms`) | **`981.33 tok/s` (`13.06ms`)** | **+91.5% / +144.2%** (`-44%/-62% TPOT`) |
| **Pareto `c=128`** (`512/256, T=0`) | `2396.98` (`44.35ms`) | `2338.86` (`46.98ms`) | **`2892.36 tok/s` (`35.80ms`)** | **+20.7% / +23.7%** (`-19%/-24% TPOT`) |
| **LongCtx 4K `c=32`** (`budget=2048`) | `525.14` (`44.80ms`) | `605.39` (`39.92ms`) | **`633.82 tok/s` (`33.64ms`)** | **+20.7% / +4.7%** (`-25%/-16% TPOT`) |
| **ShareGPT `QPS=4`** (`T=0.6`) | `534.69` (`1505ms TTFT`) | `537.76` (`1115ms TTFT`) | **`614.07 tok/s` (`158.6ms TTFT`)** | **+14.8% / +14.2%** (`7.0–9.5× TTFT`, `124ms P99`) |
| **ShareGPT `QPS=8`** (`T=0.6`) | `785.21` (`1430ms TTFT`) | `747.65` (`912ms TTFT`) | **`860.29 tok/s` (`180.2ms TTFT`)** | **+9.6% / +15.1%** (`5.1–7.9× TTFT`, `128ms P99`) |
| **ShareGPT `QPS=16`** (`T=0.6`) | `862.74` (`97.1ms TPOT`) | `945.08` (`66.3ms TPOT`) | **`1053.27 tok/s` (`48.3ms TPOT`)** | **+22.1% / +11.4%** (`2.2–16× TTFT`, `138ms P99`) |
| **Stochastic `c=16`** (`T=0.6`) | `837.89` (`16.21ms`) | `795.57` (`17.52ms`) | **`945.49 tok/s` (`14.59ms`)** | **+12.8% / +18.8%** (`-10%/-17% TPOT`) |

### DSpark Speculative Decoding (Unified Single-Graph + GPU-Async Double-Step Overlap)

| Suite / Case | `vllm-dp4-deepgemm-dspark` | **`dsv4-vllm-sm120fp4-dspark`** | Delta vs vLLM DeepGEMM-DSpark |
|---|---:|---:|---|
| **Pareto `c=1`** (`512/256, T=0`) | `171.07 tok/s` (`4.98ms`) | **`251.27 tok/s` (`2.75ms`)** | **+46.9% out / -44.8% (`1.81×`) TPOT!** |
| **Pareto `c=16`** (`512/256, T=0`) | `998.86 tok/s` (`12.72ms`) | **`1046.40 tok/s` (`10.91ms`)** | **+4.8% out / -14.2% TPOT / -3.5% P99 ITL** |
| **Pareto `c=64`** (`512/256, T=0`) | `1980.71 tok/s` (`24.56ms`) | **`2275.56 tok/s` (`19.07ms`)** | **+14.9% out / -22.4% TPOT** |
| **Pareto `c=128`** (`512/256, T=0`) | `1583.17 tok/s` (`63.91ms`) | **`2899.37 tok/s` (`35.61ms`)** | **+83.1% (`1.83×`) out / -44.3% TPOT / 4.3× P99 ITL** |
| **LongCtx 4K `c=32`** (`budget=2048`) | `660.78 tok/s` (`33.14ms`) | `639.16 tok/s` (**`30.67ms`**) | **`-7.5%` FASTER TPOT** (`96.7%` out parity, `3.89 GiB` KV) |
| **ShareGPT `QPS=4`** (`T=0.6`) | `673.74 tok/s` (`278.8ms TTFT`) | `673.25 tok/s` (**`164.9ms TTFT`**) | **Parity out / -40.9% TTFT / -6.8% TPOT / -13.4% P99** |
| **ShareGPT `QPS=8`** (`T=0.6`) | `1003.81 tok/s` (`340.1ms TTFT`) | **`1033.49 tok/s` (`172.3ms TTFT`)** | **+3.0% out / -49.3% TTFT / -20.5% TPOT / -3.7% P99 (4/4 WIN!)** |
| **ShareGPT `QPS=16`** (`T=0.6`) | `1217.40 tok/s` (`429.4ms TTFT`) | **`1287.01 tok/s` (`187.8ms TTFT`)** | **+5.7% out / -56.3% TTFT / -25.4% TPOT / -11.6% P99 (4/4 WIN!)** |
| **Stochastic `c=1`** (`T=0.6, p=0.95`) | `180.38 tok/s` (`4.76ms`) | **`192.60 tok/s` (`4.68ms`)** | **+6.8% out / -34.3% TTFT / -1.7% TPOT (WIN!)** |

## Architecture & Review Guides

- **Phase 1 — Config, Distributed, Kernels, Modular `FusedMoE`, & Model** ([docs/phase1_review_guide.md](docs/phase1_review_guide.md))
  - `dsv4_vllm/config/` (`VllmConfig` + 7 sub-configs), `dsv4_vllm/distributed/parallel_state.py` (`GroupCoordinator` TP4×DP2×EP8 + SP)
  - Leaf-level SM120 kernels (`dsv4_vllm/csrc/` + `dsv4_vllm/csrc_sm120_w4a8/` + `dsv4_vllm/kernels/`: CUDA W4A8 V2, Triton, TileLang mHC, CuTe DSL compressor)
  - Modular `FusedMoE` (`FusedMoEModularKernel` + `prepare_finalize/` [`StandardAgRs`, `SingleShotFP8AgRs`, `PrefillFP8All2All`] decoupled from `FusedMoEExperts` [`Sm120Fp4Mxfp4Experts`, `MarlinMxfp4Experts`, `DeepGemmMxfp4Experts`]) & `DeepseekV4ForCausalLM`
- **Phase 2 — V1 Core Scheduler, Unified Shared Hybrid KV Pool, MRV2 Runner, & Sampler** ([docs/phase2_review_guide.md](docs/phase2_review_guide.md))
  - `dsv4_vllm/v1/kv_cache_interface.py` (`KVCacheSpec`, `SlidingWindowSpec`, `KVCacheGroupSpec`, `KVCacheConfig`)
  - `dsv4_vllm/v1/core/` (`BlockPool`, `SingleTypeKVCacheManager` [`FullAttentionManager`, `SlidingWindowManager`], `HybridKVCacheCoordinator`, `Scheduler`, `AsyncScheduler` with DSpark lookahead)
  - `dsv4_vllm/v1/worker/gpu/` (`StagedWriteTensor`, passive 5-group MRV2 `BlockTables`, `CUDAGraphManager`, `GPUModelRunner`, `GPUWorker`, real `profile_run()` `memory_profiler.py`)
  - `dsv4_vllm/v1/sample/` (zero-H2D async FlashInfer `Sampler`, lossless `RejectionSampler`)
- **Phase 3 — GPU-Async DSpark Speculative Decoding, EngineCore + ZMQ DPCoordinator, & OpenAI Server** ([docs/phase3_review_guide.md](docs/phase3_review_guide.md))
  - `dsv4_vllm/v1/spec_decode/` (`DSparkDraftModel` unified single CUDA Graph + fused `mHC+FP8` + `observe_gpu()`, `DSparkProposer` exact lossless GPU one-hot rejection + `PendingDSparkStep` double-step overlap + adaptive-K)
  - `dsv4_vllm/v1/engine/` (`EngineCore` with Unequal-DP2 Eager Prefill & GPU-Async DSpark overlap, Gloo-isolated `DPCoordinator` ZMQ IPC, `IncrementalDetokenizer`, `AsyncLLM`)
  - `dsv4_vllm/entrypoints/openai/` (decoupled CPU FastAPI/Uvicorn server + unified launcher, `vllm bench serve` verified)
- **Phase 4 & 4++ — 8×RTX 5090 Surpassing Optimizations** ([docs/phase4_review_guide.md](docs/phase4_review_guide.md))
  - Custom SM120 Native W4A8 V2 Tensor Core MoE (`m16n8k32.e4m3`, `ldmatrix.m8n8.x4`, 4-inst `PRMT/SHF/LOP3` FP4 unpack, double-buffered `cp.async.cg.16`) + buffer-aliased DeepGEMM Prefill
  - Single-Shot EP8 `FP8 + Routing` Collective (`4,176 B/row`, 1 `ncclAllGather`/layer vs 4 separate tensors in vLLM `AgRsAll2AllManager`, `-49.3%` bytes vs Marlin BF16) + Unequal-DP2 Deduplicated Pure-NCCL Prefill `FP8 All-to-All`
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
  --output-dir benchmarks/results/full_8x5090_v1_dspark_v2_final
```
