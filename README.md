# `dsv4_vllm` — vLLM V1 + MRV2 Aligned DeepSeek-V4-Flash Engine for 8×RTX 5090

`dsv4_vllm` (branch `5090-dsv4-vllm`) is a clean, standalone inference framework for **DeepSeek-V4-Flash-0731** on **8×RTX 5090 (SM120, 32 GiB GDDR7, PCIe without NVLink)**, strictly modeled after **vLLM V1 (0.28.0) + Model Runner V2 (MRV2)** with zero runtime `vllm` imports (verified under `benchmarks/isolated.py`).

## Architecture & Review Guides

- **Phase 1 — Config, Distributed, Kernels, FusedMoE, & Model** ([docs/phase1_review_guide.md](docs/phase1_review_guide.md))
  - `dsv4_vllm/config/` (`VllmConfig` + 7 sub-configs), `dsv4_vllm/distributed/parallel_state.py` (`GroupCoordinator` TP4×DP2×EP8 + SP)
  - Leaf-level SM120 kernels (`dsv4_vllm/csrc/` + `dsv4_vllm/kernels/`: Triton, TileLang mHC, CuTe DSL compressor)
  - Pluggable `FusedMoE` (`MarlinMxfp4Experts` W4A16 & `DeepGemmMxfp4Experts` FP8×FP4 contiguous/masked) & `DeepseekV4ForCausalLM`
- **Phase 2 — V1 Core Scheduler, Hybrid KV Manager, MRV2 Runner, & Sampler** ([docs/phase2_review_guide.md](docs/phase2_review_guide.md))
  - `dsv4_vllm/v1/core/` (`BlockPool`, `HybridKVCacheCoordinator`, `Scheduler`, `AsyncScheduler`)
  - `dsv4_vllm/v1/worker/gpu/` (`StagedWriteTensor`, `BlockTables`, `DeepSeekV4WindowTables`, `CUDAGraphManager`, `GPUModelRunner`, `GPUWorker`)
  - `dsv4_vllm/v1/sample/` (`Sampler`, lossless `RejectionSampler`)
- **Phase 3 — DSpark Speculative Decoding, EngineCore + ZMQ DPCoordinator, & OpenAI Server** ([docs/phase3_review_guide.md](docs/phase3_review_guide.md))
  - `dsv4_vllm/v1/spec_decode/` (`DSparkDraftModel`, `DSparkProposer` greedy + lossless stochastic)
  - `dsv4_vllm/v1/engine/` (`EngineCore`, `DPCoordinator` ZMQ IPC, `IncrementalDetokenizer`, `AsyncLLM`)
  - `dsv4_vllm/entrypoints/openai/` (decoupled CPU FastAPI/Uvicorn server + unified launcher, `vllm bench serve` verified)
- **Phase 4 — 8×RTX 5090 Surpassing Optimizations** ([docs/phase4_review_guide.md](docs/phase4_review_guide.md))
  - RTX 5090 (170-SM) empirically tuned Marlin MXFP4 kernel oracle (`--marlin-5090-tuned`)
  - Fused `mHC + RMSNorm + FP8 1×128 UE8M0` Triton kernel (`--fuse-mhc-fp8`)
  - Single-collective Quant-Before-Comm FP8 TP `all_gather` (`--enable-fp8-comm`, -49.6% PCIe bytes on SWA layers)
  - Static dual-stream CUDA-Graph Two-Batch Overlap (`--enable-tbo`)
  - Zero-extra-graph Adaptive DSpark $K(\text{batch})$ (`--dspark --adaptive-k`)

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
python3 benchmarks/run_vllm_compare.py --suite pareto \
  --targets vllm-dp4-marlin dsv4-vllm-base dsv4-vllm-opt dsv4-vllm-dspark \
  --output-dir benchmarks/results/pareto_8x5090
```
