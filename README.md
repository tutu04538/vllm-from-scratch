# `dsv4_vllm`: vLLM V1-Aligned DeepSeek-V4-Flash Inference Engine for 8×RTX 5090 (SM120)

本分支（`5090-dsv4-vllm`）严格参考 **vLLM V1（0.28.0）** 的分层架构与核心抽象，针对 **DeepSeek-V4-Flash-0731 + 单机 8×RTX 5090（SM120 / 无 NVLink PCIe / 32 GiB VRAM）** 重新搭建，完全独立运行（通过 `benchmarks/isolated.py` 强制禁止加载上游 `vllm` 运行时）。

> 原自研扁平推理框架保留在 `5090-dsv4-flat` 分支；早期 step1–step125 教学仓库保留在 `master` 分支。

## 架构目录与 vLLM V1 对照

```text
dsv4_vllm/
├── config/                   # 对齐 vllm/config/ (VllmConfig 及 7 个子配置)
├── distributed/              # 对齐 vllm/distributed/parallel_state.py (GroupCoordinator: TP4/DP2/EP8)
├── csrc/ & kernels/          # 叶子算子层：CUDA C++ (Marlin/Router/Quant/RoPE) + Triton + TileLang + CuTe DSL
├── model_executor/
│   ├── layers/               # RMSNorm / VocabParallelEmbedding / ParallelLMHead / FP8BlockLinear / HyperConnectionLayer
│   │   └── fused_moe/        # 对齐 vllm/.../fused_moe/ (MarlinMxfp4Experts + DeepGemmMxfp4Experts + MoEBackendOracle)
│   └── models/deepseek_v4/   # 对齐 vllm/models/deepseek_v4/nvidia/ (Attention / DecoderLayer / Model / ForCausalLM)
├── v1/                       # [Phase 2–3] Scheduler / Hybrid KVCacheManager / GPUModelRunner / Sampler / DSpark / EngineCore
└── entrypoints/              # [Phase 3] OpenAI FastAPI + Uvicorn + ZMQ IPC 前端
```

## 重构与优化路线图

- **Phase 1（当前）**：vLLM V1 底层骨架（`config/` + `distributed/` + `model_executor/layers/` + `FusedMoE` Marlin & DeepGEMM 双后端 + `DeepseekV4ForCausalLM`）+ 单卡三层全类型验收 + 5090 SM120 MoE Roofline 微基准。详阅 [Phase 1 Review 导读](docs/phase1_review_guide.md)。
- **Phase 2**：`v1/core/`（`Scheduler`/`AsyncScheduler` + `HybridKVCacheCoordinator` 管理 SWA/C4/C128）+ `v1/worker/`（`GPUModelRunner` + `InputBatch` + `CUDAGraphDispatcher`）+ `v1/sample/`。
- **Phase 3**：`v1/engine/`（`EngineCore` + ZMQ IPC + `DPCoordinator`）+ `entrypoints/openai/` + `v1/spec_decode/`（`DSparkProposer` + 无损 `RejectionSampler`）→ 跑通 `vllm bench serve`。
- **Phase 4**：8×5090 软硬件协同超越优化（Prefill/Decode 异构 MoE + 5090 小 M 调优 → `mHC + FP8 Quant` 融合 → Quant-Before-Comm + PCIe 双流 CUDA Graph TBO）。

## 快速运行 Phase 1 验收与 MoE 微基准（单卡 RTX 5090）

```bash
source /data/syh/infra/stage1/tp8-sm120-8heads-fi0618/activate.sh
export PYTHONPATH="$PWD" CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=1

# 1. 三层全类型精度验收（SWA + C4 + C128；Triton vs TileLang/CuTe；Marlin vs DeepGEMM）
python3 benchmarks/isolated.py tests/phase1/test_phase1_single_gpu.py

# 2. RTX 5090 SM120 MoE Roofline 微基准（Layer 3 真实 32 专家 EP8 切片，M=1..2048）
python3 benchmarks/isolated.py benchmarks/phase1_moe_bench.py
```
