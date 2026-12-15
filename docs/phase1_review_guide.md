# Phase 1 Review 导读：`dsv4_vllm`（vLLM V1 架构对齐版）

> **分支**：`5090-dsv4-vllm`（原扁平基线已更名保留为 `5090-dsv4-flat`）  
> **隔离保证**：所有测试与基准均通过 `benchmarks/dsv4_block/isolated.py` 运行，零 `vllm` 运行时依赖。

---

## 1. 严格分层的无环依赖架构（DAG）

```text
config/ (VllmConfig)   +   distributed/ (GroupCoordinator: TP4/DP2/EP8)
                                │
                                ▼
                    kernels/ + csrc/ (叶子算子层：CUDA C++ / Triton / TileLang / CuTe DSL)
                                │
                                ▼
             model_executor/layers/ (RMSNorm / VocabParallelEmbedding / FP8BlockLinear / HyperConnectionLayer / FusedMoE)
                                │
                                ▼
      model_executor/models/deepseek_v4/ (Attention / DecoderLayer / Model / ForCausalLM)
```

---

## 2. 逐文件对照 vLLM 0.28.0 源码映射表（建议左右分屏 Review）

| 本项目文件 (`dsv4_vllm/`) | 对应 vLLM 0.28.0 源码 (`vllm/`) | 核心类 / 职责 | 与 vLLM 的精简/差异点 |
|---|---|---|---|
| `config/vllm.py` 及同目录 7 个配置 | `vllm/config/{vllm,model,parallel,cache,scheduler,compilation,speculative,kernel}.py` | `VllmConfig` 统一配置容器 | 砍掉多模态/LoRA/PP/ROCm 配置；在 `ParallelConfig` 预留 `enable_tbo` / `enable_fp8_comm`，在 `KernelConfig` 支持 `moe_backend` (`marlin`/`deep_gemm`/`hybrid`)、`mhc_backend` (`triton`/`tilelang`)、`compress_backend` (`triton`/`cute`) |
| `distributed/parallel_state.py` | `vllm/distributed/parallel_state.py` | `GroupCoordinator`、`get_tp_group()`、`get_dp_group()`、`get_ep_group()`、`get_world_group()` | 完整保留 vLLM 的全局 coordinator 单例 API 与 SP token 切分原语，并补充 `init_single_gpu_parallel()` 支持单卡免 `torchrun` 快速验证与算子微基准 |
| `model_executor/layers/layernorm.py` | `vllm/model_executor/layers/layernorm.py` | `RMSNorm`、`fused_q_kv_rmsnorm` | 通用 FP32 累加 Triton RMSNorm（支持 512/1536/4096 任意维度，`max_abs=0.0`） |
| `model_executor/layers/vocab_parallel_embedding.py` | `vllm/model_executor/layers/vocab_parallel_embedding.py` | `VocabParallelEmbedding`、`ParallelLMHead` | `VocabParallelEmbedding` 内置 SP `reduce_scatter_tokens`；`ParallelLMHead` 同时提供 `compute_logits()`（非零温度采样用）与 `greedy()`（CUDA Graph 内高速标量 argmax 规约） |
| `model_executor/layers/linear.py` | `vllm/model_executor/layers/linear.py` + `quantization/fp8.py` | `FP8BlockLinear`、`FP8GroupedEinsum` | 直接基于 DeepGEMM SM120 128×128 块量化；`forward(..., fp8_input=...)` 已预留 **Phase 4 Quant-Before-Comm（外部传入预量化 FP8 跳过重复量化）** 接口 |
| `model_executor/layers/mhc.py` | `vllm/models/deepseek_v4/nvidia/model.py` mHC 调用 | `HyperConnectionLayer`、`apply_hc_head` | 将 4-stream mHC 封装为标准 `nn.Module`，通过 `KernelConfig.mhc_backend` 无缝切换 `triton` 或 `tilelang` |
| `model_executor/layers/fused_moe/experts/base.py` | `vllm/model_executor/layers/fused_moe/modular_kernel.py` | `FusedMoEExperts` 抽象基类 | 统一 `load_local_experts()` 与 `apply(x, topk_weights, topk_ids)`，统一管理 `ownership`（全局专家 ID → 本地专家 ID 映射） |
| `model_executor/layers/fused_moe/experts/marlin.py` | `vllm/model_executor/layers/fused_moe/experts/marlin_moe.py` | `MarlinMxfp4Experts` | W4A16 MXFP4 Marlin（支持 `tile=8/16/32/48/64`，Decode 小 M 无 `BLOCK_M=128` padding 浪费） |
| `model_executor/layers/fused_moe/experts/deep_gemm.py` | `vllm/model_executor/layers/fused_moe/experts/deep_gemm_moe.py` | `DeepGemmMxfp4Experts` | **核心研究对象**：同一份原生 MXFP4 (UE8M0) 权重下同时封装 `contiguous`（`BLOCK_M=128`，大 M 算力优先）与 `masked`（小 M 免 128 对齐），供 Roofline 对照与混合调度 |
| `model_executor/layers/fused_moe/oracle.py` & `layer.py` | `vllm/model_executor/layers/fused_moe/oracle/mxfp4.py` & `layer.py` | `select_mxfp4_experts`、`FusedMoE` | 负责 EP8 `all_gather`（支持 `coalesced_all_gather`）→ 本地专家计算 → EP8 `reduce_scatter`（支持 BF16/FP32 归约） |
| `model_executor/models/deepseek_v4/kv_cache.py` | `vllm/v1/attention/backends/` | `PagedKVTensor`、`LayerKVCache`、`C4AuxStreams`、`AttentionMetadata` | 将全模型 43 层共享的页表/slot/SWA/C4/C128 索引元数据抽离成标准 `AttentionMetadata`，供 Phase 2 `GPUModelRunner` 直接构造传入 |
| `model_executor/models/deepseek_v4/attention.py` | `vllm/models/deepseek_v4/nvidia/attention.py` | `DeepseekV4Attention` | FlashInfer SM120 稀疏 MLA + DeepGEMM FP8 + 可选 `triton`/`cute` 主压缩后端 |
| `model_executor/models/deepseek_v4/decoder_layer.py` | `vllm/models/deepseek_v4/nvidia/model.py` (L89–990) | `DeepseekV4MLP`、`DeepseekV4MoE`、`DeepseekV4DecoderLayer` | 完整复现 vLLM 的模块层级拆解，包含 `shared_expert_stream` 共享专家重叠 |
| `model_executor/models/deepseek_v4/model.py` & `weight_loader.py` | `vllm/models/deepseek_v4/nvidia/model.py` (L994–1560) | `DeepseekV4Model`、`DeepseekV4ForCausalLM` | 支持任意 `layer_indices` 子集加载（单卡 3 层验证）或全 43 层 + 完整 safetensors 覆盖审计；预留 `draft_hook` 对接 Phase 3 DSpark |

---

## 3. Review 重点建议（带着 3 个问题读 Phase 1）

1. **看 `parallel_state.py` + `decoder_layer.py`**：TP4 的 Sequence Parallel 切片边界在哪？（Embedding 之后 `reduce_scatter_tokens` 进入 SP → Attention 前 `gather_tokens` → Attention 后 `reduce_scatter_tokens` → MoE 内 EP8 `all_gather` + `reduce_scatter` → 最终 `norm` 后 `gather_tokens` 进 `lm_head`）。
2. **看 `fused_moe/experts/marlin.py` vs `deep_gemm.py`**：同样是 32 个本地 MXFP4 专家，`Marlin` 为什么必须 repack 成特殊位排布而 `DeepGEMM` 可以直接吃原生 packed FP4 + UE8M0 scale？为什么 `DeepGEMM contiguous` 的 `align=128` 在 Decode 小 M 下会造成 90%+ padding 浪费？
3. **看 `kv_cache.py` (`AttentionMetadata`)**：为什么构造一次 `AttentionMetadata` 就能同时服务 43 层（SWA / C4 / C128）并省掉 ~1 ms/step 的重复地址翻译开销？

---

## 4. Phase 1 单卡实测结果（RTX 5090 SM120，隔离验证）

所有测试均在 `NSSL-5090X8` 空闲 GPU 4 上通过 `benchmarks/isolated.py` 运行（**零 `vllm` 模块或 `.so` 加载**）：

### 4.1 三层全类型前向与多后端数值一致性（真实权重 Layers `[0, 2, 3]`）

- **CPU 单元测试**（`tests/phase1/test_phase1_config_and_parallel.py`）：**4/4 通过**（`VllmConfig`、配置校验、`GroupCoordinator`、`CacheLayout`）。
- **单卡三层全类型前向**（Layer 0 SWA+Hash、Layer 2 C4+Hash、Layer 3 C128+Top-6）：
  - `Triton mHC + Triton compress + Marlin MoE`：`prefill(16)` + `decode(1)` 输出 `tok0=32974, tok1=115654`，`greedy()` 与 `compute_logits().argmax()` 100% 一致。
  - `TileLang mHC + CuTe DSL compress + Marlin MoE` vs `Triton`：`prefill_rms=0.0151`、`decode1_rms=0.0064`，**`tok0=(32974, 32974)`、`tok1=(115654, 115654)` 逐 token 完全一致**。
- **MoE 三后端数值对齐**（Layer 3 真实 32 专家 EP8 切片）：
  - `M=8`：`DG-Contig vs Marlin = 0.0446`，`DG-Masked vs Marlin = 0.0446`，**`DG-Contig vs DG-Masked = 0.00000`（逐元素完全一致）**；
  - `M=64`：`DG-Contig vs Marlin = 0.0454`，**`DG-Contig vs DG-Masked = 0.00000`**；
  - `M=256`：`DG-Contig vs Marlin = 0.0453`，**`DG-Contig vs DG-Masked = 0.00000`**。
  - *注：排错过程中发现 DeepGEMM 2.6.1 的 `m_grouped_fp8_fp4_gemm_nt_masked` 在 SM120 上对 `max_m` 有隐式 128-byte TMA / `BLOCK_M` 对齐要求（`max_m=16` 时通过布局 assert 但奇数偏移专家结果损坏，对齐 `max_m` 至 `BLOCK_M=128` 后所有 batch 均 `0.00000` 一致）。*

### 4.2 RTX 5090 SM120 MoE Roofline 实测（Layer 3，`E_global=256, E_local=32, top_k=6, H=4096, I=2048`）

| `M_global` | `M / expert` | `Marlin W4A16` (端到端 ms) | `DG-Contig W4A8` (纯 GEMM ms) | `DG-Contig` (Python 未融合端到端 ms) | 结论 |
|---:|---:|---:|---:|---:|---|
| 1 | 0.02 | **0.173** | ~0.375 (全 32×128) | 0.702 | **Marlin 胜（Decode 带宽受限）** |
| 16 | 0.38 | **0.144** | ~0.375 | 1.012 | **Marlin 胜（无 128 padding）** |
| 64 | 1.50 | **0.259** | ~0.375 | 1.630 | **Marlin 胜** |
| 128 | 3.00 | **0.294** | ~0.375 | 1.608 | **Marlin 胜** |
| 256 | 6.00 | **0.307** | **0.375** (`mm1=0.246 + mm2=0.128`) | 1.712 | **Marlin 仍胜（满 256 并发 Decode）** |
| 512 | 12.00 | **0.321** | **0.375** | 1.613 | **Marlin 胜** |
| 1024 | 24.00 | **0.381** | **0.375** | 1.773 | **Roofline 拐点（~24 tokens/expert）** |
| 2048 | 48.00 | 0.594 | **0.375** | 1.824 | **纯 GEMM 下 DeepGEMM 快 1.58×（Prefill 算力受限，需融合 permute/quant）** |

**对 Phase 4 优化的关键数据指导**：
1. 整个 Decode 区间（`M=1..512`, `M/exp <= 12`）：哪怕只算 DeepGEMM 纯 GEMM 时间（`0.375 ms`），也慢于 Marlin 端到端（`0.144–0.321 ms`），根因正是 SM120 `BLOCK_M=128` 填充地板；因此 **Decode 主路径明确应以 Marlin 为主**，并在 Phase 4 针对 5090 170 SM 做 Marlin tile/split-K 精调。
2. 43 层 × `0.307 ms` ≈ `13.2 ms`（约占 33 ms 总步时的 39%），而无 NVLink PCIe 通信占 30%~40%——**Phase 4 投入产出比最高的战场是 PCIe Quant-Before-Comm（FP8 `all_gather`）+ 双流 CUDA Graph TBO + `mHC+FP8` 融合 + 5090 Marlin 调优**。

