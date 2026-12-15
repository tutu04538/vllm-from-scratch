# Phase 2 Review 导读：vLLM V1 Core + Model Runner V2 (MRV2)

> **分支**：`5090-dsv4-vllm`  
> **隔离保证**：全部测试通过 `benchmarks/isolated.py` 强制禁止 `import vllm`。

---

## 1. 为什么 Phase 2 直接对齐 MRV2（`vllm/v1/worker/gpu/`）而非旧单体 Runner？

vLLM 0.28.0 起正在用模块化的 **Model Runner V2 (`vllm/v1/worker/gpu/`)** 替换已经膨胀到 6,700+ 行的旧 `gpu_model_runner.py`。MRV2 的三大核心设计在本项目 Phase 2 中全部 1:1 复现：
1. **持久化请求态与步输入解耦**：`RequestState`（`states.py`）只维护请求级元数据（slot `1..max_reqs`、`SamplingParams`、`torch.Generator`、逻辑块快照），与每步执行的 `InputBatch`/`InputBuffers`（`input_batch.py`）彻底分离，请求进出无需 CPU 重排大张量。
2. **GPU-Native 分阶段更新 + 零同步异步前瞻**：`StagedWriteTensor`（`buffer_utils.py`）把零散页表写入合并为单次异步 `index_copy_`；`InputBuffers.prepare_step(..., previous_rows=...)` 直接在 GPU 上将上一步 `sampled` 拷贝到下一步 `input_ids`，实现 `AsyncScheduler` 的零 CPU barrier 重叠。
3. **贪心留图内、随机采样按需出图**：`CUDAGraphManager` 仅在图内拷贝静态 `hidden`（1 MiB）并执行标量 TP `greedy()`；当 `SamplingMetadata.has_stochastic` 为 False 时**零额外开销**，为 True 时仅对非贪心行计算 `compute_logits` 并走 FlashInfer SM120 `Sampler`。

---

## 2. 逐文件对照 vLLM 0.28.0 源码映射表

| 本项目文件 (`dsv4_vllm/`) | 对应 vLLM 0.28.0 源码 (`vllm/`) | 核心类 / 职责 |
|---|---|---|
| `sampling_params.py` | `vllm/sampling_params.py` | `SamplingParams`（`temperature`/`top_k`/`top_p`/`min_p`/`seed`/`stop_token_ids`） |
| `v1/request.py` | `vllm/v1/request.py` | `Request`、`RequestStatus`（支持分块 prefill、异步 placeholder、DSpark `spec_token_ids`） |
| `v1/core/block_pool.py` | `vllm/v1/core/block_pool.py` | `BlockPool`、`KVCacheBlock`（永久保留 block 0 作 CUDA Graph padding 块） |
| `v1/core/kv_cache_coordinator.py` | `vllm/v1/core/kv_cache_coordinator.py` & `kv_cache_manager.py` | `HybridKVCacheCoordinator`、`KVCacheManager`（协调逻辑 64-token 块与 SWA/C4/C128 物理容量 `CacheLayout`） |
| `v1/core/sched/output.py` | `vllm/v1/core/sched/output.py` | `NewRequestData`、`CachedRequestData`、`SchedulerOutput`、`ModelRunnerOutput` |
| `v1/core/sched/scheduler.py` | `vllm/v1/core/sched/scheduler.py` & `async_scheduler.py` | `Scheduler`、`AsyncScheduler`（统一 token budget 分块预填 + LIFO 重计算抢占 + DSpark 投机调度与部分拒绝回滚） |
| `v1/sample/metadata.py` & `sampler.py` | `vllm/v1/worker/gpu/sample/` | `SamplingMetadata`、`Sampler`（FlashInfer SM120 `top_k_top_p_sampling_from_probs` + per-request `Generator` + TP4 broadcast） |
| `v1/sample/rejection_sampler.py` | `vllm/v1/worker/gpu/sample/rejection_sampler.py` | `RejectionSampler`（greedy 前缀验证 + Leviathan et al. 无损拒绝采样） |
| `v1/worker/gpu/buffer_utils.py` | `vllm/v1/worker/gpu/buffer_utils.py` | `StagedWriteTensor`、`async_tensor_h2d` |
| `v1/worker/gpu/block_table.py` | `vllm/v1/worker/gpu/block_table.py` | `BlockTables`、`DeepSeekV4WindowTables`、`CachePageTable`（支持 DSpark `defer_retirement` 延迟回收） |
| `v1/worker/gpu/states.py` | `vllm/v1/worker/gpu/states.py` | `RequestState`（MRV2 持久化请求槽位表） |
| `v1/worker/gpu/input_batch.py` | `vllm/v1/worker/gpu/input_batch.py` | `InputBuffers`、`InputBatch`（含 GPU-to-GPU `previous_rows` 异步前瞻） |
| `v1/worker/gpu/cudagraph_utils.py` | `vllm/v1/worker/gpu/cudagraph_utils.py` | `CUDAGraphManager`（常规 decode 桶 + DSpark 验证步幅桶共享单内存池） |
| `v1/worker/gpu/memory_profiler.py` | `vllm/v1/worker/gpu_worker.py` | `determine_available_kv_blocks`（显存自动定容 + 跨卡 `all_reduce(MIN)`） |
| `v1/worker/gpu/model_runner.py` & `worker.py` | `vllm/v1/worker/gpu/model_runner.py` & `gpu_worker.py` | `GPUModelRunner`、`GPUWorker` |

---

## 3. Phase 2 验收结果（单卡 RTX 5090 GPU 4，`benchmarks/isolated.py`）

- `tests/phase2/test_phase2_v1_core_and_mrv2.py` 全部通过（零 `vllm` import）：
  - `Scheduler` 分块预填、满历史准入保护、DSpark 投机部分拒绝位置回滚（`num_computed_tokens` 精确回退）与 EOS 截断通过；
  - `Sampler` + `RejectionSampler`：12,000 次 GPU 蒙特卡洛拒绝采样边缘分布检验通过；
  - 真实 DeepSeek-V4 三层（Layers `[0, 2, 3]`）全链路 `GPUWorker → CUDAGraphManager (1/2/4) → GPUModelRunner`：
    - **Eager Decode == CUDA Graph Decode == MRV2 Zero-Barrier Async Lookahead Decode 逐 token 100% 一致**；
    - CUDA Graph 之上叠加非零温度固定种子采样完全可复现、不同种子发散；
    - SWA / C4 / C128 / History 四组物理窗口页池释放后 **`used == 0`（零泄漏）**。
