# `dsv4_vllm` — Lightweight Inference Engine for DeepSeek-V4 on 8×RTX 5090

A standalone inference engine for **DeepSeek-V4-Flash** (43 hybrid SWA / C4+Indexer / C128 attention layers + 256-expert MoE + 3-stage DSpark speculative drafter) targeting consumer multi-GPU clusters without NVLink (**8×RTX 5090, 32 GiB GDDR7, SM120 / Blackwell, dual-socket PCIe Gen5**, `TP4 × DP2 × EP8 + SP`).

Architected after **vLLM 0.28.0 V1** (Master-Worker POSIX SHM `MessageQueue` IPC, `AsyncScheduler`, pure-GPU `ModelRunner V2` with UVA pools & `StagedWriteTensor`, unified shared hybrid `BlockPool`), with zero runtime `vllm` imports (`benchmarks/isolated.py` verified).

---

## Key Optimizations for Non-NVLink 8×RTX 5090

1. **Hybrid MoE Communication (`Single-Shot FP8-AgRs` + `1-Sync Deduplicated FP8-All2All` + Prefill TBO)**
   - Orthogonal `FusedMoEModularKernel` separating communication (`prepare_finalize/`) from expert compute (`experts/`).
   - **Small-M / Decode (`< 512` rows)**: **Single-Shot FP8-AgRs** packs FP8 activations, UE8M0 scales, Top-K IDs, and weights into a single contiguous EP8 `AllGather` (static shape, CUDA Graph compatible).
   - **Large Prefill & Asymmetric DP2 (`≥ 512` rows)**: **1-Sync Deduplicated FP8-All2All** piggybacks per-expert token counts onto the single metadata exchange, providing both variable-split `all_to_all_single` arguments and exact 128-aligned DeepGEMM row counts (cutting padded blocks by 45%–76% vs worst-case upper bounds), paired with dual-stream **Prefill Two-Batch Overlap (TBO)**.
2. **Custom SM120 MXFP4 W4A8 CUDA Kernel (`csrc_sm120_w4a8/`)**
   - DeepGEMM grouped GEMM requires 128-row padding per expert, wasting compute on small-M decode.
   - Implements a fine-grained **M=16, K=256** SM120 MXFP4 W4A8 CUDA kernel (`mma.sync.aligned.m16n8k32.e4m3`, `ldmatrix.m8n8.x4`, `cp.async` double buffering) that directly consumes DeepGEMM's MN-major int32 scale layout—sharing weights and scales between Decode and Prefill with zero memory duplication.
3. **DSpark Speculative Decoding (`v1/spec_decode/`)**
   - Parallel block drafting (`[anchor, MASK×4]`) + low-rank Markov bigram head (`rank=256`) with unified single-graph greedy proposing (`draft_sample_method='greedy'`).
   - Dedicated 128-token ring draft KV cache, Prefill 128-window tail trimming, dual CUDA Graphs (`observe_graphs` + `graphs`), and load-adaptive DSpark toggle / draft length (`K = 4 / 3`).
4. **Single-Pass TP-Sharded Online-LSE Gumbel-Max & Fused Rejection Sampling (`kernels/fused_rejection_sample.py`)**
   - Eliminates full-vocabulary (129K) TP `AllGather` and $O(V\log V)$ sorting on PCIe-only GPUs.
   - Each TP rank scans its local 1/4 vocabulary shard once to emit **7 `float32` scalars/row** (`shard_max`, `shard_sumexp`, `draft_z`, full & residual Gumbel-Max winners), combined via a 2-Pass distributed 256×256 histogram for exact `top_p` / `min_p` thresholds and an ~8 μs fused One-Hot rejection kernel.
5. **Master-Worker Async Pipeline & Pure MRV2 (`v1/engine/`, `v1/executor/`, `v1/worker/gpu/`)**
   - `DPCoordinator` + 2× CPU-only `DPEngineCoreProc` + 8× `WorkerProc` communicating via lock-free POSIX SHM (`ShmRingBuffer` + `SpinCondition`).
   - `WorkerAsyncOutputCopy` background thread on a dedicated `output_copy_stream`, 2-deep `batch_queue` + async idle-DP dummy lockstep (`_pending_dummy`), persistent GPU `RequestState`, multi-buffered `UvaBufferPool`, stream-ordered `StagedWriteTensor` / `FusedStagedWriter`, and a unified Triton `_prepare_inputs_kernel`.

---

## Paired 8×RTX 5090 Benchmarks vs `vLLM 0.28.0`

All measurements collected on the same 8×RTX 5090 host (`TP4 × DP2 × EP8`, `--prefill-token-budget 2048`, `failed = 0` across all 22 cases) via `vllm bench serve`. Throughput values are aggregate **Output Throughput (tok/s)**.

### DSpark Speculative Decoding (`dsv4-vllm-sm120fp4-dspark` vs `vllm-dp4-deepgemm-dspark`)

| Dataset / Case | `vLLM 0.28.0` Out tok/s (TPOT) | **`dsv4_vllm`** Out tok/s (TPOT) | Throughput Gain |
|---|---:|---:|---:|
| **ShareGPT `QPS=4`** (`T=0.6, top_p=0.95`) | `669.6` (`25.1 ms`) | **`716.9`** (**`14.1 ms`**) | **+7.1%** (`-43.9% TPOT`) |
| **ShareGPT `QPS=8`** (`T=0.6, top_p=0.95`) | `992.4` (`29.2 ms`) | **`1,156.6`** (**`19.9 ms`**) | **+16.5%** (`-31.7% TPOT`) |
| **ShareGPT `QPS=16`** (`T=0.6, top_p=0.95`) | `1,196.5` (`43.6 ms`) | **`1,436.6`** (**`30.2 ms`**) | **+20.1%** (`-30.7% TPOT`) |
| **Random `c=1`** (`in512/out256, T=0`) | `150.9` (`5.58 ms`) | **`267.7`** (**`3.27 ms`**) | **+77.3%** (`-41.4% TPOT`) |
| **Random `c=16`** (`in512/out256, T=0`) | `1,010.5` (`12.78 ms`) | **`1,229.0`** (**`10.30 ms`**) | **+21.6%** (`-19.4% TPOT`) |
| **Random `c=64`** (`in512/out256, T=0`) | `1,886.1` (`26.03 ms`) | **`2,541.7`** (**`18.18 ms`**) | **+34.8%** (`-30.2% TPOT`) |
| **Random `c=128`** (`in512/out256, T=0`) | `1,882.8` (`54.77 ms`) | **`2,926.2`** (**`37.71 ms`**) | **+55.4%** (`-31.1% TPOT`) |
| **Random LongCtx `c=32`** (`in4096/out256`) | `649.9` (`34.38 ms`) | **`778.3`** (**`27.80 ms`**) | **+19.8%** (`-19.1% TPOT`) |
| **Random Stochastic `c=16`** (`T=0.6, in512/out256`) | `865.2` (`14.97 ms`) | **`1,188.0`** (**`11.48 ms`**) | **+37.3%** (`-23.3% TPOT`) |

### Non-Speculative (`dsv4-vllm-sm120fp4` vs `vllm-dp4-deepgemm`)

| Dataset / Case | `vLLM 0.28.0` Out tok/s (TPOT) | **`dsv4_vllm`** Out tok/s (TPOT) | Throughput Gain |
|---|---:|---:|---:|
| **ShareGPT `QPS=4 / 8 / 16`** (`T=0.6, top_p=0.95`) | `544.2 / 768.9 / 957.2` | **`637.7 / 881.3 / 1,097.3`** | **+17.2% / +14.6% / +14.6%** |
| **Random `c=1 / 16 / 128`** (`in512/out256, T=0`) | `78.0 / 729.6 / 2,683.8` | **`92.4 / 1,001.3 / 3,099.4`** | **+18.5% / +37.2% / +15.5%** |
| **Random LongCtx `c=32`** (`in4096/out256`) | `611.3` (`39.41 ms`) | **`709.6`** (**`34.36 ms`**) | **+16.1%** (`-12.8% TPOT`) |

### Full GSM8K Accuracy Parity (`N = 1,319`, Greedy)

| Engine | Strict Match | Flexible Extract | End-to-End Throughput | Speedup |
|---|---:|---:|---:|---:|
| `vLLM 0.28.0` (`vllm-dp4-deepgemm`, `c=64`) | `96.59%` | `97.12%` | `820.5 tok/s` (`207.9 s`) | `1.00×` |
| **`dsv4_vllm`** (`sm120fp4`, `c=64`) | **`96.82%`** | **`96.97%`** | **`1,522.7 tok/s`** (`117.4 s`) | **`1.86×`** |
| **`dsv4_vllm + DSpark`** (`sm120fp4-dspark`, `c=32`) | **`96.66%`** | **`96.82%`** | **`1,613.6 tok/s`** (`111.7 s`) | **`1.97×`** |

---

## Repository Structure

```text
dsv4_vllm/
├── config/                   # VllmConfig and sub-configs (model, cache, parallel, scheduler, spec)
├── csrc/                     # SM120 auxiliary CUDA ops (ep_dedup_meta, FP8+routing pack/unpack)
├── csrc_sm120_w4a8/          # Custom SM120 MXFP4 W4A8 grouped MoE GEMM kernel (M=16, K=256)
├── distributed/              # TP/DP/EP/SP process groups, NUMA affinity, lock-free POSIX SHM MessageQueue
├── entrypoints/openai/       # Decoupled FastAPI/Uvicorn OpenAI-compatible server & launcher
├── kernels/                  # Triton/CUDA kernels (fused_rejection_sample, mHC+FP8, shared RoPE, C4 top-k)
├── model_executor/
│   ├── layers/fused_moe/     # Orthogonal FusedMoEModularKernel (prepare_finalize/ + experts/)
│   └── models/deepseek_v4/   # 43-layer hybrid attention (SWA / C4+Indexer / C128) + mHC + SP
└── v1/
    ├── core/                 # Unified hybrid BlockPool, KVCacheCoordinator, Scheduler, AsyncScheduler
    ├── engine/               # DPCoordinator, EngineCore, DPEngineCoreProc (2-deep batch_queue)
    ├── executor/             # MultiprocExecutor, WorkerProc, WorkerAsyncOutputCopy, FutureWrapper
    ├── sample/               # Sampler & lossless RejectionSampler
    ├── spec_decode/          # DSparkDraftModel (dual CUDA Graphs) & DSparkProposer
    └── worker/gpu/           # Pure MRV2 (buffer_utils UVA/StagedWriteTensor, states, input_batch, dp_utils, model_runner)
```

---

## Verification & Benchmarking

```bash
# Isolated unit & integration tests (zero upstream vllm imports)
PYTHONPATH=. CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=1 python3 benchmarks/isolated.py tests/phase1/test_phase1_config_and_parallel.py
PYTHONPATH=. CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=1 python3 benchmarks/isolated.py tests/phase3/test_phase3_engine_and_openai.py

# 4-GPU TP2xDP2xEP4 Master-Worker + POSIX SHM + Async lockstep test
PYTHONPATH=. CUDA_VISIBLE_DEVICES=0,1,2,3 python3 benchmarks/isolated.py tests/phase3/test_master_worker_dp_shm.py

# Paired 8xRTX 5090 benchmark against vLLM 0.28.0
PYTHONPATH=. python3 benchmarks/run_vllm_compare.py --suite all \
  --targets vllm-dp4-deepgemm dsv4-vllm-sm120fp4 \
            vllm-dp4-deepgemm-dspark dsv4-vllm-sm120fp4-dspark \
  --output-dir benchmarks/results/full_8x5090_compare
```
