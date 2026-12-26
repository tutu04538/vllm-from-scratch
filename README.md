# `dsv4_vllm` — Lightweight Inference Engine for DeepSeek-V4-Flash-0731 on 8×RTX 5090

A standalone inference engine for **DeepSeek-V4-Flash-0731** (43 hybrid SWA / C4+Indexer / C128 attention layers + 256-expert MoE + 3-stage DSpark speculative drafter) targeting consumer multi-GPU clusters without NVLink (**8×RTX 5090, 32 GiB GDDR7, SM120 / Blackwell, dual-socket PCIe Gen5**, `TP4 × DP2 × EP8 + SP`).

Architected after **vLLM 0.28.0 V1** (Master-Worker POSIX SHM `MessageQueue` IPC, `AsyncScheduler`, pure-GPU `ModelRunner V2` with UVA pools & `StagedWriteTensor`, unified shared hybrid `BlockPool` with Automatic Prefix Caching), with zero runtime `vllm` imports (`benchmarks/isolated.py` verified).

---

## Key Optimizations for Non-NVLink 8×RTX 5090

1. **Hybrid MoE Communication (`Single-Shot FP8-AgRs` + `1-Sync Deduplicated FP8-All2All` + Prefill TBO)**
   - Orthogonal `FusedMoEModularKernel` separating communication (`prepare_finalize/`) from expert compute (`experts/`).
   - **Small-M / Decode (`< 512` rows)**: **Single-Shot FP8-AgRs** packs FP8 activations, UE8M0 scales, Top-K IDs, and weights into a single contiguous EP8 `AllGather` (static shape, CUDA Graph compatible).
   - **Large Prefill & Asymmetric DP2 (`≥ 512` rows)**: **1-Sync Deduplicated FP8-All2All** piggybacks per-expert token counts onto the single metadata exchange, providing both variable-split `all_to_all_single` arguments and exact 128-aligned DeepGEMM row counts (cutting padded blocks by 45%–76% vs worst-case upper bounds), paired with dual-stream **Prefill Two-Batch Overlap (TBO)**.
2. **Custom SM120 MXFP4 W4A8 CUDA Kernel (`csrc_sm120_w4a8/`)**
   - DeepGEMM grouped GEMM requires 128-row padding per expert, wasting compute on small-M decode.
   - Implements a fine-grained **M=16, K=256** SM120 MXFP4 W4A8 CUDA kernel (`mma.sync.aligned.m16n8k32.e4m3`, `ldmatrix.m8n8.x4`, `cp.async` double buffering) that directly consumes DeepGEMM's MN-major int32 scale layout—sharing weights and scales between Decode and Prefill with zero memory duplication.
   - **Fill-efficiency kernel dispatch**: on deduplicated All2All inputs, selects DeepGEMM vs SM120 M=16 using exact zero-extra-sync `local_pairs` and `total_padded` (`local_pairs >= 512` and `local_pairs / total_padded >= 0.25`), preventing mid-sized delta prefills from falling back to the small-M decode kernel; falls back to `m * k > 32 * num_experts` on unfiltered AgRs.
3. **DSpark Speculative Decoding (`v1/spec_decode/`)**
   - Parallel block drafting (`[anchor, MASK×4]`) + low-rank Markov bigram head (`rank=256`) with unified single-graph greedy proposing (`draft_sample_method='greedy'`).
   - Dedicated 128-token ring draft KV cache, Prefill 128-window tail trimming, dual CUDA Graphs (`observe_graphs` + `graphs`), and load-adaptive DSpark toggle / draft length (`K = 4 / 3`).
4. **Single-Pass TP-Sharded Online-LSE Gumbel-Max & Fused Rejection Sampling (`kernels/fused_rejection_sample.py`)**
   - Eliminates full-vocabulary (129K) TP `AllGather` and $O(V\log V)$ sorting on PCIe-only GPUs.
   - Each TP rank scans its local 1/4 vocabulary shard once to emit **7 `float32` scalars/row** (`shard_max`, `shard_sumexp`, `draft_z`, full & residual Gumbel-Max winners), combined via a 2-Pass distributed 256×256 histogram for exact `top_p` / `min_p` thresholds and an ~8 μs fused One-Hot rejection kernel.
5. **Master-Worker Async Pipeline & Pure MRV2 (`v1/engine/`, `v1/executor/`, `v1/worker/gpu/`)**
   - `DPCoordinator` + 2× CPU-only `DPEngineCoreProc` + 8× `WorkerProc` communicating via lock-free POSIX SHM (`ShmRingBuffer` + `SpinCondition`).
   - `WorkerAsyncOutputCopy` background thread on a dedicated `output_copy_stream`, 2-deep `batch_queue` + async idle-DP dummy lockstep (`_pending_dummy`), persistent GPU `RequestState`, multi-buffered `UvaBufferPool`, stream-ordered `StagedWriteTensor` / `FusedStagedWriter`, and a unified Triton `_prepare_inputs_kernel`.
6. **5-Group Hybrid Automatic Prefix Caching & Stateful LRU DP Routing (`v1/core/`, `v1/engine/coordinator.py`)**
   - Unified prefix hashing across DeepSeek-V4's 5 hybrid KV groups (`swa_lo`, `swa_hi`, `full_history`, `c4_state`, `c128_state`) with DSpark 128-token uncached tail invariant and a 2-tier `BlockPool` (draining transient uncached scratch blocks before evicting cached LRU blocks).
   - Stateful LRU `prefix_to_ranks` DP coordinator with `max_imbalance` and `dspark_max_batch` cliff protection: pins recurring sessions to warm replicas while balancing unseen prompts strictly evenly across DP ranks.

---

## Paired 8×RTX 5090 Benchmarks vs `vLLM 0.28.0`

All measurements collected on the same 8×RTX 5090 host serving **DeepSeek-V4-Flash-0731** under identical parallel topology (`TP4 × DP2 × EP8`, FP8 KV cache, `block_size=256`, `max_model_len=9216`, `max_num_seqs=128`, `--prefill-token-budget 2048`, identical 19 CUDA Graph sizes, `failed = 0`). Chat benchmarks (`ShareGPT` and `GSM8K`) are verified to produce **0-token prompt difference** across both engines under identical DeepSeek-V4 chat template & thinking mode settings.

> **Benchmark Provenance**:
> - **ShareGPT**, **Synthetic Random (DSpark & Non-Spec)**, and **GSM8K (`max=2048` / Non-Thinking)** were measured on commit **`07898ab`** (APC OFF, `vllm_compile=False`).
> - **Industrial Workload Profiles (APC ON)** and **GSM8K Thinking (`max=8192`)** were measured on commit **`df61759`** (5-group Hybrid APC + Stateful LRU DP routing, `vllm_compile=False`).
> - The subsequent fill-efficiency MoE dispatch upgrade (`local_pairs / total_padded`) is verified by isolated unit tests (`tests/phase4/test_moe_fill_efficiency_dispatch.py`); the tables below reflect the exact measured `07898ab` / `df61759` runs prior to that patch.

### DSpark Speculative Decoding (`dsv4-vllm-sm120fp4-dspark` vs `vllm-dp4-deepgemm-dspark`)

#### Real Conversation (`ShareGPT`, `T=0.6, top_p=0.95`, `thinking=True, reasoning_effort="high"`, commit `07898ab`)

| Workload | `vLLM 0.28.0` Out tok/s (TTFT / TPOT) | **`dsv4_vllm`** Out tok/s (TTFT / TPOT) | Gain |
|---|---:|---:|---:|
| **QPS=4** (`N=100`, arrival-bound) | `653.6` (`299.6 / 23.3 ms`) | **`714.1`** (**`157.7 / 12.6 ms`**) | **-47.4% TTFT / -45.8% TPOT** |
| **QPS=8** (`N=100`, arrival-bound) | `958.7` (`379.3 / 32.8 ms`) | **`1,071.0`** (**`185.6 / 19.4 ms`**) | **-51.1% TTFT / -41.0% TPOT** |
| **QPS=16** (`N=100`, arrival-bound) | `1,210.6` (`458.2 / 42.8 ms`) | **`1,319.7`** (**`284.2 / 33.0 ms`**) | **-38.0% TTFT / -22.8% TPOT** |
| **Closed-Loop `c=64`** (`N=300`) | `1,367.7` (`573.3 / 44.9 ms`) | **`1,784.4`** (**`412.4 / 36.2 ms`**) | **1.30×** (`-28.1% TTFT`) |
| **High-Load `QPS=32`** (`N=300`) | `1,389.6` (`2,641.6 / 131.0 ms`) | **`2,508.7`** (**`399.9 / 71.6 ms`**) | **1.81×** (`-84.9% TTFT`) |
| **Burst `QPS=64`** (`N=300`) | `1,651.1` (`2,011.3 / 90.8 ms`) | **`2,777.9`** (**`800.9 / 80.9 ms`**) | **1.68×** (`-60.2% TTFT`) |

#### Industrial Workload Profiles (`APC=ON`, `T=0.6, top_p=0.95`, `/v1/completions`, `--ignore-eos`, commit `df61759`)

| Profile & Concurrency | `vLLM 0.28.0` Out tok/s (User tok/s / TTFT) | **`dsv4_vllm`** Out tok/s (User tok/s / TTFT) | Gain |
|---|---:|---:|---:|
| **Chat `1K/1K` `c=1`** | `189.8` (`198.2 / 231 ms`) | **`268.7`** (**`291.6 / 301 ms`**) | **1.42×** |
| **Chat `1K/1K` `c=16`** | `1,261.6` (`101.6 / 638 ms`) | **`1,431.4`** (**`108.0 / 585 ms`**) | **1.13×** |
| **Chat `1K/1K` `c=32`** | `2,042.7` (`80.3 / 778 ms`) | **`2,364.6`** (**`88.9 / 509 ms`**) | **1.16×** (`-34.5% TTFT`) |
| **Chat `1K/1K` `c=64`** | `2,386.9` (`46.0 / 1,856 ms`) | **`3,501.5`** (**`68.6 / 797 ms`**) | **1.47×** (`-57.1% TTFT`) |
| **Reasoning `1K/4K` `c=1`** | `250.8` (`254.2 / 217 ms`) | **`357.8`** (**`363.0 / 166 ms`**) | **1.43×** |
| **Reasoning `1K/4K` `c=16`** | `1,898.6` (`128.4 / 677 ms`) | **`1,927.0`** (**`129.2 / 644 ms`**) | **1.01×** |
| **Reasoning `1K/4K` `c=32`** | `2,843.3` (`99.5 / 995 ms`) | **`3,101.1`** (**`111.7 / 630 ms`**) | **1.09×** (`-36.7% TTFT`) |
| **Reasoning `1K/4K` `c=64` (`N=128`)** | `2,858.6` (`52.9 / 1,729 ms`) | **`3,266.2`** (**`75.9 / 1,588 ms`**) | **1.14×** (`+43.5% user tok/s`) |
| **Coding Agent `7K+1K/512` `c=1`** | `177.0` (`237.0 / 737 ms`) | **`208.8`** (**`279.3 / 622 ms`**) | **1.18×** (`-15.6% TTFT`) |
| **Coding Agent `7K+1K/512` `c=16`** | `935.6` (`77.6 / 1,411 ms`) | `697.8` (`55.0 / 1,963 ms`) | `0.75×` (prefill-bound) |
| **Coding Agent `7K+1K/512` `c=32`** | `1,362.7` (`62.7 / 2,699 ms`) | `1,170.2` (`51.7 / 3,023 ms`) | `0.86×` (prefill-bound) |

> On Coding Agent (`87.5%` prefix reuse, `16:1` input/output ratio), enabling 5-group Hybrid APC speeds up `dsv4_vllm` `c=32` by **2.26×–2.37×** vs APC OFF (`516.7 → 1,170–1,227 tok/s`), while high-concurrency `c=16/32` remains prefill-step-bound (`~395 ms` vs vLLM `~280 ms` per 8K-context chunked prefill step) due to `--no-enable-tbo`, `m <= 1024` SM120-kernel fallback on 1K delta prefills, and per-layer A2A metadata sync under CPU load.

#### Synthetic Throughput & Long-Context (`Random`, `/v1/completions`, `--ignore-eos`, commit `07898ab`)

| Dataset / Case | `vLLM 0.28.0` Out tok/s (TPOT) | **`dsv4_vllm`** Out tok/s (TPOT) | Throughput Gain |
|---|---:|---:|---:|
| **Random `c=1`** (`in512/out256, T=0`) | `150.9` (`5.58 ms`) | **`267.7`** (**`3.27 ms`**) | **+77.3%** (`-41.4% TPOT`) |
| **Random `c=16`** (`in512/out256, T=0`) | `1,010.5` (`12.78 ms`) | **`1,229.0`** (**`10.30 ms`**) | **+21.6%** (`-19.4% TPOT`) |
| **Random `c=64`** (`in512/out256, T=0`) | `1,886.1` (`26.03 ms`) | **`2,541.7`** (**`18.18 ms`**) | **+34.8%** (`-30.2% TPOT`) |
| **Random `c=128`** (`in512/out256, T=0`) | `1,882.8` (`54.77 ms`) | **`2,926.2`** (**`37.71 ms`**) | **+55.4%** (`-31.1% TPOT`) |
| **Random LongCtx `c=32`** (`in4096/out256`) | `649.9` (`34.38 ms`) | **`778.3`** (**`27.80 ms`**) | **+19.8%** (`-19.1% TPOT`) |
| **Random Stochastic `c=16`** (`T=0.6, in512/out256`) | `865.2` (`14.97 ms`) | **`1,188.0`** (**`11.48 ms`**) | **+37.3%** (`-23.3% TPOT`) |

### Non-Speculative (`dsv4-vllm-sm120fp4` vs `vllm-dp4-deepgemm`, `/v1/completions`, commit `07898ab`)

| Dataset / Case | `vLLM 0.28.0` Out tok/s (TPOT) | **`dsv4_vllm`** Out tok/s (TPOT) | Throughput Gain |
|---|---:|---:|---:|
| **Random `c=1 / 16 / 64 / 128`** (`in512/out256, T=0`) | `78.0 / 729.6 / 1,802.1 / 2,683.8` | **`92.4 / 1,001.3 / 2,062.4 / 3,099.4`** | **+18.5% / +37.2% / +14.4% / +15.5%** |
| **Random LongCtx `c=32`** (`in4096/out256`) | `611.3` (`39.41 ms`) | **`709.6`** (**`34.36 ms`**) | **+16.1%** (`-12.8% TPOT`) |
| **Random Stochastic `c=16`** (`T=0.6, in512/out256`) | `779.2` (`18.24 ms`) | **`983.2`** (**`14.66 ms`**) | **+26.2%** (`-19.6% TPOT`) |

### Full GSM8K Accuracy & Throughput Parity (`N = 1,319`, `TP4 × DP2 × EP8`, `DSpark=ON`, `c=64`, Greedy)

| Mode | Engine | Prompt Tokens | Strict Match | Flexible Extract | Agreement | End-to-End Throughput | Speedup |
|---|---|---:|---:|---:|---:|---:|---:|
| **Thinking** (`effort=high`, `max=8192`, `df61759`) | `vLLM 0.28.0` (DSpark) | `231,734` | `96.13%` | `96.36%` | — | `1,765.4 tok/s` (`511.4 s`) | `1.00×` |
| **Thinking** (`effort=high`, `max=8192`, `df61759`) | **`dsv4_vllm`** (DSpark) | **`231,734`** | **`96.21%`** (`97.68%` non-trunc) | **`96.29%`** | **`97.80%`** | **`2,658.0 tok/s`** (`330.7 s`) | **`1.51×`** |
| **Thinking** (`effort=high`, `max=2048`, `07898ab`) | `vLLM 0.28.0` (DSpark) | `231,734` | `94.69%` | `95.07%` | — | `1,687.7 tok/s` (`345.5 s`) | `1.00×` |
| **Thinking** (`effort=high`, `max=2048`, `07898ab`) | **`dsv4_vllm`** (DSpark) | **`231,734`** | **`94.39%`** | **`94.84%`** | **`96.44%`** | **`3,361.1 tok/s`** (`176.0 s`) | **`1.99×`** |
| **Non-Thinking** (`thinking=False`, `max=512`, `07898ab`) | `vLLM 0.28.0` (DSpark) | `127,533` | `96.82%` | `96.89%` | — | `1,404.2 tok/s` (`126.5 s`) | `1.00×` |
| **Non-Thinking** (`thinking=False`, `max=512`, `07898ab`) | **`dsv4_vllm`** (DSpark) | **`127,533`** | **`96.66%`** | **`96.82%`** | **`98.71%`** | **`2,710.4 tok/s`** (`65.3 s`) | **`1.93×`** |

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
    ├── core/                 # Unified hybrid BlockPool (2-tier APC), KVCacheCoordinator, Scheduler, AsyncScheduler
    ├── engine/               # Stateful LRU DPCoordinator, EngineCore, DPEngineCoreProc (2-deep batch_queue)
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
PYTHONPATH=. CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=1 python3 benchmarks/isolated.py tests/phase2/test_prefix_caching.py
PYTHONPATH=. CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=1 python3 benchmarks/isolated.py tests/phase4/test_moe_fill_efficiency_dispatch.py
PYTHONPATH=. CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=1 python3 benchmarks/isolated.py tests/phase3/test_phase3_engine_and_openai.py

# 4-GPU TP2xDP2xEP4 Master-Worker + POSIX SHM + Async lockstep test
PYTHONPATH=. CUDA_VISIBLE_DEVICES=0,1,2,3 python3 benchmarks/isolated.py tests/phase3/test_master_worker_dp_shm.py

# Paired 8xRTX 5090 benchmark against vLLM 0.28.0
PYTHONPATH=. python3 benchmarks/run_vllm_compare.py --suite all \
  --targets vllm-dp4-deepgemm dsv4-vllm-sm120fp4 \
            vllm-dp4-deepgemm-dspark dsv4-vllm-sm120fp4-dspark \
  --output-dir benchmarks/results/full_8x5090_compare
```

