# `dsv4_vllm` — DeepSeek-V4-Flash-0731 on 8×RTX 5090

A standalone inference engine for **DeepSeek-V4-Flash-0731** on eight 32 GiB RTX 5090 GPUs connected over PCIe. It runs 43 target layers with hybrid attention, 256 routed experts and an optional three-stage DSpark drafter. The eight-GPU configuration uses **TP4 × DP2 × EP8** with sequence parallelism.

The engine follows the vLLM V1 architecture. The [isolation wrapper](benchmarks/isolated.py) blocks upstream `vllm` imports in the serving processes. The paired benchmark uses upstream vLLM separately as a reference.

[Serving results](#serving-results) · [ShareGPT and GSM8K](#sharegpt-and-gsm8k) · [Implementation](#implementation) · [Verification](#verification--benchmarking)

## Serving results

**At 128 concurrent requests, the engine produced 2,236 output tokens/s with speculation disabled.** The faster of the two vLLM backends reached 1,868 tokens/s. Mean time to first token (TTFT) fell from 2.60 s to 1.91 s.

These numbers come from the [paired HTTP runs and ablations](docs/serving_key_results.md) on inference revision `d591e36` (checkout `2d335da`). Both servers used the same model, eight GPUs, FP8 KV, a 9,216-token context limit and a 2,048-token batch budget per replica. Prefix caching was off. Each cell shows **output tokens/s · mean TTFT in ms**, rounded from the median of three runs. Gain compares output throughput with the faster vLLM 0.28.0 backend in each row.

| Input → output | Concurrency | vLLM Marlin | vLLM DeepGEMM | dsv4_vllm | Gain |
|---|---:|---:|---:|---:|---:|
| 512 → 128 | 1 | 81 · 202 | 75 · 187 | 89 · 99 | +9.8% |
| 512 → 128 | 16 | 650 · 608 | 678 · 598 | 834 · 394 | +23.0% |
| 512 → 128 | 64 | 1,113 · 1,427 | 1,161 · 1,266 | 1,471 · 890 | +26.7% |
| 512 → 128 | 128 | 1,683 · 3,068 | 1,868 · 2,599 | 2,236 · 1,914 | +19.7% |
| 4,096 → 64 | 16 | 161 · 3,244 | 187 · 2,675 | 231 · 2,103 | +23.6% |

- **Prefill** · At 4,096 input tokens and concurrency 16, mean TTFT was 2,545 ms with AllGather, 2,345 ms with All2All enabled and 2,103 ms with prefill overlap also enabled. The combined reduction was **17.4%**. [Worker CPU contention](docs/prefill_cpu_contention.md) can reverse the benefit.
- **Speculation** · With 512 input and 128 output tokens, fixed K=3 raised single-request throughput from 89 to 177 tokens/s. At concurrency 128 it fell from 2,236 to 1,877 tokens/s. A separate adaptive run reached 2,384 tokens/s at that concurrency, with mean TTFT increasing from 1.91 to 2.05 s versus speculation off.
- **Scope** · These are short, fixed-length streaming replays via `/v1/completions`. They include HTTP, queueing and both inference phases. Greedy text can differ between engines. Output length checks alone do not establish task accuracy.

## ShareGPT and GSM8K

### ShareGPT mixed traffic

The same serving run replayed first-turn ShareGPT prompts at a target of 8 requests/s with Poisson arrivals. Each of three rounds used 48 requests, 32–1,972 input tokens and 64, 128 or 192 output tokens. The client sent identical token IDs to both engines with temperature 0.6 and Top-P 0.95. EOS was ignored to equalize output lengths.

| Configuration | Output tokens/s | Mean TTFT (ms) | P95 TTFT (ms) | Mean time per output token (ms) |
|---|---:|---:|---:|---:|
| vLLM Marlin, off | 617 | 360 | 591 | 40.03 |
| vLLM DeepGEMM, off | 599 | 354 | 548 | 41.39 |
| dsv4_vllm, off | 694 | 182 | 330 | 26.18 |
| vLLM DeepGEMM, K=3 | 711 | 409 | 594 | 30.41 |
| dsv4_vllm, K=3 | 764 | 200 | 360 | 16.38 |

P95 pools all requests across the three rounds. Per-round throughput ranges overlap. This replay measures latency under a specific arrival trace. It does not establish maximum sustainable QPS.

### GSM8K and ShareGPT chat checks

The [chat benchmark](benchmarks/bench_readme.py) compares the token IDs rendered by both engines for every prompt. It also simulates 500 queued bursts of 32 requests, with the same inputs for both DP2 routing policies. The last two columns show the mean prompt tokens assigned to the busier replica per burst.

| Non-thinking chat inputs | Examples | Prompt tokens | Token ID mismatches | One arrival at a time | Adjacent arrivals paired |
|---|---:|---:|---:|---:|---:|
| GSM8K main test | 1,319 | 127,533 | 0 | 1,593 | 1,555 |
| ShareGPT first turns | 576 | 212,326 | 0 | 6,877 | 6,170 |

These CPU checks measure input parity and routing balance. **GSM8K generation accuracy is pending a new eight-GPU run.** The scoring protocol uses all 1,319 questions, greedy decoding, concurrency 64, a 512-token output cap and thinking disabled. The final line must match `#### <number>`. Truncated and malformed responses count as misses.

### Reproduce the chat benchmark

Run from the repository root with the model directory configured in [run_vllm_compare.py](benchmarks/run_vllm_compare.py). Supply the GSM8K main test JSONL and the ShareGPT conversation JSON array. Use a new output directory for every run. Append `--check-inputs` to run only the CPU checks.

```bash
export PYTHONPATH=. OMP_NUM_THREADS=1 NCCL_IB_DISABLE=1
export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
python benchmarks/bench_readme.py \
  --gsm8k /path/to/gsm8k/test.jsonl --sharegpt /path/to/sharegpt.json \
  --output-dir benchmarks/results/chat-run-01
```

The full run starts the two servers sequentially on idle GPUs, with DeepGEMM for vLLM and SM120 FP4 for dsv4_vllm. Both use fixed K=3 and prefix caching off. The chat suite uses `/v1/chat/completions` and includes a separate ShareGPT replay at 8 requests/s and closed-loop concurrency 64 with 128 output tokens. Each run saves input hashes, launch arguments, per-request measurements and summaries.

## Implementation

1. **MoE communication and prefill overlap** · [FusedMoEModularKernel](dsv4_vllm/model_executor/layers/fused_moe/modular_kernel.py) separates dispatch and combine from expert computation. The small-batch path packs FP8 activations, scales and routing data for AllGather. When enabled, deduplicated All2All uses one metadata readback per MoE call for variable splits and expert row counts. On TP4 × DP2 × EP8 it switches above 1,024 aggregate rows for equal batches. Unequal batches larger than 512 rows on the busiest replica can use local padding with coordinated All2All.
   - [Prefill TBO](dsv4_vllm/v1/worker/gpu/dp_utils.py) overlaps two microbatches on separate streams. With FP8 All2All enabled, both replicas must have at least 1,792 active rows or the larger must have at least 2,048. Local padded rows must also meet the split alignment. Pure decode stays single-batch.
2. **SM120 MXFP4 W4A8** · A [custom M=16, K=256 CUDA kernel](dsv4_vllm/csrc_sm120_w4a8/) shares expert weights and scales with the grouped DeepGEMM prefill path. For this model's EP8 Top-6 layout, the [eager dispatcher](dsv4_vllm/model_executor/layers/fused_moe/experts/sm120_fp4.py) uses DeepGEMM at ≥512 local route pairs and ≥37.5% occupancy of the 128-row padded tiles when exact counts are available. Graph capture uses M=16. [Ordered reductions](docs/sm120_fp4_reproducibility.md) accumulate in FP32 by route and source rank.
3. **DSpark** · The [proposer](dsv4_vllm/v1/spec_decode/dspark_proposer.py) uses a 128-token ring cache, separate graphs for observing context and proposing greedy draft tokens, and one-hot rejection sampling on the target. [Adaptive K](dsv4_vllm/config/speculative.py) can choose 1–4 candidates based on the busiest replica and verification graph capacity. The load threshold for turning speculation off is separate.
4. **Sharded sampling** · The [packed sampler](dsv4_vllm/v1/sample/sampler.py) supports per-request seeds, heterogeneous Top-K and variable verification lengths. [BF16 Radix Top-P](dsv4_vllm/kernels/bf16_radix_top_p.py) uses a maximum reduction, a 256-bin FP64 mass reduction and a 256-bin int32 count gather. Equal scores are ordered by global token ID. The [final candidate gather](dsv4_vllm/kernels/fused_rejection_sample.py) sends **seven FP32 values per rank per row**. Top-K, Top-P and Min-P can require additional communication.
5. **Scheduling and KV reuse** · Two CPU engine cores coordinate eight workers through shared memory. The GPU runner stages request state and copies sampled outputs asynchronously. The DP coordinator can pair queued arrivals and use prefix-locality hints for five hybrid KV groups. The hints can lag actual KV eviction.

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
    ├── sample/               # Packed sampling and one-hot rejection
    ├── spec_decode/          # DSparkDraftModel (dual CUDA Graphs) & DSparkProposer
    └── worker/gpu/           # MRV2 (buffer_utils UVA/StagedWriteTensor, states, input_batch, dp_utils, model_runner)
```

---

## Verification & Benchmarking

```bash
# Isolated unit & integration tests (zero upstream vllm imports)
PYTHONPATH=. CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=1 python3 benchmarks/isolated.py tests/phase1/test_phase1_config_and_parallel.py
PYTHONPATH=. CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=1 python3 benchmarks/isolated.py tests/phase2/test_prefix_caching.py
PYTHONPATH=. CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=1 python3 benchmarks/isolated.py tests/phase4/test_moe_fill_efficiency_dispatch.py
PYTHONPATH=. CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=1 python3 benchmarks/isolated.py tests/phase3/test_phase3_engine_and_openai.py

# Sampling regression tests (synthetic logits, no checkpoint required)
PYTHONPATH=. CUDA_VISIBLE_DEVICES=0 python3 benchmarks/isolated.py tests/phase4/test_tp_radix_sampling.py
PYTHONPATH=. CUDA_VISIBLE_DEVICES=0,1,2,3 python3 -m torch.distributed.run --standalone --nproc_per_node=4 \
  benchmarks/isolated.py tests/phase4/test_tp_radix_sampling.py

# 4-GPU TP2xDP2xEP4 Master-Worker + POSIX SHM + Async lockstep test
PYTHONPATH=. CUDA_VISIBLE_DEVICES=0,1,2,3 python3 benchmarks/isolated.py tests/phase3/test_master_worker_dp_shm.py

# Optional vllm bench serve suites with separate datasets and workload settings
PYTHONPATH=. python3 benchmarks/run_vllm_compare.py --suite all \
  --targets vllm-dp4-deepgemm-dspark dsv4-vllm-sm120fp4-dspark \
  --output-dir benchmarks/results/full_8x5090_compare
```
