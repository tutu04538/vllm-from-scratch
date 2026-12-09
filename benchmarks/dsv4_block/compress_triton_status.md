# Main attention compressor Triton backend

`MINIVLLM_COMPRESS_BACKEND=cute` (default) retains the existing CuTe DSL implementation.
Set `MINIVLLM_COMPRESS_BACKEND=triton` before process startup to select the new implementation.
The Indexer compressor remains on its existing Triton path.

## Single-GPU checks

On 2026-12-08, physical GPU 7 on NSSL-5090X8, `check_compress_main.py` compared 264 positions for each of five seeds, separately for C4 and C128. The test uses synthetic FP32 states, random page tables and BF16 RMS weights. It checks inactive positions, decodes the stored FP8/BF16 cache, and checks the relative RMS against CuTe. Five C4 records and one C128 record differed in bytes. The largest per-record relative RMS was 2.0734e-5 for C4 and 1.6892e-4 for C128. This is not a full-model token equivalence test.

`bench_compress_main.py` measures only the compressor calls on synthetic inputs with CUDA Graph replay, not full attention or end-to-end inference. One informal run on GPU 7 yielded these microseconds:

| ratio | token rows | CuTe | Triton |
| ---: | ---: | ---: | ---: |
| 4 | 1 | 5.49 | 2.84 |
| 4 | 128 | 5.67 | 3.11 |
| 4 | 256 | 5.71 | 3.90 |
| 128 | 1 | 3.75 | 4.84 |
| 128 | 128 | 4.13 | 5.18 |
| 128 | 256 | 5.37 | 6.21 |

These are one-run synthetic measurements, not a performance claim for the 004 workload. One-token cases are at a compression boundary; multi-row cases use consecutive positions and thus include non-boundary early exits. GPU 0 was concurrently occupied by an unrelated process; GPU 7 was free.

## Eight-GPU correctness and A/B

**Not yet run.** GPU 0 was occupied by another user's training job. Do not run an eight-GPU benchmark concurrently with it.

Once all eight GPUs are idle, from the project root run:

```bash
bash benchmarks/dsv4_block/run_compress_ab.sh /data/syh/infra/stage1/compress-triton-ab-NEW
```

The script first runs `check_single_decode.py` for each backend and requires exact eight-rank per-token equality before starting benchmarks. It then runs independent services in CuTe/Triton/Triton/CuTe order. Each uses the published 3949.4 tok/s configuration (10600 blocks, prefill budget 2048, GC freeze, C4 aux streams, and decode limits 128/128/32), runs the batch-1 benchmark, and replays 004 warmup and long workloads with full token IDs. It stops before each run if any GPU compute process is present. On completion it summarizes performance and request-level token differences; inspect each run's `single-request.json`, `long.json`, request histories, logs and rank metadata as well.
