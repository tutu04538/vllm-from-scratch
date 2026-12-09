# C4/C128 main compressor: single-GPU A/B

2026-12-08, NSSL-5090X8, physical GPU 7 (RTX 5090). GPU 7 was idle before the run; GPU 0 was concurrently occupied by an unrelated training process, so the server as a whole was not isolated. Both backends use identical synthetic FP32 states and page mappings, BF16 norm weights and preallocated C128 scratch. CUDA graph replay measures the compressor callable only: C4 is one kernel and C128 includes its two kernels; projection, state insertion, model forward, distributed communication, graph capture and CPU input preparation are excluded.

Each case checks output against CuTe first, then uses CuTe/Triton/Triton/CuTe timing order, 80 ms of replay per measurement, reporting the median of each backend's two measurements. The input patterns are: `mixed`, consecutive positions starting at 1024; `boundary`, all rows at a compression boundary (a stress case, not a claim about the typical distribution); `nonboundary`, a one-row step without compression. Full individual measurements and per-case error are in `compress_single_gpu_results.json`.

| Ratio | Rows | Pattern | Active compressions | CuTe μs | Triton μs | Triton / CuTe time |
| ---: | ---: | --- | ---: | ---: | ---: | ---: |
| 4 | 1 | nonboundary | 0 | 0.745 | 0.802 | 1.08 |
| 4 | 1 | boundary | 1 | 5.623 | 2.999 | 0.53 |
| 4 | 32 | mixed | 8 | 5.639 | 3.047 | 0.54 |
| 4 | 128 | mixed | 32 | 5.653 | 3.091 | 0.55 |
| 4 | 256 | mixed | 64 | 5.801 | 4.075 | 0.70 |
| 128 | 1 | nonboundary | 0 | 1.652 | 1.566 | 0.95 |
| 128 | 1 | boundary | 1 | 3.692 | 4.909 | 1.33 |
| 128 | 32 | mixed | 0 | 1.761 | 1.660 | 0.94 |
| 128 | 128 | mixed | 1 | 4.583 | 5.248 | 1.15 |
| 128 | 256 | mixed | 2 | 5.262 | 6.196 | 1.18 |

For the all-boundary stress cases at 32/128/256 rows, C4 CuTe→Triton was 5.845→3.132, 5.833→3.373, 6.080→4.408 μs; C128 was 5.663→7.454, 13.688→16.373, 23.492→26.946 μs. Across this run, the largest relative RMS of an individual changed output record was 8.63e-5 (C4) and 6.94e-4 (C128); several records differed at the byte level. Inactive slots were checked for matching writes. These are synthetic cache comparisons, not full-model token equivalence.

Reproduce:

```bash
cd /data/syh/infra/vllm-from-scratch
CUDA_VISIBLE_DEVICES=7 PYTHONPATH=. /data/syh/envs/minivllm-fi0618/bin/python \
  benchmarks/dsv4_block/bench_compress_single_gpu.py \
  benchmarks/dsv4_block/compress_single_gpu_results.json
```

The two timing repetitions per backend support a local paired comparison, but do not establish run-to-run variance or predict batch-1/004 serving throughput. CuTe remains the default backend. Eight-GPU token verification and serving A/B remain outstanding.
