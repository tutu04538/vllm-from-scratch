# C128 Triton compressor: single-GPU optimization

Tested 2026-12-08 on physical GPU 7, NSSL-5090X8 RTX 5090, `minivllm-fi0618`, PyTorch 2.13.0+cu130 / Triton 3.7.1. GPU 7 was unused before testing; an unrelated training process used GPU 0, so the host was not isolated. CuTe remains the default backend.

The optimized compressor splits the 512 output dimensions into 16 tiles of 32, rather than 8 tiles of 64; its compression kernel uses four warps instead of eight, and its normalization/RoPE/store kernel uses one warp instead of eight. C4 is unchanged. Both C128 variants use the existing two-launch scratch-based design.

`bench_compress_single_gpu.py` uses preallocated scratch and identical synthetic states, random non-contiguous page tables and RMS weights. It checks cache records before timing; each case uses CUDA graph replay and `cute, triton, triton, cute` twice, reporting the median of four measurements per backend. `mixed` is consecutive positions starting at 1024, `boundary` makes all rows trigger compression (a stress test), and `nonboundary` triggers no compression. The measurement includes only compression and cache insertion, excluding projection, state write, model forward, host preparation, graph capture and multi-GPU communication.

| rows | pattern | active | CuTe μs | Triton μs | Triton/CuTe |
| ---: | --- | ---: | ---: | ---: | ---: |
| 1 | nonboundary | 0 | 1.639 | 1.558 | 0.951 |
| 1 | boundary | 1 | 3.701 | 3.629 | 0.980 |
| 32 | mixed | 0 | 1.873 | 1.780 | 0.951 |
| 32 | boundary | 32 | 5.932 | 6.268 | 1.057 |
| 128 | mixed | 1 | 4.271 | 4.226 | 0.989 |
| 128 | boundary | 128 | 14.033 | 15.117 | 1.077 |
| 256 | mixed | 2 | 5.368 | 5.202 | 0.969 |
| 256 | boundary | 256 | 23.777 | 23.989 | 1.009 |

The previous one-pass run on the same GPU measured 4.909 μs for the original Triton implementation at one active row; the final implementation measured 3.629 μs, about 26% less. This before/after comparison is across runs; the within-run CuTe comparison above is paired. Four measurements are insufficient to claim broad statistical stability, and differences near 1–3% should be treated as near ties. All-boundary 32 and 128 rows remain slower by about 6–8%. Full raw measurements and per-case errors: `c128_optimized_results.json`.

## Correctness

`check_compress_main.py`: five seeds, 264 positions each for C4 and C128, including initial and page boundaries, non-boundaries, invalid slots, random non-contiguous state page tables and Triton eager vs CUDA graph replay. C128 had two cache records with differing bytes over the five seeds; the largest per-record relative RMS after dequantization was 0.0014072. The pass threshold is relative RMS < 0.02; this is a synthetic check, not proof of full-model token equivalence.

`check_c128_reference.py`: independent PyTorch FP64 implementation of compression, RMSNorm and RoPE, followed by comparison to the decoded FP8/BF16 cache. Three seeds and score magnitudes 0.1, 1 and 8, with 30 valid output positions per case, non-contiguous pages and two invalid slots. Maximum per-record relative RMS to the unquantized FP64 reference was 0.034607 for both backends; comparing each backend after quantized storage includes the expected FP8/BF16 rounding. Maximum Triton-vs-CuTe error on this set was 5.91e-7. The independent-reference test uses limits 0.06 vs FP64 and 0.02 vs CuTe; those limits do not establish full-model accuracy.

```bash
cd /data/syh/infra/vllm-from-scratch
export CUDA_VISIBLE_DEVICES=7 PYTHONPATH=.
/data/syh/envs/minivllm-fi0618/bin/python benchmarks/dsv4_block/check_compress_main.py
/data/syh/envs/minivllm-fi0618/bin/python benchmarks/dsv4_block/check_c128_reference.py
/data/syh/envs/minivllm-fi0618/bin/python benchmarks/dsv4_block/bench_compress_single_gpu.py \
  benchmarks/dsv4_block/c128_optimized_results.json --ratio 128 --rounds 2 --rep-ms 100
```

Full-model token equivalence and 8-GPU batch-1/004 serving performance are not established by these tests.
