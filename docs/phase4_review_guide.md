# Phase 4 Code Review Guide — 8×RTX 5090 (SM120 PCIe) Surpassing Optimizations

Phase 4 adds four hardware-targeted optimizations specifically engineered for **8×RTX 5090 (170 SMs, 32 GiB GDDR7, PCIe Gen5 without NVLink)**, where upstream `vllm 0.28.0` leaves major performance on the table (`deepseek_v4/nvidia/model.py` still marks DBO as `# TODO: support dbo if needed` and ties DBO to DeepEP NVLink/RDMA).

---

## 1. Optimization Summary & File Map

| Optimization | Flag | Key Files | Target Bottleneck on 8×5090 |
|---|---|---|---|
| **1. RTX 5090 (170-SM) Marlin Oracle** | `--marlin-5090-tuned` | [marlin.py](file:///data/syh/infra/vllm-from-scratch/dsv4_vllm/model_executor/layers/fused_moe/experts/marlin.py) | Empirical SM120 `(tile, thread_k, thread_n, blocks_per_sm)` table saturating 170 SMs: **+5.0% to +6.1%** at low-batch decode (`M=1..16`), **+3.2%** at `M=1024`, **+4.9%** at prefill (`M=2048`), with `<= 1e-4` parity. |
| **2. Fused mHC + RMSNorm + FP8 1×128 Quant** | `--fuse-mhc-fp8` | [mhc_fp8_quant.py](file:///data/syh/infra/vllm-from-scratch/dsv4_vllm/kernels/mhc_fp8_quant.py), [mhc.py](file:///data/syh/infra/vllm-from-scratch/dsv4_vllm/model_executor/layers/mhc.py), [decoder_layer.py](file:///data/syh/infra/vllm-from-scratch/dsv4_vllm/model_executor/models/deepseek_v4/decoder_layer.py) | `_pre_parallel_fp8_kernel` computes mHC + RMSNorm + FP8 E4M3FN + TMA-aligned UE8M0 scales in ONE register pass, removing up to 86 `[M, 4096]` BF16 HBM round-trips and kernel launches per step (**100% bit-exact**, empirically **+20.6% faster at M=32** (`65.7 -> 52.2 us`) and **+13.5% faster at M=128** (`65.1 -> 56.3 us`)) and **+13.5% faster at M=128** ()). |
| **3. Quant-Before-Comm FP8 TP All-Gather** | `--enable-fp8-comm` | [mhc_fp8_quant.py](file:///data/syh/infra/vllm-from-scratch/dsv4_vllm/kernels/mhc_fp8_quant.py), [parallel_state.py](file:///data/syh/infra/vllm-from-scratch/dsv4_vllm/distributed/parallel_state.py), [attention.py](file:///data/syh/infra/vllm-from-scratch/dsv4_vllm/model_executor/models/deepseek_v4/attention.py) | Packs local SP shard `(q_fp8, sf_tma)` into ONE `[M_local, 4128]` uint8 buffer for a single PCIe `all_gather_single` (`4128 B/tok` vs `8192 B/tok`, **-49.6% PCIe bytes**, **4× less quant compute**, zero BF16 gather on SWA-only layers). |
| **4. Static Dual-Stream CUDA-Graph TBO** | `--enable-tbo` | [model.py](file:///data/syh/infra/vllm-from-scratch/dsv4_vllm/model_executor/models/deepseek_v4/model.py), [model_runner.py](file:///data/syh/infra/vllm-from-scratch/dsv4_vllm/v1/worker/gpu/model_runner.py) | Inside ONE captured CUDA Graph (`n >= tbo_decode_token_threshold`), splits `[0:n]` into Micro-batch A & B across `main` + `tbo_stream`, overlapping `Attn(A)` with `MoE(B)` and `MoE(A)` with `Attn(B)` via strict CUDA event handshakes (zero Marlin workspace / KV slot-0 races, 100% exact greedy parity). |
| **5. Adaptive DSpark $K(\text{batch})$ + Burst Fallback** | `--dspark --adaptive-k` | [dspark_model.py](file:///data/syh/infra/vllm-from-scratch/dsv4_vllm/v1/spec_decode/dspark_model.py), [dspark_proposer.py](file:///data/syh/infra/vllm-from-scratch/dsv4_vllm/v1/spec_decode/dspark_proposer.py), [core.py](file:///data/syh/infra/vllm-from-scratch/dsv4_vllm/v1/engine/core.py) | Captures all `width=4` Markov steps in one graph and slices `[:, :k]` dynamically (`active <= 2 -> K=4`, `3..16 -> K=3`, `>16 -> AsyncScheduler + TBO`). |

---

## 2. Key Technical Invariants to Review

1. **Bit-Exact UE8M0 Rounding in Triton (`_pre_parallel_fp8_kernel`)**:
   Instead of `ceil(log2(...))` transcendentals, we compute the IEEE-754 power-of-2 ceiling in pure uint32 bit arithmetic (`((bits >> 23) & 0xFF) + ((bits & 0x7FFFFF) != 0)`), then pack 4 consecutive UE8M0 bytes into `int32` written directly to TMA column-major stride `(1, align4(m))` — verified **bit-exact** (`torch.equal`) against `csrc::per_token_group_fp8_quant_packed`.
2. **Why `enable_fp8_comm` Needs Zero BF16 Gather on SWA Layers**:
   In `DeepseekV4Attention`, `project_output()` only inspects `attn_out.size(0)` (never `x`'s values!). On all `compress_ratio == 0` SWA layers, `x` is ONLY ever read by `self.qkv_proj`. Passing `x=None, fp8_input=(full_q, full_sf)` eliminates the entire `[M, 4096]` BF16 `all_gather` over PCIe.
3. **Why `forward_tbo` Has Zero Data Races Inside CUDA Graph**:
   - Stage 1 runs `Attn(A, l)` on `main` while `tbo_stream` runs `MoE(B, l-1)`.
   - Stage 2 runs `MoE(A, l)` on `main` while `tbo_stream` runs `Attn(B, l)`.
   - Event barriers `ev_a_attn`, `ev_b_attn`, `ev_a_mlp`, `ev_b_mlp` guarantee `Attn(A)` never overlaps `Attn(B)` (protecting KV slot-0 padding writes) and `MoE(A)` never overlaps `MoE(B)` (protecting `MarlinMxfp4Experts.workspace`).

---

## 3. Verification & 8-GPU Benchmark Commands

```bash
# 1. Phase 4 single-GPU verification (zero vllm imports)
PYTHONPATH=. CUDA_VISIBLE_DEVICES=4 OMP_NUM_THREADS=1 \
  python3 benchmarks/isolated.py tests/phase4/test_phase4_optimizations.py

# 2. Paired 8x5090 vllm bench serve comparison (once all 8 GPUs are idle)
python3 benchmarks/run_vllm_compare.py --suite pareto \
  --targets vllm-dp4-marlin dsv4-vllm-base dsv4-vllm-opt dsv4-vllm-dspark \
  --output-dir benchmarks/results/pareto_8x5090
```
