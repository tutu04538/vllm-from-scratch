#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cstdint>
#include <optional>
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>

namespace {

// SM120 hardware ldmatrix.m8n8.x4.shared.b16: loads a [16, 32] FP8 A-tile in 1 instruction
// (replaces 4x LDS.32 + 4x XOR address calculations per MMA K-atom).
__device__ __forceinline__ void ldmatrix_a_x4(
    uint32_t& a0, uint32_t& a1, uint32_t& a2, uint32_t& a3, const void* smem_ptr
) {
    uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
        : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3)
        : "r"(addr)
    );
}

// 4-instruction PRMT + SHF + LOP3 unpack of 4 packed e2m1 nibbles into SM120 bits [5:2]
// (replaces 11 scalar bit-ops while preserving 128B cp.async.cg.16 streaming on TILE_K=256).
__device__ __forceinline__ uint32_t unpack4_fp4_to_sm120(uint32_t raw16) {
    uint32_t t = __byte_perm(raw16, 0u, 0x1100u);
    uint32_t lo = t << 2;
    uint32_t hi = (t >> 2) & 0x3C003C00u;
    uint32_t out;
    asm("lop3.b32 %0, %1, %2, %3, 0xEA;\n" : "=r"(out) : "r"(lo), "r"(0x003C003Cu), "r"(hi));
    return out;
}

__device__ __forceinline__ void cp_async_cg_16_z(void* smem_ptr, const void* gmem_ptr, int src_bytes) {
    uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
                 :: "r"(smem_addr), "l"(gmem_ptr), "r"(src_bytes));
}

__device__ __forceinline__ void cp_async_cg_16(void* smem_ptr, const void* gmem_ptr) {
    uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n"
                 :: "r"(smem_addr), "l"(gmem_ptr));
}

__device__ __forceinline__ void cp_async_ca_8(void* smem_ptr, const void* gmem_ptr) {
    uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("cp.async.ca.shared.global [%0], [%1], 8;\n"
                 :: "r"(smem_addr), "l"(gmem_ptr));
}

__device__ __forceinline__ void cp_async_ca_4(void* smem_ptr, const void* gmem_ptr) {
    uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("cp.async.ca.shared.global [%0], [%1], 4;\n"
                 :: "r"(smem_addr), "l"(gmem_ptr));
}

__device__ __forceinline__ void cp_async_ca_4_z(void* smem_ptr, const void* gmem_ptr, int src_bytes) {
    uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("cp.async.ca.shared.global [%0], [%1], 4, %2;\n"
                 :: "r"(smem_addr), "l"(gmem_ptr), "r"(src_bytes));
}

__device__ __forceinline__ void cp_async_commit() {
    asm volatile("cp.async.commit_group;\n" ::);
}

template <int N>
__device__ __forceinline__ void cp_async_wait() {
    asm volatile("cp.async.wait_group %0;\n" :: "n"(N));
}

__device__ __forceinline__ void mma_m16n8k32_e4m3_e2m1(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1,
    float c0, float c1, float c2, float c3,
    uint32_t sfa, uint32_t sfb
) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200)
    constexpr uint16_t zero16 = 0;
    asm volatile(
        "mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e2m1.f32.ue8m0 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13}, "
        "{%14}, {%15, %16}, {%17}, {%18, %19};\n"
        : "=f"(d0), "=f"(d1), "=f"(d2), "=f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
          "r"(b0), "r"(b1),
          "f"(c0), "f"(c1), "f"(c2), "f"(c3),
          "r"(sfa), "h"(zero16), "h"(zero16),
          "r"(sfb), "h"(zero16), "h"(zero16)
    );
#endif
}

__device__ __forceinline__ void red_global_add_bf16x2(__nv_bfloat162* addr, __nv_bfloat162 val) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    uint32_t v = *reinterpret_cast<uint32_t*>(&val);
    asm volatile("red.relaxed.gpu.global.add.noftz.bf16x2 [%0], %1;\n" :: "l"(addr), "r"(v));
#else
    atomicAdd(addr, val);
#endif
}

// ============================================================================
// 1. Ultra-fast single-CTA local expert aligner (~3-4 us vs 41 us Triton align_local)
//    Supports num_local_experts <= 256 (covers both EP8=32 and single-GPU=256).
// ============================================================================
__global__ void sm120_fast_align_local_kernel(
    const int32_t* __restrict__ topk_ids,
    int32_t* __restrict__ sorted_ids,
    int32_t* __restrict__ expert_ids,
    int32_t* __restrict__ num_padded_out,
    int32_t* __restrict__ inverse,
    int num_elems,
    int first_expert,
    int num_local_experts,
    int tile_m
) {
    __shared__ int32_t s_counts[256];
    __shared__ int32_t s_tile_base[257];
    __shared__ int32_t s_write_pos[256];

    const int tid = threadIdx.x; // 0..255
    if (tid < num_local_experts) {
        s_counts[tid] = 0;
    }
    __syncthreads();

    // Pass 1: histogram local expert hits in one coalesced pass
    for (int i = tid; i < num_elems; i += blockDim.x) {
        int e = topk_ids[i] - first_expert;
        if (e >= 0 && e < num_local_experts) {
            atomicAdd(&s_counts[e], 1);
        }
    }
    __syncthreads();

    // Pass 2: prefix sum of aligned tile counts (<=256 iters in SMEM < 0.3 us)
    if (tid == 0) {
        int acc_tiles = 0;
        for (int e = 0; e < num_local_experts; ++e) {
            s_tile_base[e] = acc_tiles;
            s_write_pos[e] = acc_tiles * tile_m;
            int cnt = s_counts[e];
            int tiles = (cnt + tile_m - 1) / tile_m;
            acc_tiles += tiles;
        }
        s_tile_base[num_local_experts] = acc_tiles;
        *num_padded_out = acc_tiles * tile_m;
    }
    __syncthreads();

    const int total_tiles = s_tile_base[num_local_experts];
    const int total_padded = total_tiles * tile_m;

    // Initialize sorted_ids[0..total_padded) = num_elems (padding sentinel)
    for (int i = tid; i < total_padded; i += blockDim.x) {
        sorted_ids[i] = num_elems;
    }
    // Fill expert_ids[0..total_tiles)
    if (tid < num_local_experts) {
        int t0 = s_tile_base[tid];
        int t1 = s_tile_base[tid + 1];
        for (int t = t0; t < t1; ++t) {
            expert_ids[t] = tid;
        }
    }
    __syncthreads();

    // Pass 3: scatter token slot indices into their expert buckets
    for (int i = tid; i < num_elems; i += blockDim.x) {
        int e = topk_ids[i] - first_expert;
        if (e >= 0 && e < num_local_experts) {
            int pos = atomicAdd(&s_write_pos[e], 1);
            sorted_ids[pos] = i;
            if (inverse) inverse[i] = pos;
        } else if (inverse) {
            inverse[i] = -1;
        }
    }
}

// ============================================================================
// 2. SM120 Native FP8 x MXFP4 W4A8 Grouped GEMM V2 (TILE_K=256, True Double-Buffered)
//    - Hardware ldmatrix.m8n8.x4 for A (replaces 4x LDS.32 + 4x XOR address calc)
//    - 4-instruction PRMT + SHF + LOP3 unpack for B (preserves 128B cp.async.cg.16)
//    - True overlapped STAGES=2 pipeline: issues next K-tile cp.async immediately
//      after __syncthreads() before the 8-sub MMA loop (1 barrier/tile, 24.5 KB SMEM
//      for 16x64 -> 4 CTAs/SM, 40.5 KB for 16x128 -> 2 CTAs/SM, 48.5 KB for 32x128)
//    - Reads RAW [E_local, N, K/2] uint8 FP4 weights (100% shared zero-copy with DeepGEMM)
// ============================================================================
template <int TILE_M, int TILE_N, int THREADS, int STAGES, int OUT_MODE, bool MUL_WEIGHT>
__global__ void __launch_bounds__(THREADS, 2) sm120_w4a8_moe_k256_kernel(
    const uint8_t* __restrict__ A,
    const int32_t* __restrict__ SFA_tma,
    int sfa_stride,
    const uint8_t* __restrict__ B,
    const uint32_t* __restrict__ SFB_dg,
    const int32_t* __restrict__ sorted_ids,
    const int32_t* __restrict__ expert_ids,
    const int32_t* __restrict__ num_padded_ptr,
    const float* __restrict__ topk_weights,
    void* __restrict__ C_out,
    int num_valid_rows,
    int a_div,
    int out_div,
    int N,
    int K,
    int split_k
) {
    const int m_tile = blockIdx.y;
    const int num_padded = *num_padded_ptr;
    if (m_tile * TILE_M >= num_padded) return;

    const int expert_id = expert_ids[m_tile];
    if (expert_id < 0) return;

    const int n_base = blockIdx.x * TILE_N;
    const int k_split = blockIdx.z;
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int group_id = lane >> 2;
    const int tid_in_grp = lane & 3;

    constexpr int TILE_K = 256;
    constexpr int HALF_TILE_K = 128;
    constexpr int NUM_WARPS = THREADS / 32;
    constexpr int WARPS_M = TILE_M / 16;
    constexpr int WARPS_N = NUM_WARPS / WARPS_M;
    constexpr int WN = TILE_N / WARPS_N;
    constexpr int N_ATOMS = WN / 8;

    __shared__ __align__(16) uint8_t sA[STAGES][TILE_M][TILE_K];
    __shared__ __align__(16) uint8_t sB[STAGES][TILE_N][HALF_TILE_K];
    __shared__ __align__(16) int32_t sSFA[STAGES][TILE_M];
    __shared__ __align__(16) uint32_t sSFB[STAGES][2][TILE_N];
    __shared__ int32_t sRowTok[TILE_M];
    __shared__ int32_t sRowSorted[TILE_M];

    if (tid < TILE_M) {
        int s_id = sorted_ids[m_tile * TILE_M + tid];
        sRowSorted[tid] = s_id;
        sRowTok[tid] = (s_id < num_valid_rows) ? (s_id / a_div) : -1;
    }
    __syncthreads();

    const int total_k_tiles = K / TILE_K;
    const int k_per_split = (total_k_tiles + split_k - 1) / split_k;
    const int k_start = k_split * k_per_split;
    const int k_end = min(total_k_tiles, k_start + k_per_split);
    if (k_start >= k_end) return;

    const int half_K = K >> 1;
    const int k128_per_exp = K >> 7;
    const uint8_t* B_exp = B + static_cast<int64_t>(expert_id) * N * half_K + static_cast<int64_t>(n_base) * half_K;
    const uint32_t* SFB_exp = SFB_dg + static_cast<int64_t>(expert_id) * k128_per_exp * N + n_base;

    auto issue_stage = [&](int stage, int kt256) {
        constexpr int A_CHUNKS = TILE_M * 16;
        #pragma unroll
        for (int it = 0; it < A_CHUNKS / THREADS; ++it) {
            int idx = it * THREADS + tid;
            int r = idx >> 4;
            int c16 = idx & 15;
            int swiz = c16 ^ (r & 7);
            int tok = sRowTok[r];
            const void* gptr = (tok >= 0) ? (A + static_cast<int64_t>(tok) * K + kt256 * TILE_K + c16 * 16) : A;
            cp_async_cg_16_z(&sA[stage][r][swiz * 16], gptr, (tok >= 0) ? 16 : 0);
        }
        constexpr int B_CHUNKS = TILE_N * 8;
        #pragma unroll
        for (int it = 0; it < B_CHUNKS / THREADS; ++it) {
            int idx = it * THREADS + tid;
            int r = idx >> 3;
            int c16 = idx & 7;
            int swiz = c16 ^ (r & 7);
            cp_async_cg_16(&sB[stage][r][swiz * 16], B_exp + static_cast<int64_t>(r) * half_K + kt256 * HALF_TILE_K + c16 * 16);
        }
        if (tid < TILE_M) {
            int tok = sRowTok[tid];
            int k128 = kt256 * 2;
            const void* gptr = (tok >= 0) ? (&SFA_tma[(k128 >> 2) * sfa_stride + tok]) : SFA_tma;
            cp_async_ca_4_z(&sSFA[stage][tid], gptr, (tok >= 0) ? 4 : 0);
        }
        if (tid < 2 * TILE_N) {
            int half = tid / TILE_N;
            int col = tid % TILE_N;
            cp_async_ca_4(&sSFB[stage][half][col], SFB_exp + static_cast<int64_t>(kt256 * 2 + half) * N + col);
        }
        cp_async_commit();
    };

    const int num_iters = k_end - k_start;
    const int preload = min(STAGES - 1, num_iters);
    for (int s = 0; s < preload; ++s) {
        issue_stage(s, k_start + s);
    }

    const int wm = warp_id / WARPS_N;
    const int wn = warp_id % WARPS_N;
    const int m_off = wm * 16;
    const int n_off = wn * WN;
    const int sfa_row = m_off + group_id + ((lane & 1) << 3);
    const int a_ldm_row = m_off + (lane & 15);
    const int a_ldm_half = lane >> 4;

    float acc[N_ATOMS][4];
    #pragma unroll
    for (int ni = 0; ni < N_ATOMS; ++ni) {
        acc[ni][0] = 0.f; acc[ni][1] = 0.f; acc[ni][2] = 0.f; acc[ni][3] = 0.f;
    }

    for (int step = 0; step < num_iters; ++step) {
        const int cur_stage = step % STAGES;
        const int kt256 = k_start + step;
        const int remaining_after = num_iters - 1 - step;
        if constexpr (STAGES == 2) {
            cp_async_wait<0>();
        } else {
            if (remaining_after >= STAGES - 2) {
                cp_async_wait<STAGES - 2>();
            } else {
                cp_async_wait<0>();
            }
        }
        __syncthreads();

        // Overlap next K-tile GDDR7 prefetch 100% with the 8-sub MMA compute loop.
        // Safe because all warps completed reading (step + preload) % STAGES prior to __syncthreads().
        int next_kt = k_start + step + preload;
        if (next_kt < k_end) {
            issue_stage((step + preload) % STAGES, next_kt);
        }

        uint32_t sfa_packed = static_cast<uint32_t>(sSFA[cur_stage][sfa_row]);
        int k128_base = (kt256 * 2) & 3;
        uint32_t sfa_b[2] = {
            (sfa_packed >> (k128_base * 8)) & 0xFFu,
            (sfa_packed >> ((k128_base + 1) * 8)) & 0xFFu
        };

        uint32_t sfb_lo[N_ATOMS];
        uint32_t sfb_hi[N_ATOMS];
        #pragma unroll
        for (int ni = 0; ni < N_ATOMS; ++ni) {
            int bn_s = n_off + ni * 8 + group_id;
            sfb_lo[ni] = sSFB[cur_stage][0][bn_s];
            sfb_hi[ni] = sSFB[cur_stage][1][bn_s];
        }

        #pragma unroll
        for (int sub = 0; sub < 8; ++sub) {
            int a_c16 = sub * 2 + a_ldm_half;
            int a_swiz = a_c16 ^ (a_ldm_row & 7);
            uint32_t a0, a1, a2, a3;
            ldmatrix_a_x4(a0, a1, a2, a3, &sA[cur_stage][a_ldm_row][a_swiz * 16]);
            uint32_t sfa_cur = sfa_b[sub >> 2];

            #pragma unroll
            for (int ni = 0; ni < N_ATOMS; ++ni) {
                int bn = n_off + ni * 8 + group_id;
                int b_chunk = sub ^ (bn & 7);
                uint16_t raw_b0 = *reinterpret_cast<const uint16_t*>(&sB[cur_stage][bn][b_chunk * 16 + tid_in_grp * 2]);
                uint16_t raw_b1 = *reinterpret_cast<const uint16_t*>(&sB[cur_stage][bn][b_chunk * 16 + 8 + tid_in_grp * 2]);
                uint32_t b0 = unpack4_fp4_to_sm120(raw_b0);
                uint32_t b1 = unpack4_fp4_to_sm120(raw_b1);
                uint32_t sfb_byte = (((sub < 4) ? sfb_lo[ni] : sfb_hi[ni]) >> ((sub & 3) * 8)) & 0xFFu;
                mma_m16n8k32_e4m3_e2m1(
                    acc[ni][0], acc[ni][1], acc[ni][2], acc[ni][3],
                    a0, a1, a2, a3, b0, b1,
                    acc[ni][0], acc[ni][1], acc[ni][2], acc[ni][3],
                    sfa_cur, sfb_byte
                );
            }
        }
    }

    const int r0 = m_off + group_id;
    const int r1 = m_off + group_id + 8;
    const int s0 = sRowSorted[r0];
    const int s1 = sRowSorted[r1];
    const float w0 = (MUL_WEIGHT && s0 < num_valid_rows) ? topk_weights[s0] : 1.0f;
    const float w1 = (MUL_WEIGHT && s1 < num_valid_rows) ? topk_weights[s1] : 1.0f;
    const int out_r0 = (s0 < num_valid_rows) ? (s0 / out_div) : -1;
    const int out_r1 = (s1 < num_valid_rows) ? (s1 / out_div) : -1;

    #pragma unroll
    for (int ni = 0; ni < N_ATOMS; ++ni) {
        int col = n_base + n_off + ni * 8 + tid_in_grp * 2;
        if constexpr (OUT_MODE == 0) {
            __nv_bfloat16* out_b = reinterpret_cast<__nv_bfloat16*>(C_out);
            if (out_r0 >= 0) {
                __nv_bfloat162 v0 = __floats2bfloat162_rn(acc[ni][0] * w0, acc[ni][1] * w0);
                *reinterpret_cast<__nv_bfloat162*>(&out_b[static_cast<int64_t>(out_r0) * N + col]) = v0;
            }
            if (out_r1 >= 0) {
                __nv_bfloat162 v1 = __floats2bfloat162_rn(acc[ni][2] * w1, acc[ni][3] * w1);
                *reinterpret_cast<__nv_bfloat162*>(&out_b[static_cast<int64_t>(out_r1) * N + col]) = v1;
            }
        } else if constexpr (OUT_MODE == 1) {
            __nv_bfloat16* out_b = reinterpret_cast<__nv_bfloat16*>(C_out);
            if (out_r0 >= 0) {
                __nv_bfloat162 v0 = __floats2bfloat162_rn(acc[ni][0] * w0, acc[ni][1] * w0);
                red_global_add_bf16x2(reinterpret_cast<__nv_bfloat162*>(&out_b[static_cast<int64_t>(out_r0) * N + col]), v0);
            }
            if (out_r1 >= 0) {
                __nv_bfloat162 v1 = __floats2bfloat162_rn(acc[ni][2] * w1, acc[ni][3] * w1);
                red_global_add_bf16x2(reinterpret_cast<__nv_bfloat162*>(&out_b[static_cast<int64_t>(out_r1) * N + col]), v1);
            }
        } else {
            float* out_f = reinterpret_cast<float*>(C_out);
            if (out_r0 >= 0) {
                atomicAdd(&out_f[static_cast<int64_t>(out_r0) * N + col + 0], acc[ni][0] * w0);
                atomicAdd(&out_f[static_cast<int64_t>(out_r0) * N + col + 1], acc[ni][1] * w0);
            }
            if (out_r1 >= 0) {
                atomicAdd(&out_f[static_cast<int64_t>(out_r1) * N + col + 0], acc[ni][2] * w1);
                atomicAdd(&out_f[static_cast<int64_t>(out_r1) * N + col + 1], acc[ni][3] * w1);
            }
        }
    }
}

// ============================================================================
// 3. Fused SwiGLU clamp + 1x128 FP8 E4M3FN UE8M0 TMA-packed quantizer
// ============================================================================
template <typename IN_T>
__global__ void sm120_fused_swiglu_clamp_fp8_quant_kernel(
    const IN_T* __restrict__ in_ptr,
    uint8_t* __restrict__ out_q,
    int32_t* __restrict__ out_sf,
    int R,
    int I,
    int sf_stride,
    float limit
) {
    const int row = blockIdx.y;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int g = blockIdx.x * 8 + warp;
    const int base_col = g * 128 + lane * 4;
    const int64_t row_off = static_cast<int64_t>(row) * (2 * I);

    float vals[4];
    float local_amax = 0.0f;
    if constexpr (sizeof(IN_T) == 2) {
        uint64_t g4 = *reinterpret_cast<const uint64_t*>(in_ptr + row_off + base_col);
        uint64_t u4 = *reinterpret_cast<const uint64_t*>(in_ptr + row_off + I + base_col);
        const __nv_bfloat16* gp = reinterpret_cast<const __nv_bfloat16*>(&g4);
        const __nv_bfloat16* up = reinterpret_cast<const __nv_bfloat16*>(&u4);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float gv = fminf(__bfloat162float(gp[j]), limit);
            float uv = fmaxf(fminf(__bfloat162float(up[j]), limit), -limit);
            float y = (gv / (1.0f + __expf(-gv))) * uv;
            vals[j] = y;
            local_amax = fmaxf(local_amax, fabsf(y));
        }
    } else {
        float4 g4 = *reinterpret_cast<const float4*>(in_ptr + row_off + base_col);
        float4 u4 = *reinterpret_cast<const float4*>(in_ptr + row_off + I + base_col);
        float ga[4] = {g4.x, g4.y, g4.z, g4.w};
        float ua[4] = {u4.x, u4.y, u4.z, u4.w};
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float gv = fminf(ga[j], limit);
            float uv = fmaxf(fminf(ua[j], limit), -limit);
            float y = (gv / (1.0f + __expf(-gv))) * uv;
            vals[j] = y;
            local_amax = fmaxf(local_amax, fabsf(y));
        }
    }
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        local_amax = fmaxf(local_amax, __shfl_xor_sync(0xFFFFFFFFu, local_amax, offset));
    }
    float raw_scale = fmaxf(local_amax, 1e-10f) / 448.0f;
    uint32_t bits = __float_as_uint(raw_scale);
    uint32_t ue8m0 = ((bits >> 23) & 0xFFu) + ((bits & 0x7FFFFFu) != 0u ? 1u : 0u);
    ue8m0 = min(max(ue8m0, 1u), 254u);
    float inv_scale = 1.0f / __uint_as_float(ue8m0 << 23);

    uint8_t q4[4];
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        __nv_fp8_e4m3 fp8v(fminf(fmaxf(vals[j] * inv_scale, -448.0f), 448.0f));
        q4[j] = fp8v.__x;
    }
    *reinterpret_cast<uint32_t*>(out_q + static_cast<int64_t>(row) * I + base_col) = *reinterpret_cast<uint32_t*>(q4);

    __shared__ uint8_t s_ue8m0[8];
    if (lane == 0) s_ue8m0[warp] = static_cast<uint8_t>(ue8m0);
    __syncthreads();
    if (threadIdx.x < 2) {
        int c = blockIdx.x * 2 + threadIdx.x;
        out_sf[c * sf_stride + row] = static_cast<int32_t>(*reinterpret_cast<uint32_t*>(&s_ue8m0[threadIdx.x * 4]));
    }
}

// ============================================================================
// 4. Ultra-fast CUDA permute & unpermute for Prefill DeepGEMM contiguous path
// ============================================================================
__global__ void sm120_dg_permute_fp8_kernel(
    const uint8_t* __restrict__ in_q,
    const int32_t* __restrict__ in_sf,
    int in_sf_stride,
    const int32_t* __restrict__ sorted_ids,
    const int32_t* __restrict__ expert_ids,
    uint8_t* __restrict__ out_q,
    int32_t* __restrict__ out_sf,
    int out_sf_stride,
    int32_t* __restrict__ m_indices,
    int total_padded,
    int num_valid_rows,
    int top_k,
    int H
) {
    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    const int s_id = sorted_ids[row];
    const bool valid = (s_id < num_valid_rows);
    const int tok = valid ? (s_id / top_k) : -1;
    const int sf_cols = H / 512;

    if (tid == 0) {
        m_indices[row] = expert_ids[row >> 7];
    }

    int64_t dst_off = static_cast<int64_t>(row) * H + tid * 16;
    if (tid * 16 < H) {
        if (valid) {
            *reinterpret_cast<uint4*>(out_q + dst_off) =
                *reinterpret_cast<const uint4*>(in_q + static_cast<int64_t>(tok) * H + tid * 16);
        } else {
            *reinterpret_cast<uint4*>(out_q + dst_off) = make_uint4(0, 0, 0, 0);
        }
    }
    if (tid < sf_cols) {
        out_sf[tid * out_sf_stride + row] = valid ? in_sf[tid * in_sf_stride + tok] : 0x7F7F7F7F;
    }
}

// ============================================================================
// 5. Single-Shot EP8 FP8+Routing Comm Pack / Unpack (~3.5 us CUDA vs 3 NCCL calls!)
//    Packs [FP8 H bytes | TMA int32 SF (H/128) bytes | topk_weights (4*K) | topk_ids (4*K)]
//    into ONE 16B-aligned row (4176 B for H=4096, K=6) -> 1 single all_gather (-49.3% bytes,
//    -66.7% cross-NUMA SYS NCCL collective launches: 129 -> 43 per decode step!).
// ============================================================================
__global__ void sm120_pack_fp8_routing_comm_kernel(
    const uint8_t* __restrict__ in_q,
    const int32_t* __restrict__ in_sf,
    int in_sf_stride,
    const float* __restrict__ in_weights,
    const int32_t* __restrict__ in_ids,
    uint8_t* __restrict__ out_packed,
    int H,
    int K,
    int row_bytes
) {
    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    const int sf_cols = H / 512;
    uint8_t* dst_row = out_packed + static_cast<int64_t>(row) * row_bytes;

    for (int off = tid * 16; off < H; off += blockDim.x * 16) {
        *reinterpret_cast<uint4*>(dst_row + off) =
            *reinterpret_cast<const uint4*>(in_q + static_cast<int64_t>(row) * H + off);
    }
    if (tid < sf_cols) {
        reinterpret_cast<int32_t*>(dst_row + H)[tid] = in_sf[tid * in_sf_stride + row];
    }
    if (tid < K) {
        const int w_off = H + sf_cols * 4;
        const int i_off = w_off + K * 4;
        reinterpret_cast<float*>(dst_row + w_off)[tid] = in_weights[static_cast<int64_t>(row) * K + tid];
        reinterpret_cast<int32_t*>(dst_row + i_off)[tid] = in_ids[static_cast<int64_t>(row) * K + tid];
    }
}

__global__ void sm120_unpack_fp8_routing_comm_kernel(
    const uint8_t* __restrict__ in_packed,
    uint8_t* __restrict__ out_q,
    int32_t* __restrict__ out_sf,
    int out_sf_stride,
    float* __restrict__ out_weights,
    int32_t* __restrict__ out_ids,
    int H,
    int K,
    int row_bytes
) {
    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    const int sf_cols = H / 512;
    const uint8_t* src_row = in_packed + static_cast<int64_t>(row) * row_bytes;

    for (int off = tid * 16; off < H; off += blockDim.x * 16) {
        *reinterpret_cast<uint4*>(out_q + static_cast<int64_t>(row) * H + off) =
            *reinterpret_cast<const uint4*>(src_row + off);
    }
    if (tid < sf_cols) {
        out_sf[tid * out_sf_stride + row] = reinterpret_cast<const int32_t*>(src_row + H)[tid];
    }
    if (tid < K) {
        const int w_off = H + sf_cols * 4;
        const int i_off = w_off + K * 4;
        out_weights[static_cast<int64_t>(row) * K + tid] = reinterpret_cast<const float*>(src_row + w_off)[tid];
        out_ids[static_cast<int64_t>(row) * K + tid] = reinterpret_cast<const int32_t*>(src_row + i_off)[tid];
    }
}

// ============================================================================
// 6. Zero-torch.nonzero EP All-to-All Dedup Meta + Fused Gather-Pack (~4 us!)
//    Computes deduplicated send_counts[ep_size], per-expert histogram[num_experts],
//    and compact send_tok_idx[s_tot] in 1 single CTA with ZERO GPU->CPU sync!
//    Packing send_counts + expert_hist into send_meta[ep_size, 1 + experts_per_rank]
//    also lets the receiver compute exact 128-aligned total_padded on CPU inside
//    the single NCCL split-exchange sync (eliminating num_padded_t.item() too!).
// ============================================================================
__global__ void sm120_ep_dedup_meta_kernel(
    const int32_t* __restrict__ topk_ids,
    int32_t* __restrict__ send_meta,
    int64_t* __restrict__ send_tok_idx,
    int32_t* __restrict__ return_rows,
    int m_loc,
    int K,
    int ep_size,
    int experts_per_rank
) {
    __shared__ int32_t s_counts[16];
    __shared__ int32_t s_cursors[16];
    __shared__ int32_t s_hist[256];

    const int tid = threadIdx.x;
    const int num_experts = ep_size * experts_per_rank;
    if (tid < 16) {
        s_counts[tid] = 0;
        s_cursors[tid] = 0;
    }
    if (tid < num_experts) {
        s_hist[tid] = 0;
    }
    __syncthreads();

    // Pass 1: count unique destination EP ranks per token + per-expert histogram
    for (int t = tid; t < m_loc; t += blockDim.x) {
        uint32_t rmask = 0u;
        const int base = t * K;
        for (int j = 0; j < K; ++j) {
            int e = topk_ids[base + j];
            if (e >= 0 && e < num_experts) {
                atomicAdd(&s_hist[e], 1);
                rmask |= (1u << (e / experts_per_rank));
            }
        }
        while (rmask) {
            int r = __ffs(rmask) - 1;
            rmask &= (rmask - 1u);
            atomicAdd(&s_counts[r], 1);
        }
    }
    __syncthreads();

    // Exclusive prefix sum over ep_size ranks (<= 16)
    if (tid == 0) {
        int acc = 0;
        for (int r = 0; r < ep_size; ++r) {
            s_cursors[r] = acc;
            acc += s_counts[r];
        }
    }
    __syncthreads();

    // Write send_meta[ep_size, 1 + experts_per_rank]
    const int meta_cols = 1 + experts_per_rank;
    if (tid < ep_size) {
        send_meta[tid * meta_cols] = s_counts[tid];
    }
    if (tid < num_experts) {
        int r = tid / experts_per_rank;
        int le = tid % experts_per_rank;
        send_meta[r * meta_cols + 1 + le] = s_hist[tid];
    }

    // Pass 2: scatter token indices into compact destination-rank segments
    for (int t = tid; t < m_loc; t += blockDim.x) {
        // This thread owns the entire return map for token t.
        for (int r = 0; r < ep_size; ++r) return_rows[t * ep_size + r] = -1;
        uint32_t rmask = 0u;
        const int base = t * K;
        for (int j = 0; j < K; ++j) {
            int e = topk_ids[base + j];
            if (e >= 0 && e < num_experts) {
                rmask |= (1u << (e / experts_per_rank));
            }
        }
        while (rmask) {
            int r = __ffs(rmask) - 1;
            rmask &= (rmask - 1u);
            int pos = atomicAdd(&s_cursors[r], 1);
            send_tok_idx[pos] = static_cast<int64_t>(t);
            return_rows[t * ep_size + r] = pos;
        }
    }
}

__global__ void sm120_pack_fp8_routing_gather_kernel(
    const uint8_t* __restrict__ in_q,
    const int32_t* __restrict__ in_sf,
    int in_sf_stride,
    const float* __restrict__ in_weights,
    const int32_t* __restrict__ in_ids,
    const int64_t* __restrict__ send_tok_idx,
    uint8_t* __restrict__ out_packed,
    int H,
    int K,
    int row_bytes
) {
    const int dst_row_idx = blockIdx.x;
    const int src_row = static_cast<int>(send_tok_idx[dst_row_idx]);
    const int tid = threadIdx.x;
    const int sf_cols = H / 512;
    uint8_t* dst_row = out_packed + static_cast<int64_t>(dst_row_idx) * row_bytes;

    for (int off = tid * 16; off < H; off += blockDim.x * 16) {
        *reinterpret_cast<uint4*>(dst_row + off) =
            *reinterpret_cast<const uint4*>(in_q + static_cast<int64_t>(src_row) * H + off);
    }
    if (tid < sf_cols) {
        reinterpret_cast<int32_t*>(dst_row + H)[tid] = in_sf[tid * in_sf_stride + src_row];
    }
    if (tid < K) {
        const int w_off = H + sf_cols * 4;
        const int i_off = w_off + K * 4;
        reinterpret_cast<float*>(dst_row + w_off)[tid] = in_weights[static_cast<int64_t>(src_row) * K + tid];
        reinterpret_cast<int32_t*>(dst_row + i_off)[tid] = in_ids[static_cast<int64_t>(src_row) * K + tid];
    }
}

// Each thread owns eight channels of one token. The slot order is independent
// of the order in which CTAs finished computing their expert contributions.
template <int WIDTH, bool MAPPED, bool WEIGHTED>
__global__ void ordered_sum_kernel(
    const __nv_bfloat16* __restrict__ values,
    const int32_t* __restrict__ ids,
    const float* __restrict__ weights,
    __nv_bfloat16* __restrict__ out,
    int first, int local, int width, int hidden, int rows
) {
    const int tiles = hidden / 512;
    const int token = blockIdx.x / tiles;
    const int col = ((blockIdx.x % tiles) * 64 + threadIdx.x) * 8;
    float acc[8] = {};
    const int count = WIDTH ? WIDTH : width;

    #pragma unroll
    for (int j = 0; j < count; ++j) {
        const int slot = token * count + j;
        // Decode indexes the original slot. Prefill maps that slot back to
        // its padded expert row. Never read non-local or padding values.
        const int id = ids[slot];
        if constexpr (MAPPED) {
            if (id < 0 || id >= rows) continue;
        } else if (id < first || id >= first + local) {
            continue;
        }
        const int64_t offset = static_cast<int64_t>(MAPPED ? id : slot) * hidden + col;
        const uint4 vec = *reinterpret_cast<const uint4*>(values + offset);
        const auto* pairs = reinterpret_cast<const __nv_bfloat162*>(&vec);
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            float2 v = __bfloat1622float2(pairs[i]);
            if constexpr (WEIGHTED) {
                // Preserve the original BF16 rounding of each contribution.
                const float w = weights[slot];
                v = __bfloat1622float2(__floats2bfloat162_rn(v.x * w, v.y * w));
            }
            acc[2*i] += v.x;
            acc[2*i+1] += v.y;
        }
    }
    uint4 result;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        reinterpret_cast<__nv_bfloat162*>(&result)[i] =
            __floats2bfloat162_rn(acc[2*i], acc[2*i+1]);
    }
    *reinterpret_cast<uint4*>(out + static_cast<int64_t>(token) * hidden + col) = result;
}

} // namespace

template <bool MAPPED, bool WEIGHTED>
void launch_ordered_sum(torch::Tensor values, torch::Tensor ids, torch::Tensor out,
                        int first, int local, const float* weights) {
    TORCH_CHECK(values.is_cuda() && values.device() == out.device() && ids.device() == out.device());
    TORCH_CHECK(values.is_contiguous() && out.is_contiguous() && ids.is_contiguous());
    TORCH_CHECK(values.scalar_type() == at::kBFloat16 && out.scalar_type() == at::kBFloat16);
    TORCH_CHECK(ids.dim() == 2 && values.dim() == 2 && out.dim() == 2);
    const int m = out.size(0), h = out.size(1), width = ids.size(1);
    TORCH_CHECK(h > 0 && h % 512 == 0 && values.size(1) == h && ids.size(0) == m);
    TORCH_CHECK(width > 0 && (MAPPED || values.size(0) == ids.numel()));
    TORCH_CHECK(reinterpret_cast<uintptr_t>(values.data_ptr()) % 16 == 0 &&
                reinterpret_cast<uintptr_t>(out.data_ptr()) % 16 == 0);
    if (m == 0) return;
    auto stream = at::cuda::getCurrentCUDAStream().stream();
    auto launch = [&](auto k) {
        ordered_sum_kernel<k.value, MAPPED, WEIGHTED><<<m * (h / 512), 64, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(values.data_ptr()),
            ids.data_ptr<int32_t>(), weights, reinterpret_cast<__nv_bfloat16*>(out.data_ptr()),
            first, local, width, h, values.size(0));
    };
    if constexpr (MAPPED && !WEIGHTED) {
        if (width == 8) launch(std::integral_constant<int, 8>{});
        else launch(std::integral_constant<int, 0>{});
    } else {
        if (width == 6) launch(std::integral_constant<int, 6>{});
        else launch(std::integral_constant<int, 0>{});
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void ordered_local_sum(torch::Tensor values, torch::Tensor ids, torch::Tensor out,
                       int first, int local) {
    launch_ordered_sum<false, false>(values, ids, out, first, local, nullptr);
}

void ordered_prefill_sum(torch::Tensor values, torch::Tensor inverse, torch::Tensor weights,
                         torch::Tensor out) {
    TORCH_CHECK(weights.device() == out.device() && weights.is_contiguous() &&
                weights.sizes() == inverse.sizes());
    launch_ordered_sum<true, true>(values, inverse, out, 0, 0, weights.data_ptr<float>());
}

void ordered_rank_sum(torch::Tensor values, torch::Tensor return_rows, torch::Tensor out) {
    launch_ordered_sum<true, false>(values, return_rows, out, 0, 0, nullptr);
}

void sm120_fast_align_local(
    torch::Tensor topk_ids,
    torch::Tensor sorted_ids,
    torch::Tensor expert_ids,
    torch::Tensor num_padded,
    int first_expert,
    int num_local_experts,
    int tile_m,
    std::optional<torch::Tensor> inverse
) {
    if (inverse) {
        TORCH_CHECK(inverse->sizes() == topk_ids.sizes() && inverse->is_contiguous() &&
                    inverse->device() == topk_ids.device());
    }
    TORCH_CHECK(num_local_experts <= 256, "num_local_experts must be <= 256");
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();
    sm120_fast_align_local_kernel<<<1, 256, 0, stream>>>(
        topk_ids.data_ptr<int32_t>(),
        sorted_ids.data_ptr<int32_t>(),
        expert_ids.data_ptr<int32_t>(),
        num_padded.data_ptr<int32_t>(),
        inverse ? inverse->data_ptr<int32_t>() : nullptr,
        static_cast<int>(topk_ids.numel()),
        first_expert,
        num_local_experts,
        tile_m
    );
}

void sm120_w4a8_moe_k256(
    torch::Tensor A, torch::Tensor SFA_tma,
    torch::Tensor B, torch::Tensor SFB,
    torch::Tensor sorted_ids, torch::Tensor expert_ids, torch::Tensor num_padded,
    torch::Tensor topk_weights, torch::Tensor C_out,
    int num_valid_rows, int a_div, int out_div,
    int tile_m, int tile_n, int split_k, int out_mode, bool mul_weight
) {
    int N = B.size(1);
    int K = A.size(1);
    if (out_mode == 0) {
        TORCH_CHECK(split_k == 1 && out_div == 1, "Exclusive stores require one writer per slot");
        TORCH_CHECK(C_out.scalar_type() == at::kBFloat16 && C_out.is_contiguous() &&
                    C_out.numel() >= static_cast<int64_t>(num_valid_rows) * N);
    }
    int max_m_tiles = expert_ids.size(0);
    int sfa_stride = SFA_tma.stride(1);
    dim3 grid(N / tile_n, max_m_tiles, split_k);
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();

    auto dispatch = [&](auto tm, auto tn, auto th, auto st, auto om, auto mw) {
        sm120_w4a8_moe_k256_kernel<tm.value, tn.value, th.value, st.value, om.value, mw.value>
            <<<grid, dim3(th.value), 0, stream>>>(
                reinterpret_cast<const uint8_t*>(A.data_ptr()),
                SFA_tma.data_ptr<int32_t>(), sfa_stride,
                reinterpret_cast<const uint8_t*>(B.data_ptr()),
                reinterpret_cast<const uint32_t*>(SFB.data_ptr()),
                sorted_ids.data_ptr<int32_t>(),
                expert_ids.data_ptr<int32_t>(),
                num_padded.data_ptr<int32_t>(),
                topk_weights.data_ptr<float>(),
                C_out.data_ptr(),
                num_valid_rows, a_div, out_div, N, K, split_k
            );
    };

    // V2 true-overlapped STAGES=2 pipeline: 24.5 KB (4 CTAs/SM) for 16x64,
    // 40.5 KB (2 CTAs/SM) for 16x128, 48.5 KB (2 CTAs/SM) for 32x128.
    if (tile_m == 16 && tile_n == 64) {
        if (out_mode == 0 && !mul_weight)      dispatch(std::integral_constant<int,16>{}, std::integral_constant<int,64>{},  std::integral_constant<int,128>{}, std::integral_constant<int,2>{}, std::integral_constant<int,0>{}, std::false_type{});
        else if (out_mode == 0 && mul_weight) dispatch(std::integral_constant<int,16>{}, std::integral_constant<int,64>{},  std::integral_constant<int,128>{}, std::integral_constant<int,2>{}, std::integral_constant<int,0>{}, std::true_type{});
        else if (out_mode == 1 && mul_weight)  dispatch(std::integral_constant<int,16>{}, std::integral_constant<int,64>{},  std::integral_constant<int,128>{}, std::integral_constant<int,2>{}, std::integral_constant<int,1>{}, std::true_type{});
        else                                   dispatch(std::integral_constant<int,16>{}, std::integral_constant<int,64>{},  std::integral_constant<int,128>{}, std::integral_constant<int,2>{}, std::integral_constant<int,2>{}, std::false_type{});
    } else if (tile_m == 16 && tile_n == 128) {
        if (out_mode == 0 && !mul_weight)      dispatch(std::integral_constant<int,16>{}, std::integral_constant<int,128>{}, std::integral_constant<int,256>{}, std::integral_constant<int,2>{}, std::integral_constant<int,0>{}, std::false_type{});
        else if (out_mode == 0 && mul_weight) dispatch(std::integral_constant<int,16>{}, std::integral_constant<int,128>{}, std::integral_constant<int,256>{}, std::integral_constant<int,2>{}, std::integral_constant<int,0>{}, std::true_type{});
        else if (out_mode == 1 && mul_weight)  dispatch(std::integral_constant<int,16>{}, std::integral_constant<int,128>{}, std::integral_constant<int,256>{}, std::integral_constant<int,2>{}, std::integral_constant<int,1>{}, std::true_type{});
        else                                   dispatch(std::integral_constant<int,16>{}, std::integral_constant<int,128>{}, std::integral_constant<int,256>{}, std::integral_constant<int,2>{}, std::integral_constant<int,2>{}, std::false_type{});
    } else if (tile_m == 32 && tile_n == 128) {
        if (out_mode == 0 && !mul_weight)      dispatch(std::integral_constant<int,32>{}, std::integral_constant<int,128>{}, std::integral_constant<int,256>{}, std::integral_constant<int,2>{}, std::integral_constant<int,0>{}, std::false_type{});
        else if (out_mode == 0 && mul_weight) dispatch(std::integral_constant<int,32>{}, std::integral_constant<int,128>{}, std::integral_constant<int,256>{}, std::integral_constant<int,2>{}, std::integral_constant<int,0>{}, std::true_type{});
        else                                   dispatch(std::integral_constant<int,32>{}, std::integral_constant<int,128>{}, std::integral_constant<int,256>{}, std::integral_constant<int,2>{}, std::integral_constant<int,1>{}, std::true_type{});
    } else {
        TORCH_CHECK(false, "Unsupported (tile_m, tile_n) = (", tile_m, ", ", tile_n, ")");
    }
}

void sm120_fused_swiglu_clamp_fp8_quant(
    torch::Tensor inp, torch::Tensor out_q, torch::Tensor out_sf, float limit
) {
    int R = inp.size(0);
    int I = inp.size(1) / 2;
    if (R == 0) return;
    int sf_stride = out_sf.stride(1);
    dim3 grid(I / 1024, R);
    dim3 block(256);
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();
    if (inp.scalar_type() == torch::kBFloat16) {
        sm120_fused_swiglu_clamp_fp8_quant_kernel<__nv_bfloat16><<<grid, block, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(inp.data_ptr()),
            reinterpret_cast<uint8_t*>(out_q.data_ptr()),
            out_sf.data_ptr<int32_t>(), R, I, sf_stride, limit
        );
    } else {
        sm120_fused_swiglu_clamp_fp8_quant_kernel<float><<<grid, block, 0, stream>>>(
            inp.data_ptr<float>(),
            reinterpret_cast<uint8_t*>(out_q.data_ptr()),
            out_sf.data_ptr<int32_t>(), R, I, sf_stride, limit
        );
    }
}

void sm120_dg_permute_fp8(
    torch::Tensor in_q, torch::Tensor in_sf,
    torch::Tensor sorted_ids, torch::Tensor expert_ids,
    torch::Tensor out_q, torch::Tensor out_sf, torch::Tensor m_indices,
    int total_padded, int num_valid_rows, int top_k
) {
    if (total_padded == 0) return;
    int H = in_q.size(1);
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();
    sm120_dg_permute_fp8_kernel<<<total_padded, 256, 0, stream>>>(
        reinterpret_cast<const uint8_t*>(in_q.data_ptr()),
        in_sf.data_ptr<int32_t>(), static_cast<int>(in_sf.stride(1)),
        sorted_ids.data_ptr<int32_t>(),
        expert_ids.data_ptr<int32_t>(),
        reinterpret_cast<uint8_t*>(out_q.data_ptr()),
        out_sf.data_ptr<int32_t>(), static_cast<int>(out_sf.stride(1)),
        m_indices.data_ptr<int32_t>(),
        total_padded, num_valid_rows, top_k, H
    );
}

torch::Tensor sm120_pack_fp8_routing_comm(
    torch::Tensor in_q, torch::Tensor in_sf,
    torch::Tensor in_weights, torch::Tensor in_ids
) {
    int R = in_q.size(0);
    int H = in_q.size(1);
    int K = in_ids.size(1);
    int sf_bytes = (H / 512) * 4;
    int row_bytes = ((H + sf_bytes + 8 * K + 15) / 16) * 16;
    auto out = torch::empty({R, row_bytes}, torch::TensorOptions().dtype(torch::kUInt8).device(in_q.device()));
    if (R == 0) return out;
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();
    sm120_pack_fp8_routing_comm_kernel<<<R, 256, 0, stream>>>(
        reinterpret_cast<const uint8_t*>(in_q.data_ptr()),
        in_sf.data_ptr<int32_t>(), static_cast<int>(in_sf.stride(1)),
        in_weights.data_ptr<float>(),
        in_ids.data_ptr<int32_t>(),
        out.data_ptr<uint8_t>(),
        H, K, row_bytes
    );
    return out;
}

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor> sm120_unpack_fp8_routing_comm(
    torch::Tensor in_packed, int H, int K
) {
    int R = in_packed.size(0);
    int row_bytes = in_packed.size(1);
    int sf_cols = H / 512;
    int sf_stride = ((R + 3) / 4) * 4;
    auto dev = in_packed.device();
    auto out_q = torch::empty({R, H}, torch::TensorOptions().dtype(torch::kFloat8_e4m3fn).device(dev));
    auto out_sf = torch::empty_strided({R, sf_cols}, {1, sf_stride}, torch::TensorOptions().dtype(torch::kInt32).device(dev));
    auto out_w = torch::empty({R, K}, torch::TensorOptions().dtype(torch::kFloat32).device(dev));
    auto out_ids = torch::empty({R, K}, torch::TensorOptions().dtype(torch::kInt32).device(dev));
    if (R == 0) return {out_q, out_sf, out_w, out_ids};
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();
    sm120_unpack_fp8_routing_comm_kernel<<<R, 256, 0, stream>>>(
        in_packed.data_ptr<uint8_t>(),
        reinterpret_cast<uint8_t*>(out_q.data_ptr()),
        out_sf.data_ptr<int32_t>(), sf_stride,
        out_w.data_ptr<float>(),
        out_ids.data_ptr<int32_t>(),
        H, K, row_bytes
    );
    return {out_q, out_sf, out_w, out_ids};
}

void sm120_ep_dedup_meta(
    torch::Tensor topk_ids,
    torch::Tensor send_meta,
    torch::Tensor send_tok_idx,
    int ep_size,
    int experts_per_rank,
    torch::Tensor return_rows
) {
    int m_loc = topk_ids.size(0);
    int K = topk_ids.size(1);
    TORCH_CHECK(ep_size > 0 && ep_size <= 16 && experts_per_rank > 0 &&
                ep_size * experts_per_rank <= 256);
    TORCH_CHECK(topk_ids.is_cuda() && topk_ids.is_contiguous() && topk_ids.dim() == 2);
    TORCH_CHECK(return_rows.device() == topk_ids.device() && return_rows.is_contiguous() &&
                return_rows.dim() == 2 && return_rows.size(0) == m_loc && return_rows.size(1) == ep_size);
    TORCH_CHECK(send_tok_idx.is_contiguous() && send_tok_idx.device() == topk_ids.device() &&
                send_tok_idx.numel() >= return_rows.numel());
    TORCH_CHECK(send_meta.is_contiguous() && send_meta.device() == topk_ids.device() &&
                send_meta.numel() >= ep_size * (experts_per_rank + 1));
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();
    sm120_ep_dedup_meta_kernel<<<1, 256, 0, stream>>>(
        topk_ids.data_ptr<int32_t>(),
        send_meta.data_ptr<int32_t>(),
        send_tok_idx.data_ptr<int64_t>(), return_rows.data_ptr<int32_t>(),
        m_loc, K, ep_size, experts_per_rank
    );
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

torch::Tensor sm120_pack_fp8_routing_gather(
    torch::Tensor in_q, torch::Tensor in_sf,
    torch::Tensor in_weights, torch::Tensor in_ids,
    torch::Tensor send_tok_idx, int s_tot
) {
    int H = in_q.size(1);
    int K = in_ids.size(1);
    int sf_bytes = (H / 512) * 4;
    int row_bytes = ((H + sf_bytes + 8 * K + 15) / 16) * 16;
    auto out = torch::empty({s_tot, row_bytes}, torch::TensorOptions().dtype(torch::kUInt8).device(in_q.device()));
    if (s_tot == 0) return out;
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();
    sm120_pack_fp8_routing_gather_kernel<<<s_tot, 256, 0, stream>>>(
        reinterpret_cast<const uint8_t*>(in_q.data_ptr()),
        in_sf.data_ptr<int32_t>(), static_cast<int>(in_sf.stride(1)),
        in_weights.data_ptr<float>(),
        in_ids.data_ptr<int32_t>(),
        send_tok_idx.data_ptr<int64_t>(),
        out.data_ptr<uint8_t>(),
        H, K, row_bytes
    );
    return out;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("fast_align_local", &sm120_fast_align_local,
          pybind11::arg("topk_ids"), pybind11::arg("sorted_ids"), pybind11::arg("expert_ids"),
          pybind11::arg("num_padded"), pybind11::arg("first_expert"),
          pybind11::arg("num_local_experts"), pybind11::arg("tile_m"),
          pybind11::arg("inverse") = pybind11::none());
    m.def("ordered_local_sum", &ordered_local_sum);
    m.def("w4a8_moe_k256", &sm120_w4a8_moe_k256);
    m.def("fused_swiglu_clamp_fp8_quant", &sm120_fused_swiglu_clamp_fp8_quant);
    m.def("dg_permute_fp8", &sm120_dg_permute_fp8);
    m.def("ordered_prefill_sum", &ordered_prefill_sum);
    m.def("pack_fp8_routing_comm", &sm120_pack_fp8_routing_comm);
    m.def("unpack_fp8_routing_comm", &sm120_unpack_fp8_routing_comm);
    m.def("ordered_rank_sum", &ordered_rank_sum);
    m.def("ep_dedup_meta", &sm120_ep_dedup_meta);
    m.def("pack_fp8_routing_gather", &sm120_pack_fp8_routing_gather);
}
