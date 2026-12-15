#include "qwen4_moe_common.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <math.h>
#include <stdint.h>

namespace {

__device__ __forceinline__ uint32_t prmt_b32(uint32_t a, uint32_t b, uint32_t sel) {
    uint32_t out;
    asm("prmt.b32 %0, %1, %2, %3;" : "=r"(out) : "r"(a), "r"(b), "r"(sel));
    return out;
}

// Branchless register-only NVFP4 (E2M1) unpack: 4 nibbles in low 16 bits of `q16` -> 2 exact BF16x2 regs.
// E2M1 magnitude LUT in BF16:
//   hi bytes: {0x00, 0x3F, 0x3F, 0x3F, 0x40, 0x40, 0x40, 0x40}
//   lo bytes: {0x00, 0x00, 0x80, 0xC0, 0x00, 0x40, 0x80, 0xC0}
// Zero constant cache, zero SMEM, zero subnormals, exact sign bit including -0.0.
__device__ __forceinline__ void unpack_fp4x4_to_bf16x2(uint32_t q16, uint32_t& bf01, uint32_t& bf23) {
    uint32_t sel = q16 & 0x7777u;
    uint32_t hi4 = prmt_b32(0x3F3F3F00u, 0x40404040u, sel);
    uint32_t lo4 = prmt_b32(0xC0800000u, 0xC0804000u, sel);
    uint32_t sb = (q16 >> 3u) & 0x1111u;
    uint32_t sgn = prmt_b32(0x00008000u, 0u, sb);
    hi4 |= sgn;
    bf01 = prmt_b32(lo4, hi4, 0x5140u);
    bf23 = prmt_b32(lo4, hi4, 0x7362u);
}

#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ < 890
__device__ __forceinline__ float fp8_e4m3_to_f32_scalar(uint8_t b) {
    uint32_t sign = static_cast<uint32_t>(b >> 7u);
    uint32_t exp = static_cast<uint32_t>((b >> 3u) & 0x0Fu);
    uint32_t mant = static_cast<uint32_t>(b & 0x07u);
    if (exp == 0u) {
        float v = static_cast<float>(mant) * (1.0f / 512.0f);
        return sign ? -v : v;
    }
    if (exp == 15u && mant == 7u) {
        return 0.0f;
    }
    uint32_t bits = (sign << 31u) | ((exp + 120u) << 23u) | (mant << 20u);
    return __uint_as_float(bits);
}
#endif

// Convert 2 packed FP8 E4M3FN bytes to float2 (hardware cvt.rn.f16x2.e4m3x2 on sm_89+).
__device__ __forceinline__ float2 fp8x2_to_f32x2(uint16_t raw) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    uint32_t b0 = raw & 0xFFu;
    uint32_t b1 = (raw >> 8u) & 0xFFu;
    if ((b0 & 0x7Fu) == 0x7Fu) {
        b0 = 0u;
    }
    if ((b1 & 0x7Fu) == 0x7Fu) {
        b1 = 0u;
    }
    uint16_t clean = static_cast<uint16_t>(b0 | (b1 << 8u));
    uint32_t h2_bits;
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h2_bits) : "h"(clean));
    __half2 h2 = *reinterpret_cast<const __half2*>(&h2_bits);
    return __half22float2(h2);
#else
    return make_float2(fp8_e4m3_to_f32_scalar(static_cast<uint8_t>(raw & 0xFFu)),
                       fp8_e4m3_to_f32_scalar(static_cast<uint8_t>(raw >> 8u)));
#endif
}

// Fast branchless FP8 E4M3FN pair -> float2 for valid non-NaN NVFP4 block scales (hardware cvt on sm_89+).
__device__ __forceinline__ float2 fp8x2_to_f32x2_fast(uint16_t raw) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    uint32_t h2_bits;
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h2_bits) : "h"(raw));
    __half2 h2 = *reinterpret_cast<const __half2*>(&h2_bits);
    return __half22float2(h2);
#else
    return fp8x2_to_f32x2(raw);
#endif
}

__device__ __forceinline__ void ldmatrix_x4_b16(uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3,
                                                const void* smem_ptr) {
    uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
                 : "r"(smem_addr)
                 : "memory");
}

__device__ __forceinline__ void cp_async_cg_16(void* smem_ptr, const void* gmem_ptr) {
    uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" : : "r"(smem_addr), "l"(gmem_ptr) : "memory");
}

__device__ __forceinline__ void cp_async_commit() {
    asm volatile("cp.async.commit_group;" : : : "memory");
}

__device__ __forceinline__ void cp_async_wait_all() {
    asm volatile("cp.async.wait_group 0;" : : : "memory");
}

__device__ __forceinline__ uint4 ld_cs_u4(const uint4* ptr) {
    uint4 out;
    asm volatile("ld.global.cs.v4.b32 {%0, %1, %2, %3}, [%4];"
                 : "=r"(out.x), "=r"(out.y), "=r"(out.z), "=r"(out.w)
                 : "l"(ptr));
    return out;
}

__device__ __forceinline__ void unpack_u4_f32(uint4 v, float f[8]) {
    f[0] = __uint_as_float(v.x << 16u);
    f[1] = __uint_as_float(v.x & 0xFFFF0000u);
    f[2] = __uint_as_float(v.y << 16u);
    f[3] = __uint_as_float(v.y & 0xFFFF0000u);
    f[4] = __uint_as_float(v.z << 16u);
    f[5] = __uint_as_float(v.z & 0xFFFF0000u);
    f[6] = __uint_as_float(v.w << 16u);
    f[7] = __uint_as_float(v.w & 0xFFFF0000u);
}

__device__ __forceinline__ float dot_f8_u4(const float w[8], uint4 x) {
    float s0 = fmaf(w[0], __uint_as_float(x.x << 16u), w[1] * __uint_as_float(x.x & 0xFFFF0000u));
    float s1 = fmaf(w[2], __uint_as_float(x.y << 16u), w[3] * __uint_as_float(x.y & 0xFFFF0000u));
    float s2 = fmaf(w[4], __uint_as_float(x.z << 16u), w[5] * __uint_as_float(x.z & 0xFFFF0000u));
    float s3 = fmaf(w[6], __uint_as_float(x.w << 16u), w[7] * __uint_as_float(x.w & 0xFFFF0000u));
    return (s0 + s1) + (s2 + s3);
}

__device__ __forceinline__ void mma_m16n8k16_bf16_zero(float& d0, float& d1, float& d2, float& d3, uint32_t a0,
                                                       uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0,
                                                       uint32_t b1) {
    asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};"
        : "=f"(d0), "=f"(d1), "=f"(d2), "=f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "f"(0.0f), "f"(0.0f), "f"(0.0f), "f"(0.0f));
}

__device__ __forceinline__ void mma_m16n8k16_bf16_acc(float& d0, float& d1, float& d2, float& d3, uint32_t a0,
                                                      uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
    asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__device__ __forceinline__ float silu_dev(float x) {
    return x / (1.0f + expf(-x));
}

__device__ __forceinline__ float sigmoid_dev(float x) {
    return 1.0f / (1.0f + expf(-x));
}

__device__ __forceinline__ float warp_reduce_sum(float v) {
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        v += __shfl_down_sync(0xFFFFFFFFu, v, offset);
    }
    return v;
}

__device__ __forceinline__ float half_warp_reduce_sum(float v) {
#pragma unroll
    for (int offset = 8; offset > 0; offset >>= 1) {
        v += __shfl_down_sync(0xFFFFFFFFu, v, offset, 16);
    }
    return v;
}

__device__ __forceinline__ float warp_reduce_max(float v) {
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        v = fmaxf(v, __shfl_down_sync(0xFFFFFFFFu, v, offset));
    }
    return v;
}

__device__ __forceinline__ void warp_reduce_argmax(float& v, int32_t& idx) {
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        float ov = __shfl_down_sync(0xFFFFFFFFu, v, offset);
        int32_t oi = __shfl_down_sync(0xFFFFFFFFu, idx, offset);
        if (ov > v || (ov == v && oi < idx)) {
            v = ov;
            idx = oi;
        }
    }
}

__device__ __forceinline__ float block_reduce_sum_256(float v, float* smem) {
    uint32_t tid = threadIdx.x;
    uint32_t lane = tid & 31u;
    uint32_t warp = tid >> 5u;
    v = warp_reduce_sum(v);
    if (lane == 0u) {
        smem[warp] = v;
    }
    __syncthreads();
    if (warp == 0u) {
        float acc = (lane < 8u) ? smem[lane] : 0.0f;
        acc = warp_reduce_sum(acc);
        if (lane == 0u) {
            smem[0] = acc;
        }
    }
    __syncthreads();
    float res = smem[0];
    __syncthreads();
    return res;
}

__device__ __forceinline__ float block_reduce_max_256(float v, float* smem) {
    uint32_t tid = threadIdx.x;
    uint32_t lane = tid & 31u;
    uint32_t warp = tid >> 5u;
    v = warp_reduce_max(v);
    if (lane == 0u) {
        smem[warp] = v;
    }
    __syncthreads();
    if (warp == 0u) {
        float acc = (lane < 8u) ? smem[lane] : -1e30f;
        acc = warp_reduce_max(acc);
        if (lane == 0u) {
            smem[0] = acc;
        }
    }
    __syncthreads();
    float res = smem[0];
    __syncthreads();
    return res;
}

// Parallel block-wide exclusive scan over 256 uint32_t values; returns total sum via `total_out`.
__device__ __forceinline__ uint32_t block_excl_scan_256(uint32_t val, uint32_t* s_warp_tot, uint32_t& total_out) {
    uint32_t tid = threadIdx.x;
    uint32_t lane = tid & 31u;
    uint32_t warp = tid >> 5u;
    uint32_t incl = val;
#pragma unroll
    for (uint32_t offset = 1u; offset < 32u; offset <<= 1u) {
        uint32_t n = __shfl_up_sync(0xFFFFFFFFu, incl, offset);
        if (lane >= offset) {
            incl += n;
        }
    }
    if (lane == 31u) {
        s_warp_tot[warp] = incl;
    }
    __syncthreads();
    if (warp == 0u) {
        uint32_t wv = (lane < 8u) ? s_warp_tot[lane] : 0u;
        uint32_t wi = wv;
#pragma unroll
        for (uint32_t offset = 1u; offset < 8u; offset <<= 1u) {
            uint32_t n = __shfl_up_sync(0xFFFFFFFFu, wi, offset);
            if (lane >= offset) {
                wi += n;
            }
        }
        if (lane < 8u) {
            s_warp_tot[lane] = wi - wv;
        }
        if (lane == 7u) {
            s_warp_tot[8] = wi;
        }
    }
    __syncthreads();
    uint32_t warp_base = s_warp_tot[warp];
    total_out = s_warp_tot[8];
    __syncthreads();
    return warp_base + (incl - val);
}

// Parallel 512-element bitonic sort on (ts, slot) ascending across 256 threads.
__device__ __forceinline__ void bitonic_sort_512(uint64_t* s_ts, uint32_t* s_slot, uint32_t tid) {
    for (uint32_t k = 2u; k <= 512u; k <<= 1u) {
        for (uint32_t j = k >> 1u; j > 0u; j >>= 1u) {
            uint32_t low = tid & (j - 1u);
            uint32_t i = ((tid - low) << 1u) | low;
            uint32_t ixj = i | j;
            bool asc = ((i & k) == 0u);
            uint64_t ts_i = s_ts[i];
            uint32_t sl_i = s_slot[i];
            uint64_t ts_j = s_ts[ixj];
            uint32_t sl_j = s_slot[ixj];
            bool gt = (ts_i > ts_j) || (ts_i == ts_j && sl_i > sl_j);
            bool lt = (ts_i < ts_j) || (ts_i == ts_j && sl_i < sl_j);
            if (asc ? gt : lt) {
                s_ts[i] = ts_j;
                s_slot[i] = sl_j;
                s_ts[ixj] = ts_i;
                s_slot[ixj] = sl_i;
            }
            __syncthreads();
        }
    }
}

// Non-allocating L1 global 16B load (prevents UVA PCIe gather from thrashing GPU L1 cache).
__device__ __forceinline__ uint4 ld_global_noalloc_u4(const uint4* ptr) {
    uint4 out;
    asm volatile("ld.global.L1::no_allocate.v4.b32 {%0, %1, %2, %3}, [%4];"
                 : "=r"(out.x), "=r"(out.y), "=r"(out.z), "=r"(out.w)
                 : "l"(ptr));
    return out;
}

// Write-through global 16B store into VRAM expert cache.
__device__ __forceinline__ void st_global_wt_u4(uint4* ptr, uint4 val) {
    asm volatile("st.global.wt.v4.b32 [%0], {%1, %2, %3, %4};"
                 :
                 : "l"(ptr), "r"(val.x), "r"(val.y), "r"(val.z), "r"(val.w));
}

// Unpack 4 NVFP4 nibbles and accumulate dot product against M_CNT tokens from bank-conflict-free s_x_bf2.
template <int M_CNT, int STRIDE_LANES>
__device__ __forceinline__ void dot_fp4x4_gate_up(uint32_t gq16, uint32_t uq16,
                                                  const uint32_t (*s_x_bf2)[32][STRIDE_LANES], uint32_t j_off,
                                                  uint32_t lane, float (&g_blk)[M_CNT], float (&u_blk)[M_CNT]) {
    uint32_t g01, g23, u01, u23;
    unpack_fp4x4_to_bf16x2(gq16, g01, g23);
    unpack_fp4x4_to_bf16x2(uq16, u01, u23);
    float gw0 = __uint_as_float(g01 << 16u);
    float gw1 = __uint_as_float(g01 & 0xFFFF0000u);
    float gw2 = __uint_as_float(g23 << 16u);
    float gw3 = __uint_as_float(g23 & 0xFFFF0000u);
    float uw0 = __uint_as_float(u01 << 16u);
    float uw1 = __uint_as_float(u01 & 0xFFFF0000u);
    float uw2 = __uint_as_float(u23 << 16u);
    float uw3 = __uint_as_float(u23 & 0xFFFF0000u);
#pragma unroll
    for (int m = 0; m < M_CNT; ++m) {
        uint32_t x01 = s_x_bf2[m][j_off][lane];
        uint32_t x23 = s_x_bf2[m][j_off + 1u][lane];
        float xf0 = __uint_as_float(x01 << 16u);
        float xf1 = __uint_as_float(x01 & 0xFFFF0000u);
        float xf2 = __uint_as_float(x23 << 16u);
        float xf3 = __uint_as_float(x23 & 0xFFFF0000u);
        g_blk[m] += gw0 * xf0 + gw1 * xf1;
        g_blk[m] += gw2 * xf2 + gw3 * xf3;
        u_blk[m] += uw0 * xf0 + uw1 * xf1;
        u_blk[m] += uw2 * xf2 + uw3 * xf3;
    }
}

template <int M_CNT>
__device__ __forceinline__ void
eval_gate_up_u4_unscaled(uint4 gw, uint4 uw, const uint32_t (*s_x_bf2)[32][34], uint32_t j_base, uint32_t lane,
                         float (&gbe)[M_CNT], float (&gbo)[M_CNT], float (&ube)[M_CNT], float (&ubo)[M_CNT]) {
#pragma unroll
    for (int m = 0; m < M_CNT; ++m) {
        gbe[m] = 0.0f;
        ube[m] = 0.0f;
        gbo[m] = 0.0f;
        ubo[m] = 0.0f;
    }
    dot_fp4x4_gate_up<M_CNT, 34>(gw.x, uw.x, s_x_bf2, j_base + 0u, lane, gbe, ube);
    dot_fp4x4_gate_up<M_CNT, 34>(gw.x >> 16u, uw.x >> 16u, s_x_bf2, j_base + 2u, lane, gbe, ube);
    dot_fp4x4_gate_up<M_CNT, 34>(gw.y, uw.y, s_x_bf2, j_base + 4u, lane, gbe, ube);
    dot_fp4x4_gate_up<M_CNT, 34>(gw.y >> 16u, uw.y >> 16u, s_x_bf2, j_base + 6u, lane, gbe, ube);
    dot_fp4x4_gate_up<M_CNT, 34>(gw.z, uw.z, s_x_bf2, j_base + 8u, lane, gbo, ubo);
    dot_fp4x4_gate_up<M_CNT, 34>(gw.z >> 16u, uw.z >> 16u, s_x_bf2, j_base + 10u, lane, gbo, ubo);
    dot_fp4x4_gate_up<M_CNT, 34>(gw.w, uw.w, s_x_bf2, j_base + 12u, lane, gbo, ubo);
    dot_fp4x4_gate_up<M_CNT, 34>(gw.w >> 16u, uw.w >> 16u, s_x_bf2, j_base + 14u, lane, gbo, ubo);
}

template <int M_CNT>
__device__ __forceinline__ void
gate_up_gemv_rows(const uint32_t (*s_x_bf2)[32][34], const uint8_t* gate_w, const uint8_t* gate_s, const uint8_t* up_w,
                  const uint8_t* up_s, float s2_g, float s2_u, uint32_t r_base, uint32_t n_tile, uint32_t assign_base,
                  uint32_t warp, uint32_t lane, __nv_bfloat16* gpu_inter) {
    uint32_t iters = n_tile >> 3u; // 2 (for 16) or 4 (for 32)
    uint32_t row0 = r_base + warp;

    // Software-pipeline 2 rows across iterations (hides VRAM long_scoreboard stalls).
    const uint4* gw_ptr = reinterpret_cast<const uint4*>(gate_w + static_cast<uint64_t>(row0) * 1024u);
    const uint16_t* gs_ptr = reinterpret_cast<const uint16_t*>(gate_s + static_cast<uint64_t>(row0) * 128u);
    const uint4* uw_ptr = reinterpret_cast<const uint4*>(up_w + static_cast<uint64_t>(row0) * 1024u);
    const uint16_t* us_ptr = reinterpret_cast<const uint16_t*>(up_s + static_cast<uint64_t>(row0) * 128u);

    uint4 gw0 = gw_ptr[lane];
    uint4 uw0 = uw_ptr[lane];
    uint4 gw1 = gw_ptr[32u + lane];
    uint4 uw1 = uw_ptr[32u + lane];
    uint16_t gs0 = gs_ptr[lane];
    uint16_t us0 = us_ptr[lane];
    uint16_t gs1 = gs_ptr[32u + lane];
    uint16_t us1 = us_ptr[32u + lane];

#pragma unroll 1
    for (uint32_t iter = 0u; iter < iters; ++iter) {
        uint32_t row = row0 + iter * 8u;
        uint4 gw0_n, uw0_n, gw1_n, uw1_n;
        uint16_t gs0_n = 0u, us0_n = 0u, gs1_n = 0u, us1_n = 0u;
        if (iter + 1u < iters) {
            uint32_t next_row = row + 8u;
            const uint4* gw_np = reinterpret_cast<const uint4*>(gate_w + static_cast<uint64_t>(next_row) * 1024u);
            const uint16_t* gs_np = reinterpret_cast<const uint16_t*>(gate_s + static_cast<uint64_t>(next_row) * 128u);
            const uint4* uw_np = reinterpret_cast<const uint4*>(up_w + static_cast<uint64_t>(next_row) * 1024u);
            const uint16_t* us_np = reinterpret_cast<const uint16_t*>(up_s + static_cast<uint64_t>(next_row) * 128u);
            gw0_n = gw_np[lane];
            uw0_n = uw_np[lane];
            gw1_n = gw_np[32u + lane];
            uw1_n = uw_np[32u + lane];
            gs0_n = gs_np[lane];
            us0_n = us_np[lane];
            gs1_n = gs_np[32u + lane];
            us1_n = us_np[32u + lane];
        }

        float gbe0[M_CNT], gbo0[M_CNT], ube0[M_CNT], ubo0[M_CNT];
        float gbe1[M_CNT], gbo1[M_CNT], ube1[M_CNT], ubo1[M_CNT];
        eval_gate_up_u4_unscaled<M_CNT>(gw0, uw0, s_x_bf2, 0u, lane, gbe0, gbo0, ube0, ubo0);
        eval_gate_up_u4_unscaled<M_CNT>(gw1, uw1, s_x_bf2, 16u, lane, gbe1, gbo1, ube1, ubo1);

        float2 gsc0 = fp8x2_to_f32x2(gs0);
        float2 gsc1 = fp8x2_to_f32x2(gs1);
        float2 usc0 = fp8x2_to_f32x2(us0);
        float2 usc1 = fp8x2_to_f32x2(us1);

        float gsc0_xp = __shfl_xor_sync(0xFFFFFFFFu, gsc0.x, 16);
        float gsc0_yp = __shfl_xor_sync(0xFFFFFFFFu, gsc0.y, 16);
        float gsc1_xp = __shfl_xor_sync(0xFFFFFFFFu, gsc1.x, 16);
        float gsc1_yp = __shfl_xor_sync(0xFFFFFFFFu, gsc1.y, 16);
        float gs_0 = (lane < 16u) ? gsc0.x : gsc0_yp;
        float gs_1 = (lane < 16u) ? gsc0_xp : gsc0.y;
        float gs_2 = (lane < 16u) ? gsc1.x : gsc1_yp;
        float gs_3 = (lane < 16u) ? gsc1_xp : gsc1.y;

        float usc0_xp = __shfl_xor_sync(0xFFFFFFFFu, usc0.x, 16);
        float usc0_yp = __shfl_xor_sync(0xFFFFFFFFu, usc0.y, 16);
        float usc1_xp = __shfl_xor_sync(0xFFFFFFFFu, usc1.x, 16);
        float usc1_yp = __shfl_xor_sync(0xFFFFFFFFu, usc1.y, 16);
        float us_0 = (lane < 16u) ? usc0.x : usc0_yp;
        float us_1 = (lane < 16u) ? usc0_xp : usc0.y;
        float us_2 = (lane < 16u) ? usc1.x : usc1_yp;
        float us_3 = (lane < 16u) ? usc1_xp : usc1.y;

        // Bit-exact baseline 4-step stride-32 FMA accumulation + 32-lane warp_reduce_sum tree.
#pragma unroll
        for (int m = 0; m < M_CNT; ++m) {
            float gbe0_p = __shfl_xor_sync(0xFFFFFFFFu, gbe0[m], 16);
            float gbo0_p = __shfl_xor_sync(0xFFFFFFFFu, gbo0[m], 16);
            float gbe1_p = __shfl_xor_sync(0xFFFFFFFFu, gbe1[m], 16);
            float gbo1_p = __shfl_xor_sync(0xFFFFFFFFu, gbo1[m], 16);
            float g_lane = 0.0f;
            g_lane += ((lane < 16u) ? gbe0[m] : gbo0_p) * gs_0;
            g_lane += ((lane < 16u) ? gbe0_p : gbo0[m]) * gs_1;
            g_lane += ((lane < 16u) ? gbe1[m] : gbo1_p) * gs_2;
            g_lane += ((lane < 16u) ? gbe1_p : gbo1[m]) * gs_3;
            float g_half = half_warp_reduce_sum(g_lane);
            float g_odd = __shfl_down_sync(0xFFFFFFFFu, g_half, 16);
            float g_tot = g_half + g_odd;

            float ube0_p = __shfl_xor_sync(0xFFFFFFFFu, ube0[m], 16);
            float ubo0_p = __shfl_xor_sync(0xFFFFFFFFu, ubo0[m], 16);
            float ube1_p = __shfl_xor_sync(0xFFFFFFFFu, ube1[m], 16);
            float ubo1_p = __shfl_xor_sync(0xFFFFFFFFu, ubo1[m], 16);
            float u_lane = 0.0f;
            u_lane += ((lane < 16u) ? ube0[m] : ubo0_p) * us_0;
            u_lane += ((lane < 16u) ? ube0_p : ubo0[m]) * us_1;
            u_lane += ((lane < 16u) ? ube1[m] : ubo1_p) * us_2;
            u_lane += ((lane < 16u) ? ube1_p : ubo1[m]) * us_3;
            float u_half = half_warp_reduce_sum(u_lane);
            float u_odd = __shfl_down_sync(0xFFFFFFFFu, u_half, 16);
            float u_tot = u_half + u_odd;

            if (lane == 0u) {
                float h_val = silu_dev(g_tot * s2_g) * (u_tot * s2_u);
                gpu_inter[static_cast<uint64_t>(assign_base + static_cast<uint32_t>(m)) * QWEN4_MOE_INTER + row] =
                    __float2bfloat16(h_val);
            }
        }

        if (iter + 1u < iters) {
            gw0 = gw0_n;
            uw0 = uw0_n;
            gw1 = gw1_n;
            uw1 = uw1_n;
            gs0 = gs0_n;
            us0 = us0_n;
            gs1 = gs1_n;
            us1 = us1_n;
        }
    }
}

template <int M_CNT, int STRIDE_HLANES>
__device__ __forceinline__ void dot_fp4x4_down(uint32_t dq16, const uint32_t (*s_h_bf2)[16][STRIDE_HLANES],
                                               uint32_t j_off, uint32_t hlane, float (&d_blk)[M_CNT]) {
    uint32_t d01, d23;
    unpack_fp4x4_to_bf16x2(dq16, d01, d23);
    float dw0 = __uint_as_float(d01 << 16u);
    float dw1 = __uint_as_float(d01 & 0xFFFF0000u);
    float dw2 = __uint_as_float(d23 << 16u);
    float dw3 = __uint_as_float(d23 & 0xFFFF0000u);
#pragma unroll
    for (int m = 0; m < M_CNT; ++m) {
        uint32_t h01 = s_h_bf2[m][j_off][hlane];
        uint32_t h23 = s_h_bf2[m][j_off + 1u][hlane];
        float hf0 = __uint_as_float(h01 << 16u);
        float hf1 = __uint_as_float(h01 & 0xFFFF0000u);
        float hf2 = __uint_as_float(h23 << 16u);
        float hf3 = __uint_as_float(h23 & 0xFFFF0000u);
        d_blk[m] += dw0 * hf0 + dw1 * hf1;
        d_blk[m] += dw2 * hf2 + dw3 * hf3;
    }
}

template <int M_CNT>
__device__ __forceinline__ void finish_down_row(uint4 dw, uint16_t ds_raw, const uint32_t (*s_h_bf2)[16][18],
                                                uint32_t row, const uint32_t (&dst_row)[M_CNT],
                                                const float (&rw_sc)[M_CNT], uint32_t hlane, float* gpu_slot_out) {
    float2 sc = fp8x2_to_f32x2(ds_raw);
    float b0[M_CNT];
    float b1[M_CNT];
#pragma unroll
    for (int m = 0; m < M_CNT; ++m) {
        b0[m] = 0.0f;
        b1[m] = 0.0f;
    }
    dot_fp4x4_down<M_CNT, 18>(dw.x, s_h_bf2, 0u, hlane, b0);
    dot_fp4x4_down<M_CNT, 18>(dw.x >> 16u, s_h_bf2, 2u, hlane, b0);
    dot_fp4x4_down<M_CNT, 18>(dw.y, s_h_bf2, 4u, hlane, b0);
    dot_fp4x4_down<M_CNT, 18>(dw.y >> 16u, s_h_bf2, 6u, hlane, b0);
    dot_fp4x4_down<M_CNT, 18>(dw.z, s_h_bf2, 8u, hlane, b1);
    dot_fp4x4_down<M_CNT, 18>(dw.z >> 16u, s_h_bf2, 10u, hlane, b1);
    dot_fp4x4_down<M_CNT, 18>(dw.w, s_h_bf2, 12u, hlane, b1);
    dot_fp4x4_down<M_CNT, 18>(dw.w >> 16u, s_h_bf2, 14u, hlane, b1);
#pragma unroll
    for (int m = 0; m < M_CNT; ++m) {
        // Exact baseline 32-lane warp_reduce_sum tree order (even/odd lanes reduced separately, summed at off=1).
        float even_tot = half_warp_reduce_sum(b0[m] * sc.x);
        float odd_tot = half_warp_reduce_sum(b1[m] * sc.y);
        if (hlane == 0u) {
            gpu_slot_out[static_cast<uint64_t>(dst_row[m]) * QWEN4_HIDDEN_SIZE + row] = (even_tot + odd_tot) * rw_sc[m];
        }
    }
}

template <int M_CNT>
__device__ __forceinline__ void down_gemv_rows(const uint32_t (*s_h_bf2)[16][18], const uint8_t* down_w,
                                               const uint8_t* down_s, const uint32_t* s_dst_row, const float* s_rw,
                                               uint32_t r_base, uint32_t n_tile, uint32_t half_warp, uint32_t hlane,
                                               float* gpu_slot_out) {
    uint32_t dst_row[M_CNT];
    float rw_sc[M_CNT];
#pragma unroll
    for (int m = 0; m < M_CNT; ++m) {
        dst_row[m] = s_dst_row[m];
        rw_sc[m] = s_rw[m];
    }

    // 16 half-warps per block; software-pipeline 2 rows ahead (32 B/thread in flight).
    uint32_t iters = n_tile >> 4u; // 4 (for 64) or 8 (for 128)
    uint32_t row0 = r_base + half_warp;
    uint4 dw_a = reinterpret_cast<const uint4*>(down_w + static_cast<uint64_t>(row0) * 256u)[hlane];
    uint4 dw_b = reinterpret_cast<const uint4*>(down_w + static_cast<uint64_t>(row0 + 16u) * 256u)[hlane];
    uint16_t ds_a = reinterpret_cast<const uint16_t*>(down_s + static_cast<uint64_t>(row0) * 32u)[hlane];
    uint16_t ds_b = reinterpret_cast<const uint16_t*>(down_s + static_cast<uint64_t>(row0 + 16u) * 32u)[hlane];

#pragma unroll 1
    for (uint32_t iter = 0u; iter < iters; iter += 2u) {
        uint32_t row_a = row0 + iter * 16u;
        uint32_t row_b = row_a + 16u;
        uint4 dw_an, dw_bn;
        uint16_t ds_an = 0u, ds_bn = 0u;
        if (iter + 2u < iters) {
            uint32_t nr_a = row_a + 32u;
            uint32_t nr_b = row_b + 32u;
            dw_an = reinterpret_cast<const uint4*>(down_w + static_cast<uint64_t>(nr_a) * 256u)[hlane];
            dw_bn = reinterpret_cast<const uint4*>(down_w + static_cast<uint64_t>(nr_b) * 256u)[hlane];
            ds_an = reinterpret_cast<const uint16_t*>(down_s + static_cast<uint64_t>(nr_a) * 32u)[hlane];
            ds_bn = reinterpret_cast<const uint16_t*>(down_s + static_cast<uint64_t>(nr_b) * 32u)[hlane];
        }
        finish_down_row<M_CNT>(dw_a, ds_a, s_h_bf2, row_a, dst_row, rw_sc, hlane, gpu_slot_out);
        finish_down_row<M_CNT>(dw_b, ds_b, s_h_bf2, row_b, dst_row, rw_sc, hlane, gpu_slot_out);
        if (iter + 2u < iters) {
            dw_a = dw_an;
            dw_b = dw_bn;
            ds_a = ds_an;
            ds_b = ds_bn;
        }
    }
}

// Keep cnt <= 8 on Path 1 (bit-exact FP32 GEMV, split into 1-2 tiles of <= 4 tokens) so 40L L1
// `prefill_chunk_invariance` (8 vs 4+4) stays bit-exact, matching Pitfall P10. Active experts with cnt >= 9
// use Path 2 BF16 Tensor Core MMA.
__device__ __forceinline__ void moe_split_tiles(uint32_t cnt, uint32_t& n_p2, uint32_t& n_p1) {
    if (cnt == 0u) {
        n_p2 = 0u;
        n_p1 = 0u;
    } else if (cnt <= 8u) {
        n_p2 = 0u;
        n_p1 = (cnt + 3u) >> 2u;
    } else {
        uint32_t n_full = cnt >> 4u;
        uint32_t rem = cnt & 15u;
        n_p2 = n_full + ((rem >= 5u) ? 1u : 0u);
        n_p1 = (rem >= 1u && rem <= 4u) ? 1u : 0u;
    }
}

// Prefill tile split: route ALL cnt >= 1 through unified high-occupancy BM=32 BF16 Tensor Core MMA so
// single-chunk vs multi-chunk prefill (`39` vs `19+19+1`, `16` vs `8+8`, etc.) executes identical K-order
// and BF16 weight rounding across every expert count (zero Path 1/Path 2 router tie flips).
__device__ __forceinline__ void moe_split_tiles_prefill(uint32_t cnt, uint32_t& n_p2, uint32_t& n_p1) {
    if (cnt == 0u) {
        n_p2 = 0u;
        n_p1 = 0u;
    } else {
        n_p2 = (cnt + 31u) >> 5u;
        n_p1 = 0u;
    }
}

// Compact single-token-loop Path 1 GEMV helpers (0 register bloat for __launch_bounds__(256, 2) prefill kernels;
// 100% bit-exact with `gate_up_gemv_rows<M_CNT>` and `down_gemv_rows<M_CNT>`).
__device__ __forceinline__ void gate_up_gemv_rows_compact(const uint32_t (*s_x_bf2)[32][34], const uint8_t* gate_w,
                                                          const uint8_t* gate_s, const uint8_t* up_w,
                                                          const uint8_t* up_s, float s2_g, float s2_u, uint32_t r_base,
                                                          uint32_t n_tile, uint32_t assign_base, uint32_t m_cnt,
                                                          uint32_t warp, uint32_t lane, __nv_bfloat16* gpu_inter) {
    uint32_t iters = n_tile >> 3u;
    uint32_t row0 = r_base + warp;
#pragma unroll 1
    for (uint32_t iter = 0u; iter < iters; ++iter) {
        uint32_t row = row0 + iter * 8u;
        const uint4* gw_ptr = reinterpret_cast<const uint4*>(gate_w + static_cast<uint64_t>(row) * 1024u);
        const uint16_t* gs_ptr = reinterpret_cast<const uint16_t*>(gate_s + static_cast<uint64_t>(row) * 128u);
        const uint4* uw_ptr = reinterpret_cast<const uint4*>(up_w + static_cast<uint64_t>(row) * 1024u);
        const uint16_t* us_ptr = reinterpret_cast<const uint16_t*>(up_s + static_cast<uint64_t>(row) * 128u);
        uint4 gw0 = gw_ptr[lane];
        uint4 uw0 = uw_ptr[lane];
        uint4 gw1 = gw_ptr[32u + lane];
        uint4 uw1 = uw_ptr[32u + lane];
        float2 gsc0 = fp8x2_to_f32x2_fast(gs_ptr[lane]);
        float2 gsc1 = fp8x2_to_f32x2_fast(gs_ptr[32u + lane]);
        float2 usc0 = fp8x2_to_f32x2_fast(us_ptr[lane]);
        float2 usc1 = fp8x2_to_f32x2_fast(us_ptr[32u + lane]);

        float gsc0_xp = __shfl_xor_sync(0xFFFFFFFFu, gsc0.x, 16);
        float gsc0_yp = __shfl_xor_sync(0xFFFFFFFFu, gsc0.y, 16);
        float gsc1_xp = __shfl_xor_sync(0xFFFFFFFFu, gsc1.x, 16);
        float gsc1_yp = __shfl_xor_sync(0xFFFFFFFFu, gsc1.y, 16);
        float gs_0 = (lane < 16u) ? gsc0.x : gsc0_yp;
        float gs_1 = (lane < 16u) ? gsc0_xp : gsc0.y;
        float gs_2 = (lane < 16u) ? gsc1.x : gsc1_yp;
        float gs_3 = (lane < 16u) ? gsc1_xp : gsc1.y;

        float usc0_xp = __shfl_xor_sync(0xFFFFFFFFu, usc0.x, 16);
        float usc0_yp = __shfl_xor_sync(0xFFFFFFFFu, usc0.y, 16);
        float usc1_xp = __shfl_xor_sync(0xFFFFFFFFu, usc1.x, 16);
        float usc1_yp = __shfl_xor_sync(0xFFFFFFFFu, usc1.y, 16);
        float us_0 = (lane < 16u) ? usc0.x : usc0_yp;
        float us_1 = (lane < 16u) ? usc0_xp : usc0.y;
        float us_2 = (lane < 16u) ? usc1.x : usc1_yp;
        float us_3 = (lane < 16u) ? usc1_xp : usc1.y;

#pragma unroll 1
        for (uint32_t m = 0u; m < m_cnt; ++m) {
            float gbe0[1], gbo0[1], ube0[1], ubo0[1];
            float gbe1[1], gbo1[1], ube1[1], ubo1[1];
            eval_gate_up_u4_unscaled<1>(gw0, uw0, s_x_bf2 + m, 0u, lane, gbe0, gbo0, ube0, ubo0);
            eval_gate_up_u4_unscaled<1>(gw1, uw1, s_x_bf2 + m, 16u, lane, gbe1, gbo1, ube1, ubo1);

            float gbe0_p = __shfl_xor_sync(0xFFFFFFFFu, gbe0[0], 16);
            float gbo0_p = __shfl_xor_sync(0xFFFFFFFFu, gbo0[0], 16);
            float gbe1_p = __shfl_xor_sync(0xFFFFFFFFu, gbe1[0], 16);
            float gbo1_p = __shfl_xor_sync(0xFFFFFFFFu, gbo1[0], 16);
            float g_lane = 0.0f;
            g_lane += ((lane < 16u) ? gbe0[0] : gbo0_p) * gs_0;
            g_lane += ((lane < 16u) ? gbe0_p : gbo0[0]) * gs_1;
            g_lane += ((lane < 16u) ? gbe1[0] : gbo1_p) * gs_2;
            g_lane += ((lane < 16u) ? gbe1_p : gbo1[0]) * gs_3;
            float g_half = half_warp_reduce_sum(g_lane);
            float g_tot = g_half + __shfl_down_sync(0xFFFFFFFFu, g_half, 16);

            float ube0_p = __shfl_xor_sync(0xFFFFFFFFu, ube0[0], 16);
            float ubo0_p = __shfl_xor_sync(0xFFFFFFFFu, ubo0[0], 16);
            float ube1_p = __shfl_xor_sync(0xFFFFFFFFu, ube1[0], 16);
            float ubo1_p = __shfl_xor_sync(0xFFFFFFFFu, ubo1[0], 16);
            float u_lane = 0.0f;
            u_lane += ((lane < 16u) ? ube0[0] : ubo0_p) * us_0;
            u_lane += ((lane < 16u) ? ube0_p : ubo0[0]) * us_1;
            u_lane += ((lane < 16u) ? ube1[0] : ubo1_p) * us_2;
            u_lane += ((lane < 16u) ? ube1_p : ubo1[0]) * us_3;
            float u_half = half_warp_reduce_sum(u_lane);
            float u_tot = u_half + __shfl_down_sync(0xFFFFFFFFu, u_half, 16);

            if (lane == 0u) {
                float h_val = silu_dev(g_tot * s2_g) * (u_tot * s2_u);
                gpu_inter[static_cast<uint64_t>(assign_base + m) * QWEN4_MOE_INTER + row] = __float2bfloat16(h_val);
            }
        }
    }
}

__device__ __forceinline__ void down_gemv_rows_compact(const uint32_t (*s_h_bf2)[16][18], const uint8_t* down_w,
                                                       const uint8_t* down_s, const uint32_t* s_dst_row,
                                                       const float* s_rw, uint32_t r_base, uint32_t n_tile,
                                                       uint32_t m_cnt, uint32_t half_warp, uint32_t hlane,
                                                       float* gpu_slot_out) {
    uint32_t iters = n_tile >> 4u;
    uint32_t row0 = r_base + half_warp;
#pragma unroll 1
    for (uint32_t iter = 0u; iter < iters; ++iter) {
        uint32_t row = row0 + iter * 16u;
        uint4 dw = reinterpret_cast<const uint4*>(down_w + static_cast<uint64_t>(row) * 256u)[hlane];
        uint16_t ds_raw = reinterpret_cast<const uint16_t*>(down_s + static_cast<uint64_t>(row) * 32u)[hlane];
        float2 sc = fp8x2_to_f32x2_fast(ds_raw);
#pragma unroll 1
        for (uint32_t m = 0u; m < m_cnt; ++m) {
            float b0[1] = {0.0f};
            float b1[1] = {0.0f};
            dot_fp4x4_down<1, 18>(dw.x, s_h_bf2 + m, 0u, hlane, b0);
            dot_fp4x4_down<1, 18>(dw.x >> 16u, s_h_bf2 + m, 2u, hlane, b0);
            dot_fp4x4_down<1, 18>(dw.y, s_h_bf2 + m, 4u, hlane, b0);
            dot_fp4x4_down<1, 18>(dw.y >> 16u, s_h_bf2 + m, 6u, hlane, b0);
            dot_fp4x4_down<1, 18>(dw.z, s_h_bf2 + m, 8u, hlane, b1);
            dot_fp4x4_down<1, 18>(dw.z >> 16u, s_h_bf2 + m, 10u, hlane, b1);
            dot_fp4x4_down<1, 18>(dw.w, s_h_bf2 + m, 12u, hlane, b1);
            dot_fp4x4_down<1, 18>(dw.w >> 16u, s_h_bf2 + m, 14u, hlane, b1);
            float even_tot = half_warp_reduce_sum(b0[0] * sc.x);
            float odd_tot = half_warp_reduce_sum(b1[0] * sc.y);
            if (hlane == 0u) {
                gpu_slot_out[static_cast<uint64_t>(s_dst_row[m]) * QWEN4_HIDDEN_SIZE + row] =
                    (even_tot + odd_tot) * s_rw[m];
            }
        }
    }
}

} // namespace

extern "C" {

// 24-byte hardware DMA Copy Engine plan entry matching `extern:dma_gather_batch`.
struct DmaBatchEntry {
    uint64_t src_offset;
    uint64_t dst_offset;
    uint64_t num_bytes;
};
static_assert(sizeof(DmaBatchEntry) == 24u, "DmaBatchEntry size mismatch");

// Packed launch struct for `moe_plan_and_publish` (144 B).
struct MoePlanArgs {
    const __nv_bfloat16* x_in;      // [tokens, 2048]
    const int32_t* top_ids;         // [tokens, 8]
    const float* top_weights;       // [tokens, 8]
    const uint64_t* expert_cap;     // [1] live byte_pool bytes (fill: state_capacity)
    const uint32_t* offload_policy; // [2] [frac_q16, promote_min_k] (fill: offload_policy)
    int32_t* cache_slot_owner;      // [max_cache_slots] (fill: cache_slot_owner)
    int32_t* expert_to_slot;        // [num_layers, 256]
    uint64_t* slot_last_used;       // [max_cache_slots]
    uint64_t* lru_clock;            // [2] ([0]=clock, [1]=prev_live_slots+1; 0=uninitialized)
    Qwen4GpuMoePlan* gpu_plan;      // vram_static
    Qwen4CpuMoePlan* mb_cpu_plan;   // host_mapped
    __nv_bfloat16* mb_io_x;         // host_mapped [tokens, 2048]
    uint64_t* mb_cpu_done;          // host_mapped [1]
    uint64_t* mb_cpu_ready;         // host_mapped [1]
    uint64_t* mb_dma_plan;          // host_mapped (ignored when write_dma_plan == 0)
    uint32_t layer;
    uint32_t tokens;
    uint32_t max_cache_slots;
    uint32_t write_dma_plan;
    uint32_t default_frac_q16; // Calibrated OFFLOAD_FRAC_Q16 fallback if offload_policy == nullptr
    uint32_t pad;
};
static_assert(sizeof(MoePlanArgs) == 144u, "MoePlanArgs size mismatch");

// Packed launch struct for `moe_gpu_nvfp4_gate_up` (56 B).
struct MoeGpuGateUpArgs {
    const __nv_bfloat16* x_in;   // [tokens, 2048]
    const uint8_t* expert_cache; // vram_vmm byte_pool
    const float* moe_scale2_dev; // [num_layers, 256, 3]
    const Qwen4GpuMoePlan* plan; // vram_static
    __nv_bfloat16* gpu_inter;    // [QWEN4_MAX_ASSIGN, 512]
    uint32_t layer;
    uint32_t pad;
    uint64_t pad2;
};
static_assert(sizeof(MoeGpuGateUpArgs) == 56u, "MoeGpuGateUpArgs size mismatch");

// Packed launch struct for `moe_gpu_nvfp4_down` (56 B).
struct MoeGpuDownArgs {
    const __nv_bfloat16* gpu_inter; // [QWEN4_MAX_ASSIGN, 512]
    const uint8_t* expert_cache;    // vram_vmm byte_pool
    const float* moe_scale2_dev;    // [num_layers, 256, 3]
    const Qwen4GpuMoePlan* plan;    // vram_static
    float* gpu_slot_out;            // [QWEN4_MAX_ASSIGN, 2048] FP32
    uint32_t layer;
    uint32_t pad;
    uint64_t pad2;
};
static_assert(sizeof(MoeGpuDownArgs) == 56u, "MoeGpuDownArgs size mismatch");

// Packed launch struct for `moe_combine_shared` (64 B).
struct MoeCombineArgs {
    const __nv_bfloat16* x_in;       // [tokens, 2048]
    const __nv_bfloat16* shared_out; // [tokens, 2048]
    const __nv_bfloat16* shared_gw;  // [1, 2048]
    const float* gpu_slot_out;       // [tokens, 8, 2048] FP32
    const float* mb_io_y;            // host_mapped [tokens, 2048] FP32
    const Qwen4GpuMoePlan* gpu_plan; // vram_static
    const Qwen4CpuMoePlan* cpu_plan; // host_mapped
    __nv_bfloat16* block_out;        // [tokens, 2048]
};
static_assert(sizeof(MoeCombineArgs) == 64u, "MoeCombineArgs size mismatch");

// Initialize persistent LRU expert cache metadata (`init` program, `preserve_on_reset: true`).
__global__ void moe_init_cache_tables(int32_t* cache_slot_owner, int32_t* expert_to_slot, uint64_t* slot_last_used,
                                      uint64_t* lru_clock, uint32_t max_cache_slots, uint32_t num_layers) {
    uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < max_cache_slots) {
        cache_slot_owner[idx] = -1;
        slot_last_used[idx] = 0ULL;
    }
    uint32_t total_exp = num_layers * QWEN4_NUM_EXPERTS;
    if (idx < total_exp) {
        expert_to_slot[idx] = -1;
    }
    if (idx == 0u) {
        lru_clock[0] = 1ULL;
        lru_clock[1] = 0ULL;
    }
}

// Router FP32 softmax + parallel 256-thread deterministic top-8 selection + BF16 renorm (`norm_topk_prob = True`).
// Grid: (tokens, 1, 1), Block: (256, 1, 1).
__global__ void moe_router_topk(const float* __restrict__ router_logits, int32_t* __restrict__ top_ids,
                                float* __restrict__ top_weights, uint32_t tokens) {
    __shared__ float s_red[8];
    __shared__ float s_max_v[8];
    __shared__ int32_t s_max_i[8];
    __shared__ float s_top_v[QWEN4_TOP_K];
    __shared__ int32_t s_top_i[QWEN4_TOP_K];
    __shared__ float s_inv_sum;

    uint32_t t = blockIdx.x;
    uint32_t e = threadIdx.x;
    if (t >= tokens) {
        return;
    }
    uint32_t lane = e & 31u;
    uint32_t warp = e >> 5u;

    float val = router_logits[static_cast<uint64_t>(t) * QWEN4_NUM_EXPERTS + e];
    float max_v = block_reduce_max_256(val, s_red);
    float ex = expf(val - max_v);
    float sum_e = block_reduce_sum_256(ex, s_red);
    float p = ex / sum_e;

    // 8 parallel rounds of deterministic argmax (lower expert ID wins exact ties).
#pragma unroll
    for (uint32_t k = 0u; k < QWEN4_TOP_K; ++k) {
        float bv = p;
        int32_t bi = static_cast<int32_t>(e);
        warp_reduce_argmax(bv, bi);
        if (lane == 0u) {
            s_max_v[warp] = bv;
            s_max_i[warp] = bi;
        }
        __syncthreads();
        if (warp == 0u) {
            float wv = (lane < 8u) ? s_max_v[lane] : -2.0f;
            int32_t wi = (lane < 8u) ? s_max_i[lane] : static_cast<int32_t>(QWEN4_NUM_EXPERTS);
            warp_reduce_argmax(wv, wi);
            if (lane == 0u) {
                s_top_v[k] = wv;
                s_top_i[k] = wi;
            }
        }
        __syncthreads();
        if (static_cast<int32_t>(e) == s_top_i[k]) {
            p = -2.0f;
        }
    }

    if (e == 0u) {
        float sum_top = 0.0f;
#pragma unroll
        for (uint32_t k = 0u; k < QWEN4_TOP_K; ++k) {
            sum_top += s_top_v[k];
        }
        s_inv_sum = (sum_top > 0.0f) ? (1.0f / sum_top) : 0.0f;
    }
    __syncthreads();

    if (e < QWEN4_TOP_K) {
        top_ids[static_cast<uint64_t>(t) * QWEN4_TOP_K + e] = s_top_i[e];
        top_weights[static_cast<uint64_t>(t) * QWEN4_TOP_K + e] =
            __bfloat162float(__float2bfloat16(s_top_v[e] * s_inv_sum));
    }
}

} // extern "C"

// Single-block 256-thread parallel LRU ExpertCache planner + GPU/CPU offload split + host_mapped doorbell publish.
// When `FUSED_TOPK` is true (`tokens <= 8`), runs 0-barrier 1-warp/token FP32 softmax + top-8 directly from
// `router_logits`.
template <bool FUSED_TOPK>
__device__ __forceinline__ void moe_plan_and_publish_core(MoePlanArgs a, const float* __restrict__ router_logits) {
    __shared__ uint32_t s_cnt[QWEN4_NUM_EXPERTS];
    __shared__ uint8_t s_layer_experts_active[QWEN4_NUM_EXPERTS];
    __shared__ uint8_t hit_ids[QWEN4_NUM_EXPERTS];
    __shared__ uint32_t hit_slots[QWEN4_NUM_EXPERTS];
    __shared__ uint8_t miss_ids[QWEN4_NUM_EXPERTS];
    __shared__ uint32_t fetch_slots[QWEN4_NUM_EXPERTS];
    __shared__ uint8_t exp_role[QWEN4_NUM_EXPERTS];
    __shared__ uint32_t exp_cursor[QWEN4_NUM_EXPERTS];
    __shared__ uint32_t s_warp_tot[9];
    __shared__ uint64_t s_red_u64[8];
    __shared__ uint32_t s_red_u32[8];
    __shared__ uint64_t s_clk0;
    __shared__ uint32_t s_live_slots;
    __shared__ uint32_t s_shrink_hi;
    __shared__ uint32_t s_empty_cur;
    __shared__ uint32_t s_frac_q16;
    __shared__ uint32_t s_promote_min_k;
    __shared__ uint32_t s_need_cpu;
    __shared__ uint32_t s_any_invalid;
    __shared__ uint32_t s_cand_cnt;
    __shared__ uint32_t s_b_cut;
    __shared__ uint32_t s_below;
    __shared__ uint32_t s_in_cut;
    __shared__ int32_t s_fused_ids[64];
    __shared__ float s_fused_weights[64];

    __shared__ union {
        struct {
            uint64_t cand_ts[512];
            uint32_t cand_slot[512];
            uint32_t hist[256];
            uint32_t hist_pref[256];
        } lru;
        struct {
            uint16_t slice_cnt[32][QWEN4_NUM_EXPERTS];
            uint16_t item_pos[QWEN4_MAX_ASSIGN];
            uint8_t top_ids_smem[QWEN4_MAX_ASSIGN];
        } scat;
    } s_u;

    uint32_t tid = threadIdx.x;
    uint32_t lane = tid & 31u;
    uint32_t warp = tid >> 5u;
    uint32_t total_assigns = a.tokens * QWEN4_TOP_K;
    uint32_t layer_base_gid = a.layer * QWEN4_NUM_EXPERTS;

    s_cnt[tid] = 0u;
    s_layer_experts_active[tid] = 0u;
    exp_role[tid] = 0u;
    exp_cursor[tid] = 0u;
    for (uint32_t i = tid; i < total_assigns; i += 256u) {
        a.gpu_plan->gpu_slot_mask[i] = 0u;
    }
    if (tid == 0u) {
        uint64_t cap_bytes = a.expert_cap[0];
        uint32_t live = static_cast<uint32_t>(cap_bytes / static_cast<uint64_t>(QWEN4_EXPERT_BYTES));
        if (live > a.max_cache_slots) {
            live = a.max_cache_slots;
        }
        uint32_t frac = (a.offload_policy != nullptr) ? a.offload_policy[0] : a.default_frac_q16;
        if (frac > 65536u) {
            frac = 65536u;
        }
        uint32_t promote_min_k = (a.offload_policy != nullptr) ? a.offload_policy[1] : 0u;
        s_live_slots = live;
        s_frac_q16 = frac;
        s_promote_min_k = promote_min_k;
        s_clk0 = a.lru_clock[0];
        uint64_t meta = a.lru_clock[1];
        uint32_t enc_prev = static_cast<uint32_t>(meta & 0xFFFFFFFFULL);
        uint32_t empty_cur = static_cast<uint32_t>(meta >> 32u);
        uint32_t prev_live = (enc_prev == 0u) ? a.max_cache_slots : (enc_prev - 1u);
        if (prev_live > a.max_cache_slots) {
            prev_live = a.max_cache_slots;
        }
        s_shrink_hi = (live < prev_live) ? prev_live : 0u;
        if (enc_prev == 0u) {
            empty_cur = 0u;
        } else if (live < prev_live) {
            if (empty_cur > live) {
                empty_cur = live;
            }
        } else if (live > prev_live) {
            if (empty_cur > prev_live) {
                empty_cur = prev_live;
            }
        }
        s_empty_cur = empty_cur;
    }
    __syncthreads();

    uint32_t live_slots = s_live_slots;
    uint32_t shrink_hi = s_shrink_hi;
    uint32_t empty_cur = s_empty_cur;
    uint32_t frac_q16 = s_frac_q16;
    uint32_t promote_min_k = s_promote_min_k;
    uint64_t clk = s_clk0;

    // 1. Parallel invalidation of any slots above `live_slots` ONLY when VMM tail shrinks (`live_slots < prev_live`).
    if (shrink_hi > live_slots) {
        for (uint32_t s = live_slots + tid; s < shrink_hi; s += 256u) {
            int32_t owner = a.cache_slot_owner[s];
            if (owner >= 0) {
                a.expert_to_slot[owner] = -1;
                a.cache_slot_owner[s] = -1;
                a.slot_last_used[s] = 0ULL;
            }
        }
    }

    // 2. Parallel tally of per-expert token counts in this layer (with optional fused 1-warp/token softmax top-8).
    if constexpr (FUSED_TOPK) {
        if (warp < a.tokens) {
            const float4* row4 =
                reinterpret_cast<const float4*>(router_logits + static_cast<uint64_t>(warp) * QWEN4_NUM_EXPERTS);
            float4 v0 = row4[lane * 2u + 0u];
            float4 v1 = row4[lane * 2u + 1u];
            float vals[8] = {v0.x, v0.y, v0.z, v0.w, v1.x, v1.y, v1.z, v1.w};

            float lmax = fmaxf(fmaxf(fmaxf(vals[0], vals[1]), fmaxf(vals[2], vals[3])),
                               fmaxf(fmaxf(vals[4], vals[5]), fmaxf(vals[6], vals[7])));
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                lmax = fmaxf(lmax, __shfl_xor_sync(0xFFFFFFFFu, lmax, off));
            }

            float lsum = 0.0f;
#pragma unroll
            for (uint32_t i = 0u; i < 8u; ++i) {
                vals[i] = expf(vals[i] - lmax);
                lsum += vals[i];
            }
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                lsum += __shfl_xor_sync(0xFFFFFFFFu, lsum, off);
            }
            float inv_sum_e = 1.0f / lsum;
#pragma unroll
            for (uint32_t i = 0u; i < 8u; ++i) {
                vals[i] *= inv_sum_e;
            }

            int32_t top_i[QWEN4_TOP_K];
            float top_v[QWEN4_TOP_K];
            int32_t base_e = static_cast<int32_t>(lane * 8u);
#pragma unroll
            for (uint32_t k = 0u; k < QWEN4_TOP_K; ++k) {
                float bv = vals[0];
                int32_t bi = base_e;
#pragma unroll
                for (uint32_t i = 1u; i < 8u; ++i) {
                    if (vals[i] > bv) {
                        bv = vals[i];
                        bi = base_e + static_cast<int32_t>(i);
                    }
                }
#pragma unroll
                for (int off = 16; off > 0; off >>= 1) {
                    float ov = __shfl_xor_sync(0xFFFFFFFFu, bv, off);
                    int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, bi, off);
                    if (ov > bv || (ov == bv && oi < bi)) {
                        bv = ov;
                        bi = oi;
                    }
                }
                top_v[k] = bv;
                top_i[k] = bi;
#pragma unroll
                for (uint32_t i = 0u; i < 8u; ++i) {
                    if (bi == base_e + static_cast<int32_t>(i)) {
                        vals[i] = -2.0f;
                    }
                }
            }

            if (lane == 0u) {
                float sum_top =
                    ((top_v[0] + top_v[1]) + (top_v[2] + top_v[3])) + ((top_v[4] + top_v[5]) + (top_v[6] + top_v[7]));
                float inv_top = (sum_top > 0.0f) ? (1.0f / sum_top) : 0.0f;
#pragma unroll
                for (uint32_t k = 0u; k < QWEN4_TOP_K; ++k) {
                    int32_t eid = top_i[k];
                    s_fused_ids[warp * QWEN4_TOP_K + k] = eid;
                    s_fused_weights[warp * QWEN4_TOP_K + k] = __bfloat162float(__float2bfloat16(top_v[k] * inv_top));
                    if (eid >= 0 && eid < static_cast<int32_t>(QWEN4_NUM_EXPERTS)) {
                        atomicAdd(&s_cnt[eid], 1u);
                        s_layer_experts_active[eid] = 1u;
                    }
                }
            }
        }
    } else {
        for (uint32_t i = tid; i < total_assigns; i += 256u) {
            int32_t eid = a.top_ids[i];
            if (eid >= 0 && eid < static_cast<int32_t>(QWEN4_NUM_EXPERTS)) {
                atomicAdd(&s_cnt[eid], 1u);
                s_layer_experts_active[eid] = 1u;
            }
        }
    }
    __syncthreads();

    // 3. Parallel hit/miss classification in exact ascending expert-ID order.
    uint32_t cnt_e = s_cnt[tid];
    int32_t hit_sl = -1;
    uint32_t is_hit = 0u;
    uint32_t is_miss = 0u;
    if (cnt_e > 0u) {
        int32_t gid = static_cast<int32_t>(layer_base_gid + tid);
        int32_t sl = a.expert_to_slot[gid];
        if (sl >= 0 && static_cast<uint32_t>(sl) < live_slots && a.cache_slot_owner[sl] == gid) {
            hit_sl = sl;
            is_hit = 1u;
        } else {
            is_miss = 1u;
        }
    }

    uint32_t n_hits = 0u;
    uint32_t h_idx = block_excl_scan_256(is_hit, s_warp_tot, n_hits);
    if (is_hit != 0u) {
        hit_ids[h_idx] = tid;
        hit_slots[h_idx] = static_cast<uint32_t>(hit_sl);
        a.slot_last_used[hit_sl] = clk + 1ULL + static_cast<uint64_t>(h_idx);
    }

    // Partition misses so high-reuse experts (`cnt >= promote_min_k`) are promoted to GPU first
    // and low-reuse cold misses go to CPU offload first, keeping deterministic ascending expert ID order.
    uint32_t n_miss = 0u;
    if (promote_min_k <= 1u) {
        uint32_t m_idx = block_excl_scan_256(is_miss, s_warp_tot, n_miss);
        if (is_miss != 0u) {
            miss_ids[m_idx] = tid;
        }
    } else {
        uint32_t is_miss_hi = (is_miss != 0u && cnt_e >= promote_min_k) ? 1u : 0u;
        uint32_t is_miss_lo = (is_miss != 0u && cnt_e < promote_min_k) ? 1u : 0u;
        uint32_t n_miss_hi = 0u;
        uint32_t n_miss_lo = 0u;
        uint32_t hi_idx = block_excl_scan_256(is_miss_hi, s_warp_tot, n_miss_hi);
        uint32_t lo_idx = block_excl_scan_256(is_miss_lo, s_warp_tot, n_miss_lo);
        n_miss = n_miss_hi + n_miss_lo;
        if (is_miss_hi != 0u) {
            miss_ids[hi_idx] = tid;
        } else if (is_miss_lo != 0u) {
            miss_ids[n_miss_hi + lo_idx] = tid;
        }
    }
    clk += static_cast<uint64_t>(n_hits);
    __syncthreads();

    // Compute GPU fetch count `q` out of `n_miss` misses (FreeToken anti-starvation floor).
    // Treat both 65535 (runtime VMM policy max u16) and 65536 as 100% GPU promotion.
    uint32_t q = (n_miss * frac_q16) >> 16u;
    if (n_miss > 0u && q == 0u && live_slots > 0u && frac_q16 > 0u) {
        q = 1u;
    }
    if (frac_q16 >= 65535u) {
        q = n_miss;
    }
    uint32_t avail_slots = (live_slots > n_hits) ? (live_slots - n_hits) : 0u;
    if (q > avail_slots) {
        q = avail_slots;
    }

    // 4. Parallel exact LRU victim selection for all `q` misses (0..256) in O(live_slots / 256).
    uint32_t actual_q = 0u;
    uint32_t new_empty_cur = empty_cur;
    if (q > 0u) {
        // Fast ascending empty-slot harvest starting from `empty_cur & ~255u` (O(1) chunk on cold warmup!).
        if (empty_cur < live_slots) {
            for (uint32_t base = empty_cur & ~255u; base < live_slots && actual_q < q; base += 256u) {
                uint32_t s = base + tid;
                uint32_t is_empty = (s < live_slots && a.cache_slot_owner[s] < 0) ? 1u : 0u;
                uint32_t chunk_empty = 0u;
                uint32_t e_off = block_excl_scan_256(is_empty, s_warp_tot, chunk_empty);
                if (is_empty != 0u && actual_q + e_off < q) {
                    fetch_slots[actual_q + e_off] = s;
                }
                actual_q += (actual_q + chunk_empty <= q) ? chunk_empty : (q - actual_q);
            }
            __syncthreads();
            if (actual_q == q) {
                new_empty_cur = fetch_slots[actual_q - 1u] + 1u;
            } else {
                new_empty_cur = live_slots;
            }
        }

        uint32_t need = q - actual_q;
        if (need > 0u) {
            // Barrier-free steady-state scan tracking min/max timestamp + occupied count across all live slots.
            uint64_t loc_min_ts = 0xFFFFFFFFFFFFFFFFULL;
            uint32_t loc_min_sl = 0xFFFFFFFFu;
            uint64_t loc_max_ts = 0ULL;
            uint32_t loc_occ_cnt = 0u;
            for (uint32_t s = tid; s < live_slots; s += 256u) {
                int32_t own = a.cache_slot_owner[s];
                if (own >= 0) {
                    bool active = (own >= static_cast<int32_t>(layer_base_gid) &&
                                   own < static_cast<int32_t>(layer_base_gid + QWEN4_NUM_EXPERTS) &&
                                   s_layer_experts_active[own - static_cast<int32_t>(layer_base_gid)] != 0u);
                    if (!active) {
                        uint64_t ts = a.slot_last_used[s];
                        loc_occ_cnt += 1u;
                        if (ts < loc_min_ts || (ts == loc_min_ts && s < loc_min_sl)) {
                            loc_min_ts = ts;
                            loc_min_sl = s;
                        }
                        if (ts > loc_max_ts) {
                            loc_max_ts = ts;
                        }
                    }
                }
            }
            uint64_t w_min_ts = loc_min_ts;
            uint32_t w_min_sl = loc_min_sl;
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                uint64_t ots = __shfl_down_sync(0xFFFFFFFFu, w_min_ts, off);
                uint32_t osl = __shfl_down_sync(0xFFFFFFFFu, w_min_sl, off);
                if (ots < w_min_ts || (ots == w_min_ts && osl < w_min_sl)) {
                    w_min_ts = ots;
                    w_min_sl = osl;
                }
            }
            if (lane == 0u) {
                s_red_u64[warp] = w_min_ts;
                s_red_u32[warp] = w_min_sl;
            }
            __syncthreads();
            if (warp == 0u) {
                uint64_t bts = (lane < 8u) ? s_red_u64[lane] : 0xFFFFFFFFFFFFFFFFULL;
                uint32_t bsl = (lane < 8u) ? s_red_u32[lane] : 0xFFFFFFFFu;
#pragma unroll
                for (int off = 4; off > 0; off >>= 1) {
                    uint64_t ots = __shfl_down_sync(0xFFFFFFFFu, bts, off);
                    uint32_t osl = __shfl_down_sync(0xFFFFFFFFu, bsl, off);
                    if (ots < bts || (ots == bts && osl < bsl)) {
                        bts = ots;
                        bsl = osl;
                    }
                }
                if (lane == 0u) {
                    s_red_u64[0] = bts;
                    s_red_u32[0] = bsl;
                }
            }
            __syncthreads();
            uint64_t lo_ts = s_red_u64[0];
            uint32_t best_sl = s_red_u32[0];
            __syncthreads();

            uint64_t w_max_ts = loc_max_ts;
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                uint64_t ots = __shfl_down_sync(0xFFFFFFFFu, w_max_ts, off);
                if (ots > w_max_ts) {
                    w_max_ts = ots;
                }
            }
            if (lane == 0u) {
                s_red_u64[warp] = w_max_ts;
            }
            __syncthreads();
            if (warp == 0u) {
                uint64_t bts = (lane < 8u) ? s_red_u64[lane] : 0ULL;
#pragma unroll
                for (int off = 4; off > 0; off >>= 1) {
                    uint64_t ots = __shfl_down_sync(0xFFFFFFFFu, bts, off);
                    if (ots > bts) {
                        bts = ots;
                    }
                }
                if (lane == 0u) {
                    s_red_u64[0] = bts;
                }
            }
            __syncthreads();
            uint64_t hi_ts = s_red_u64[0];
            __syncthreads();

            uint32_t total_occ = 0u;
            (void)block_excl_scan_256(loc_occ_cnt, s_warp_tot, total_occ);

            if (total_occ == 0u || best_sl == 0xFFFFFFFFu) {
                need = 0u;
            } else if (need == 1u) {
                if (tid == 0u) {
                    fetch_slots[actual_q] = best_sl;
                }
                actual_q += 1u;
                need = 0u;
                __syncthreads();
            } else {
                if (need > total_occ) {
                    need = total_occ;
                }
                while (need > 0u) {
                    if (lo_ts >= hi_ts) {
                        for (uint32_t base = 0u; base < live_slots && need > 0u; base += 256u) {
                            uint32_t s = base + tid;
                            uint32_t match = 0u;
                            if (s < live_slots) {
                                int32_t own = a.cache_slot_owner[s];
                                if (own >= 0) {
                                    bool active =
                                        (own >= static_cast<int32_t>(layer_base_gid) &&
                                         own < static_cast<int32_t>(layer_base_gid + QWEN4_NUM_EXPERTS) &&
                                         s_layer_experts_active[own - static_cast<int32_t>(layer_base_gid)] != 0u);
                                    if (!active && a.slot_last_used[s] == lo_ts) {
                                        match = 1u;
                                    }
                                }
                            }
                            uint32_t chunk_m = 0u;
                            uint32_t m_off = block_excl_scan_256(match, s_warp_tot, chunk_m);
                            if (match != 0u && m_off < need) {
                                fetch_slots[actual_q + m_off] = s;
                            }
                            uint32_t take = (chunk_m < need) ? chunk_m : need;
                            actual_q += take;
                            need -= take;
                        }
                        break;
                    }

                    uint64_t span = hi_ts - lo_ts;
                    int msb = 63 - __clzll(span);
                    uint32_t shift = (msb >= 8) ? static_cast<uint32_t>(msb - 7) : 0u;

                    s_u.lru.hist[tid] = 0u;
                    __syncthreads();
                    for (uint32_t s = tid; s < live_slots; s += 256u) {
                        int32_t own = a.cache_slot_owner[s];
                        if (own >= 0) {
                            bool active = (own >= static_cast<int32_t>(layer_base_gid) &&
                                           own < static_cast<int32_t>(layer_base_gid + QWEN4_NUM_EXPERTS) &&
                                           s_layer_experts_active[own - static_cast<int32_t>(layer_base_gid)] != 0u);
                            if (!active) {
                                uint64_t ts = a.slot_last_used[s];
                                if (ts >= lo_ts && ts <= hi_ts) {
                                    uint32_t b = static_cast<uint32_t>((ts - lo_ts) >> shift);
                                    atomicAdd(&s_u.lru.hist[b], 1u);
                                }
                            }
                        }
                    }
                    __syncthreads();

                    uint32_t h_val = s_u.lru.hist[tid];
                    uint32_t hist_tot = 0u;
                    uint32_t h_pref = block_excl_scan_256(h_val, s_warp_tot, hist_tot);
                    s_u.lru.hist_pref[tid] = h_pref;
                    __syncthreads();

                    if (tid == 0u) {
                        uint32_t bc = 255u;
                        for (uint32_t b = 0u; b < 256u; ++b) {
                            if (s_u.lru.hist_pref[b] + s_u.lru.hist[b] >= need) {
                                bc = b;
                                break;
                            }
                        }
                        s_b_cut = bc;
                        s_below = s_u.lru.hist_pref[bc];
                        s_in_cut = s_u.lru.hist[bc];
                        s_cand_cnt = 0u;
                    }
                    __syncthreads();

                    uint32_t b_cut = s_b_cut;
                    uint32_t below = s_below;
                    uint32_t in_cut = s_in_cut;

                    if (below + in_cut <= 512u) {
                        for (uint32_t s = tid; s < live_slots; s += 256u) {
                            int32_t own = a.cache_slot_owner[s];
                            if (own >= 0) {
                                bool active =
                                    (own >= static_cast<int32_t>(layer_base_gid) &&
                                     own < static_cast<int32_t>(layer_base_gid + QWEN4_NUM_EXPERTS) &&
                                     s_layer_experts_active[own - static_cast<int32_t>(layer_base_gid)] != 0u);
                                if (!active) {
                                    uint64_t ts = a.slot_last_used[s];
                                    if (ts >= lo_ts && ts <= hi_ts &&
                                        static_cast<uint32_t>((ts - lo_ts) >> shift) <= b_cut) {
                                        uint32_t pos = atomicAdd(&s_cand_cnt, 1u);
                                        if (pos < 512u) {
                                            s_u.lru.cand_ts[pos] = ts;
                                            s_u.lru.cand_slot[pos] = s;
                                        }
                                    }
                                }
                            }
                        }
                        __syncthreads();
                        uint32_t c_cnt = s_cand_cnt;
                        if (c_cnt > 512u) {
                            c_cnt = 512u;
                        }
                        if (tid >= c_cnt) {
                            s_u.lru.cand_ts[tid] = 0xFFFFFFFFFFFFFFFFULL;
                            s_u.lru.cand_slot[tid] = 0xFFFFFFFFu;
                        }
                        if (tid + 256u >= c_cnt) {
                            s_u.lru.cand_ts[tid + 256u] = 0xFFFFFFFFFFFFFFFFULL;
                            s_u.lru.cand_slot[tid + 256u] = 0xFFFFFFFFu;
                        }
                        __syncthreads();
                        bitonic_sort_512(s_u.lru.cand_ts, s_u.lru.cand_slot, tid);
                        uint32_t take = (c_cnt < need) ? c_cnt : need;
                        if (tid < take) {
                            fetch_slots[actual_q + tid] = s_u.lru.cand_slot[tid];
                        }
                        actual_q += take;
                        need = 0u;
                        __syncthreads();
                    } else {
                        if (below > 0u) {
                            for (uint32_t s = tid; s < live_slots; s += 256u) {
                                int32_t own = a.cache_slot_owner[s];
                                if (own >= 0) {
                                    bool active =
                                        (own >= static_cast<int32_t>(layer_base_gid) &&
                                         own < static_cast<int32_t>(layer_base_gid + QWEN4_NUM_EXPERTS) &&
                                         s_layer_experts_active[own - static_cast<int32_t>(layer_base_gid)] != 0u);
                                    if (!active) {
                                        uint64_t ts = a.slot_last_used[s];
                                        if (ts >= lo_ts && ts <= hi_ts &&
                                            static_cast<uint32_t>((ts - lo_ts) >> shift) < b_cut) {
                                            uint32_t pos = atomicAdd(&s_cand_cnt, 1u);
                                            if (pos < 512u) {
                                                s_u.lru.cand_ts[pos] = ts;
                                                s_u.lru.cand_slot[pos] = s;
                                            }
                                        }
                                    }
                                }
                            }
                            __syncthreads();
                            uint32_t c_cnt = s_cand_cnt;
                            if (c_cnt > 512u) {
                                c_cnt = 512u;
                            }
                            if (tid >= c_cnt) {
                                s_u.lru.cand_ts[tid] = 0xFFFFFFFFFFFFFFFFULL;
                                s_u.lru.cand_slot[tid] = 0xFFFFFFFFu;
                            }
                            if (tid + 256u >= c_cnt) {
                                s_u.lru.cand_ts[tid + 256u] = 0xFFFFFFFFFFFFFFFFULL;
                                s_u.lru.cand_slot[tid + 256u] = 0xFFFFFFFFu;
                            }
                            __syncthreads();
                            bitonic_sort_512(s_u.lru.cand_ts, s_u.lru.cand_slot, tid);
                            uint32_t take = (c_cnt < below) ? c_cnt : below;
                            if (tid < take) {
                                fetch_slots[actual_q + tid] = s_u.lru.cand_slot[tid];
                            }
                            actual_q += take;
                            need -= take;
                            __syncthreads();
                        }
                        uint64_t width = 1ULL << shift;
                        uint64_t off_lo = static_cast<uint64_t>(b_cut) << shift;
                        uint64_t max_off = off_lo + (width - 1ULL);
                        uint64_t new_hi = (max_off < span) ? (lo_ts + max_off) : hi_ts;
                        lo_ts = lo_ts + off_lo;
                        hi_ts = new_hi;
                    }
                }
            }
        }
    }

    __syncthreads();
    // Commit victim evictions and fetch table updates in parallel.
    if (tid < actual_q) {
        uint32_t victim = fetch_slots[tid];
        int32_t old_owner = a.cache_slot_owner[victim];
        if (old_owner >= 0) {
            a.expert_to_slot[old_owner] = -1;
        }
    }
    __syncthreads();
    if (tid < actual_q) {
        uint32_t e = miss_ids[tid];
        uint32_t victim = fetch_slots[tid];
        int32_t gid = static_cast<int32_t>(layer_base_gid + e);
        a.cache_slot_owner[victim] = gid;
        a.expert_to_slot[gid] = static_cast<int32_t>(victim);
        a.slot_last_used[victim] = clk + 1ULL + static_cast<uint64_t>(tid);
        a.gpu_plan->fetch_expert_id[tid] = e;
        a.gpu_plan->fetch_cache_slot[tid] = victim;
        if (a.write_dma_plan != 0u) {
            DmaBatchEntry* entries = reinterpret_cast<DmaBatchEntry*>(a.mb_dma_plan + 1u);
            entries[tid].src_offset = static_cast<uint64_t>(gid) * static_cast<uint64_t>(QWEN4_EXPERT_W_BYTES);
            entries[tid].dst_offset = static_cast<uint64_t>(victim) * static_cast<uint64_t>(QWEN4_EXPERT_BYTES);
            entries[tid].num_bytes = static_cast<uint64_t>(QWEN4_EXPERT_W_BYTES);
        }
    }
    clk += static_cast<uint64_t>(actual_q);
    if (tid == 0u) {
        a.lru_clock[0] = clk;
        a.lru_clock[1] = (static_cast<uint64_t>(new_empty_cur) << 32u) | (static_cast<uint64_t>(live_slots) + 1ULL);
        if (a.write_dma_plan != 0u) {
            a.mb_dma_plan[0] = (1ULL << 32) | static_cast<uint64_t>(actual_q);
        }
    }
    __syncthreads();

    // 5. Parallel construction of GPU and CPU per-expert task descriptors.
    uint32_t gpu_task_cnt = n_hits + actual_q;
    uint32_t cpu_task_cnt = n_miss - actual_q;
    uint32_t g_eid = 0u;
    uint32_t g_slot = 0u;
    uint32_t g_cnt = 0u;
    if (tid < n_hits) {
        g_eid = hit_ids[tid];
        g_slot = hit_slots[tid];
        g_cnt = s_cnt[g_eid];
    } else if (tid < gpu_task_cnt) {
        uint32_t fi = tid - n_hits;
        g_eid = miss_ids[fi];
        g_slot = fetch_slots[fi];
        g_cnt = s_cnt[g_eid];
    }
    uint32_t total_gpu_assigns = 0u;
    uint32_t g_off = block_excl_scan_256(g_cnt, s_warp_tot, total_gpu_assigns);
    if (tid < gpu_task_cnt) {
        exp_role[g_eid] = 1u;
        exp_cursor[g_eid] = g_off;
        a.gpu_plan->tasks[tid].expert_id = g_eid;
        a.gpu_plan->tasks[tid].cache_slot = g_slot;
        a.gpu_plan->tasks[tid].assign_off = g_off;
        a.gpu_plan->tasks[tid].assign_cnt = g_cnt;
    }

    uint32_t c_eid = 0u;
    uint32_t c_cnt = 0u;
    if (tid < cpu_task_cnt) {
        c_eid = miss_ids[actual_q + tid];
        c_cnt = s_cnt[c_eid];
    }
    uint32_t total_cpu_assigns = 0u;
    uint32_t c_off = block_excl_scan_256(c_cnt, s_warp_tot, total_cpu_assigns);
    if (tid < cpu_task_cnt) {
        exp_role[c_eid] = 2u;
        exp_cursor[c_eid] = c_off;
        a.mb_cpu_plan->tasks[tid].expert_id = c_eid;
        a.mb_cpu_plan->tasks[tid].assign_off = c_off;
        a.mb_cpu_plan->tasks[tid].assign_cnt = c_cnt;
        a.mb_cpu_plan->tasks[tid].pad = 0u;
    }

    if (tid == 0u) {
        a.gpu_plan->num_fetch = actual_q;
        a.gpu_plan->num_gpu_experts = gpu_task_cnt;
        a.gpu_plan->tokens = a.tokens;
        a.gpu_plan->layer = a.layer;

        a.mb_cpu_plan->num_cpu_experts = cpu_task_cnt;
        if (cpu_task_cnt > 0u) {
            a.mb_cpu_plan->layer = a.layer;
            a.mb_cpu_plan->tokens = a.tokens;
            a.mb_cpu_plan->total_cpu_assigns = total_cpu_assigns;
        }
        s_need_cpu = (cpu_task_cnt > 0u) ? 1u : 0u;
    }
    __syncthreads();

    // 6. Deterministic ascending-i parallel scatter into GPU and CPU plans.
    if (total_assigns <= 64u) {
        if constexpr (!FUSED_TOPK) {
            if (tid < total_assigns) {
                int32_t eid = a.top_ids[tid];
                s_fused_ids[tid] = (eid >= 0 && eid < static_cast<int32_t>(QWEN4_NUM_EXPERTS)) ? eid : -1;
                s_fused_weights[tid] = a.top_weights[tid];
            }
            __syncthreads();
        }
        if (tid < total_assigns) {
            int32_t eid = s_fused_ids[tid];
            uint32_t role = (eid >= 0) ? exp_role[eid] : 0u;
            if (s_need_cpu != 0u) {
                a.mb_cpu_plan->cpu_slot_mask[tid] = (role == 2u) ? 1u : 0u;
            }
            if (eid >= 0 && role != 0u) {
                uint32_t rank = 0u;
                for (uint32_t j = 0u; j < tid; ++j) {
                    if (s_fused_ids[j] == eid) {
                        rank += 1u;
                    }
                }
                uint32_t pos = exp_cursor[eid] + rank;
                uint32_t tok = tid >> 3u;
                uint32_t k_slot = tid & 7u;
                float rw = s_fused_weights[tid];
                if (role == 1u) {
                    a.gpu_plan->token_idx[pos] = tok;
                    a.gpu_plan->topk_slot[pos] = k_slot;
                    a.gpu_plan->token_weight[pos] = rw;
                    a.gpu_plan->gpu_slot_mask[tid] = 1u;
                } else if (role == 2u) {
                    a.mb_cpu_plan->token_idx[pos] = tok;
                    a.mb_cpu_plan->topk_slot[pos] = k_slot;
                    a.mb_cpu_plan->token_weight[pos] = rw;
                }
            }
        }
    } else if constexpr (!FUSED_TOPK) {
        if (s_need_cpu != 0u) {
            for (uint32_t i = tid; i < total_assigns; i += 256u) {
                a.mb_cpu_plan->cpu_slot_mask[i] = 0u;
            }
        }
#pragma unroll
        for (uint32_t s = 0u; s < 32u; ++s) {
            s_u.scat.slice_cnt[s][tid] = 0u;
        }
        if (tid == 0u) {
            s_any_invalid = 0u;
        }
        __syncthreads();
        for (uint32_t i = tid; i < total_assigns; i += 256u) {
            int32_t eid = a.top_ids[i];
            if (eid >= 0 && eid < static_cast<int32_t>(QWEN4_NUM_EXPERTS)) {
                s_u.scat.top_ids_smem[i] = static_cast<uint8_t>(eid);
            } else {
                s_u.scat.top_ids_smem[i] = 0u;
                s_any_invalid = 1u;
            }
        }
        __syncthreads();
        uint32_t any_inv = s_any_invalid;

        // 32 parallel deterministic slices (4 threads/warp across all 8 warps -> 4x faster scatter on prefill).
        uint32_t slice_len = (total_assigns + 31u) >> 5u;
        if (lane < 4u) {
            uint32_t sid = warp * 4u + lane;
            uint32_t s_lo = sid * slice_len;
            uint32_t s_hi = s_lo + slice_len;
            if (s_hi > total_assigns) {
                s_hi = total_assigns;
            }
            for (uint32_t i = s_lo; i < s_hi; ++i) {
                int32_t eid = (any_inv != 0u) ? a.top_ids[i] : static_cast<int32_t>(s_u.scat.top_ids_smem[i]);
                if (eid >= 0 && eid < static_cast<int32_t>(QWEN4_NUM_EXPERTS)) {
                    s_u.scat.slice_cnt[sid][eid] += 1u;
                }
            }
        }
        __syncthreads();

        {
            uint32_t run = exp_cursor[tid];
#pragma unroll
            for (uint32_t s = 0u; s < 32u; ++s) {
                uint32_t c = s_u.scat.slice_cnt[s][tid];
                s_u.scat.slice_cnt[s][tid] = static_cast<uint16_t>(run);
                run += c;
            }
        }
        __syncthreads();

        if (lane < 4u) {
            uint32_t sid = warp * 4u + lane;
            uint32_t s_lo = sid * slice_len;
            uint32_t s_hi = s_lo + slice_len;
            if (s_hi > total_assigns) {
                s_hi = total_assigns;
            }
            for (uint32_t i = s_lo; i < s_hi; ++i) {
                int32_t eid = (any_inv != 0u) ? a.top_ids[i] : static_cast<int32_t>(s_u.scat.top_ids_smem[i]);
                if (eid >= 0 && eid < static_cast<int32_t>(QWEN4_NUM_EXPERTS)) {
                    s_u.scat.item_pos[i] = s_u.scat.slice_cnt[sid][eid]++;
                }
            }
        }
        __syncthreads();

        for (uint32_t i = tid; i < total_assigns; i += 256u) {
            int32_t eid = (any_inv != 0u) ? a.top_ids[i] : static_cast<int32_t>(s_u.scat.top_ids_smem[i]);
            if (eid < 0 || eid >= static_cast<int32_t>(QWEN4_NUM_EXPERTS)) {
                continue;
            }
            uint32_t role = exp_role[eid];
            uint32_t pos = s_u.scat.item_pos[i];
            uint32_t tok = i >> 3u;
            uint32_t k_slot = i & 7u;
            float rw = a.top_weights[i];
            if (role == 1u) {
                a.gpu_plan->token_idx[pos] = tok;
                a.gpu_plan->topk_slot[pos] = k_slot;
                a.gpu_plan->token_weight[pos] = rw;
                a.gpu_plan->gpu_slot_mask[i] = 1u;
            } else if (role == 2u) {
                a.mb_cpu_plan->token_idx[pos] = tok;
                a.mb_cpu_plan->topk_slot[pos] = k_slot;
                a.mb_cpu_plan->token_weight[pos] = rw;
                a.mb_cpu_plan->cpu_slot_mask[i] = 1u;
            }
        }
    }
    __syncthreads();

    // 7. Copy input activations to host_mapped bridge only when CPU has work.
    if (s_need_cpu != 0u) {
        uint32_t total_u4 = (a.tokens * QWEN4_HIDDEN_SIZE) / 8u; // 8 bf16 = 16 B
        const uint4* src = reinterpret_cast<const uint4*>(a.x_in);
        uint4* dst = reinterpret_cast<uint4*>(a.mb_io_x);
        for (uint32_t i = tid; i < total_u4; i += 256u) {
            dst[i] = src[i];
        }
        __syncthreads();
        if (tid == 0u) {
            *reinterpret_cast<volatile uint64_t*>(a.mb_cpu_done) = 0ULL;
            __threadfence_system();
            uint64_t payload = (static_cast<uint64_t>(a.layer + 1u) << 32) | static_cast<uint64_t>(a.tokens);
            *reinterpret_cast<volatile uint64_t*>(a.mb_cpu_ready) = payload;
        }
    } else if (tid == 0u) {
        *reinterpret_cast<volatile uint64_t*>(a.mb_cpu_done) = 1ULL;
    }
}

extern "C" {

// Single-block 256-thread parallel LRU ExpertCache planner + GPU/CPU offload split + host_mapped doorbell publish.
// Grid: (1, 1, 1), Block: (256, 1, 1).
__global__ void moe_plan_and_publish(MoePlanArgs a) {
    moe_plan_and_publish_core<false>(a, nullptr);
}

// Fused softmax top-8 + LRU ExpertCache planner for decode / spec_decode (`tokens <= 8`).
// Reuses `MoePlanArgs` layout with `top_ids` slot carrying `const float* router_logits` (`top_weights` ignored).
// Grid: (1, 1, 1), Block: (256, 1, 1).
__global__ void moe_topk_plan_and_publish(MoePlanArgs a) {
    if (a.tokens == 0u || a.tokens > 8u) {
        return;
    }
    moe_plan_and_publish_core<true>(a, reinterpret_cast<const float*>(a.top_ids));
}

// Ring hardware DMA Copy Engine worker doorbell (`dma` topology only).
// Grid: (1, 1, 1), Block: (1, 1, 1).
__global__ void moe_trigger_dma(const Qwen4GpuMoePlan* gpu_plan, uint64_t* mb_dma_done, uint64_t* mb_dma_ready,
                                uint32_t layer) {
    uint32_t q = gpu_plan->num_fetch;
    *reinterpret_cast<volatile uint64_t*>(mb_dma_done) = 0ULL;
    __threadfence_system();
    if (q == 0u) {
        *reinterpret_cast<volatile uint64_t*>(mb_dma_done) = 1ULL;
    } else {
        uint64_t payload = (static_cast<uint64_t>(layer + 1u) << 32) | static_cast<uint64_t>(q);
        *reinterpret_cast<volatile uint64_t*>(mb_dma_ready) = payload;
    }
}

// UVA non-allocating PCIe gather of promoted experts (U8 weights + FP8 scales) from `host_pinned` into `expert_cache`.
// Grid: (64, 1, 1), Block: (256, 1, 1).
__global__ void moe_uva_gather_experts(const uint8_t* __restrict__ host_weights,
                                       const uint8_t* __restrict__ host_scales, uint8_t* __restrict__ expert_cache,
                                       const Qwen4GpuMoePlan* __restrict__ plan, uint32_t layer) {
    uint32_t q = plan->num_fetch;
    if (q == 0u) {
        return;
    }
    constexpr uint32_t kU4W = QWEN4_EXPERT_W_BYTES / 16u; // 98,304 uint4s
    constexpr uint32_t kU4S = QWEN4_EXPERT_S_BYTES / 16u; // 12,288 uint4s
    uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t stride = gridDim.x * blockDim.x;
    uint64_t layer_base_gid = static_cast<uint64_t>(layer) * QWEN4_NUM_EXPERTS;

    for (uint32_t f_idx = 0u; f_idx < q; ++f_idx) {
        uint32_t eid = plan->fetch_expert_id[f_idx];
        uint32_t slot = plan->fetch_cache_slot[f_idx];
        const uint4* src_w = reinterpret_cast<const uint4*>(
            host_weights + (layer_base_gid + eid) * static_cast<uint64_t>(QWEN4_EXPERT_W_BYTES));
        const uint4* src_s = reinterpret_cast<const uint4*>(
            host_scales + (layer_base_gid + eid) * static_cast<uint64_t>(QWEN4_EXPERT_S_BYTES));
        uint4* dst_w = reinterpret_cast<uint4*>(expert_cache + static_cast<uint64_t>(slot) *
                                                                   static_cast<uint64_t>(QWEN4_EXPERT_BYTES));
        uint4* dst_s = dst_w + kU4W;
        uint32_t off = tid;
        for (; off + stride < kU4W; off += stride * 2u) {
            uint4 v0 = ld_global_noalloc_u4(src_w + off);
            uint4 v1 = ld_global_noalloc_u4(src_w + off + stride);
            st_global_wt_u4(dst_w + off, v0);
            st_global_wt_u4(dst_w + off + stride, v1);
        }
        if (off < kU4W) {
            st_global_wt_u4(dst_w + off, ld_global_noalloc_u4(src_w + off));
        }
        for (uint32_t so = tid; so < kU4S; so += stride) {
            st_global_wt_u4(dst_s + so, ld_global_noalloc_u4(src_s + so));
        }
    }
}

// UVA non-allocating PCIe gather of FP8 scales only (`dma` topology after hardware DMA copies U8 weights).
// Grid: (32, 1, 1), Block: (256, 1, 1).
__global__ void moe_uva_gather_scales(const uint8_t* __restrict__ host_scales, uint8_t* __restrict__ expert_cache,
                                      const Qwen4GpuMoePlan* __restrict__ plan, uint32_t layer) {
    uint32_t q = plan->num_fetch;
    if (q == 0u) {
        return;
    }
    constexpr uint32_t kU4S = QWEN4_EXPERT_S_BYTES / 16u; // 12,288 uint4s
    uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t stride = gridDim.x * blockDim.x;
    uint64_t layer_base_gid = static_cast<uint64_t>(layer) * QWEN4_NUM_EXPERTS;

    for (uint32_t f_idx = 0u; f_idx < q; ++f_idx) {
        uint32_t eid = plan->fetch_expert_id[f_idx];
        uint32_t slot = plan->fetch_cache_slot[f_idx];
        const uint4* src_s = reinterpret_cast<const uint4*>(
            host_scales + (layer_base_gid + eid) * static_cast<uint64_t>(QWEN4_EXPERT_S_BYTES));
        uint4* dst_s = reinterpret_cast<uint4*>(
            expert_cache + static_cast<uint64_t>(slot) * static_cast<uint64_t>(QWEN4_EXPERT_BYTES) +
            static_cast<uint64_t>(QWEN4_EXPERT_W_BYTES));
        for (uint32_t so = tid; so < kU4S; so += stride) {
            st_global_wt_u4(dst_s + so, ld_global_noalloc_u4(src_s + so));
        }
    }
}

// Expert-grouped persistent GPU NVFP4 Gate+Up+SiLU*Up over all GPU-assigned experts in `expert_cache`.
// Two tailored fast paths:
//   - Path 1 (`cnt <= 8`, or tail `rem <= 4`): 0-conflict lane-interleaved SMEM (stride 34) + 2-row pipelined loads.
//   - Path 2 (`cnt >= 9`, BM=16, BN=64): cp.async double-buffered A + ldmatrix.x4 + 100% coalesced 128b scale loads +
//     software-pipelined weights + interleaved BF16 Tensor Core `mma.sync.aligned.m16n8k16`.
// Grid: (128, 1, 1), Block: (256, 1, 1).
__global__ void moe_gpu_nvfp4_gate_up(MoeGpuGateUpArgs a) {
    __shared__ uint32_t s_task_unit_off[QWEN4_NUM_EXPERTS + 1u];
    __shared__ uint32_t s_warp_tot[9];
    __shared__ uint32_t s_tok_idx[16];
    __shared__ alignas(16) union {
        uint32_t x_bf2[4][32][34];   // 17,408 B (Path 1: 0 store AND 0 read bank conflicts)
        uint16_t a_bf16[2][16][264]; // 16,896 B (Path 2: double-buffered K=256 tile, 0 bank conflicts)
    } s_buf;

    uint32_t num_exp = a.plan->num_gpu_experts;
    if (num_exp == 0u) {
        return;
    }

    uint32_t tid = threadIdx.x;
    uint32_t warp = tid >> 5u;
    uint32_t lane = tid & 31u;
    uint32_t group_id = lane >> 2u;
    uint32_t tid_in_grp = lane & 3u;

    uint32_t p1_n_tile = (num_exp <= 8u) ? 16u : 32u;
    uint32_t p1_n_tiles = QWEN4_MOE_INTER / p1_n_tile; // 32 or 16
    constexpr uint32_t kP2NTile = 64u;
    constexpr uint32_t kP2NTiles = QWEN4_MOE_INTER / kP2NTile; // 8

    uint32_t my_units = 0u;
    if (tid < num_exp) {
        uint32_t n_p2 = 0u;
        uint32_t n_p1 = 0u;
        moe_split_tiles(a.plan->tasks[tid].assign_cnt, n_p2, n_p1);
        my_units = n_p2 * kP2NTiles + n_p1 * p1_n_tiles;
    }
    uint32_t total_units = 0u;
    uint32_t u_off = block_excl_scan_256(my_units, s_warp_tot, total_units);
    if (tid < num_exp) {
        s_task_unit_off[tid] = u_off;
    }
    if (tid == 0u) {
        s_task_unit_off[num_exp] = total_units;
    }
    __syncthreads();

    const float* layer_s2 = a.moe_scale2_dev + static_cast<uint64_t>(a.layer) * QWEN4_NUM_EXPERTS * 3u;
    uint32_t q_sel = tid_in_grp | ((tid_in_grp + 4u) << 4u);
    uint32_t ldsm_row = lane & 15u;
    uint32_t ldsm_col_off = (lane >> 4u) * 8u;

    for (uint32_t unit = blockIdx.x; unit < total_units; unit += gridDim.x) {
        uint32_t lo = 0u;
        uint32_t hi = num_exp;
        while (lo + 1u < hi) {
            uint32_t mid = (lo + hi) >> 1u;
            if (s_task_unit_off[mid] <= unit) {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        uint32_t task_idx = lo;
        uint32_t local_u = unit - s_task_unit_off[task_idx];
        const Qwen4GpuExpertTask tk = a.plan->tasks[task_idx];

        const uint8_t* exp_ptr =
            a.expert_cache + static_cast<uint64_t>(tk.cache_slot) * static_cast<uint64_t>(QWEN4_EXPERT_BYTES);
        const uint8_t* gate_w = exp_ptr + QWEN4_OFF_GATE_W;
        const uint8_t* gate_s = exp_ptr + QWEN4_OFF_GATE_S;
        const uint8_t* up_w = exp_ptr + QWEN4_OFF_UP_W;
        const uint8_t* up_s = exp_ptr + QWEN4_OFF_UP_S;
        float s2_g = layer_s2[static_cast<uint64_t>(tk.expert_id) * 3u + 0u];
        float s2_u = layer_s2[static_cast<uint64_t>(tk.expert_id) * 3u + 1u];

        uint32_t n_p2 = 0u;
        uint32_t n_p1 = 0u;
        moe_split_tiles(tk.assign_cnt, n_p2, n_p1);
        uint32_t p2_units = n_p2 * kP2NTiles;

        if (local_u < p2_units) {
            // ---------------- Path 2: Software-pipelined BF16 Tensor Core MMA (BM=16, BN=64, BK=256) ----------------
            uint32_t m_tile = local_u / kP2NTiles;
            uint32_t n_tile = local_u % kP2NTiles;
            uint32_t m_off = m_tile * 16u;
            uint32_t m_cnt = tk.assign_cnt - m_off;
            if (m_cnt > 16u) {
                m_cnt = 16u;
            }
            uint32_t assign_base = tk.assign_off + m_off;
            uint32_t r_base = n_tile * kP2NTile + warp * 8u;

            if (tid < m_cnt) {
                s_tok_idx[tid] = a.plan->token_idx[assign_base + tid];
            }
            __syncthreads();

            // Each warp loads 2 rows (warp and warp+8) x 32 uint4 (256 BF16) = 100% coalesced 512B/row!
            uint32_t ld_r0 = warp;
            uint32_t ld_r1 = warp + 8u;
            const uint4* my_x0 = (ld_r0 < m_cnt)
                                     ? reinterpret_cast<const uint4*>(a.x_in + static_cast<uint64_t>(s_tok_idx[ld_r0]) *
                                                                                   QWEN4_HIDDEN_SIZE)
                                     : nullptr;
            const uint4* my_x1 = (ld_r1 < m_cnt)
                                     ? reinterpret_cast<const uint4*>(a.x_in + static_cast<uint64_t>(s_tok_idx[ld_r1]) *
                                                                                   QWEN4_HIDDEN_SIZE)
                                     : nullptr;

            // Stage kc=0 activation tile [16, 256] via cp.async; zero padded rows once in both buffers.
            if (my_x0 != nullptr) {
                cp_async_cg_16(&s_buf.a_bf16[0][ld_r0][lane * 8u], my_x0 + lane);
            } else {
                uint4 z = {0u, 0u, 0u, 0u};
                reinterpret_cast<uint4*>(s_buf.a_bf16[0][ld_r0])[lane] = z;
                reinterpret_cast<uint4*>(s_buf.a_bf16[1][ld_r0])[lane] = z;
            }
            if (my_x1 != nullptr) {
                cp_async_cg_16(&s_buf.a_bf16[0][ld_r1][lane * 8u], my_x1 + lane);
            } else {
                uint4 z = {0u, 0u, 0u, 0u};
                reinterpret_cast<uint4*>(s_buf.a_bf16[0][ld_r1])[lane] = z;
                reinterpret_cast<uint4*>(s_buf.a_bf16[1][ld_r1])[lane] = z;
            }
            cp_async_commit();

            uint32_t my_row = r_base + group_id;
            const uint4* gw_row_u4 = reinterpret_cast<const uint4*>(gate_w + static_cast<uint64_t>(my_row) * 1024u);
            const uint4* uw_row_u4 = reinterpret_cast<const uint4*>(up_w + static_cast<uint64_t>(my_row) * 1024u);
            const uint4* gs_row_u4 = reinterpret_cast<const uint4*>(gate_s + static_cast<uint64_t>(my_row) * 128u);
            const uint4* us_row_u4 = reinterpret_cast<const uint4*>(up_s + static_cast<uint64_t>(my_row) * 128u);

            // Load ALL 128 B of gate_s & up_s per row ONCE via 100% coalesced 128b loads (32/32 B/sector!).
            uint4 gs_lo = gs_row_u4[tid_in_grp];
            uint4 gs_hi = gs_row_u4[4u + tid_in_grp];
            uint4 us_lo = us_row_u4[tid_in_grp];
            uint4 us_hi = us_row_u4[4u + tid_in_grp];

            // Prefetch kc=0 weights (K=0..255 -> 2 uint4/thread for gate & 2 uint4/thread for up).
            uint4 gw0_c = gw_row_u4[tid_in_grp];
            uint4 uw0_c = uw_row_u4[tid_in_grp];
            uint4 gw1_c = gw_row_u4[4u + tid_in_grp];
            uint4 uw1_c = uw_row_u4[4u + tid_in_grp];

            cp_async_wait_all();
            __syncthreads();

            float g0 = 0.0f, g1 = 0.0f, g2 = 0.0f, g3 = 0.0f;
            float u0 = 0.0f, u1 = 0.0f, u2 = 0.0f, u3 = 0.0f;

#pragma unroll 1
            for (uint32_t kc = 0u; kc < 8u; ++kc) {
                uint32_t cur = kc & 1u;
                uint32_t nxt = cur ^ 1u;

                // Prefetch kc+1 weights (16 KB/SM in flight!) + async-copy kc+1 activations BEFORE computing kc.
                uint4 gw0_n, uw0_n, gw1_n, uw1_n;
                if (kc + 1u < 8u) {
                    uint32_t x_off = (kc + 1u) * 32u + lane;
                    if (my_x0 != nullptr) {
                        cp_async_cg_16(&s_buf.a_bf16[nxt][ld_r0][lane * 8u], my_x0 + x_off);
                    }
                    if (my_x1 != nullptr) {
                        cp_async_cg_16(&s_buf.a_bf16[nxt][ld_r1][lane * 8u], my_x1 + x_off);
                    }
                    cp_async_commit();
                    uint32_t w_off = (kc + 1u) * 8u + tid_in_grp;
                    gw0_n = gw_row_u4[w_off];
                    uw0_n = uw_row_u4[w_off];
                    gw1_n = gw_row_u4[w_off + 4u];
                    uw1_n = uw_row_u4[w_off + 4u];
                }

                // kc maps 1-to-1 to a single uint4 scale vector on lane `sc_owner = kc & 3`.
                uint32_t sc_owner = kc & 3u;
                uint4 g_vec = (kc < 4u) ? gs_lo : gs_hi;
                uint4 u_vec = (kc < 4u) ? us_lo : us_hi;
                uint32_t ev_lane = (tid_in_grp << 3u) | sc_owner;
                uint32_t od_lane = (tid_in_grp << 3u) | 4u | sc_owner;

                // Process 2 sub-halves of K=128 (h=0 -> K 0..127, h=1 -> K 128..255).
#pragma unroll
                for (uint32_t h = 0u; h < 2u; ++h) {
                    uint4 gw_h = (h == 0u) ? gw0_c : gw1_c;
                    uint4 uw_h = (h == 0u) ? uw0_c : uw1_c;
                    uint32_t g_w0 = (h == 0u) ? g_vec.x : g_vec.z;
                    uint32_t g_w1 = (h == 0u) ? g_vec.y : g_vec.w;
                    uint32_t u_w0 = (h == 0u) ? u_vec.x : u_vec.z;
                    uint32_t u_w1 = (h == 0u) ? u_vec.y : u_vec.w;

                    uint32_t ge0 = __shfl_sync(0xFFFFFFFFu, g_w0, ev_lane);
                    uint32_t ge1 = __shfl_sync(0xFFFFFFFFu, g_w1, ev_lane);
                    uint32_t go0 = __shfl_sync(0xFFFFFFFFu, g_w0, od_lane);
                    uint32_t go1 = __shfl_sync(0xFFFFFFFFu, g_w1, od_lane);
                    uint32_t ue0 = __shfl_sync(0xFFFFFFFFu, u_w0, ev_lane);
                    uint32_t ue1 = __shfl_sync(0xFFFFFFFFu, u_w1, ev_lane);
                    uint32_t uo0 = __shfl_sync(0xFFFFFFFFu, u_w0, od_lane);
                    uint32_t uo1 = __shfl_sync(0xFFFFFFFFu, u_w1, od_lane);

                    uint32_t h_col_base = h * 128u;
#pragma unroll
                    for (uint32_t g = 0u; g < 8u; ++g) {
                        uint32_t src_t = g >> 1u;
                        uint32_t src_lane = (group_id << 2u) | src_t;
                        uint32_t a0, a1, a2, a3;
                        ldmatrix_x4_b16(a0, a1, a2, a3,
                                        &s_buf.a_bf16[cur][ldsm_row][h_col_base + g * 16u + ldsm_col_off]);

                        uint32_t g_rlo = ((g & 1u) == 0u) ? gw_h.x : gw_h.z;
                        uint32_t g_rhi = ((g & 1u) == 0u) ? gw_h.y : gw_h.w;
                        uint32_t u_rlo = ((g & 1u) == 0u) ? uw_h.x : uw_h.z;
                        uint32_t u_rhi = ((g & 1u) == 0u) ? uw_h.y : uw_h.w;

                        uint32_t glo = __shfl_sync(0xFFFFFFFFu, g_rlo, src_lane);
                        uint32_t ghi = __shfl_sync(0xFFFFFFFFu, g_rhi, src_lane);
                        uint32_t ulo = __shfl_sync(0xFFFFFFFFu, u_rlo, src_lane);
                        uint32_t uhi = __shfl_sync(0xFFFFFFFFu, u_rhi, src_lane);

                        uint32_t gq16 = prmt_b32(glo, ghi, q_sel);
                        uint32_t uq16 = prmt_b32(ulo, uhi, q_sel);
                        uint32_t gb0, gb1, ub0, ub1;
                        unpack_fp4x4_to_bf16x2(gq16, gb0, gb1);
                        unpack_fp4x4_to_bf16x2(uq16, ub0, ub1);

                        uint32_t sc_sel = (g & 3u) | (((g & 3u) + 4u) << 4u);
                        uint16_t g_sc_raw =
                            static_cast<uint16_t>(prmt_b32((g < 4u) ? ge0 : ge1, (g < 4u) ? go0 : go1, sc_sel));
                        uint16_t u_sc_raw =
                            static_cast<uint16_t>(prmt_b32((g < 4u) ? ue0 : ue1, (g < 4u) ? uo0 : uo1, sc_sel));
                        float2 g_sc = fp8x2_to_f32x2(g_sc_raw);
                        float2 u_sc = fp8x2_to_f32x2(u_sc_raw);

                        float tg0, tg1, tg2, tg3;
                        float tu0, tu1, tu2, tu3;
                        mma_m16n8k16_bf16_zero(tg0, tg1, tg2, tg3, a0, a1, a2, a3, gb0, gb1);
                        mma_m16n8k16_bf16_zero(tu0, tu1, tu2, tu3, a0, a1, a2, a3, ub0, ub1);

                        g0 = fmaf(tg0, g_sc.x, g0);
                        g1 = fmaf(tg1, g_sc.y, g1);
                        g2 = fmaf(tg2, g_sc.x, g2);
                        g3 = fmaf(tg3, g_sc.y, g3);
                        u0 = fmaf(tu0, u_sc.x, u0);
                        u1 = fmaf(tu1, u_sc.y, u1);
                        u2 = fmaf(tu2, u_sc.x, u2);
                        u3 = fmaf(tu3, u_sc.y, u3);
                    }
                }

                if (kc + 1u < 8u) {
                    cp_async_wait_all();
                    __syncthreads();
                    gw0_c = gw0_n;
                    uw0_c = uw0_n;
                    gw1_c = gw1_n;
                    uw1_c = uw1_n;
                }
            }

            uint32_t col = r_base + tid_in_grp * 2u;
            if (group_id < m_cnt) {
                float h0 = silu_dev(g0 * s2_g) * (u0 * s2_u);
                float h1 = silu_dev(g1 * s2_g) * (u1 * s2_u);
                *reinterpret_cast<__nv_bfloat162*>(
                    a.gpu_inter + static_cast<uint64_t>(assign_base + group_id) * QWEN4_MOE_INTER + col) =
                    __floats2bfloat162_rn(h0, h1);
            }
            if (group_id + 8u < m_cnt) {
                float h2 = silu_dev(g2 * s2_g) * (u2 * s2_u);
                float h3 = silu_dev(g3 * s2_g) * (u3 * s2_u);
                *reinterpret_cast<__nv_bfloat162*>(
                    a.gpu_inter + static_cast<uint64_t>(assign_base + group_id + 8u) * QWEN4_MOE_INTER + col) =
                    __floats2bfloat162_rn(h2, h3);
            }
            __syncthreads();
        } else {
            // ---------------- Path 1: Low-M VRAM-saturating GEMV (m_cnt in 1..4) ----------------
            uint32_t p1_local = local_u - p2_units;
            uint32_t p1_m_tile = p1_local / p1_n_tiles;
            uint32_t n_tile = p1_local % p1_n_tiles;
            uint32_t r_base = n_tile * p1_n_tile;
            uint32_t m_off = n_p2 * 16u + p1_m_tile * 4u;
            uint32_t m_cnt = tk.assign_cnt - m_off;
            if (m_cnt > 4u) {
                m_cnt = 4u;
            }
            uint32_t assign_base = tk.assign_off + m_off;

            // Load m_cnt activations (each 2048 bf16 = 256 uint4) into 0-conflict stride-34 s_buf.x_bf2.
            uint32_t g_half = tid >> 7u;
            uint32_t in_half = tid & 127u;
            uint32_t dst_lane = in_half >> 2u;
            uint32_t dst_q = in_half & 3u;
            uint32_t j_base = g_half * 16u + dst_q * 4u;
            for (uint32_t m = 0u; m < m_cnt; ++m) {
                uint32_t tok = a.plan->token_idx[assign_base + m];
                const uint4* xr =
                    reinterpret_cast<const uint4*>(a.x_in + static_cast<uint64_t>(tok) * QWEN4_HIDDEN_SIZE);
                uint4 v = xr[tid];
                s_buf.x_bf2[m][j_base + 0u][dst_lane] = v.x;
                s_buf.x_bf2[m][j_base + 1u][dst_lane] = v.y;
                s_buf.x_bf2[m][j_base + 2u][dst_lane] = v.z;
                s_buf.x_bf2[m][j_base + 3u][dst_lane] = v.w;
            }
            __syncthreads();

            if (m_cnt == 1u) {
                gate_up_gemv_rows<1>(s_buf.x_bf2, gate_w, gate_s, up_w, up_s, s2_g, s2_u, r_base, p1_n_tile,
                                     assign_base, warp, lane, a.gpu_inter);
            } else if (m_cnt == 2u) {
                gate_up_gemv_rows<2>(s_buf.x_bf2, gate_w, gate_s, up_w, up_s, s2_g, s2_u, r_base, p1_n_tile,
                                     assign_base, warp, lane, a.gpu_inter);
            } else if (m_cnt == 3u) {
                gate_up_gemv_rows<3>(s_buf.x_bf2, gate_w, gate_s, up_w, up_s, s2_g, s2_u, r_base, p1_n_tile,
                                     assign_base, warp, lane, a.gpu_inter);
            } else {
                gate_up_gemv_rows<4>(s_buf.x_bf2, gate_w, gate_s, up_w, up_s, s2_g, s2_u, r_base, p1_n_tile,
                                     assign_base, warp, lane, a.gpu_inter);
            }
            __syncthreads();
        }
    }
}

// Expert-grouped persistent GPU NVFP4 Down projection weighted by routing weight into `gpu_slot_out[tok*8 + k, 2048]`.
// Two tailored fast paths:
//   - Path 1 (`cnt <= 8`, or tail `rem <= 4`): 16 half-warps/block, 2-row pipelined 128b loads, 0-conflict SMEM.
//   - Path 2 (`cnt >= 9`, BM=16, BN=128): full K=512 in SMEM (1 barrier), ldmatrix.x4, 100% coalesced 32B scale loads,
//     software-pipelined 2x m16n8k16 BF16 Tensor Core tiles/warp.
// Grid: (128, 1, 1), Block: (256, 1, 1).
__global__ void moe_gpu_nvfp4_down(MoeGpuDownArgs a) {
    __shared__ uint32_t s_task_unit_off[QWEN4_NUM_EXPERTS + 1u];
    __shared__ uint32_t s_warp_tot[9];
    __shared__ uint32_t s_dst_row[16];
    __shared__ float s_rw[16];
    __shared__ alignas(16) union {
        uint32_t h_bf2[4][16][18]; // 4,608 B  (Path 1: 0 store AND 0 read bank conflicts)
        uint16_t a_bf16[16][520];  // 16,640 B (Path 2: full K=512 tile, stride 260 u32 -> 0 bank conflicts)
    } s_buf;

    uint32_t num_exp = a.plan->num_gpu_experts;
    if (num_exp == 0u) {
        return;
    }

    uint32_t tid = threadIdx.x;
    uint32_t warp = tid >> 5u;
    uint32_t lane = tid & 31u;
    uint32_t half_warp = tid >> 4u;
    uint32_t hlane = tid & 15u;
    uint32_t group_id = lane >> 2u;
    uint32_t tid_in_grp = lane & 3u;

    uint32_t p1_n_tile = (num_exp <= 8u) ? 64u : 128u;
    uint32_t p1_n_tiles = QWEN4_HIDDEN_SIZE / p1_n_tile; // 32 or 16
    constexpr uint32_t kP2NTile = 128u;
    constexpr uint32_t kP2NTiles = QWEN4_HIDDEN_SIZE / kP2NTile; // 16

    uint32_t my_units = 0u;
    if (tid < num_exp) {
        uint32_t n_p2 = 0u;
        uint32_t n_p1 = 0u;
        moe_split_tiles(a.plan->tasks[tid].assign_cnt, n_p2, n_p1);
        my_units = n_p2 * kP2NTiles + n_p1 * p1_n_tiles;
    }
    uint32_t total_units = 0u;
    uint32_t u_off = block_excl_scan_256(my_units, s_warp_tot, total_units);
    if (tid < num_exp) {
        s_task_unit_off[tid] = u_off;
    }
    if (tid == 0u) {
        s_task_unit_off[num_exp] = total_units;
    }
    __syncthreads();

    const float* layer_s2 = a.moe_scale2_dev + static_cast<uint64_t>(a.layer) * QWEN4_NUM_EXPERTS * 3u;
    uint32_t q_sel = tid_in_grp | ((tid_in_grp + 4u) << 4u);
    uint32_t ldsm_row = lane & 15u;
    uint32_t ldsm_col_off = (lane >> 4u) * 8u;

    for (uint32_t unit = blockIdx.x; unit < total_units; unit += gridDim.x) {
        uint32_t lo = 0u;
        uint32_t hi = num_exp;
        while (lo + 1u < hi) {
            uint32_t mid = (lo + hi) >> 1u;
            if (s_task_unit_off[mid] <= unit) {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        uint32_t task_idx = lo;
        uint32_t local_u = unit - s_task_unit_off[task_idx];
        const Qwen4GpuExpertTask tk = a.plan->tasks[task_idx];

        const uint8_t* exp_ptr =
            a.expert_cache + static_cast<uint64_t>(tk.cache_slot) * static_cast<uint64_t>(QWEN4_EXPERT_BYTES);
        const uint8_t* down_w = exp_ptr + QWEN4_OFF_DOWN_W;
        const uint8_t* down_s = exp_ptr + QWEN4_OFF_DOWN_S;
        float s2_d = layer_s2[static_cast<uint64_t>(tk.expert_id) * 3u + 2u];

        uint32_t n_p2 = 0u;
        uint32_t n_p1 = 0u;
        moe_split_tiles(tk.assign_cnt, n_p2, n_p1);
        uint32_t p2_units = n_p2 * kP2NTiles;

        if (local_u < p2_units) {
            // ---------------- Path 2: BF16 Tensor Core MMA (BM=16, BN=128, full K=512 in SMEM) ----------------
            uint32_t m_tile = local_u / kP2NTiles;
            uint32_t n_tile = local_u % kP2NTiles;
            uint32_t m_off = m_tile * 16u;
            uint32_t m_cnt = tk.assign_cnt - m_off;
            if (m_cnt > 16u) {
                m_cnt = 16u;
            }
            uint32_t assign_base = tk.assign_off + m_off;
            uint32_t r_base = n_tile * kP2NTile + warp * 16u;

            if (tid < m_cnt) {
                uint32_t ai = assign_base + tid;
                s_dst_row[tid] = a.plan->token_idx[ai] * QWEN4_TOP_K + a.plan->topk_slot[ai];
                s_rw[tid] = a.plan->token_weight[ai] * s2_d;
            }

            // Load full [16, 512] BF16 activation tile into s_buf.a_bf16 via cp.async (4 uint4/thread).
#pragma unroll
            for (uint32_t step = 0u; step < 4u; ++step) {
                uint32_t idx = tid + step * 256u;
                uint32_t row = idx >> 6u;    // 0..15
                uint32_t col_u4 = idx & 63u; // 0..63
                if (row < m_cnt) {
                    const uint4* hr = reinterpret_cast<const uint4*>(
                        a.gpu_inter + static_cast<uint64_t>(assign_base + row) * QWEN4_MOE_INTER);
                    cp_async_cg_16(&s_buf.a_bf16[row][col_u4 * 8u], hr + col_u4);
                } else {
                    reinterpret_cast<uint4*>(s_buf.a_bf16[row])[col_u4] = make_uint4(0u, 0u, 0u, 0u);
                }
            }
            cp_async_commit();

            uint32_t row_a = r_base + group_id;
            uint32_t row_b = r_base + 8u + group_id;
            const uint4* dwa_row = reinterpret_cast<const uint4*>(down_w + static_cast<uint64_t>(row_a) * 256u);
            const uint4* dwb_row = reinterpret_cast<const uint4*>(down_w + static_cast<uint64_t>(row_b) * 256u);
            const uint2* dsa_row = reinterpret_cast<const uint2*>(down_s + static_cast<uint64_t>(row_a) * 32u);
            const uint2* dsb_row = reinterpret_cast<const uint2*>(down_s + static_cast<uint64_t>(row_b) * 32u);

            // Load ALL 32 B of down_s per row ONCE via 100% coalesced 64-bit loads (4 * 8B = 32/32 B/sector!).
            uint2 dsa_all = dsa_row[tid_in_grp];
            uint2 dsb_all = dsb_row[tid_in_grp];

            // Prefetch kc=0 weights while cp.async & barrier complete.
            uint4 dwa_cur = dwa_row[tid_in_grp];
            uint4 dwb_cur = dwb_row[tid_in_grp];

            cp_async_wait_all();
            __syncthreads();

            float da0 = 0.0f, da1 = 0.0f, da2 = 0.0f, da3 = 0.0f;
            float db0 = 0.0f, db1 = 0.0f, db2 = 0.0f, db3 = 0.0f;

#pragma unroll 1
            for (uint32_t kc = 0u; kc < 4u; ++kc) {
                uint4 dwa_nxt, dwb_nxt;
                if (kc + 1u < 4u) {
                    dwa_nxt = dwa_row[(kc + 1u) * 4u + tid_in_grp];
                    dwb_nxt = dwb_row[(kc + 1u) * 4u + tid_in_grp];
                }

                uint32_t ev_lane = (tid_in_grp << 3u) | kc;
                uint32_t od_lane = (tid_in_grp << 3u) | 4u | kc;
                uint32_t ae0 = __shfl_sync(0xFFFFFFFFu, dsa_all.x, ev_lane);
                uint32_t ae1 = __shfl_sync(0xFFFFFFFFu, dsa_all.y, ev_lane);
                uint32_t ao0 = __shfl_sync(0xFFFFFFFFu, dsa_all.x, od_lane);
                uint32_t ao1 = __shfl_sync(0xFFFFFFFFu, dsa_all.y, od_lane);
                uint32_t be0 = __shfl_sync(0xFFFFFFFFu, dsb_all.x, ev_lane);
                uint32_t be1 = __shfl_sync(0xFFFFFFFFu, dsb_all.y, ev_lane);
                uint32_t bo0 = __shfl_sync(0xFFFFFFFFu, dsb_all.x, od_lane);
                uint32_t bo1 = __shfl_sync(0xFFFFFFFFu, dsb_all.y, od_lane);

                uint32_t kc_col_base = kc * 128u;
#pragma unroll
                for (uint32_t g = 0u; g < 8u; ++g) {
                    uint32_t src_t = g >> 1u;
                    uint32_t src_lane = (group_id << 2u) | src_t;
                    uint32_t a0, a1, a2, a3;
                    ldmatrix_x4_b16(a0, a1, a2, a3, &s_buf.a_bf16[ldsm_row][kc_col_base + g * 16u + ldsm_col_off]);

                    uint32_t a_rlo = ((g & 1u) == 0u) ? dwa_cur.x : dwa_cur.z;
                    uint32_t a_rhi = ((g & 1u) == 0u) ? dwa_cur.y : dwa_cur.w;
                    uint32_t b_rlo = ((g & 1u) == 0u) ? dwb_cur.x : dwb_cur.z;
                    uint32_t b_rhi = ((g & 1u) == 0u) ? dwb_cur.y : dwb_cur.w;

                    uint32_t alo = __shfl_sync(0xFFFFFFFFu, a_rlo, src_lane);
                    uint32_t ahi = __shfl_sync(0xFFFFFFFFu, a_rhi, src_lane);
                    uint32_t blo = __shfl_sync(0xFFFFFFFFu, b_rlo, src_lane);
                    uint32_t bhi = __shfl_sync(0xFFFFFFFFu, b_rhi, src_lane);

                    uint32_t aq16 = prmt_b32(alo, ahi, q_sel);
                    uint32_t bq16 = prmt_b32(blo, bhi, q_sel);
                    uint32_t ab0, ab1, bb0, bb1;
                    unpack_fp4x4_to_bf16x2(aq16, ab0, ab1);
                    unpack_fp4x4_to_bf16x2(bq16, bb0, bb1);

                    uint32_t sc_sel = (g & 3u) | (((g & 3u) + 4u) << 4u);
                    uint16_t a_sc_raw =
                        static_cast<uint16_t>(prmt_b32((g < 4u) ? ae0 : ae1, (g < 4u) ? ao0 : ao1, sc_sel));
                    uint16_t b_sc_raw =
                        static_cast<uint16_t>(prmt_b32((g < 4u) ? be0 : be1, (g < 4u) ? bo0 : bo1, sc_sel));
                    float2 a_sc = fp8x2_to_f32x2(a_sc_raw);
                    float2 b_sc = fp8x2_to_f32x2(b_sc_raw);

                    float ta0, ta1, ta2, ta3;
                    float tb0, tb1, tb2, tb3;
                    mma_m16n8k16_bf16_zero(ta0, ta1, ta2, ta3, a0, a1, a2, a3, ab0, ab1);
                    mma_m16n8k16_bf16_zero(tb0, tb1, tb2, tb3, a0, a1, a2, a3, bb0, bb1);

                    da0 = fmaf(ta0, a_sc.x, da0);
                    da1 = fmaf(ta1, a_sc.y, da1);
                    da2 = fmaf(ta2, a_sc.x, da2);
                    da3 = fmaf(ta3, a_sc.y, da3);
                    db0 = fmaf(tb0, b_sc.x, db0);
                    db1 = fmaf(tb1, b_sc.y, db1);
                    db2 = fmaf(tb2, b_sc.x, db2);
                    db3 = fmaf(tb3, b_sc.y, db3);
                }

                if (kc + 1u < 4u) {
                    dwa_cur = dwa_nxt;
                    dwb_cur = dwb_nxt;
                }
            }

            uint32_t col_a = r_base + tid_in_grp * 2u;
            uint32_t col_b = r_base + 8u + tid_in_grp * 2u;
            if (group_id < m_cnt) {
                float rw = s_rw[group_id];
                float* dst = a.gpu_slot_out + static_cast<uint64_t>(s_dst_row[group_id]) * QWEN4_HIDDEN_SIZE;
                *reinterpret_cast<float2*>(dst + col_a) = make_float2(da0 * rw, da1 * rw);
                *reinterpret_cast<float2*>(dst + col_b) = make_float2(db0 * rw, db1 * rw);
            }
            if (group_id + 8u < m_cnt) {
                float rw = s_rw[group_id + 8u];
                float* dst = a.gpu_slot_out + static_cast<uint64_t>(s_dst_row[group_id + 8u]) * QWEN4_HIDDEN_SIZE;
                *reinterpret_cast<float2*>(dst + col_a) = make_float2(da2 * rw, da3 * rw);
                *reinterpret_cast<float2*>(dst + col_b) = make_float2(db2 * rw, db3 * rw);
            }
            __syncthreads();
        } else {
            // ---------------- Path 1: Low-M Half-Warp GEMV (m_cnt in 1..4) ----------------
            uint32_t p1_local = local_u - p2_units;
            uint32_t p1_m_tile = p1_local / p1_n_tiles;
            uint32_t n_tile = p1_local % p1_n_tiles;
            uint32_t r_base = n_tile * p1_n_tile;
            uint32_t m_off = n_p2 * 16u + p1_m_tile * 4u;
            uint32_t m_cnt = tk.assign_cnt - m_off;
            if (m_cnt > 4u) {
                m_cnt = 4u;
            }
            uint32_t assign_base = tk.assign_off + m_off;

            if (tid < m_cnt) {
                uint32_t ai = assign_base + tid;
                s_dst_row[tid] = a.plan->token_idx[ai] * QWEN4_TOP_K + a.plan->topk_slot[ai];
                s_rw[tid] = a.plan->token_weight[ai] * s2_d;
            }

            // Load m_cnt tokens (64 uint4 each) into 0-conflict stride-18 s_buf.h_bf2.
            uint32_t m_ld = tid >> 6u;
            uint32_t u4_idx = tid & 63u;
            uint32_t dst_hl = u4_idx >> 2u;
            uint32_t dst_q = u4_idx & 3u;
            if (m_ld < m_cnt) {
                const uint4* hr = reinterpret_cast<const uint4*>(
                    a.gpu_inter + static_cast<uint64_t>(assign_base + m_ld) * QWEN4_MOE_INTER);
                uint4 v = hr[u4_idx];
                uint32_t j_base = dst_q * 4u;
                s_buf.h_bf2[m_ld][j_base + 0u][dst_hl] = v.x;
                s_buf.h_bf2[m_ld][j_base + 1u][dst_hl] = v.y;
                s_buf.h_bf2[m_ld][j_base + 2u][dst_hl] = v.z;
                s_buf.h_bf2[m_ld][j_base + 3u][dst_hl] = v.w;
            }
            __syncthreads();

            if (m_cnt == 1u) {
                down_gemv_rows<1>(s_buf.h_bf2, down_w, down_s, s_dst_row, s_rw, r_base, p1_n_tile, half_warp, hlane,
                                  a.gpu_slot_out);
            } else if (m_cnt == 2u) {
                down_gemv_rows<2>(s_buf.h_bf2, down_w, down_s, s_dst_row, s_rw, r_base, p1_n_tile, half_warp, hlane,
                                  a.gpu_slot_out);
            } else if (m_cnt == 3u) {
                down_gemv_rows<3>(s_buf.h_bf2, down_w, down_s, s_dst_row, s_rw, r_base, p1_n_tile, half_warp, hlane,
                                  a.gpu_slot_out);
            } else {
                down_gemv_rows<4>(s_buf.h_bf2, down_w, down_s, s_dst_row, s_rw, r_base, p1_n_tile, half_warp, hlane,
                                  a.gpu_slot_out);
            }
            __syncthreads();
        }
    }
}

// Deterministic vectorized combine of GPU routed experts (fixed k=0..7 order), CPU routed experts (`mb_io_y`),
// and sigmoid-gated shared expert output into `block_out [tokens, 2048]`.
// Grid: (tokens, 1, 1), Block: (256, 1, 1).
__global__ void moe_combine_shared(MoeCombineArgs a) {
    __shared__ float s_red[8];
    uint32_t t = blockIdx.x;
    uint32_t tid = threadIdx.x;
    if (t >= a.gpu_plan->tokens) {
        return;
    }

    // Preserve exact baseline stride-256 FP32 reduction order for shared gate `sg`.
    const __nv_bfloat16* xr = a.x_in + static_cast<uint64_t>(t) * QWEN4_HIDDEN_SIZE;
    float dot = 0.0f;
#pragma unroll
    for (uint32_t i = 0u; i < 8u; ++i) {
        uint32_t d = tid + i * 256u;
        dot += __bfloat162float(xr[d]) * __bfloat162float(a.shared_gw[d]);
    }
    float sg = sigmoid_dev(block_reduce_sum_256(dot, s_red));

    uint32_t has_cpu = (a.cpu_plan->num_cpu_experts > 0u) ? 1u : 0u;
    const uint8_t* gpu_mask = a.gpu_plan->gpu_slot_mask + static_cast<uint64_t>(t) * QWEN4_TOP_K;
    uint32_t gmask = 0u;
#pragma unroll
    for (uint32_t k = 0u; k < QWEN4_TOP_K; ++k) {
        if (gpu_mask[k] != 0u) {
            gmask |= (1u << k);
        }
    }

    uint32_t f4_idx = tid * 2u;
    float4 a0 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float4 a1 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
#pragma unroll
    for (uint32_t k = 0u; k < QWEN4_TOP_K; ++k) {
        if ((gmask & (1u << k)) != 0u) {
            const float4* g_ptr = reinterpret_cast<const float4*>(
                a.gpu_slot_out + (static_cast<uint64_t>(t) * QWEN4_TOP_K + k) * QWEN4_HIDDEN_SIZE);
            float4 v0 = g_ptr[f4_idx];
            float4 v1 = g_ptr[f4_idx + 1u];
            a0.x += v0.x;
            a0.y += v0.y;
            a0.z += v0.z;
            a0.w += v0.w;
            a1.x += v1.x;
            a1.y += v1.y;
            a1.z += v1.z;
            a1.w += v1.w;
        }
    }
    if (has_cpu != 0u) {
        const float4* c_ptr = reinterpret_cast<const float4*>(a.mb_io_y + static_cast<uint64_t>(t) * QWEN4_HIDDEN_SIZE);
        float4 c0 = c_ptr[f4_idx];
        float4 c1 = c_ptr[f4_idx + 1u];
        a0.x += c0.x;
        a0.y += c0.y;
        a0.z += c0.z;
        a0.w += c0.w;
        a1.x += c1.x;
        a1.y += c1.y;
        a1.z += c1.z;
        a1.w += c1.w;
    }

    const uint4* sh_u4 = reinterpret_cast<const uint4*>(a.shared_out + static_cast<uint64_t>(t) * QWEN4_HIDDEN_SIZE);
    uint4 shv = sh_u4[tid];
    a0.x = fmaf(sg, __uint_as_float(shv.x << 16u), a0.x);
    a0.y = fmaf(sg, __uint_as_float(shv.x & 0xFFFF0000u), a0.y);
    a0.z = fmaf(sg, __uint_as_float(shv.y << 16u), a0.z);
    a0.w = fmaf(sg, __uint_as_float(shv.y & 0xFFFF0000u), a0.w);
    a1.x = fmaf(sg, __uint_as_float(shv.z << 16u), a1.x);
    a1.y = fmaf(sg, __uint_as_float(shv.z & 0xFFFF0000u), a1.y);
    a1.z = fmaf(sg, __uint_as_float(shv.w << 16u), a1.z);
    a1.w = fmaf(sg, __uint_as_float(shv.w & 0xFFFF0000u), a1.w);

    uint4 out_u4;
    __nv_bfloat162 p0 = __floats2bfloat162_rn(a0.x, a0.y);
    __nv_bfloat162 p1 = __floats2bfloat162_rn(a0.z, a0.w);
    __nv_bfloat162 p2 = __floats2bfloat162_rn(a1.x, a1.y);
    __nv_bfloat162 p3 = __floats2bfloat162_rn(a1.z, a1.w);
    out_u4.x = *reinterpret_cast<const uint32_t*>(&p0);
    out_u4.y = *reinterpret_cast<const uint32_t*>(&p1);
    out_u4.z = *reinterpret_cast<const uint32_t*>(&p2);
    out_u4.w = *reinterpret_cast<const uint32_t*>(&p3);
    reinterpret_cast<uint4*>(a.block_out + static_cast<uint64_t>(t) * QWEN4_HIDDEN_SIZE)[tid] = out_u4;
}

// High-accuracy FP32 MoE router GEMV [tokens, 2048] @ [256, 2048]^T -> [tokens, 256] FP32.
// Grid: (256, 1, 1) (1 row/CTA = 2 CTAs/SM), Block: (128, 1, 1) (2 uint4s/thread, zero split-K).
__global__ void __launch_bounds__(128, 2)
    moe_router_gemv_g256(const __nv_bfloat16* __restrict__ x, const __nv_bfloat16* __restrict__ w,
                         float* __restrict__ out, uint32_t tokens) {
    __shared__ float s_red[8][4];
    if (tokens == 0u || tokens > 8u) {
        return;
    }
    uint32_t tid = threadIdx.x;
    uint32_t warp = tid >> 5u;
    uint32_t lane = tid & 31u;
    uint32_t row = blockIdx.x;

    const uint4* w4 = reinterpret_cast<const uint4*>(w + static_cast<uint64_t>(row) * QWEN4_HIDDEN_SIZE);
    const uint4* x4 = reinterpret_cast<const uint4*>(x);

    uint4 wc0 = ld_cs_u4(w4 + tid);
    uint4 wc1 = ld_cs_u4(w4 + tid + 128u);
    float wf0[8];
    float wf1[8];
    unpack_u4_f32(wc0, wf0);
    unpack_u4_f32(wc1, wf1);

    for (uint32_t m = 0u; m < tokens; ++m) {
        uint4 x0 = __ldg(x4 + static_cast<uint64_t>(m) * 256u + tid);
        uint4 x1 = __ldg(x4 + static_cast<uint64_t>(m) * 256u + tid + 128u);
        float d = warp_reduce_sum(dot_f8_u4(wf0, x0) + dot_f8_u4(wf1, x1));
        if (lane == 0u) {
            s_red[m][warp] = d;
        }
    }
    __syncthreads();
    if (tid < tokens) {
        out[static_cast<uint64_t>(tid) * QWEN4_NUM_EXPERTS + row] =
            (s_red[tid][0] + s_red[tid][1]) + (s_red[tid][2] + s_red[tid][3]);
    }
}

// Deterministic chunk-invariant prefill MoE router GEMM: [tokens, 2048] @ [256, 2048]^T -> [tokens, 256] FP32.
// Every token row executes the exact same m16n8k16 BF16 Tensor Core K-loop independent of `tokens`, eliminating
// cuBLASLt heuristic K-order drift across prefill chunk boundaries (`39` vs `19+19+1`, `16` vs `8+8`, etc.).
// Grid: (ceil_div(tokens, 16), 4, 1), Block: (256, 1, 1).
__global__ void __launch_bounds__(256, 2)
    moe_router_gemm_prefill_f32(const __nv_bfloat16* __restrict__ x, const __nv_bfloat16* __restrict__ w,
                                float* __restrict__ out, uint32_t tokens) {
    alignas(16) __shared__ uint32_t s_a[16][36]; // 16 rows x 64 bf16 (32 u32 + 4 pad = 16B aligned, 0-conflict)
    alignas(16) __shared__ uint32_t s_b[64][36]; // 64 rows x 64 bf16 (32 u32 + 4 pad)

    uint32_t m0 = blockIdx.x * 16u;
    uint32_t n0 = blockIdx.y * 64u;
    if (m0 >= tokens || n0 >= QWEN4_NUM_EXPERTS) {
        return;
    }

    uint32_t tid = threadIdx.x;
    uint32_t warp = tid >> 5u;
    uint32_t lane = tid & 31u;
    uint32_t group_id = lane >> 2u;
    uint32_t tid_in_grp = lane & 3u;

    float d0 = 0.0f;
    float d1 = 0.0f;
    float d2 = 0.0f;
    float d3 = 0.0f;

    uint32_t a_r = tid >> 3u;        // 0..15 (for tid < 128)
    uint32_t a_c4 = (tid & 7u) * 4u; // 0, 4, ..., 28 u32
    uint32_t b_r0 = tid >> 3u;       // 0..31
    uint32_t b_c4 = (tid & 7u) * 4u;

    for (uint32_t kb = 0u; kb < QWEN4_HIDDEN_SIZE; kb += 64u) {
        if (tid < 128u) {
            uint32_t gm = m0 + a_r;
            uint4 zv = {0u, 0u, 0u, 0u};
            if (gm < tokens) {
                zv =
                    *reinterpret_cast<const uint4*>(x + static_cast<uint64_t>(gm) * QWEN4_HIDDEN_SIZE + kb + a_c4 * 2u);
            }
            *reinterpret_cast<uint4*>(&s_a[a_r][a_c4]) = zv;
        }
        *reinterpret_cast<uint4*>(&s_b[b_r0][b_c4]) =
            *reinterpret_cast<const uint4*>(w + static_cast<uint64_t>(n0 + b_r0) * QWEN4_HIDDEN_SIZE + kb + b_c4 * 2u);
        *reinterpret_cast<uint4*>(&s_b[b_r0 + 32u][b_c4]) = *reinterpret_cast<const uint4*>(
            w + static_cast<uint64_t>(n0 + b_r0 + 32u) * QWEN4_HIDDEN_SIZE + kb + b_c4 * 2u);
        __syncthreads();

        uint32_t wn_base = warp * 8u;
#pragma unroll
        for (uint32_t k2 = 0u; k2 < 32u; k2 += 8u) {
            uint32_t a0 = s_a[group_id][k2 + tid_in_grp];
            uint32_t a1 = s_a[group_id + 8u][k2 + tid_in_grp];
            uint32_t a2 = s_a[group_id][k2 + tid_in_grp + 4u];
            uint32_t a3 = s_a[group_id + 8u][k2 + tid_in_grp + 4u];
            uint32_t b0 = s_b[wn_base + group_id][k2 + tid_in_grp];
            uint32_t b1 = s_b[wn_base + group_id][k2 + tid_in_grp + 4u];
            mma_m16n8k16_bf16_acc(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);
        }
        __syncthreads();
    }

    uint32_t out_c = n0 + warp * 8u + 2u * tid_in_grp;
    uint32_t r0 = m0 + group_id;
    uint32_t r1 = r0 + 8u;
    if (r0 < tokens) {
        out[static_cast<uint64_t>(r0) * QWEN4_NUM_EXPERTS + out_c] = d0;
        out[static_cast<uint64_t>(r0) * QWEN4_NUM_EXPERTS + out_c + 1u] = d1;
    }
    if (r1 < tokens) {
        out[static_cast<uint64_t>(r1) * QWEN4_NUM_EXPERTS + out_c] = d2;
        out[static_cast<uint64_t>(r1) * QWEN4_NUM_EXPERTS + out_c + 1u] = d3;
    }
}

// Packed launch struct for `moe_combine_shared_hc` (80 B): fuses `moe_combine_shared` + `mlp.hc_combine`.
struct MoeCombineHcArgs {
    const __nv_bfloat16* x_mixed;    // [tokens, 2048]
    const __nv_bfloat16* shared_out; // [tokens, 2048]
    const __nv_bfloat16* sh_gate_w;  // [2048]
    const float* gpu_slot_out;       // [tokens * 8, 2048]
    const float* mb_io_y;            // [tokens, 2048]
    const Qwen4GpuMoePlan* gpu_plan; // vram_static
    const Qwen4CpuMoePlan* cpu_plan; // host_mapped
    __nv_bfloat16* h_streams;        // [tokens, 8192] in-place += inj_w[t, s] * block_out[t, d]
    const float* inj_w;              // [tokens, 4]
    uint32_t tokens;
    uint32_t pad;
};
static_assert(sizeof(MoeCombineHcArgs) == 80u, "MoeCombineHcArgs size mismatch");

// Fused MoE routed+shared combine + 4-stream HyperConnection residual injection (bit-exact with moe_combine_shared +
// hc_combine). Grid: (tokens, 1, 1), Block: (256, 1, 1).
__global__ void moe_combine_shared_hc(MoeCombineHcArgs a) {
    __shared__ float s_red[8];
    uint32_t t = blockIdx.x;
    uint32_t tid = threadIdx.x;
    if (t >= a.gpu_plan->tokens) {
        return;
    }

    // Preserve exact baseline stride-256 FP32 reduction order for shared gate `sg`.
    const __nv_bfloat16* xr = a.x_mixed + static_cast<uint64_t>(t) * QWEN4_HIDDEN_SIZE;
    float dot = 0.0f;
#pragma unroll
    for (uint32_t i = 0u; i < 8u; ++i) {
        uint32_t d = tid + i * 256u;
        dot += __bfloat162float(xr[d]) * __bfloat162float(a.sh_gate_w[d]);
    }
    float sg = sigmoid_dev(block_reduce_sum_256(dot, s_red));

    uint32_t has_cpu = (a.cpu_plan->num_cpu_experts > 0u) ? 1u : 0u;
    const uint8_t* gpu_mask = a.gpu_plan->gpu_slot_mask + static_cast<uint64_t>(t) * QWEN4_TOP_K;
    uint32_t gmask = 0u;
#pragma unroll
    for (uint32_t k = 0u; k < QWEN4_TOP_K; ++k) {
        if (gpu_mask[k] != 0u) {
            gmask |= (1u << k);
        }
    }

    float4 a0 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float4 a1 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    uint32_t f4_idx = tid * 2u;

#pragma unroll
    for (uint32_t k = 0u; k < QWEN4_TOP_K; ++k) {
        if ((gmask & (1u << k)) != 0u) {
            const float4* g_ptr = reinterpret_cast<const float4*>(
                a.gpu_slot_out + (static_cast<uint64_t>(t) * QWEN4_TOP_K + k) * QWEN4_HIDDEN_SIZE);
            float4 v0 = g_ptr[f4_idx];
            float4 v1 = g_ptr[f4_idx + 1u];
            a0.x += v0.x;
            a0.y += v0.y;
            a0.z += v0.z;
            a0.w += v0.w;
            a1.x += v1.x;
            a1.y += v1.y;
            a1.z += v1.z;
            a1.w += v1.w;
        }
    }
    if (has_cpu != 0u) {
        const float4* c_ptr = reinterpret_cast<const float4*>(a.mb_io_y + static_cast<uint64_t>(t) * QWEN4_HIDDEN_SIZE);
        float4 c0 = c_ptr[f4_idx];
        float4 c1 = c_ptr[f4_idx + 1u];
        a0.x += c0.x;
        a0.y += c0.y;
        a0.z += c0.z;
        a0.w += c0.w;
        a1.x += c1.x;
        a1.y += c1.y;
        a1.z += c1.z;
        a1.w += c1.w;
    }

    const uint4* sh_u4 = reinterpret_cast<const uint4*>(a.shared_out + static_cast<uint64_t>(t) * QWEN4_HIDDEN_SIZE);
    uint4 shv = sh_u4[tid];
    a0.x = fmaf(sg, __uint_as_float(shv.x << 16u), a0.x);
    a0.y = fmaf(sg, __uint_as_float(shv.x & 0xFFFF0000u), a0.y);
    a0.z = fmaf(sg, __uint_as_float(shv.y << 16u), a0.z);
    a0.w = fmaf(sg, __uint_as_float(shv.y & 0xFFFF0000u), a0.w);
    a1.x = fmaf(sg, __uint_as_float(shv.z << 16u), a1.x);
    a1.y = fmaf(sg, __uint_as_float(shv.z & 0xFFFF0000u), a1.y);
    a1.z = fmaf(sg, __uint_as_float(shv.w << 16u), a1.z);
    a1.w = fmaf(sg, __uint_as_float(shv.w & 0xFFFF0000u), a1.w);

    // Round block_out to BF16 first (bit-exact match with moe_combine_shared -> hc_combine).
    float2 bf0 = __bfloat1622float2(__floats2bfloat162_rn(a0.x, a0.y));
    float2 bf1 = __bfloat1622float2(__floats2bfloat162_rn(a0.z, a0.w));
    float2 bf2 = __bfloat1622float2(__floats2bfloat162_rn(a1.x, a1.y));
    float2 bf3 = __bfloat1622float2(__floats2bfloat162_rn(a1.z, a1.w));

    uint4* hs4 = reinterpret_cast<uint4*>(a.h_streams + static_cast<uint64_t>(t) * QWEN4_HC_HIDDEN);
    constexpr uint32_t kStreamVec = QWEN4_HIDDEN_SIZE / 8u; // 256
#pragma unroll
    for (uint32_t s = 0u; s < QWEN4_HC_COUNT; ++s) {
        float w = a.inj_w[static_cast<uint64_t>(t) * QWEN4_HC_COUNT + s];
        uint4 h4 = hs4[s * kStreamVec + tid];
        float2 hf0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&h4.x));
        float2 hf1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&h4.y));
        float2 hf2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&h4.z));
        float2 hf3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&h4.w));

        __nv_bfloat162 o0 = __floats2bfloat162_rn(hf0.x + w * bf0.x, hf0.y + w * bf0.y);
        __nv_bfloat162 o1 = __floats2bfloat162_rn(hf1.x + w * bf1.x, hf1.y + w * bf1.y);
        __nv_bfloat162 o2 = __floats2bfloat162_rn(hf2.x + w * bf2.x, hf2.y + w * bf2.y);
        __nv_bfloat162 o3 = __floats2bfloat162_rn(hf3.x + w * bf3.x, hf3.y + w * bf3.y);
        uint4 out4;
        out4.x = *reinterpret_cast<const uint32_t*>(&o0);
        out4.y = *reinterpret_cast<const uint32_t*>(&o1);
        out4.z = *reinterpret_cast<const uint32_t*>(&o2);
        out4.w = *reinterpret_cast<const uint32_t*>(&o3);
        hs4[s * kStreamVec + tid] = out4;
    }
}

// High-occupancy prefill NVFP4 Gate+Up+SiLU*Up (`__launch_bounds__(256, 2)` -> 2 blocks/SM = 33.3% occupancy).
// Path 2 (`cnt >= 9`): BM=32, BN=64, BK=128 double-buffered `cp.async`, single NVFP4/FP8 unpack shared across 2 M-tiles
// (halving ALU unpack instructions and VRAM/L2 weight reads). Path 1 (`cnt <= 8`): bit-exact compact GEMV.
// Grid: (256, 1, 1), Block: (256, 1, 1).
__global__ void __launch_bounds__(256, 2) moe_gpu_nvfp4_gate_up_prefill(MoeGpuGateUpArgs a) {
    __shared__ uint32_t s_task_unit_off[QWEN4_NUM_EXPERTS + 1u];
    __shared__ uint32_t s_warp_tot[9];
    __shared__ uint32_t s_tok_idx[32];
    __shared__ alignas(16) union {
        uint32_t x_bf2[4][32][34];   // 17,408 B (Path 1: cnt <= 8)
        uint16_t a_bf16[2][32][136]; // 17,408 B (Path 2: BM=32, BK=128 double-buffered)
        uint16_t ep_bf16[32][64];    //  4,096 B (Path 2: 128B coalesced uint4 epilogue)
    } s_buf;

    uint32_t num_exp = a.plan->num_gpu_experts;
    if (num_exp == 0u) {
        return;
    }

    uint32_t tid = threadIdx.x;
    uint32_t warp = tid >> 5u;
    uint32_t lane = tid & 31u;
    uint32_t group_id = lane >> 2u;
    uint32_t tid_in_grp = lane & 3u;

    uint32_t p1_n_tile = (num_exp <= 8u) ? 16u : 32u;
    uint32_t p1_n_tiles = QWEN4_MOE_INTER / p1_n_tile;
    constexpr uint32_t kP2NTile = 64u;
    constexpr uint32_t kP2NTiles = QWEN4_MOE_INTER / kP2NTile; // 8

    uint32_t my_units = 0u;
    if (tid < num_exp) {
        uint32_t n_p2 = 0u;
        uint32_t n_p1 = 0u;
        moe_split_tiles_prefill(a.plan->tasks[tid].assign_cnt, n_p2, n_p1);
        my_units = n_p2 * kP2NTiles + n_p1 * p1_n_tiles;
    }
    uint32_t total_units = 0u;
    uint32_t u_off = block_excl_scan_256(my_units, s_warp_tot, total_units);
    if (tid < num_exp) {
        s_task_unit_off[tid] = u_off;
    }
    if (tid == 0u) {
        s_task_unit_off[num_exp] = total_units;
    }
    __syncthreads();

    const float* layer_s2 = a.moe_scale2_dev + static_cast<uint64_t>(a.layer) * QWEN4_NUM_EXPERTS * 3u;
    uint32_t q_sel = tid_in_grp | ((tid_in_grp + 4u) << 4u);
    uint32_t ldsm_row = lane & 15u;
    uint32_t ldsm_col_off = (lane >> 4u) * 8u;
    uint32_t ld_sub_r = lane >> 4u;
    uint32_t ld_col_u4 = lane & 15u;
    uint32_t ld_r0 = warp * 2u + ld_sub_r;
    uint32_t ld_r1 = 16u + ld_r0;

    for (uint32_t unit = blockIdx.x; unit < total_units; unit += gridDim.x) {
        uint32_t lo = 0u;
        uint32_t hi = num_exp;
        while (lo + 1u < hi) {
            uint32_t mid = (lo + hi) >> 1u;
            if (s_task_unit_off[mid] <= unit) {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        uint32_t task_idx = lo;
        uint32_t local_u = unit - s_task_unit_off[task_idx];
        const Qwen4GpuExpertTask tk = a.plan->tasks[task_idx];

        const uint8_t* exp_ptr =
            a.expert_cache + static_cast<uint64_t>(tk.cache_slot) * static_cast<uint64_t>(QWEN4_EXPERT_BYTES);
        float s2_g = layer_s2[static_cast<uint64_t>(tk.expert_id) * 3u + 0u];
        float s2_u = layer_s2[static_cast<uint64_t>(tk.expert_id) * 3u + 1u];

        uint32_t n_p2 = 0u;
        uint32_t n_p1 = 0u;
        moe_split_tiles_prefill(tk.assign_cnt, n_p2, n_p1);
        uint32_t p2_units = n_p2 * kP2NTiles;

        if (local_u < p2_units) {
            uint32_t m_tile = local_u / kP2NTiles;
            uint32_t n_tile = local_u % kP2NTiles;
            uint32_t m_off = m_tile * 32u;
            uint32_t m_cnt = tk.assign_cnt - m_off;
            if (m_cnt > 32u) {
                m_cnt = 32u;
            }
            bool has_m1 = (m_cnt > 16u);
            uint32_t assign_base = tk.assign_off + m_off;
            uint32_t r_base = n_tile * kP2NTile + warp * 8u;

            if (tid < m_cnt) {
                s_tok_idx[tid] = a.plan->token_idx[assign_base + tid];
            }
            __syncthreads();

            const uint4* my_x0 = (ld_r0 < m_cnt)
                                     ? reinterpret_cast<const uint4*>(a.x_in + static_cast<uint64_t>(s_tok_idx[ld_r0]) *
                                                                                   QWEN4_HIDDEN_SIZE)
                                     : nullptr;
            const uint4* my_x1 = (ld_r1 < m_cnt)
                                     ? reinterpret_cast<const uint4*>(a.x_in + static_cast<uint64_t>(s_tok_idx[ld_r1]) *
                                                                                   QWEN4_HIDDEN_SIZE)
                                     : nullptr;

            if (my_x0 != nullptr) {
                cp_async_cg_16(&s_buf.a_bf16[0][ld_r0][ld_col_u4 * 8u], my_x0 + ld_col_u4);
            } else {
                uint4 z = {0u, 0u, 0u, 0u};
                reinterpret_cast<uint4*>(s_buf.a_bf16[0][ld_r0])[ld_col_u4] = z;
                reinterpret_cast<uint4*>(s_buf.a_bf16[1][ld_r0])[ld_col_u4] = z;
            }
            if (has_m1) {
                if (my_x1 != nullptr) {
                    cp_async_cg_16(&s_buf.a_bf16[0][ld_r1][ld_col_u4 * 8u], my_x1 + ld_col_u4);
                } else {
                    uint4 z = {0u, 0u, 0u, 0u};
                    reinterpret_cast<uint4*>(s_buf.a_bf16[0][ld_r1])[ld_col_u4] = z;
                    reinterpret_cast<uint4*>(s_buf.a_bf16[1][ld_r1])[ld_col_u4] = z;
                }
            }
            cp_async_commit();

            uint32_t my_row = r_base + group_id;
            const uint4* gw_row_u4 =
                reinterpret_cast<const uint4*>(exp_ptr + QWEN4_OFF_GATE_W + static_cast<uint64_t>(my_row) * 1024u);
            const uint4* uw_row_u4 =
                reinterpret_cast<const uint4*>(exp_ptr + QWEN4_OFF_UP_W + static_cast<uint64_t>(my_row) * 1024u);

            uint4 g_vec = reinterpret_cast<const uint4*>(exp_ptr + QWEN4_OFF_GATE_S +
                                                         static_cast<uint64_t>(my_row) * 128u)[tid_in_grp];
            uint4 u_vec = reinterpret_cast<const uint4*>(exp_ptr + QWEN4_OFF_UP_S +
                                                         static_cast<uint64_t>(my_row) * 128u)[tid_in_grp];

            uint4 gw_c = gw_row_u4[tid_in_grp];
            uint4 uw_c = uw_row_u4[tid_in_grp];

            cp_async_wait_all();
            __syncthreads();

            float g0 = 0.0f, g1 = 0.0f, g2 = 0.0f, g3 = 0.0f;
            float u0 = 0.0f, u1 = 0.0f, u2 = 0.0f, u3 = 0.0f;
            float g4 = 0.0f, g5 = 0.0f, g6 = 0.0f, g7 = 0.0f;
            float u4 = 0.0f, u5 = 0.0f, u6 = 0.0f, u7 = 0.0f;

#pragma unroll 1
            for (uint32_t kc = 0u; kc < 16u; ++kc) {
                uint32_t cur = kc & 1u;
                uint32_t nxt = cur ^ 1u;

                if (kc == 8u) {
                    g_vec = reinterpret_cast<const uint4*>(exp_ptr + QWEN4_OFF_GATE_S +
                                                           static_cast<uint64_t>(my_row) * 128u)[4u + tid_in_grp];
                    u_vec = reinterpret_cast<const uint4*>(exp_ptr + QWEN4_OFF_UP_S +
                                                           static_cast<uint64_t>(my_row) * 128u)[4u + tid_in_grp];
                }

                uint4 gw_n, uw_n;
                if (kc + 1u < 16u) {
                    uint32_t x_off = (kc + 1u) * 16u + ld_col_u4;
                    if (my_x0 != nullptr) {
                        cp_async_cg_16(&s_buf.a_bf16[nxt][ld_r0][ld_col_u4 * 8u], my_x0 + x_off);
                    }
                    if (my_x1 != nullptr) {
                        cp_async_cg_16(&s_buf.a_bf16[nxt][ld_r1][ld_col_u4 * 8u], my_x1 + x_off);
                    }
                    cp_async_commit();
                    uint32_t w_off = (kc + 1u) * 4u + tid_in_grp;
                    gw_n = gw_row_u4[w_off];
                    uw_n = uw_row_u4[w_off];
                }

                uint32_t sc_owner = (kc >> 1u) & 3u;
                uint32_t g_w0 = ((kc & 1u) == 0u) ? g_vec.x : g_vec.z;
                uint32_t g_w1 = ((kc & 1u) == 0u) ? g_vec.y : g_vec.w;
                uint32_t u_w0 = ((kc & 1u) == 0u) ? u_vec.x : u_vec.z;
                uint32_t u_w1 = ((kc & 1u) == 0u) ? u_vec.y : u_vec.w;
                uint32_t ev_lane = (tid_in_grp << 3u) | sc_owner;
                uint32_t od_lane = (tid_in_grp << 3u) | 4u | sc_owner;

#pragma unroll
                for (uint32_t h2 = 0u; h2 < 2u; ++h2) {
                    uint32_t ge = __shfl_sync(0xFFFFFFFFu, (h2 == 0u) ? g_w0 : g_w1, ev_lane);
                    uint32_t go = __shfl_sync(0xFFFFFFFFu, (h2 == 0u) ? g_w0 : g_w1, od_lane);
                    uint32_t ue = __shfl_sync(0xFFFFFFFFu, (h2 == 0u) ? u_w0 : u_w1, ev_lane);
                    uint32_t uo = __shfl_sync(0xFFFFFFFFu, (h2 == 0u) ? u_w0 : u_w1, od_lane);
#pragma unroll
                    for (uint32_t g_sub = 0u; g_sub < 4u; ++g_sub) {
                        uint32_t g = h2 * 4u + g_sub;
                        uint32_t src_t = g >> 1u;
                        uint32_t src_lane = (group_id << 2u) | src_t;
                        uint32_t sc_sel = g_sub | ((g_sub + 4u) << 4u);

                        uint32_t a0, a1, a2, a3;
                        ldmatrix_x4_b16(a0, a1, a2, a3, &s_buf.a_bf16[cur][ldsm_row][g * 16u + ldsm_col_off]);

                        uint32_t b0, b1;
                        {
                            uint32_t glo = __shfl_sync(0xFFFFFFFFu, ((g & 1u) == 0u) ? gw_c.x : gw_c.z, src_lane);
                            uint32_t ghi = __shfl_sync(0xFFFFFFFFu, ((g & 1u) == 0u) ? gw_c.y : gw_c.w, src_lane);
                            unpack_fp4x4_to_bf16x2(prmt_b32(glo, ghi, q_sel), b0, b1);
                        }
                        float2 sc = fp8x2_to_f32x2_fast(static_cast<uint16_t>(prmt_b32(ge, go, sc_sel)));
                        float t0, t1, t2, t3;
                        mma_m16n8k16_bf16_zero(t0, t1, t2, t3, a0, a1, a2, a3, b0, b1);
                        g0 = fmaf(t0, sc.x, g0);
                        g1 = fmaf(t1, sc.y, g1);
                        g2 = fmaf(t2, sc.x, g2);
                        g3 = fmaf(t3, sc.y, g3);
                        if (has_m1) {
                            uint32_t m1_a0, m1_a1, m1_a2, m1_a3;
                            ldmatrix_x4_b16(m1_a0, m1_a1, m1_a2, m1_a3,
                                            &s_buf.a_bf16[cur][16u + ldsm_row][g * 16u + ldsm_col_off]);
                            mma_m16n8k16_bf16_zero(t0, t1, t2, t3, m1_a0, m1_a1, m1_a2, m1_a3, b0, b1);
                            g4 = fmaf(t0, sc.x, g4);
                            g5 = fmaf(t1, sc.y, g5);
                            g6 = fmaf(t2, sc.x, g6);
                            g7 = fmaf(t3, sc.y, g7);

                            uint32_t ulo = __shfl_sync(0xFFFFFFFFu, ((g & 1u) == 0u) ? uw_c.x : uw_c.z, src_lane);
                            uint32_t uhi = __shfl_sync(0xFFFFFFFFu, ((g & 1u) == 0u) ? uw_c.y : uw_c.w, src_lane);
                            unpack_fp4x4_to_bf16x2(prmt_b32(ulo, uhi, q_sel), b0, b1);
                            sc = fp8x2_to_f32x2_fast(static_cast<uint16_t>(prmt_b32(ue, uo, sc_sel)));
                            mma_m16n8k16_bf16_zero(t0, t1, t2, t3, a0, a1, a2, a3, b0, b1);
                            u0 = fmaf(t0, sc.x, u0);
                            u1 = fmaf(t1, sc.y, u1);
                            u2 = fmaf(t2, sc.x, u2);
                            u3 = fmaf(t3, sc.y, u3);
                            mma_m16n8k16_bf16_zero(t0, t1, t2, t3, m1_a0, m1_a1, m1_a2, m1_a3, b0, b1);
                            u4 = fmaf(t0, sc.x, u4);
                            u5 = fmaf(t1, sc.y, u5);
                            u6 = fmaf(t2, sc.x, u6);
                            u7 = fmaf(t3, sc.y, u7);
                        } else {
                            uint32_t ulo = __shfl_sync(0xFFFFFFFFu, ((g & 1u) == 0u) ? uw_c.x : uw_c.z, src_lane);
                            uint32_t uhi = __shfl_sync(0xFFFFFFFFu, ((g & 1u) == 0u) ? uw_c.y : uw_c.w, src_lane);
                            unpack_fp4x4_to_bf16x2(prmt_b32(ulo, uhi, q_sel), b0, b1);
                            sc = fp8x2_to_f32x2_fast(static_cast<uint16_t>(prmt_b32(ue, uo, sc_sel)));
                            mma_m16n8k16_bf16_zero(t0, t1, t2, t3, a0, a1, a2, a3, b0, b1);
                            u0 = fmaf(t0, sc.x, u0);
                            u1 = fmaf(t1, sc.y, u1);
                            u2 = fmaf(t2, sc.x, u2);
                            u3 = fmaf(t3, sc.y, u3);
                        }
                    }
                }

                if (kc + 1u < 16u) {
                    cp_async_wait_all();
                    __syncthreads();
                    gw_c = gw_n;
                    uw_c = uw_n;
                }
            }

            __syncthreads();
            uint32_t ep_col = warp * 8u + tid_in_grp * 2u;
            if (group_id < m_cnt) {
                *reinterpret_cast<__nv_bfloat162*>(&s_buf.ep_bf16[group_id][ep_col]) =
                    __floats2bfloat162_rn(silu_dev(g0 * s2_g) * (u0 * s2_u), silu_dev(g1 * s2_g) * (u1 * s2_u));
            }
            if (group_id + 8u < m_cnt) {
                *reinterpret_cast<__nv_bfloat162*>(&s_buf.ep_bf16[group_id + 8u][ep_col]) =
                    __floats2bfloat162_rn(silu_dev(g2 * s2_g) * (u2 * s2_u), silu_dev(g3 * s2_g) * (u3 * s2_u));
            }
            if (has_m1) {
                if (group_id + 16u < m_cnt) {
                    *reinterpret_cast<__nv_bfloat162*>(&s_buf.ep_bf16[group_id + 16u][ep_col]) =
                        __floats2bfloat162_rn(silu_dev(g4 * s2_g) * (u4 * s2_u), silu_dev(g5 * s2_g) * (u5 * s2_u));
                }
                if (group_id + 24u < m_cnt) {
                    *reinterpret_cast<__nv_bfloat162*>(&s_buf.ep_bf16[group_id + 24u][ep_col]) =
                        __floats2bfloat162_rn(silu_dev(g6 * s2_g) * (u6 * s2_u), silu_dev(g7 * s2_g) * (u7 * s2_u));
                }
            }
            __syncthreads();
            uint32_t er0 = tid >> 3u;
            uint32_t ec4 = tid & 7u;
            if (er0 < m_cnt) {
                *reinterpret_cast<uint4*>(a.gpu_inter + static_cast<uint64_t>(assign_base + er0) * QWEN4_MOE_INTER +
                                          n_tile * kP2NTile + ec4 * 8u) =
                    reinterpret_cast<const uint4*>(s_buf.ep_bf16[er0])[ec4];
            }
            __syncthreads();
        } else {
            uint32_t p1_local = local_u - p2_units;
            uint32_t p1_m_tile = p1_local / p1_n_tiles;
            uint32_t n_tile = p1_local % p1_n_tiles;
            uint32_t r_base = n_tile * p1_n_tile;
            uint32_t m_off = p1_m_tile * 4u;
            uint32_t m_cnt = tk.assign_cnt - m_off;
            if (m_cnt > 4u) {
                m_cnt = 4u;
            }
            uint32_t assign_base = tk.assign_off + m_off;

            uint32_t g_half = tid >> 7u;
            uint32_t in_half = tid & 127u;
            uint32_t dst_lane = in_half >> 2u;
            uint32_t dst_q = in_half & 3u;
            uint32_t j_base = g_half * 16u + dst_q * 4u;
            for (uint32_t m = 0u; m < m_cnt; ++m) {
                uint32_t tok = a.plan->token_idx[assign_base + m];
                const uint4* xr =
                    reinterpret_cast<const uint4*>(a.x_in + static_cast<uint64_t>(tok) * QWEN4_HIDDEN_SIZE);
                uint4 v = xr[tid];
                s_buf.x_bf2[m][j_base + 0u][dst_lane] = v.x;
                s_buf.x_bf2[m][j_base + 1u][dst_lane] = v.y;
                s_buf.x_bf2[m][j_base + 2u][dst_lane] = v.z;
                s_buf.x_bf2[m][j_base + 3u][dst_lane] = v.w;
            }
            __syncthreads();
            gate_up_gemv_rows_compact(s_buf.x_bf2, exp_ptr + QWEN4_OFF_GATE_W, exp_ptr + QWEN4_OFF_GATE_S,
                                      exp_ptr + QWEN4_OFF_UP_W, exp_ptr + QWEN4_OFF_UP_S, s2_g, s2_u, r_base, p1_n_tile,
                                      assign_base, m_cnt, warp, lane, a.gpu_inter);
            __syncthreads();
        }
    }
}

// High-occupancy prefill NVFP4 Down projection (`__launch_bounds__(256, 2)` -> 2 blocks/SM = 33.3% occupancy).
// Path 2 (`cnt >= 9`): BM=32, BN=128, BK=128 double-buffered `cp.async`, single NVFP4/FP8 unpack shared across 2
// M-tiles, coalesced `float2` stores (32/32 B/sector). Path 1 (`cnt <= 8`): bit-exact compact GEMV. Grid: (256, 1, 1),
// Block: (256, 1, 1).
__global__ void __launch_bounds__(256, 2) moe_gpu_nvfp4_down_prefill(MoeGpuDownArgs a) {
    __shared__ uint32_t s_task_unit_off[QWEN4_NUM_EXPERTS + 1u];
    __shared__ uint32_t s_warp_tot[9];
    __shared__ uint32_t s_dst_row[32];
    __shared__ float s_rw[32];
    __shared__ alignas(16) union {
        uint32_t h_bf2[4][16][18];   //  4,608 B (Path 1: cnt <= 8)
        uint16_t a_bf16[2][32][136]; // 17,408 B (Path 2: BM=32, BK=128 double-buffered, 0 bank conflicts)
    } s_buf;

    uint32_t num_exp = a.plan->num_gpu_experts;
    if (num_exp == 0u) {
        return;
    }

    uint32_t tid = threadIdx.x;
    uint32_t warp = tid >> 5u;
    uint32_t lane = tid & 31u;
    uint32_t half_warp = tid >> 4u;
    uint32_t hlane = tid & 15u;
    uint32_t group_id = lane >> 2u;
    uint32_t tid_in_grp = lane & 3u;

    uint32_t p1_n_tile = (num_exp <= 8u) ? 64u : 128u;
    uint32_t p1_n_tiles = QWEN4_HIDDEN_SIZE / p1_n_tile;
    constexpr uint32_t kP2NTile = 128u;
    constexpr uint32_t kP2NTiles = QWEN4_HIDDEN_SIZE / kP2NTile; // 16

    uint32_t my_units = 0u;
    if (tid < num_exp) {
        uint32_t n_p2 = 0u;
        uint32_t n_p1 = 0u;
        moe_split_tiles_prefill(a.plan->tasks[tid].assign_cnt, n_p2, n_p1);
        my_units = n_p2 * kP2NTiles + n_p1 * p1_n_tiles;
    }
    uint32_t total_units = 0u;
    uint32_t u_off = block_excl_scan_256(my_units, s_warp_tot, total_units);
    if (tid < num_exp) {
        s_task_unit_off[tid] = u_off;
    }
    if (tid == 0u) {
        s_task_unit_off[num_exp] = total_units;
    }
    __syncthreads();

    const float* layer_s2 = a.moe_scale2_dev + static_cast<uint64_t>(a.layer) * QWEN4_NUM_EXPERTS * 3u;
    uint32_t q_sel = tid_in_grp | ((tid_in_grp + 4u) << 4u);
    uint32_t ldsm_row = lane & 15u;
    uint32_t ldsm_col_off = (lane >> 4u) * 8u;
    uint32_t ld_sub_r = lane >> 4u;
    uint32_t ld_col_u4 = lane & 15u;
    uint32_t ld_r0 = warp * 2u + ld_sub_r;
    uint32_t ld_r1 = 16u + ld_r0;

    for (uint32_t unit = blockIdx.x; unit < total_units; unit += gridDim.x) {
        uint32_t lo = 0u;
        uint32_t hi = num_exp;
        while (lo + 1u < hi) {
            uint32_t mid = (lo + hi) >> 1u;
            if (s_task_unit_off[mid] <= unit) {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        uint32_t task_idx = lo;
        uint32_t local_u = unit - s_task_unit_off[task_idx];
        const Qwen4GpuExpertTask tk = a.plan->tasks[task_idx];

        const uint8_t* exp_ptr =
            a.expert_cache + static_cast<uint64_t>(tk.cache_slot) * static_cast<uint64_t>(QWEN4_EXPERT_BYTES);
        const uint8_t* down_w = exp_ptr + QWEN4_OFF_DOWN_W;
        const uint8_t* down_s = exp_ptr + QWEN4_OFF_DOWN_S;
        float s2_d = layer_s2[static_cast<uint64_t>(tk.expert_id) * 3u + 2u];

        uint32_t n_p2 = 0u;
        uint32_t n_p1 = 0u;
        moe_split_tiles_prefill(tk.assign_cnt, n_p2, n_p1);
        uint32_t p2_units = n_p2 * kP2NTiles;

        if (local_u < p2_units) {
            uint32_t m_tile = local_u / kP2NTiles;
            uint32_t n_tile = local_u % kP2NTiles;
            uint32_t m_off = m_tile * 32u;
            uint32_t m_cnt = tk.assign_cnt - m_off;
            if (m_cnt > 32u) {
                m_cnt = 32u;
            }
            bool has_m1 = (m_cnt > 16u);
            uint32_t assign_base = tk.assign_off + m_off;
            uint32_t r_base = n_tile * kP2NTile + warp * 16u;

            if (tid < m_cnt) {
                uint32_t ai = assign_base + tid;
                s_dst_row[tid] = a.plan->token_idx[ai] * QWEN4_TOP_K + a.plan->topk_slot[ai];
                s_rw[tid] = a.plan->token_weight[ai] * s2_d;
            }

            const uint4* my_h0 = (ld_r0 < m_cnt)
                                     ? reinterpret_cast<const uint4*>(
                                           a.gpu_inter + static_cast<uint64_t>(assign_base + ld_r0) * QWEN4_MOE_INTER)
                                     : nullptr;
            const uint4* my_h1 = (ld_r1 < m_cnt)
                                     ? reinterpret_cast<const uint4*>(
                                           a.gpu_inter + static_cast<uint64_t>(assign_base + ld_r1) * QWEN4_MOE_INTER)
                                     : nullptr;

            if (my_h0 != nullptr) {
                cp_async_cg_16(&s_buf.a_bf16[0][ld_r0][ld_col_u4 * 8u], my_h0 + ld_col_u4);
            } else {
                uint4 z = {0u, 0u, 0u, 0u};
                reinterpret_cast<uint4*>(s_buf.a_bf16[0][ld_r0])[ld_col_u4] = z;
                reinterpret_cast<uint4*>(s_buf.a_bf16[1][ld_r0])[ld_col_u4] = z;
            }
            if (has_m1) {
                if (my_h1 != nullptr) {
                    cp_async_cg_16(&s_buf.a_bf16[0][ld_r1][ld_col_u4 * 8u], my_h1 + ld_col_u4);
                } else {
                    uint4 z = {0u, 0u, 0u, 0u};
                    reinterpret_cast<uint4*>(s_buf.a_bf16[0][ld_r1])[ld_col_u4] = z;
                    reinterpret_cast<uint4*>(s_buf.a_bf16[1][ld_r1])[ld_col_u4] = z;
                }
            }
            cp_async_commit();

            uint32_t row_a = r_base + group_id;
            uint32_t row_b = r_base + 8u + group_id;
            const uint4* dwa_row = reinterpret_cast<const uint4*>(down_w + static_cast<uint64_t>(row_a) * 256u);
            const uint4* dwb_row = reinterpret_cast<const uint4*>(down_w + static_cast<uint64_t>(row_b) * 256u);
            const uint2* dsa_row = reinterpret_cast<const uint2*>(down_s + static_cast<uint64_t>(row_a) * 32u);
            const uint2* dsb_row = reinterpret_cast<const uint2*>(down_s + static_cast<uint64_t>(row_b) * 32u);

            uint2 dsa_all = dsa_row[tid_in_grp];
            uint2 dsb_all = dsb_row[tid_in_grp];
            uint4 dwa_c = dwa_row[tid_in_grp];
            uint4 dwb_c = dwb_row[tid_in_grp];

            cp_async_wait_all();
            __syncthreads();

            float da0 = 0.0f, da1 = 0.0f, da2 = 0.0f, da3 = 0.0f;
            float db0 = 0.0f, db1 = 0.0f, db2 = 0.0f, db3 = 0.0f;
            float da4 = 0.0f, da5 = 0.0f, da6 = 0.0f, da7 = 0.0f;
            float db4 = 0.0f, db5 = 0.0f, db6 = 0.0f, db7 = 0.0f;

#pragma unroll 1
            for (uint32_t kc = 0u; kc < 4u; ++kc) {
                uint32_t cur = kc & 1u;
                uint32_t nxt = cur ^ 1u;

                uint4 dwa_n, dwb_n;
                if (kc + 1u < 4u) {
                    uint32_t h_off = (kc + 1u) * 16u + ld_col_u4;
                    if (my_h0 != nullptr) {
                        cp_async_cg_16(&s_buf.a_bf16[nxt][ld_r0][ld_col_u4 * 8u], my_h0 + h_off);
                    }
                    if (my_h1 != nullptr) {
                        cp_async_cg_16(&s_buf.a_bf16[nxt][ld_r1][ld_col_u4 * 8u], my_h1 + h_off);
                    }
                    cp_async_commit();
                    uint32_t w_off = (kc + 1u) * 4u + tid_in_grp;
                    dwa_n = dwa_row[w_off];
                    dwb_n = dwb_row[w_off];
                }

                uint32_t ev_lane = (tid_in_grp << 3u) | kc;
                uint32_t od_lane = (tid_in_grp << 3u) | 4u | kc;

#pragma unroll
                for (uint32_t h2 = 0u; h2 < 2u; ++h2) {
                    uint32_t ae = __shfl_sync(0xFFFFFFFFu, (h2 == 0u) ? dsa_all.x : dsa_all.y, ev_lane);
                    uint32_t ao = __shfl_sync(0xFFFFFFFFu, (h2 == 0u) ? dsa_all.x : dsa_all.y, od_lane);
                    uint32_t be = __shfl_sync(0xFFFFFFFFu, (h2 == 0u) ? dsb_all.x : dsb_all.y, ev_lane);
                    uint32_t bo = __shfl_sync(0xFFFFFFFFu, (h2 == 0u) ? dsb_all.x : dsb_all.y, od_lane);
#pragma unroll
                    for (uint32_t g_sub = 0u; g_sub < 4u; ++g_sub) {
                        uint32_t g = h2 * 4u + g_sub;
                        uint32_t src_t = g >> 1u;
                        uint32_t src_lane = (group_id << 2u) | src_t;
                        uint32_t a_rlo = ((g & 1u) == 0u) ? dwa_c.x : dwa_c.z;
                        uint32_t a_rhi = ((g & 1u) == 0u) ? dwa_c.y : dwa_c.w;
                        uint32_t b_rlo = ((g & 1u) == 0u) ? dwb_c.x : dwb_c.z;
                        uint32_t b_rhi = ((g & 1u) == 0u) ? dwb_c.y : dwb_c.w;

                        uint32_t alo = __shfl_sync(0xFFFFFFFFu, a_rlo, src_lane);
                        uint32_t ahi = __shfl_sync(0xFFFFFFFFu, a_rhi, src_lane);
                        uint32_t blo = __shfl_sync(0xFFFFFFFFu, b_rlo, src_lane);
                        uint32_t bhi = __shfl_sync(0xFFFFFFFFu, b_rhi, src_lane);

                        uint32_t aq16 = prmt_b32(alo, ahi, q_sel);
                        uint32_t bq16 = prmt_b32(blo, bhi, q_sel);
                        uint32_t ab0, ab1, bb0, bb1;
                        unpack_fp4x4_to_bf16x2(aq16, ab0, ab1);
                        unpack_fp4x4_to_bf16x2(bq16, bb0, bb1);

                        uint32_t sc_sel = g_sub | ((g_sub + 4u) << 4u);
                        float2 a_sc = fp8x2_to_f32x2_fast(static_cast<uint16_t>(prmt_b32(ae, ao, sc_sel)));
                        float2 b_sc = fp8x2_to_f32x2_fast(static_cast<uint16_t>(prmt_b32(be, bo, sc_sel)));

                        uint32_t a0, a1, a2, a3;
                        ldmatrix_x4_b16(a0, a1, a2, a3, &s_buf.a_bf16[cur][ldsm_row][g * 16u + ldsm_col_off]);
                        float ta0, ta1, ta2, ta3, tb0, tb1, tb2, tb3;
                        mma_m16n8k16_bf16_zero(ta0, ta1, ta2, ta3, a0, a1, a2, a3, ab0, ab1);
                        mma_m16n8k16_bf16_zero(tb0, tb1, tb2, tb3, a0, a1, a2, a3, bb0, bb1);
                        da0 = fmaf(ta0, a_sc.x, da0);
                        da1 = fmaf(ta1, a_sc.y, da1);
                        da2 = fmaf(ta2, a_sc.x, da2);
                        da3 = fmaf(ta3, a_sc.y, da3);
                        db0 = fmaf(tb0, b_sc.x, db0);
                        db1 = fmaf(tb1, b_sc.y, db1);
                        db2 = fmaf(tb2, b_sc.x, db2);
                        db3 = fmaf(tb3, b_sc.y, db3);

                        if (has_m1) {
                            ldmatrix_x4_b16(a0, a1, a2, a3, &s_buf.a_bf16[cur][16u + ldsm_row][g * 16u + ldsm_col_off]);
                            mma_m16n8k16_bf16_zero(ta0, ta1, ta2, ta3, a0, a1, a2, a3, ab0, ab1);
                            mma_m16n8k16_bf16_zero(tb0, tb1, tb2, tb3, a0, a1, a2, a3, bb0, bb1);
                            da4 = fmaf(ta0, a_sc.x, da4);
                            da5 = fmaf(ta1, a_sc.y, da5);
                            da6 = fmaf(ta2, a_sc.x, da6);
                            da7 = fmaf(ta3, a_sc.y, da7);
                            db4 = fmaf(tb0, b_sc.x, db4);
                            db5 = fmaf(tb1, b_sc.y, db5);
                            db6 = fmaf(tb2, b_sc.x, db6);
                            db7 = fmaf(tb3, b_sc.y, db7);
                        }
                    }
                }

                if (kc + 1u < 4u) {
                    cp_async_wait_all();
                    __syncthreads();
                    dwa_c = dwa_n;
                    dwb_c = dwb_n;
                }
            }

            uint32_t col_a = r_base + tid_in_grp * 2u;
            uint32_t col_b = col_a + 8u;
            if (group_id < m_cnt) {
                uint64_t out_base = static_cast<uint64_t>(s_dst_row[group_id]) * QWEN4_HIDDEN_SIZE;
                float w = s_rw[group_id];
                *reinterpret_cast<float2*>(a.gpu_slot_out + out_base + col_a) = make_float2(da0 * w, da1 * w);
                *reinterpret_cast<float2*>(a.gpu_slot_out + out_base + col_b) = make_float2(db0 * w, db1 * w);
            }
            if (group_id + 8u < m_cnt) {
                uint64_t out_base = static_cast<uint64_t>(s_dst_row[group_id + 8u]) * QWEN4_HIDDEN_SIZE;
                float w = s_rw[group_id + 8u];
                *reinterpret_cast<float2*>(a.gpu_slot_out + out_base + col_a) = make_float2(da2 * w, da3 * w);
                *reinterpret_cast<float2*>(a.gpu_slot_out + out_base + col_b) = make_float2(db2 * w, db3 * w);
            }
            if (has_m1) {
                if (group_id + 16u < m_cnt) {
                    uint64_t out_base = static_cast<uint64_t>(s_dst_row[group_id + 16u]) * QWEN4_HIDDEN_SIZE;
                    float w = s_rw[group_id + 16u];
                    *reinterpret_cast<float2*>(a.gpu_slot_out + out_base + col_a) = make_float2(da4 * w, da5 * w);
                    *reinterpret_cast<float2*>(a.gpu_slot_out + out_base + col_b) = make_float2(db4 * w, db5 * w);
                }
                if (group_id + 24u < m_cnt) {
                    uint64_t out_base = static_cast<uint64_t>(s_dst_row[group_id + 24u]) * QWEN4_HIDDEN_SIZE;
                    float w = s_rw[group_id + 24u];
                    *reinterpret_cast<float2*>(a.gpu_slot_out + out_base + col_a) = make_float2(da6 * w, da7 * w);
                    *reinterpret_cast<float2*>(a.gpu_slot_out + out_base + col_b) = make_float2(db6 * w, db7 * w);
                }
            }
            __syncthreads();
        } else {
            uint32_t p1_local = local_u - p2_units;
            uint32_t p1_m_tile = p1_local / p1_n_tiles;
            uint32_t n_tile = p1_local % p1_n_tiles;
            uint32_t r_base = n_tile * p1_n_tile;
            uint32_t m_off = p1_m_tile * 4u;
            uint32_t m_cnt = tk.assign_cnt - m_off;
            if (m_cnt > 4u) {
                m_cnt = 4u;
            }
            uint32_t assign_base = tk.assign_off + m_off;

            if (tid < m_cnt) {
                uint32_t ai = assign_base + tid;
                s_dst_row[tid] = a.plan->token_idx[ai] * QWEN4_TOP_K + a.plan->topk_slot[ai];
                s_rw[tid] = a.plan->token_weight[ai] * s2_d;
            }
            uint32_t m_ld = tid >> 6u;
            uint32_t col_u4 = tid & 63u;
            if (m_ld < m_cnt) {
                const uint4* hr = reinterpret_cast<const uint4*>(
                    a.gpu_inter + static_cast<uint64_t>(assign_base + m_ld) * QWEN4_MOE_INTER);
                uint4 v = hr[col_u4];
                uint32_t dst_hl = col_u4 >> 2u;
                uint32_t j_b = (col_u4 & 3u) * 4u;
                s_buf.h_bf2[m_ld][j_b + 0u][dst_hl] = v.x;
                s_buf.h_bf2[m_ld][j_b + 1u][dst_hl] = v.y;
                s_buf.h_bf2[m_ld][j_b + 2u][dst_hl] = v.z;
                s_buf.h_bf2[m_ld][j_b + 3u][dst_hl] = v.w;
            }
            __syncthreads();
            down_gemv_rows_compact(s_buf.h_bf2, down_w, down_s, s_dst_row, s_rw, r_base, p1_n_tile, m_cnt, half_warp,
                                   hlane, a.gpu_slot_out);
            __syncthreads();
        }
    }
}

} // extern "C"
