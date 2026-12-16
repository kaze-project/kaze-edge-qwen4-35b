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

__device__ __forceinline__ uint64_t l2_evict_first_pol() {
    uint64_t pol = 0ULL;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800 &&                                                                  \
    (__CUDACC_VER_MAJOR__ > 13 || (__CUDACC_VER_MAJOR__ == 13 && __CUDACC_VER_MINOR__ >= 4))
    asm("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol));
#endif
    return pol;
}

__device__ __forceinline__ uint4 ld_evict_first_256b_u4(const void* ptr, uint64_t pol) {
    uint4 out;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800 &&                                                                  \
    (__CUDACC_VER_MAJOR__ > 13 || (__CUDACC_VER_MAJOR__ == 13 && __CUDACC_VER_MINOR__ >= 4))
    asm volatile("ld.global.nc.L1::no_allocate.L2::cache_hint.L2::256B.v4.u32 {%0, %1, %2, %3}, [%4], %5;"
                 : "=r"(out.x), "=r"(out.y), "=r"(out.z), "=r"(out.w)
                 : "l"(ptr), "l"(pol));
#else
    (void)pol;
    asm volatile("ld.global.cs.L2::256B.v4.b32 {%0, %1, %2, %3}, [%4];"
                 : "=r"(out.x), "=r"(out.y), "=r"(out.z), "=r"(out.w)
                 : "l"(ptr));
#endif
    return out;
}

__device__ __forceinline__ uint16_t ld_evict_first_u16(const void* ptr, uint64_t pol) {
    uint16_t out;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800 &&                                                                  \
    (__CUDACC_VER_MAJOR__ > 13 || (__CUDACC_VER_MAJOR__ == 13 && __CUDACC_VER_MINOR__ >= 4))
    asm volatile("ld.global.nc.L2::cache_hint.u16 %0, [%1], %2;" : "=h"(out) : "l"(ptr), "l"(pol));
#else
    (void)pol;
    out = __ldg(reinterpret_cast<const uint16_t*>(ptr));
#endif
    return out;
}

__device__ __forceinline__ uint4 ld_cs_u4(const uint4* ptr) {
    return ld_evict_first_256b_u4(ptr, l2_evict_first_pol());
}

__device__ __forceinline__ uint4 ld_cs_256b_u4(const uint4* ptr) {
    return ld_evict_first_256b_u4(ptr, l2_evict_first_pol());
}

__device__ __forceinline__ uint16_t ld_cs_u16(const uint16_t* ptr) {
    uint16_t out;
    asm volatile("ld.global.cs.u16 %0, [%1];" : "=h"(out) : "l"(ptr));
    return out;
}

// Register-only dot of 8 NVFP4 nibbles (32 bits) with 8 BF16 activations (1 uint4).
__device__ __forceinline__ void dot_fp4x8_u4(uint32_t q32, uint4 x_u4, float& acc) {
    uint32_t w01, w23;
    unpack_fp4x4_to_bf16x2(q32, w01, w23);
    float s0 = fmaf(__uint_as_float(w01 << 16u), __uint_as_float(x_u4.x << 16u),
                    __uint_as_float(w01 & 0xFFFF0000u) * __uint_as_float(x_u4.x & 0xFFFF0000u));
    float s1 = fmaf(__uint_as_float(w23 << 16u), __uint_as_float(x_u4.y << 16u),
                    __uint_as_float(w23 & 0xFFFF0000u) * __uint_as_float(x_u4.y & 0xFFFF0000u));
    unpack_fp4x4_to_bf16x2(q32 >> 16u, w01, w23);
    float s2 = fmaf(__uint_as_float(w01 << 16u), __uint_as_float(x_u4.z << 16u),
                    __uint_as_float(w01 & 0xFFFF0000u) * __uint_as_float(x_u4.z & 0xFFFF0000u));
    float s3 = fmaf(__uint_as_float(w23 << 16u), __uint_as_float(x_u4.w << 16u),
                    __uint_as_float(w23 & 0xFFFF0000u) * __uint_as_float(x_u4.w & 0xFFFF0000u));
    acc += (s0 + s1) + (s2 + s3);
}

// Fast branchless NVFP4 dot using hardware `cvt.rn.f16x2.e4m3x2` (for valid non-NaN NVFP4 block scales).
__device__ __forceinline__ float dot_fp4x32_scaled_fast(uint4 q, uint16_t sc_raw, uint4 x0, uint4 x1, uint4 x2,
                                                        uint4 x3) {
    float b0 = 0.0f;
    float b1 = 0.0f;
    dot_fp4x8_u4(q.x, x0, b0);
    dot_fp4x8_u4(q.y, x1, b0);
    dot_fp4x8_u4(q.z, x2, b1);
    dot_fp4x8_u4(q.w, x3, b1);
    float2 sc = fp8x2_to_f32x2_fast(sc_raw);
    return fmaf(b0, sc.x, b1 * sc.y);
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

struct Nvfp4Chunk {
    uint4 q;
    uint16_t s;
};

struct Nvfp4MmaFrag {
    Nvfp4Chunk r0;
    Nvfp4Chunk r1;
    uint32_t x[16];
};

__device__ __forceinline__ Nvfp4Chunk load_nvfp4_chunk(const uint8_t* codes, const uint8_t* scales, uint32_t c,
                                                       uint64_t pol) {
    Nvfp4Chunk ch;
    ch.q = ld_evict_first_256b_u4(codes + static_cast<uint64_t>(c) * 16u, pol);
    ch.s = ld_evict_first_u16(scales + static_cast<uint64_t>(c) * 2u, pol);
    return ch;
}

__device__ __forceinline__ void load_nvfp4_x(Nvfp4MmaFrag& f, const __nv_bfloat16* xrow, uint32_t c) {
    if (xrow != nullptr) {
        const uint4* xp = reinterpret_cast<const uint4*>(xrow + static_cast<uint64_t>(c) * 32u);
#pragma unroll
        for (uint32_t v = 0u; v < 4u; ++v) {
            uint4 q = __ldg(xp + v);
            f.x[4u * v + 0u] = q.x;
            f.x[4u * v + 1u] = q.y;
            f.x[4u * v + 2u] = q.z;
            f.x[4u * v + 3u] = q.w;
        }
    } else {
#pragma unroll
        for (uint32_t v = 0u; v < 16u; ++v) {
            f.x[v] = 0u;
        }
    }
}

// Stream 32 NVFP4 weights (2 block-16 scales) x 2 row groups into 8 BF16 Tensor Core `m16n8k16` MMAs (exact in BF16!).
__device__ __forceinline__ void mma_nvfp4_frag(const Nvfp4MmaFrag& f, float (&d)[4]) {
    float2 s0f = fp8x2_to_f32x2_fast(f.r0.s);
    __nv_bfloat162 s0_lo = __float2bfloat162_rn(s0f.x);
    __nv_bfloat162 s0_hi = __float2bfloat162_rn(s0f.y);
    float2 s1f = fp8x2_to_f32x2_fast(f.r1.s);
    __nv_bfloat162 s1_lo = __float2bfloat162_rn(s1f.x);
    __nv_bfloat162 s1_hi = __float2bfloat162_rn(s1f.y);

    const uint32_t w0[4] = {f.r0.q.x, f.r0.q.y, f.r0.q.z, f.r0.q.w};
    const uint32_t w1[4] = {f.r1.q.x, f.r1.q.y, f.r1.q.z, f.r1.q.w};
#pragma unroll
    for (uint32_t w = 0u; w < 4u; ++w) {
        __nv_bfloat162 sc0 = (w < 2u) ? s0_lo : s0_hi;
        __nv_bfloat162 sc1 = (w < 2u) ? s1_lo : s1_hi;
#pragma unroll
        for (uint32_t half = 0u; half < 2u; ++half) {
            uint32_t a0, a1, b0, b1;
            unpack_fp4x4_to_bf16x2((half == 0u) ? w0[w] : (w0[w] >> 16u), a0, a1);
            unpack_fp4x4_to_bf16x2((half == 0u) ? w1[w] : (w1[w] >> 16u), b0, b1);
            __nv_bfloat162 ca0 = __hmul2(*reinterpret_cast<const __nv_bfloat162*>(&a0), sc0);
            __nv_bfloat162 ca1 = __hmul2(*reinterpret_cast<const __nv_bfloat162*>(&a1), sc0);
            __nv_bfloat162 cb0 = __hmul2(*reinterpret_cast<const __nv_bfloat162*>(&b0), sc1);
            __nv_bfloat162 cb1 = __hmul2(*reinterpret_cast<const __nv_bfloat162*>(&b1), sc1);
            uint32_t ra0 = *reinterpret_cast<const uint32_t*>(&ca0);
            uint32_t ra1 = *reinterpret_cast<const uint32_t*>(&ca1);
            uint32_t rb0 = *reinterpret_cast<const uint32_t*>(&cb0);
            uint32_t rb1 = *reinterpret_cast<const uint32_t*>(&cb1);
            uint32_t idx = 2u * w + half;
            mma_m16n8k16_bf16_acc(d[0], d[1], d[2], d[3], ra0, rb0, ra1, rb1, f.x[2u * idx], f.x[2u * idx + 1u]);
        }
    }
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
__device__ __forceinline__ void eval_gate_up_u4_scaled(uint4 gw, uint4 uw, uint16_t gs_raw, uint16_t us_raw,
                                                       const uint32_t (*s_x_bf2)[32][34], uint32_t j_base,
                                                       uint32_t lane, float (&ga)[M_CNT], float (&ua)[M_CNT]) {
    float gbe[M_CNT], gbo[M_CNT], ube[M_CNT], ubo[M_CNT];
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
    float2 gsc = fp8x2_to_f32x2_fast(gs_raw);
    float2 usc = fp8x2_to_f32x2_fast(us_raw);
#pragma unroll
    for (int m = 0; m < M_CNT; ++m) {
        ga[m] = fmaf(gbe[m], gsc.x, fmaf(gbo[m], gsc.y, ga[m]));
        ua[m] = fmaf(ube[m], usc.x, fmaf(ubo[m], usc.y, ua[m]));
    }
}

// High-occupancy pipelined NVFP4 Gate+Up GEMV: zero lane-16 transpose shuffles, hardware FP8 cvt, 2-row prefetch!
template <int M_CNT>
__device__ __forceinline__ void
gate_up_gemv_rows(const uint32_t (*s_x_bf2)[32][34], const uint8_t* gate_w, const uint8_t* gate_s, const uint8_t* up_w,
                  const uint8_t* up_s, float s2_g, float s2_u, uint32_t r_base, uint32_t n_tile, uint32_t assign_base,
                  uint32_t warp, uint32_t lane, __nv_bfloat16* gpu_inter) {
    uint32_t iters = n_tile >> 3u; // 1 (for 8), 2 (for 16), or 4 (for 32)
    uint32_t row0 = r_base + warp;

    const uint4* gw_p = reinterpret_cast<const uint4*>(gate_w + static_cast<uint64_t>(row0) * 1024u) + lane;
    const uint16_t* gs_p = reinterpret_cast<const uint16_t*>(gate_s + static_cast<uint64_t>(row0) * 128u) + lane;
    const uint4* uw_p = reinterpret_cast<const uint4*>(up_w + static_cast<uint64_t>(row0) * 1024u) + lane;
    const uint16_t* us_p = reinterpret_cast<const uint16_t*>(up_s + static_cast<uint64_t>(row0) * 128u) + lane;

    uint4 gw0_cur = ld_cs_256b_u4(gw_p);
    uint4 uw0_cur = ld_cs_256b_u4(uw_p);
    uint4 gw1_cur = ld_cs_256b_u4(gw_p + 32u);
    uint4 uw1_cur = ld_cs_256b_u4(uw_p + 32u);
    uint16_t gs0_cur = __ldg(gs_p);
    uint16_t us0_cur = __ldg(us_p);
    uint16_t gs1_cur = __ldg(gs_p + 32u);
    uint16_t us1_cur = __ldg(us_p + 32u);

#pragma unroll 1
    for (uint32_t iter = 0u; iter < iters; ++iter) {
        uint32_t row = row0 + iter * 8u;
        uint4 gw0_nxt = make_uint4(0u, 0u, 0u, 0u), uw0_nxt = make_uint4(0u, 0u, 0u, 0u);
        uint4 gw1_nxt = make_uint4(0u, 0u, 0u, 0u), uw1_nxt = make_uint4(0u, 0u, 0u, 0u);
        uint16_t gs0_nxt = 0u, us0_nxt = 0u, gs1_nxt = 0u, us1_nxt = 0u;
        if (iter + 1u < iters) {
            uint64_t w_off = static_cast<uint64_t>(iter + 1u) * 8u * 64u;
            uint64_t s_off = static_cast<uint64_t>(iter + 1u) * 8u * 64u;
            gw0_nxt = ld_cs_256b_u4(gw_p + w_off);
            uw0_nxt = ld_cs_256b_u4(uw_p + w_off);
            gw1_nxt = ld_cs_256b_u4(gw_p + w_off + 32u);
            uw1_nxt = ld_cs_256b_u4(uw_p + w_off + 32u);
            gs0_nxt = __ldg(gs_p + s_off);
            us0_nxt = __ldg(us_p + s_off);
            gs1_nxt = __ldg(gs_p + s_off + 32u);
            us1_nxt = __ldg(us_p + s_off + 32u);
        }

        float ga[M_CNT], ua[M_CNT];
#pragma unroll
        for (int m = 0; m < M_CNT; ++m) {
            ga[m] = 0.0f;
            ua[m] = 0.0f;
        }
        eval_gate_up_u4_scaled<M_CNT>(gw0_cur, uw0_cur, gs0_cur, us0_cur, s_x_bf2, 0u, lane, ga, ua);
        eval_gate_up_u4_scaled<M_CNT>(gw1_cur, uw1_cur, gs1_cur, us1_cur, s_x_bf2, 16u, lane, ga, ua);

#pragma unroll
        for (int m = 0; m < M_CNT; ++m) {
            float g_tot = warp_reduce_sum(ga[m]);
            float u_tot = warp_reduce_sum(ua[m]);
            if (lane == 0u) {
                float h_val = silu_dev(g_tot * s2_g) * (u_tot * s2_u);
                gpu_inter[static_cast<uint64_t>(assign_base + static_cast<uint32_t>(m)) * QWEN4_MOE_INTER + row] =
                    __float2bfloat16(h_val);
            }
        }
        gw0_cur = gw0_nxt;
        uw0_cur = uw0_nxt;
        gw1_cur = gw1_nxt;
        uw1_cur = uw1_nxt;
        gs0_cur = gs0_nxt;
        us0_cur = us0_nxt;
        gs1_cur = gs1_nxt;
        us1_cur = us1_nxt;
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
    float2 sc = fp8x2_to_f32x2_fast(ds_raw);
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
        float tot = half_warp_reduce_sum(fmaf(b0[m], sc.x, b1[m] * sc.y));
        if (hlane == 0u) {
            gpu_slot_out[static_cast<uint64_t>(dst_row[m]) * QWEN4_HIDDEN_SIZE + row] = tot * rw_sc[m];
        }
    }
}

// High-occupancy 2-row software-pipelined NVFP4 Down GEMV (4 CTAs/SM, ld_cs_256b_u4 + __ldg scales!).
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

    uint32_t iters = n_tile >> 4u; // 2 (for 32), 4 (for 64), or 8 (for 128)
    uint32_t row0 = r_base + half_warp;
    const uint4* dw_p = reinterpret_cast<const uint4*>(down_w + static_cast<uint64_t>(row0) * 256u) + hlane;
    const uint16_t* ds_p = reinterpret_cast<const uint16_t*>(down_s + static_cast<uint64_t>(row0) * 32u) + hlane;
    uint4 dw_cur = ld_cs_256b_u4(dw_p);
    uint16_t ds_cur = __ldg(ds_p);
#pragma unroll 1
    for (uint32_t iter = 0u; iter < iters; ++iter) {
        uint32_t row = row0 + iter * 16u;
        uint4 dw_nxt = make_uint4(0u, 0u, 0u, 0u);
        uint16_t ds_nxt = 0u;
        if (iter + 1u < iters) {
            uint64_t off = static_cast<uint64_t>(iter + 1u) * 16u * 16u;
            dw_nxt = ld_cs_256b_u4(dw_p + off);
            ds_nxt = __ldg(ds_p + off);
        }
        finish_down_row<M_CNT>(dw_cur, ds_cur, s_h_bf2, row, dst_row, rw_sc, hlane, gpu_slot_out);
        dw_cur = dw_nxt;
        ds_cur = ds_nxt;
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
        uint4 gw0 = ld_cs_256b_u4(gw_ptr + lane);
        uint4 uw0 = ld_cs_256b_u4(uw_ptr + lane);
        uint4 gw1 = ld_cs_256b_u4(gw_ptr + 32u + lane);
        uint4 uw1 = ld_cs_256b_u4(uw_ptr + 32u + lane);
        uint16_t gs0 = __ldg(gs_ptr + lane);
        uint16_t us0 = __ldg(us_ptr + lane);
        uint16_t gs1 = __ldg(gs_ptr + 32u + lane);
        uint16_t us1 = __ldg(us_ptr + 32u + lane);

#pragma unroll 1
        for (uint32_t m = 0u; m < m_cnt; ++m) {
            float ga[1] = {0.0f};
            float ua[1] = {0.0f};
            eval_gate_up_u4_scaled<1>(gw0, uw0, gs0, us0, s_x_bf2 + m, 0u, lane, ga, ua);
            eval_gate_up_u4_scaled<1>(gw1, uw1, gs1, us1, s_x_bf2 + m, 16u, lane, ga, ua);
            float g_tot = warp_reduce_sum(ga[0]);
            float u_tot = warp_reduce_sum(ua[0]);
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
    const uint4* dw_p = reinterpret_cast<const uint4*>(down_w + static_cast<uint64_t>(row0) * 256u) + hlane;
    const uint16_t* ds_p = reinterpret_cast<const uint16_t*>(down_s + static_cast<uint64_t>(row0) * 32u) + hlane;
    uint4 dw_cur = ld_cs_256b_u4(dw_p);
    uint16_t ds_cur = __ldg(ds_p);
#pragma unroll 1
    for (uint32_t iter = 0u; iter < iters; ++iter) {
        uint32_t row = row0 + iter * 16u;
        uint4 dw_nxt = make_uint4(0u, 0u, 0u, 0u);
        uint16_t ds_nxt = 0u;
        if (iter + 1u < iters) {
            uint64_t off = static_cast<uint64_t>(iter + 1u) * 16u * 16u;
            dw_nxt = ld_cs_256b_u4(dw_p + off);
            ds_nxt = __ldg(ds_p + off);
        }
        float2 sc = fp8x2_to_f32x2_fast(ds_cur);
#pragma unroll 1
        for (uint32_t m = 0u; m < m_cnt; ++m) {
            float b0[1] = {0.0f};
            float b1[1] = {0.0f};
            dot_fp4x4_down<1, 18>(dw_cur.x, s_h_bf2 + m, 0u, hlane, b0);
            dot_fp4x4_down<1, 18>(dw_cur.x >> 16u, s_h_bf2 + m, 2u, hlane, b0);
            dot_fp4x4_down<1, 18>(dw_cur.y, s_h_bf2 + m, 4u, hlane, b0);
            dot_fp4x4_down<1, 18>(dw_cur.y >> 16u, s_h_bf2 + m, 6u, hlane, b0);
            dot_fp4x4_down<1, 18>(dw_cur.z, s_h_bf2 + m, 8u, hlane, b1);
            dot_fp4x4_down<1, 18>(dw_cur.z >> 16u, s_h_bf2 + m, 10u, hlane, b1);
            dot_fp4x4_down<1, 18>(dw_cur.w, s_h_bf2 + m, 12u, hlane, b1);
            dot_fp4x4_down<1, 18>(dw_cur.w >> 16u, s_h_bf2 + m, 14u, hlane, b1);
            float tot = half_warp_reduce_sum(fmaf(b0[0], sc.x, b1[0] * sc.y));
            if (hlane == 0u) {
                gpu_slot_out[static_cast<uint64_t>(s_dst_row[m]) * QWEN4_HIDDEN_SIZE + row] = tot * s_rw[m];
            }
        }
        dw_cur = dw_nxt;
        ds_cur = ds_nxt;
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

// Packed launch struct for fused M=1 UVA-miss + `moe_gpu_nvfp4_gate_up_m1` (72 B).
struct MoeGpuGateUpM1Args {
    const __nv_bfloat16* x_in;   // [1, 2048] (0)
    uint8_t* expert_cache;       // vram_vmm byte_pool (8)
    const float* moe_scale2_dev; // [num_layers, 256, 3] (16)
    const Qwen4GpuMoePlan* plan; // vram_static (24)
    __nv_bfloat16* gpu_inter;    // [QWEN4_MAX_ASSIGN, 512] (32)
    const uint8_t* host_weights; // host_pinned optional (nullptr => cache-only) (40)
    const uint8_t* host_scales;  // host_pinned optional (48)
    uint32_t layer;              // (56)
    uint32_t pad;                // (60)
    uint64_t pad2;               // (64)
};
static_assert(sizeof(MoeGpuGateUpM1Args) == 72u, "MoeGpuGateUpM1Args size mismatch");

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

// Packed launch struct for fused decode NVFP4 Down + Shared Gate + CPU Merge + HC Combine (96 B).
struct MoeDownCombineM1Args {
    const __nv_bfloat16* gpu_inter;  // [QWEN4_MAX_ASSIGN, 512]
    const uint8_t* expert_cache;     // vram_vmm byte_pool
    const float* moe_scale2_dev;     // [num_layers, 256, 3]
    const Qwen4GpuMoePlan* gpu_plan; // vram_static
    const __nv_bfloat16* x_mixed;    // [tokens, 2048] (or `float* sh_gate_scalar[tokens]`)
    const __nv_bfloat16* shared_out; // [tokens, 2048]
    const __nv_bfloat16* sh_gate_w;  // [2048]
    const float* mb_io_y;            // host_mapped [tokens, 2048]
    const Qwen4CpuMoePlan* cpu_plan; // host_mapped
    __nv_bfloat16* h_streams;        // [tokens, 8192] in-place += inj_w[s] * block_out[d]
    const float* inj_w;              // [tokens, 4]
    uint32_t layer;
    uint32_t pad;
};
static_assert(sizeof(MoeDownCombineM1Args) == 96u, "MoeDownCombineM1Args size mismatch");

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

// Startup UVA prewarm (`init` program): bulk-copy `min(live_slots, num_layers * 256)` experts from `host_pinned`
// into `expert_cache` VRAM at full PCIe Gen4 x16 speed (~0.72 s once, 0 B extra RSS) for 100% hit rate from token #1!
// Grid: (128, 1, 1), Block: (256, 1, 1).
__global__ void moe_prewarm_cache_uva(const uint8_t* __restrict__ host_weights, const uint8_t* __restrict__ host_scales,
                                      uint8_t* __restrict__ expert_cache, const uint64_t* __restrict__ expert_cap,
                                      int32_t* __restrict__ cache_slot_owner, int32_t* __restrict__ expert_to_slot,
                                      uint64_t* __restrict__ slot_last_used, uint64_t* __restrict__ lru_clock,
                                      uint32_t max_cache_slots, uint32_t num_layers) {
    if (host_weights == nullptr || host_scales == nullptr || expert_cap == nullptr) {
        return;
    }
    uint64_t cap_bytes = expert_cap[0];
    uint32_t live_slots = static_cast<uint32_t>(cap_bytes / static_cast<uint64_t>(QWEN4_EXPERT_BYTES));
    if (live_slots > max_cache_slots) {
        live_slots = max_cache_slots;
    }
    uint32_t total_exp = num_layers * QWEN4_NUM_EXPERTS;
    uint32_t fill_n = (live_slots < total_exp) ? live_slots : total_exp;
    if (fill_n == 0u) {
        return;
    }

    constexpr uint32_t kU4W = QWEN4_EXPERT_W_BYTES / 16u; // 98,304 uint4s
    constexpr uint32_t kU4S = QWEN4_EXPERT_S_BYTES / 16u; // 12,288 uint4s
    uint32_t tid = threadIdx.x;

    for (uint32_t s = blockIdx.x; s < fill_n; s += gridDim.x) {
        const uint4* src_w =
            reinterpret_cast<const uint4*>(host_weights + static_cast<uint64_t>(s) * QWEN4_EXPERT_W_BYTES);
        const uint4* src_s =
            reinterpret_cast<const uint4*>(host_scales + static_cast<uint64_t>(s) * QWEN4_EXPERT_S_BYTES);
        uint4* dst_w = reinterpret_cast<uint4*>(expert_cache + static_cast<uint64_t>(s) * QWEN4_EXPERT_BYTES);
        uint4* dst_s = dst_w + kU4W;

        for (uint32_t off = tid; off < kU4W; off += 512u) {
            uint4 v0 = ld_global_noalloc_u4(src_w + off);
            uint4 v1 = ld_global_noalloc_u4(src_w + off + 256u);
            st_global_wt_u4(dst_w + off, v0);
            st_global_wt_u4(dst_w + off + 256u, v1);
        }
        for (uint32_t so = tid; so < kU4S; so += 256u) {
            st_global_wt_u4(dst_s + so, ld_global_noalloc_u4(src_s + so));
        }
        if (tid == 0u) {
            cache_slot_owner[s] = static_cast<int32_t>(s);
            expert_to_slot[s] = static_cast<int32_t>(s);
            slot_last_used[s] = 1ULL;
        }
    }
    if (blockIdx.x == 0u && tid == 0u) {
        lru_clock[0] = 2ULL;
        lru_clock[1] = (static_cast<uint64_t>(fill_n) << 32u) | (static_cast<uint64_t>(live_slots) + 1ULL);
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
            uint16_t slice_cnt[16][QWEN4_NUM_EXPERTS];
            uint16_t item_pos[QWEN4_MAX_ASSIGN];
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
        // Exact fast division: QWEN4_EXPERT_BYTES == 1,769,472 == 27 * 65536 (avoids 64-bit software div!).
        static_assert(QWEN4_EXPERT_BYTES == 27u * 65536u, "QWEN4_EXPERT_BYTES fast-div check");
        uint32_t live = static_cast<uint32_t>(cap_bytes >> 16u) / 27u;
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
    // For large prefill chunks (`tokens >= 64`, ~32 tokens/expert) when >= 2 layers fit in VRAM,
    // keep 100% of misses on GPU (Tensor Cores + PCIe UVA are 5-6x faster than CPU AVX-512 per
    // expert-token and avoid host DDR5 contention with PCIe DMA). Preserve explicit `frac_q16 == 0`.
    uint32_t q = (n_miss * frac_q16) >> 16u;
    if (n_miss > 0u && q == 0u && live_slots > 0u && frac_q16 > 0u) {
        q = 1u;
    }
    if (frac_q16 >= 65535u || (a.tokens >= 64u && live_slots >= (2u * QWEN4_NUM_EXPERTS) && frac_q16 > 0u)) {
        q = n_miss;
    }
    uint32_t avail_slots = (live_slots > n_hits) ? (live_slots - n_hits) : 0u;
    if (q > avail_slots) {
        q = avail_slots;
    }

    // 4. Parallel victim selection for all `q` misses (0..256).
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
        // Belady-optimal cyclic-prefill tail-ring pinning: when `tokens >= 64` touches all 256 experts/layer
        // cyclically across 40 layers with `live_slots < 10240`, pure LRU suffers 0% hit rate (thrashing
        // every layer). Pin slots `[0, live_slots - 256)` permanently and stream misses through the tail
        // 256-slot scratch ring `[live_slots - 256, live_slots)` (guaranteed >= `n_miss` non-active victims!).
        if (need > 0u && a.tokens >= 64u && live_slots >= (2u * QWEN4_NUM_EXPERTS)) {
            uint32_t ring_base = live_slots - QWEN4_NUM_EXPERTS;
            uint32_t s = ring_base + tid;
            int32_t own = a.cache_slot_owner[s];
            bool active = (own >= static_cast<int32_t>(layer_base_gid) &&
                           own < static_cast<int32_t>(layer_base_gid + QWEN4_NUM_EXPERTS) &&
                           s_layer_experts_active[own - static_cast<int32_t>(layer_base_gid)] != 0u);
            uint32_t avail = active ? 0u : 1u;
            uint32_t ring_tot = 0u;
            uint32_t r_off = block_excl_scan_256(avail, s_warp_tot, ring_tot);
            if (avail != 0u && r_off < need) {
                fetch_slots[actual_q + r_off] = s;
            }
            uint32_t take = (ring_tot < need) ? ring_tot : need;
            actual_q += take;
            need -= take;
            __syncthreads();
        }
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
        for (uint32_t s = 0u; s < 16u; ++s) {
            s_u.scat.slice_cnt[s][tid] = 0u;
        }
        __syncthreads();

        // 16 parallel deterministic slices (2 threads/warp across all 8 warps, reads L2-hot `a.top_ids` directly).
        uint32_t slice_len = (total_assigns + 15u) >> 4u;
        if (lane < 2u) {
            uint32_t sid = warp * 2u + lane;
            uint32_t s_lo = sid * slice_len;
            uint32_t s_hi = s_lo + slice_len;
            if (s_hi > total_assigns) {
                s_hi = total_assigns;
            }
            for (uint32_t i = s_lo; i < s_hi; ++i) {
                int32_t eid = __ldg(a.top_ids + i);
                if (eid >= 0 && eid < static_cast<int32_t>(QWEN4_NUM_EXPERTS)) {
                    s_u.scat.slice_cnt[sid][eid] += 1u;
                }
            }
        }
        __syncthreads();

        {
            uint32_t run = exp_cursor[tid];
#pragma unroll
            for (uint32_t s = 0u; s < 16u; ++s) {
                uint32_t c = s_u.scat.slice_cnt[s][tid];
                s_u.scat.slice_cnt[s][tid] = static_cast<uint16_t>(run);
                run += c;
            }
        }
        __syncthreads();

        if (lane < 2u) {
            uint32_t sid = warp * 2u + lane;
            uint32_t s_lo = sid * slice_len;
            uint32_t s_hi = s_lo + slice_len;
            if (s_hi > total_assigns) {
                s_hi = total_assigns;
            }
            for (uint32_t i = s_lo; i < s_hi; ++i) {
                int32_t eid = __ldg(a.top_ids + i);
                if (eid >= 0 && eid < static_cast<int32_t>(QWEN4_NUM_EXPERTS)) {
                    s_u.scat.item_pos[i] = s_u.scat.slice_cnt[sid][eid]++;
                }
            }
        }
        __syncthreads();

        for (uint32_t i = tid; i < total_assigns; i += 256u) {
            int32_t eid = __ldg(a.top_ids + i);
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

// Slow-path LRU miss / VMM-shrink / CPU-offload planner for `moe_topk_plan_and_publish[_ak]` (`tokens <= 8`).
// Large scratch arrays live in unused L2-hot `gpu_plan` tail (`token_idx[1024..3327]` + `topk_slot[1024..2047]`,
// cleared back to 0 on exit) so the 100%-resident fast path keeps ~1 KiB SMEM and 0 B stack frame!
__device__ __forceinline__ void moe_topk_plan_slow_path(const MoePlanArgs& a, uint32_t live_slots, uint32_t shrink_hi,
                                                        uint32_t empty_cur, uint32_t frac_q16, uint32_t promote_min_k,
                                                        uint64_t clk, const int32_t* s_fused_ids,
                                                        const float* s_fused_weights) {
    __shared__ uint32_t s_warp_tot[9];
    __shared__ uint64_t s_red_u64[8];
    __shared__ uint32_t s_red_u32[8];
    __shared__ uint32_t s_need_cpu;
    __shared__ uint32_t s_cand_cnt;
    __shared__ uint32_t s_b_cut;
    __shared__ uint32_t s_below;
    __shared__ uint32_t s_in_cut;

    uint32_t* s_cnt = a.gpu_plan->token_idx + 1024u;
    uint32_t* hit_slots = a.gpu_plan->token_idx + 1280u;
    uint32_t* fetch_slots = a.gpu_plan->token_idx + 1536u;
    uint32_t* exp_cursor = a.gpu_plan->token_idx + 1792u;
    uint32_t* s_cand_slot = a.gpu_plan->token_idx + 2048u;
    uint32_t* s_hist = a.gpu_plan->token_idx + 2560u;
    uint32_t* s_hist_pref = a.gpu_plan->token_idx + 2816u;
    uint8_t* s_layer_experts_active = reinterpret_cast<uint8_t*>(a.gpu_plan->token_idx + 3072u);
    uint8_t* hit_ids = s_layer_experts_active + 256u;
    uint8_t* miss_ids = s_layer_experts_active + 512u;
    uint8_t* exp_role = s_layer_experts_active + 768u;
    uint64_t* s_cand_ts = reinterpret_cast<uint64_t*>(a.gpu_plan->topk_slot + 1024u);

    uint32_t tid = threadIdx.x;
    uint32_t lane = tid & 31u;
    uint32_t warp = tid >> 5u;
    uint32_t total_assigns = a.tokens * QWEN4_TOP_K;
    uint32_t layer_base_gid = a.layer * QWEN4_NUM_EXPERTS;

    s_cnt[tid] = 0u;
    s_layer_experts_active[tid] = 0u;
    exp_role[tid] = 0u;
    exp_cursor[tid] = 0u;
    if (tid < total_assigns) {
        a.gpu_plan->gpu_slot_mask[tid] = 0u;
    }
    __syncthreads();

    if (shrink_hi > live_slots) {
        for (uint32_t s = live_slots + tid; s < shrink_hi; s += 256u) {
            int32_t owner = a.cache_slot_owner[s];
            if (owner >= 0) {
                a.expert_to_slot[owner] = -1;
                a.cache_slot_owner[s] = -1;
                a.slot_last_used[s] = 0ULL;
            }
        }
        __syncthreads();
    }

    if (tid < total_assigns) {
        int32_t eid = s_fused_ids[tid];
        if (eid >= 0 && eid < static_cast<int32_t>(QWEN4_NUM_EXPERTS)) {
            atomicAdd(&s_cnt[eid], 1u);
            s_layer_experts_active[eid] = 1u;
        }
    }
    __syncthreads();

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

    uint32_t actual_q = 0u;
    uint32_t new_empty_cur = empty_cur;
    if (q > 0u) {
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

                    s_hist[tid] = 0u;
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
                                    atomicAdd(&s_hist[b], 1u);
                                }
                            }
                        }
                    }
                    __syncthreads();

                    uint32_t h_val = s_hist[tid];
                    uint32_t hist_tot = 0u;
                    uint32_t h_pref = block_excl_scan_256(h_val, s_warp_tot, hist_tot);
                    s_hist_pref[tid] = h_pref;
                    __syncthreads();

                    if (tid == 0u) {
                        uint32_t bc = 255u;
                        for (uint32_t b = 0u; b < 256u; ++b) {
                            if (s_hist_pref[b] + s_hist[b] >= need) {
                                bc = b;
                                break;
                            }
                        }
                        s_b_cut = bc;
                        s_below = s_hist_pref[bc];
                        s_in_cut = s_hist[bc];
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
                                            s_cand_ts[pos] = ts;
                                            s_cand_slot[pos] = s;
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
                            s_cand_ts[tid] = 0xFFFFFFFFFFFFFFFFULL;
                            s_cand_slot[tid] = 0xFFFFFFFFu;
                        }
                        if (tid + 256u >= c_cnt) {
                            s_cand_ts[tid + 256u] = 0xFFFFFFFFFFFFFFFFULL;
                            s_cand_slot[tid + 256u] = 0xFFFFFFFFu;
                        }
                        __syncthreads();
                        bitonic_sort_512(s_cand_ts, s_cand_slot, tid);
                        uint32_t take = (c_cnt < need) ? c_cnt : need;
                        if (tid < take) {
                            fetch_slots[actual_q + tid] = s_cand_slot[tid];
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
                                                s_cand_ts[pos] = ts;
                                                s_cand_slot[pos] = s;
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
                                s_cand_ts[tid] = 0xFFFFFFFFFFFFFFFFULL;
                                s_cand_slot[tid] = 0xFFFFFFFFu;
                            }
                            if (tid + 256u >= c_cnt) {
                                s_cand_ts[tid + 256u] = 0xFFFFFFFFFFFFFFFFULL;
                                s_cand_slot[tid + 256u] = 0xFFFFFFFFu;
                            }
                            __syncthreads();
                            bitonic_sort_512(s_cand_ts, s_cand_slot, tid);
                            uint32_t take = (c_cnt < below) ? c_cnt : below;
                            if (tid < take) {
                                fetch_slots[actual_q + tid] = s_cand_slot[tid];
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
    __syncthreads();
    // Restore unused `gpu_plan` scratch tail to 0 for strict byte-for-byte parity with `moe_plan_and_publish`.
    for (uint32_t i = tid; i < 2304u; i += 256u) {
        a.gpu_plan->token_idx[1024u + i] = 0u;
    }
    for (uint32_t i = tid; i < 1024u; i += 256u) {
        a.gpu_plan->topk_slot[1024u + i] = 0u;
    }

    if (s_need_cpu != 0u) {
        uint32_t total_u4 = (a.tokens * QWEN4_HIDDEN_SIZE) / 8u;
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

// Ultra-lean decode/spec-decode fused softmax top-8 + 100%-resident fast-path ExpertCache planner (`tokens <= 8`).
// M=1 all-hit: 1 barrier, 1 warp, ~1.2 us (vs 7.38 us). M=2..8 all-hit: 3 barriers, 2-warp dedup, ~2.0 us (vs 8.81 us).
template <bool USE_LDCG = false>
__device__ __forceinline__ void moe_topk_plan_decode_core(MoePlanArgs a, const float* __restrict__ router_logits) {
    __shared__ int32_t s_fused_ids[64];
    __shared__ float s_fused_weights[64];
    __shared__ uint8_t s_eid_off[QWEN4_NUM_EXPERTS];
    __shared__ uint32_t s_w0_tasks;
    __shared__ uint32_t s_w0_assigns;
    __shared__ uint32_t s_total_tasks;
    __shared__ uint64_t s_clk0;
    __shared__ uint32_t s_live_slots;
    __shared__ uint32_t s_shrink_hi;
    __shared__ uint32_t s_empty_cur;
    __shared__ uint32_t s_frac_q16;
    __shared__ uint32_t s_promote_min_k;

    uint32_t tid = threadIdx.x;
    uint32_t lane = tid & 31u;
    uint32_t warp = tid >> 5u;
    uint32_t total_assigns = a.tokens * QWEN4_TOP_K;
    uint32_t layer_base_gid = a.layer * QWEN4_NUM_EXPERTS;

    // 1. Read live cache capacity & LRU metadata on lane 0 of warp 0 while warps 0..tokens-1 run softmax+top-8.
    if (tid == 0u) {
        uint64_t cap_bytes = a.expert_cap[0];
        // Exact fast division: QWEN4_EXPERT_BYTES == 1,769,472 == 27 * 65536 (avoids 64-bit software div!).
        static_assert(QWEN4_EXPERT_BYTES == 27u * 65536u, "QWEN4_EXPERT_BYTES fast-div check");
        uint32_t live = static_cast<uint32_t>(cap_bytes >> 16u) / 27u;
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

    if (warp < a.tokens) {
        const float4* row4 =
            reinterpret_cast<const float4*>(router_logits + static_cast<uint64_t>(warp) * QWEN4_NUM_EXPERTS);
        float4 v0;
        float4 v1;
        if constexpr (USE_LDCG) {
            v0 = __ldcg(row4 + lane);
            v1 = __ldcg(row4 + 32u + lane);
        } else {
            v0 = row4[lane];
            v1 = row4[32u + lane];
        }
        float vals[8] = {v0.x, v0.y, v0.z, v0.w, v1.x, v1.y, v1.z, v1.w};
        uint32_t eids[8] = {
            lane * 4u + 0u,         lane * 4u + 1u,         lane * 4u + 2u,         lane * 4u + 3u,
            (32u + lane) * 4u + 0u, (32u + lane) * 4u + 1u, (32u + lane) * 4u + 2u, (32u + lane) * 4u + 3u,
        };

        // Top-8 of softmax(logits) == top-8 of raw logits (strictly monotone expf), saving 32x expf() calls!
        uint64_t keys[8];
        uint64_t my_best = 0ULL;
#pragma unroll
        for (uint32_t i = 0u; i < 8u; ++i) {
            float vf = (vals[i] == 0.0f) ? 0.0f : vals[i];
            uint32_t ub = __float_as_uint(vf);
            uint32_t ord = ((ub & 0x80000000u) != 0u) ? ~ub : (ub ^ 0x80000000u);
            uint64_t key = (static_cast<uint64_t>(ord) << 32u) | static_cast<uint64_t>(256u - eids[i]);
            keys[i] = key;
            if (key > my_best) {
                my_best = key;
            }
        }

        int32_t top_i[QWEN4_TOP_K];
        float top_v[QWEN4_TOP_K];
#pragma unroll
        for (uint32_t k = 0u; k < QWEN4_TOP_K; ++k) {
            uint64_t win = my_best;
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                uint64_t ov = __shfl_xor_sync(0xFFFFFFFFu, win, off);
                if (ov > win) {
                    win = ov;
                }
            }
            top_i[k] = static_cast<int32_t>(256u - static_cast<uint32_t>(win & 0xFFFFFFFFULL));
            uint32_t ord_w = static_cast<uint32_t>(win >> 32u);
            uint32_t ub_w = ((ord_w & 0x80000000u) != 0u) ? (ord_w ^ 0x80000000u) : ~ord_w;
            top_v[k] = __uint_as_float(ub_w);
            if (my_best == win) {
                uint64_t nxt = 0ULL;
#pragma unroll
                for (uint32_t i = 0u; i < 8u; ++i) {
                    if (keys[i] == win) {
                        keys[i] = 0ULL;
                    } else if (keys[i] > nxt) {
                        nxt = keys[i];
                    }
                }
                my_best = nxt;
            }
        }

        if (lane == 0u) {
            float lmax = top_v[0];
            float ew[QWEN4_TOP_K];
#pragma unroll
            for (uint32_t k = 0u; k < QWEN4_TOP_K; ++k) {
                ew[k] = expf(top_v[k] - lmax);
            }
            float sum_top = ((ew[0] + ew[1]) + (ew[2] + ew[3])) + ((ew[4] + ew[5]) + (ew[6] + ew[7]));
            float inv_top = (sum_top > 0.0f) ? (1.0f / sum_top) : 0.0f;
#pragma unroll
            for (uint32_t k = 0u; k < QWEN4_TOP_K; ++k) {
                s_fused_ids[warp * QWEN4_TOP_K + k] = top_i[k];
                s_fused_weights[warp * QWEN4_TOP_K + k] = __bfloat162float(__float2bfloat16(ew[k] * inv_top));
            }
        }
    }
    // 2. M=1 single-warp fast path: softmax+top-8 + cache check + direct O(1) emit inside Warp 0 -> ONLY 1 barrier!
    __shared__ uint32_t s_m1_fast_done;
    if (a.tokens == 1u) {
        if (warp == 0u) {
            if (lane == 0u) {
                s_m1_fast_done = 0u;
            }
            uint32_t live_m1 = __shfl_sync(0xFFFFFFFFu, s_live_slots, 0);
            uint32_t shrink_m1 = __shfl_sync(0xFFFFFFFFu, s_shrink_hi, 0);
            uint32_t empty_m1 = __shfl_sync(0xFFFFFFFFu, s_empty_cur, 0);
            uint64_t clk_m1 = __shfl_sync(0xFFFFFFFFu, s_clk0, 0);
            int32_t eid_m1 = (lane < QWEN4_TOP_K) ? s_fused_ids[lane] : -1;
            int32_t sl_m1 = -1;
            int ok_m1 = (shrink_m1 == 0u) ? 1 : 0;
            if (lane < QWEN4_TOP_K) {
                if (eid_m1 >= 0 && eid_m1 < static_cast<int32_t>(QWEN4_NUM_EXPERTS)) {
                    int32_t gid = static_cast<int32_t>(layer_base_gid + static_cast<uint32_t>(eid_m1));
                    int32_t sl = a.expert_to_slot[gid];
                    if (sl >= 0 && static_cast<uint32_t>(sl) < live_m1 && a.cache_slot_owner[sl] == gid) {
                        sl_m1 = sl;
                    } else {
                        ok_m1 = 0;
                    }
                } else {
                    ok_m1 = 0;
                }
            }
            if (__all_sync(0xFFFFFFFFu, ok_m1 != 0)) {
                const bool need_lru = (live_m1 < 40u * QWEN4_NUM_EXPERTS);
                if (lane < QWEN4_TOP_K) {
                    uint32_t u_eid = static_cast<uint32_t>(eid_m1);
                    uint32_t u_sl = static_cast<uint32_t>(sl_m1);
                    if (need_lru) {
                        a.slot_last_used[u_sl] = clk_m1 + 1ULL + static_cast<uint64_t>(lane);
                    }
                    a.gpu_plan->tasks[lane].expert_id = u_eid;
                    a.gpu_plan->tasks[lane].cache_slot = u_sl;
                    a.gpu_plan->tasks[lane].assign_off = lane;
                    a.gpu_plan->tasks[lane].assign_cnt = 1u;
                    a.gpu_plan->token_idx[lane] = 0u;
                    a.gpu_plan->topk_slot[lane] = lane;
                    a.gpu_plan->token_weight[lane] = s_fused_weights[lane];
                    a.gpu_plan->gpu_slot_mask[lane] = 1u;
                }
                if (lane == 0u) {
                    if (need_lru) {
                        a.lru_clock[0] = clk_m1 + QWEN4_TOP_K;
                    }
                    a.lru_clock[1] = (static_cast<uint64_t>(empty_m1) << 32u) | (static_cast<uint64_t>(live_m1) + 1ULL);
                    if (a.write_dma_plan != 0u) {
                        a.mb_dma_plan[0] = (1ULL << 32);
                    }
                    a.gpu_plan->num_fetch = 0u;
                    a.gpu_plan->num_gpu_experts = QWEN4_TOP_K;
                    a.gpu_plan->tokens = 1u;
                    a.gpu_plan->layer = a.layer;
                    *reinterpret_cast<volatile uint64_t*>(a.mb_cpu_done) = 1ULL;
                    s_m1_fast_done = 1u;
                }
            }
        }
        __syncthreads();
        if (s_m1_fast_done != 0u) {
            return;
        }
        moe_topk_plan_slow_path(a, s_live_slots, s_shrink_hi, s_empty_cur, s_frac_q16, s_promote_min_k, s_clk0,
                                s_fused_ids, s_fused_weights);
        return;
    }
    __syncthreads();

    uint32_t live_slots = s_live_slots;
    uint32_t shrink_hi = s_shrink_hi;
    uint32_t empty_cur = s_empty_cur;
    uint64_t clk = s_clk0;

    // 2b. M=2..8: Check if all routed experts are already VRAM resident (and no VMM tail shrink occurred).
    int32_t my_eid = -1;
    int32_t my_sl = -1;
    int my_ok = (shrink_hi == 0u) ? 1 : 0;
    if (tid < total_assigns) {
        my_eid = s_fused_ids[tid];
        if (my_eid >= 0 && my_eid < static_cast<int32_t>(QWEN4_NUM_EXPERTS)) {
            int32_t gid = static_cast<int32_t>(layer_base_gid + static_cast<uint32_t>(my_eid));
            int32_t sl = a.expert_to_slot[gid];
            if (sl >= 0 && static_cast<uint32_t>(sl) < live_slots && a.cache_slot_owner[sl] == gid) {
                my_sl = sl;
            } else {
                my_ok = 0;
            }
        } else {
            my_ok = 0;
        }
    }

    if (__syncthreads_and(my_ok)) {
        // 100%-resident fast path!
        if (a.tokens == 1u) {
            // M=1: top-8 experts are strictly distinct -> direct O(1) emit, ZERO further barriers!
            if (tid < QWEN4_TOP_K) {
                uint32_t u_eid = static_cast<uint32_t>(my_eid);
                uint32_t u_sl = static_cast<uint32_t>(my_sl);
                a.slot_last_used[u_sl] = clk + 1ULL + static_cast<uint64_t>(tid);
                a.gpu_plan->tasks[tid].expert_id = u_eid;
                a.gpu_plan->tasks[tid].cache_slot = u_sl;
                a.gpu_plan->tasks[tid].assign_off = tid;
                a.gpu_plan->tasks[tid].assign_cnt = 1u;
                a.gpu_plan->token_idx[tid] = 0u;
                a.gpu_plan->topk_slot[tid] = tid;
                a.gpu_plan->token_weight[tid] = s_fused_weights[tid];
                a.gpu_plan->gpu_slot_mask[tid] = 1u;
            }
            if (tid == 0u) {
                a.lru_clock[0] = clk + QWEN4_TOP_K;
                a.lru_clock[1] = (static_cast<uint64_t>(empty_cur) << 32u) | (static_cast<uint64_t>(live_slots) + 1ULL);
                if (a.write_dma_plan != 0u) {
                    a.mb_dma_plan[0] = (1ULL << 32);
                }
                a.gpu_plan->num_fetch = 0u;
                a.gpu_plan->num_gpu_experts = QWEN4_TOP_K;
                a.gpu_plan->tokens = 1u;
                a.gpu_plan->layer = a.layer;
                a.mb_cpu_plan->num_cpu_experts = 0u;
                *reinterpret_cast<volatile uint64_t*>(a.mb_cpu_done) = 1ULL;
            }
            return;
        }

        // M=2..8 all-hit fast path: 2-warp (64-thread) in-SMEM dedup + exclusive scan (2 barriers total).
        uint32_t rank = 0u;
        uint32_t cnt = 0u;
        uint32_t is_first = 0u;
        uint32_t first_cnt = 0u;
        if (tid < total_assigns) {
            for (uint32_t j = 0u; j < total_assigns; ++j) {
                if (s_fused_ids[j] == my_eid) {
                    cnt += 1u;
                    if (j < tid) {
                        rank += 1u;
                    }
                }
            }
            if (rank == 0u) {
                is_first = 1u;
                first_cnt = cnt;
            }
        }

        uint32_t t_incl = is_first;
        uint32_t a_incl = first_cnt;
        if (warp < 2u) {
#pragma unroll
            for (uint32_t off = 1u; off < 32u; off <<= 1u) {
                uint32_t nt = __shfl_up_sync(0xFFFFFFFFu, t_incl, off);
                uint32_t na = __shfl_up_sync(0xFFFFFFFFu, a_incl, off);
                if (lane >= off) {
                    t_incl += nt;
                    a_incl += na;
                }
            }
            if (warp == 0u && lane == 31u) {
                s_w0_tasks = t_incl;
                s_w0_assigns = a_incl;
            }
        }
        __syncthreads();

        if (warp < 2u) {
            uint32_t t_base = (warp == 1u) ? s_w0_tasks : 0u;
            uint32_t a_base = (warp == 1u) ? s_w0_assigns : 0u;
            if (warp == 1u && lane == 31u) {
                s_total_tasks = t_base + t_incl;
            }
            if (is_first != 0u) {
                uint32_t task_id = t_base + (t_incl - 1u);
                uint32_t assign_off = a_base + (a_incl - first_cnt);
                uint32_t u_eid = static_cast<uint32_t>(my_eid);
                uint32_t u_sl = static_cast<uint32_t>(my_sl);
                s_eid_off[u_eid] = static_cast<uint8_t>(assign_off);
                if (live_slots < 40u * QWEN4_NUM_EXPERTS) {
                    a.slot_last_used[u_sl] = clk + 1ULL + static_cast<uint64_t>(task_id);
                }
                a.gpu_plan->tasks[task_id].expert_id = u_eid;
                a.gpu_plan->tasks[task_id].cache_slot = u_sl;
                a.gpu_plan->tasks[task_id].assign_off = assign_off;
                a.gpu_plan->tasks[task_id].assign_cnt = cnt;
            }
        }
        __syncthreads();

        if (tid < total_assigns) {
            uint32_t pos = static_cast<uint32_t>(s_eid_off[my_eid]) + rank;
            a.gpu_plan->token_idx[pos] = tid >> 3u;
            a.gpu_plan->topk_slot[pos] = tid & 7u;
            a.gpu_plan->token_weight[pos] = s_fused_weights[tid];
            a.gpu_plan->gpu_slot_mask[tid] = 1u;
        }
        if (tid == 0u) {
            uint32_t total_t = s_total_tasks;
            if (live_slots < 40u * QWEN4_NUM_EXPERTS) {
                a.lru_clock[0] = clk + static_cast<uint64_t>(total_t);
            }
            a.lru_clock[1] = (static_cast<uint64_t>(empty_cur) << 32u) | (static_cast<uint64_t>(live_slots) + 1ULL);
            if (a.write_dma_plan != 0u) {
                a.mb_dma_plan[0] = (1ULL << 32);
            }
            a.gpu_plan->num_fetch = 0u;
            a.gpu_plan->num_gpu_experts = total_t;
            a.gpu_plan->tokens = a.tokens;
            a.gpu_plan->layer = a.layer;
            *reinterpret_cast<volatile uint64_t*>(a.mb_cpu_done) = 1ULL;
        }
        return;
    }

    // Slow path: cold cache miss, VMM shrink, or hybrid CPU offload.
    moe_topk_plan_slow_path(a, live_slots, shrink_hi, empty_cur, s_frac_q16, s_promote_min_k, clk, s_fused_ids,
                            s_fused_weights);
}

extern "C" {

// Single-block 256-thread parallel LRU ExpertCache planner + GPU/CPU offload split + host_mapped doorbell publish.
// Grid: (1, 1, 1), Block: (256, 1, 1).
__global__ void moe_plan_and_publish(MoePlanArgs a) {
    moe_plan_and_publish_core<false>(a, nullptr);
}

// Packed launch struct for fused M=1 `moe_router_topk_plan_m1` (176 B).
struct MoeRouterPlanM1Args {
    MoePlanArgs plan;               // 144 B (`plan.top_ids` carries `float* router_logits`)
    const __nv_bfloat16* router_w;  // [256, 2048] (144)
    const __nv_bfloat16* sh_gate_w; // [2048] (152)
    float* sh_gate_out;             // [1] precomputed sigmoid(dot(x_mixed, sh_gate_w)) (160)
    uint32_t* sync_cnt;             // [1] self-resetting arrival counter in vram carry (168)
};
static_assert(sizeof(MoeRouterPlanM1Args) == 176u, "MoeRouterPlanM1Args size mismatch");

// Core fused decode MoE Router GEMV + Shared-Gate Scalar + Softmax Top-8 + Fast-Path ExpertCache Planner (`1..8`).
// 128 CTAs x 2 rows/CTA (4 warps/row -> ALL 128 SMs busy simultaneously, 2x 512B coalesced `ld_cs_256b_u4`, ~1 KiB
// SMEM!).
static __device__ __forceinline__ void moe_router_topk_plan_core(MoeRouterPlanM1Args a, uint32_t tokens) {
    __shared__ float s_rred[8][2][4];
    __shared__ float s_sg_red[8][4];
    __shared__ uint32_t s_is_last;

    if (tokens == 0u || tokens > 8u) {
        return;
    }

    uint32_t cta = blockIdx.x;
    uint32_t tid = threadIdx.x;
    uint32_t warp = tid >> 5u;
    uint32_t lane = tid & 31u;
    uint32_t r_loc = tid >> 7u;  // 0..1 -> 2 rows per CTA
    uint32_t rtid = tid & 127u;  // 0..127 -> 4 warps per row
    uint32_t rwarp = rtid >> 5u; // 0..3
    uint32_t row = cta * 2u + r_loc;

    const uint4* w4 = reinterpret_cast<const uint4*>(a.router_w + static_cast<uint64_t>(row) * QWEN4_HIDDEN_SIZE);
    const uint4* x4 = reinterpret_cast<const uint4*>(a.plan.x_in);
    uint4 wc0 = ld_cs_256b_u4(w4 + rtid);
    uint4 wc1 = ld_cs_256b_u4(w4 + rtid + 128u);

    auto dot_u4_bf16 = [](uint4 u, uint4 v) -> float {
        float d0 = fmaf(__uint_as_float(u.x << 16u), __uint_as_float(v.x << 16u),
                        __uint_as_float(u.x & 0xFFFF0000u) * __uint_as_float(v.x & 0xFFFF0000u));
        float d1 = fmaf(__uint_as_float(u.y << 16u), __uint_as_float(v.y << 16u),
                        __uint_as_float(u.y & 0xFFFF0000u) * __uint_as_float(v.y & 0xFFFF0000u));
        float d2 = fmaf(__uint_as_float(u.z << 16u), __uint_as_float(v.z << 16u),
                        __uint_as_float(u.z & 0xFFFF0000u) * __uint_as_float(v.z & 0xFFFF0000u));
        float d3 = fmaf(__uint_as_float(u.w << 16u), __uint_as_float(v.w << 16u),
                        __uint_as_float(u.w & 0xFFFF0000u) * __uint_as_float(v.w & 0xFFFF0000u));
        return (d0 + d1) + (d2 + d3);
    };

    const bool do_shg = (cta == 0u && r_loc == 0u && a.sh_gate_w != nullptr && a.sh_gate_out != nullptr);
    const uint4* g4 = do_shg ? (reinterpret_cast<const uint4*>(a.sh_gate_w) + rtid) : nullptr;
    uint4 g0 = do_shg ? __ldg(g4) : make_uint4(0u, 0u, 0u, 0u);
    uint4 g1 = do_shg ? __ldg(g4 + 128u) : make_uint4(0u, 0u, 0u, 0u);

    for (uint32_t m = 0u; m < tokens; ++m) {
        const uint4* xm = x4 + static_cast<uint64_t>(m) * 256u + rtid;
        uint4 xa = __ldg(xm);
        uint4 xb = __ldg(xm + 128u);
        float d = dot_u4_bf16(wc0, xa) + dot_u4_bf16(wc1, xb);
        if (do_shg) {
            float sd = warp_reduce_sum(dot_u4_bf16(g0, xa) + dot_u4_bf16(g1, xb));
            if (lane == 0u) {
                s_sg_red[m][rwarp] = sd;
            }
        }
        d = warp_reduce_sum(d);
        if (lane == 0u) {
            s_rred[m][r_loc][rwarp] = d;
        }
    }
    __syncthreads();

    float* router_logits = reinterpret_cast<float*>(const_cast<int32_t*>(a.plan.top_ids));
    if (warp == 0u) {
        if (lane < tokens * 2u) {
            uint32_t m = lane >> 1u;
            uint32_t rl = lane & 1u;
            router_logits[static_cast<uint64_t>(m) * QWEN4_NUM_EXPERTS + cta * 2u + rl] =
                (s_rred[m][rl][0] + s_rred[m][rl][1]) + (s_rred[m][rl][2] + s_rred[m][rl][3]);
        }
        if (cta == 0u && lane < tokens && a.sh_gate_w != nullptr && a.sh_gate_out != nullptr) {
            a.sh_gate_out[lane] =
                sigmoid_dev((s_sg_red[lane][0] + s_sg_red[lane][1]) + (s_sg_red[lane][2] + s_sg_red[lane][3]));
        }
        __threadfence();
        __syncwarp();
        if (lane == 0u) {
            uint32_t c = atomicAdd(a.sync_cnt, 1u);
            s_is_last = (c == 127u) ? 1u : 0u;
            if (c == 127u) {
                a.sync_cnt[0] = 0u;
            }
        }
    }
    __syncthreads();
    if (s_is_last == 0u) {
        return;
    }

    a.plan.tokens = tokens;
    moe_topk_plan_decode_core<true>(a.plan, router_logits);
}

// Fused decode MoE Router GEMV + Shared-Gate Scalar + Softmax Top-8 + Fast-Path ExpertCache Planner (`tokens = 1..8`).
// Grid: (128, 1, 1), Block: (256, 1, 1).
__global__ void __launch_bounds__(256, 3) moe_router_topk_plan_m1(MoeRouterPlanM1Args a) {
    moe_router_topk_plan_core(a, a.plan.tokens);
}

// Device-adaptive-K fused MoE Router + Softmax Top-8 + ExpertCache Planner (`spec_decode`, eliminates 40 router
// launches!). Grid: (128, 1, 1), Block: (256, 1, 1).
__global__ void __launch_bounds__(256, 3) moe_router_topk_plan_ak(MoeRouterPlanM1Args a, const int32_t* active_k) {
    uint32_t tokens = a.plan.tokens;
    if (active_k != nullptr) {
        int32_t ak = active_k[0];
        if (ak >= 1 && static_cast<uint32_t>(ak) < tokens) {
            tokens = static_cast<uint32_t>(ak);
        }
    }
    moe_router_topk_plan_core(a, tokens);
}

// Fused softmax top-8 + fast-path ExpertCache planner for decode / spec_decode (`tokens <= 8`).
// Reuses `MoePlanArgs` layout with `top_ids` slot carrying `const float* router_logits` (`top_weights` ignored).
// Grid: (1, 1, 1), Block: (256, 1, 1).
__global__ void moe_topk_plan_and_publish(MoePlanArgs a) {
    if (a.tokens == 0u || a.tokens > 8u) {
        return;
    }
    moe_topk_plan_decode_core(a, reinterpret_cast<const float*>(a.top_ids));
}

// Device-adaptive-K wrapper for `moe_topk_plan_and_publish` (`spec_decode` single-graph adaptive draft shaping).
// Clamps `a.tokens` to `*active_k` in `[1..a.tokens]` so all downstream routed MoE kernels automatically skip inactive
// tokens without recapturing the CUDA Graph! Grid: (1, 1, 1), Block: (256, 1, 1).
__global__ void moe_topk_plan_and_publish_ak(MoePlanArgs a, const int32_t* active_k) {
    if (a.tokens == 0u || a.tokens > 8u) {
        return;
    }
    if (active_k != nullptr) {
        int32_t ak = active_k[0];
        if (ak >= 1 && static_cast<uint32_t>(ak) < a.tokens) {
            a.tokens = static_cast<uint32_t>(ak);
        }
    }
    moe_topk_plan_decode_core(a, reinterpret_cast<const float*>(a.top_ids));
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

// Cold-miss inline UVA fetch for 1/64 slice (8 rows of gate/up + 1/64 of down) using 128 threads (4 warps).
static __device__ __noinline__ void uva_fetch_m1_tile_128(const uint8_t* host_weights, const uint8_t* host_scales,
                                                          uint8_t* exp_ptr, uint64_t gid, uint32_t tile, uint32_t tid) {
    const uint8_t* sw = host_weights + gid * static_cast<uint64_t>(QWEN4_EXPERT_W_BYTES);
    const uint8_t* ss = host_scales + gid * static_cast<uint64_t>(QWEN4_EXPERT_S_BYTES);
    uint32_t warp = tid >> 5u;
    uint32_t lane = tid & 31u;
    uint32_t r_base = tile * 8u;

#pragma unroll
    for (uint32_t sub = 0u; sub < 2u; ++sub) {
        uint32_t r = r_base + sub * 4u + warp;
        const uint4* src_gw = reinterpret_cast<const uint4*>(sw + QWEN4_OFF_GATE_W + static_cast<uint64_t>(r) * 1024u);
        const uint4* src_uw = reinterpret_cast<const uint4*>(sw + QWEN4_OFF_UP_W + static_cast<uint64_t>(r) * 1024u);
        uint4* dst_gw = reinterpret_cast<uint4*>(exp_ptr + QWEN4_OFF_GATE_W + static_cast<uint64_t>(r) * 1024u);
        uint4* dst_uw = reinterpret_cast<uint4*>(exp_ptr + QWEN4_OFF_UP_W + static_cast<uint64_t>(r) * 1024u);
        st_global_wt_u4(dst_gw + lane, ld_global_noalloc_u4(src_gw + lane));
        st_global_wt_u4(dst_uw + lane, ld_global_noalloc_u4(src_uw + lane));
        st_global_wt_u4(dst_gw + 32u + lane, ld_global_noalloc_u4(src_gw + 32u + lane));
        st_global_wt_u4(dst_uw + 32u + lane, ld_global_noalloc_u4(src_uw + 32u + lane));

        const uint16_t* src_gs = reinterpret_cast<const uint16_t*>(ss + static_cast<uint64_t>(r) * 128u);
        const uint16_t* src_us = reinterpret_cast<const uint16_t*>(ss + 65536u + static_cast<uint64_t>(r) * 128u);
        uint16_t* dst_gs = reinterpret_cast<uint16_t*>(exp_ptr + QWEN4_OFF_GATE_S + static_cast<uint64_t>(r) * 128u);
        uint16_t* dst_us = reinterpret_cast<uint16_t*>(exp_ptr + QWEN4_OFF_UP_S + static_cast<uint64_t>(r) * 128u);
        uint16_t gs0 = src_gs[lane];
        uint16_t us0 = src_us[lane];
        uint16_t gs1 = src_gs[32u + lane];
        uint16_t us1 = src_us[32u + lane];
        asm volatile("st.global.wt.u16 [%0], %1;" ::"l"(dst_gs + lane), "h"(gs0) : "memory");
        asm volatile("st.global.wt.u16 [%0], %1;" ::"l"(dst_us + lane), "h"(us0) : "memory");
        asm volatile("st.global.wt.u16 [%0], %1;" ::"l"(dst_gs + 32u + lane), "h"(gs1) : "memory");
        asm volatile("st.global.wt.u16 [%0], %1;" ::"l"(dst_us + 32u + lane), "h"(us1) : "memory");
    }

    const uint4* src_dw = reinterpret_cast<const uint4*>(sw + QWEN4_OFF_DOWN_W);
    uint4* dst_dw = reinterpret_cast<uint4*>(exp_ptr + QWEN4_OFF_DOWN_W);
    uint32_t d_base = tile * 512u + tid;
#pragma unroll
    for (uint32_t i = 0u; i < 4u; ++i) {
        st_global_wt_u4(dst_dw + d_base + i * 128u, ld_global_noalloc_u4(src_dw + d_base + i * 128u));
    }

    if (tid < 64u) {
        const uint4* src_ds = reinterpret_cast<const uint4*>(ss + 131072u);
        uint4* dst_ds = reinterpret_cast<uint4*>(exp_ptr + QWEN4_OFF_DOWN_S);
        uint32_t s_u4 = tile * 64u + tid;
        st_global_wt_u4(dst_ds + s_u4, ld_global_noalloc_u4(src_ds + s_u4));
    }
    __threadfence();
    __syncthreads();
}

// Unified Tensor-Core `m16n8k16` BF16 NVFP4 Gate+Up+SiLU*Up for decode & spec-decode (`tokens = 1..8`).
// Zero `s_x` SMEM, zero binary search, zero `m_cnt` loop, `evict_first` L2 streaming, 2 KiB SMEM -> 6 CTAs/SM!
// Grid: (64, 64, 1) (64 8-row gate/up tiles x up to 64 active experts; M=1 uses (64, 8, 1)), Block: (128, 1, 1).
__global__ void __launch_bounds__(128, 6) moe_gpu_nvfp4_gate_up_mma(MoeGpuGateUpM1Args a) {
    __shared__ float s_red[4][32][4]; // 2,048 B

    uint32_t num_exp = a.plan->num_gpu_experts;
    uint32_t tile = blockIdx.x; // 0..63 (8 gate rows + 8 up rows = 16 MMA rows)
    if (num_exp == 0u || tile >= 64u || blockIdx.y >= num_exp) {
        return;
    }

    uint32_t tid = threadIdx.x;
    uint32_t warp = tid >> 5u; // 0..3
    uint32_t lane = tid & 31u; // 0..31
    uint32_t g = lane >> 2u;   // 0..7
    uint32_t t = lane & 3u;    // 0..3

    uint32_t num_fetch = a.plan->num_fetch;
    uint32_t num_hits = (num_fetch <= num_exp) ? (num_exp - num_fetch) : 0u;
    uint64_t wpol = l2_evict_first_pol();
    const float* layer_s2 = a.moe_scale2_dev + static_cast<uint64_t>(a.layer) * QWEN4_NUM_EXPERTS * 3u;

    for (uint32_t task_idx = blockIdx.y; task_idx < num_exp; task_idx += gridDim.y) {
        const Qwen4GpuExpertTask tk = a.plan->tasks[task_idx];
        uint32_t m_cnt = tk.assign_cnt;
        if (m_cnt == 0u) {
            continue;
        }
        uint8_t* exp_ptr =
            a.expert_cache + static_cast<uint64_t>(tk.cache_slot) * static_cast<uint64_t>(QWEN4_EXPERT_BYTES);

        if (a.host_weights != nullptr && task_idx >= num_hits) {
            uint64_t gid = static_cast<uint64_t>(a.layer) * QWEN4_NUM_EXPERTS + tk.expert_id;
            uva_fetch_m1_tile_128(a.host_weights, a.host_scales, exp_ptr, gid, tile, tid);
        }

        uint32_t row = tile * 8u + g;
        const uint8_t* gw_row = exp_ptr + QWEN4_OFF_GATE_W + static_cast<uint64_t>(row) * 1024u;
        const uint8_t* gs_row = exp_ptr + QWEN4_OFF_GATE_S + static_cast<uint64_t>(row) * 128u;
        const uint8_t* uw_row = exp_ptr + QWEN4_OFF_UP_W + static_cast<uint64_t>(row) * 1024u;
        const uint8_t* us_row = exp_ptr + QWEN4_OFF_UP_S + static_cast<uint64_t>(row) * 128u;
        const __nv_bfloat16* xrow =
            (g < m_cnt) ? (a.x_in + static_cast<uint64_t>(a.plan->token_idx[tk.assign_off + g]) * QWEN4_HIDDEN_SIZE)
                        : nullptr;

        Nvfp4MmaFrag nxt;
        uint32_t c0 = 4u * warp + t;
        nxt.r0 = load_nvfp4_chunk(gw_row, gs_row, c0, wpol);
        nxt.r1 = load_nvfp4_chunk(uw_row, us_row, c0, wpol);
        load_nvfp4_x(nxt, xrow, c0);

        float d[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
        for (uint32_t it = 0u; it < 4u; ++it) {
            Nvfp4MmaFrag cur = nxt;
            if (it + 1u < 4u) {
                uint32_t cn = 4u * (warp + (it + 1u) * 4u) + t;
                nxt.r0 = load_nvfp4_chunk(gw_row, gs_row, cn, wpol);
                nxt.r1 = load_nvfp4_chunk(uw_row, us_row, cn, wpol);
                load_nvfp4_x(nxt, xrow, cn);
            }
            mma_nvfp4_frag(cur, d);
        }

        s_red[warp][lane][0] = d[0];
        s_red[warp][lane][1] = d[1];
        s_red[warp][lane][2] = d[2];
        s_red[warp][lane][3] = d[3];
        __syncthreads();

        if (warp == 0u) {
            float s0 = (s_red[0][lane][0] + s_red[1][lane][0]) + (s_red[2][lane][0] + s_red[3][lane][0]);
            float s1 = (s_red[0][lane][1] + s_red[1][lane][1]) + (s_red[2][lane][1] + s_red[3][lane][1]);
            float s2 = (s_red[0][lane][2] + s_red[1][lane][2]) + (s_red[2][lane][2] + s_red[3][lane][2]);
            float s3 = (s_red[0][lane][3] + s_red[1][lane][3]) + (s_red[2][lane][3] + s_red[3][lane][3]);
            float s2_g = layer_s2[static_cast<uint64_t>(tk.expert_id) * 3u + 0u];
            float s2_u = layer_s2[static_cast<uint64_t>(tk.expert_id) * 3u + 1u];
            uint32_t n0 = 2u * t;
            uint32_t n1 = 2u * t + 1u;
            if (n0 < m_cnt) {
                a.gpu_inter[static_cast<uint64_t>(tk.assign_off + n0) * QWEN4_MOE_INTER + row] =
                    __float2bfloat16(silu_dev(s0 * s2_g) * (s2 * s2_u));
            }
            if (n1 < m_cnt) {
                a.gpu_inter[static_cast<uint64_t>(tk.assign_off + n1) * QWEN4_MOE_INTER + row] =
                    __float2bfloat16(silu_dev(s1 * s2_g) * (s3 * s2_u));
            }
        }
        if (task_idx + gridDim.y < num_exp) {
            __syncthreads();
        }
    }
}

// Unified Fused Tensor-Core `m16n8k16` NVFP4 Down + Shared Gate + CPU Merge + 4-Stream HC Combine (`tokens = 1..8`).
// Eliminates `moe_combine_shared_hc` (-40 launches) and 20 MB `gpu_slot_out` DRAM round-trip!
// 16 warps (4 K-groups x 4 parallel experts) double-buffered -> 8 experts in flight/SM, 21 KiB SMEM!
// Grid: (128, 1, 1), Block: (512, 1, 1).
__global__ void __launch_bounds__(512, 1) moe_gpu_nvfp4_down_combine_mma(MoeDownCombineM1Args a) {
    __shared__ float s_part[2][16][32][4]; // 16,384 B (2-stage K-reduction across 4 parallel experts)
    __shared__ float s_ybuf[8][8][18];     //  4,608 B (8 tokens x 8 topk slots x 16 dims, 0-conflict stride 18)
    __shared__ uint32_t s_has_cpu;

    uint32_t tile = blockIdx.x; // 0..127 -> 16 dims [tile*16 .. tile*16+15]
    uint32_t tokens = a.gpu_plan->tokens;
    if (tile >= 128u || tokens == 0u || tokens > 8u) {
        return;
    }

    uint32_t tid = threadIdx.x;
    uint32_t warp = tid >> 5u; // 0..15
    uint32_t lane = tid & 31u; // 0..31
    uint32_t g = lane >> 2u;   // 0..7
    uint32_t t = lane & 3u;    // 0..3
    uint32_t p = warp >> 2u;   // 0..3 (which of 4 parallel experts)
    uint32_t c = (warp & 3u) * 4u + t;

    uint32_t total_assigns = tokens * QWEN4_TOP_K;
    int my_gpu = (tid < total_assigns) ? static_cast<int>(a.gpu_plan->gpu_slot_mask[tid]) : 1;
    int all_gpu = __syncthreads_and(my_gpu);
    if (tid == 0u) {
        s_has_cpu = (all_gpu == 0 && a.cpu_plan != nullptr && a.cpu_plan->num_cpu_experts > 0u) ? 1u : 0u;
    }

    for (uint32_t i = tid; i < total_assigns * 16u; i += 512u) {
        uint32_t tok = i >> 7u;
        uint32_t ks = (i >> 4u) & 7u;
        uint32_t r = i & 15u;
        s_ybuf[tok][ks][r] = 0.0f;
    }
    __syncthreads();

    uint32_t num_exp = a.gpu_plan->num_gpu_experts;
    const float* layer_s2 = a.moe_scale2_dev + static_cast<uint64_t>(a.layer) * QWEN4_NUM_EXPERTS * 3u;
    uint64_t wpol = l2_evict_first_pol();
    uint32_t row0 = tile * 16u + g;
    uint32_t row1 = row0 + 8u;
    uint64_t off_w0 = QWEN4_OFF_DOWN_W + static_cast<uint64_t>(row0) * 256u;
    uint64_t off_s0 = QWEN4_OFF_DOWN_S + static_cast<uint64_t>(row0) * 32u;
    uint64_t off_w1 = QWEN4_OFF_DOWN_W + static_cast<uint64_t>(row1) * 256u;
    uint64_t off_s1 = QWEN4_OFF_DOWN_S + static_cast<uint64_t>(row1) * 32u;

    auto load_exp = [&](uint32_t u, Nvfp4MmaFrag& f) {
        const Qwen4GpuExpertTask tk = a.gpu_plan->tasks[u];
        const uint8_t* ep =
            a.expert_cache + static_cast<uint64_t>(tk.cache_slot) * static_cast<uint64_t>(QWEN4_EXPERT_BYTES);
        f.r0 = load_nvfp4_chunk(ep + off_w0, ep + off_s0, c, wpol);
        f.r1 = load_nvfp4_chunk(ep + off_w1, ep + off_s1, c, wpol);
        const __nv_bfloat16* xrow =
            (g < tk.assign_cnt) ? (a.gpu_inter + static_cast<uint64_t>(tk.assign_off + g) * QWEN4_MOE_INTER) : nullptr;
        load_nvfp4_x(f, xrow, c);
    };

    Nvfp4MmaFrag nxt;
    if (p < num_exp) {
        load_exp(p, nxt);
    }

    uint32_t stage = 0u;
#pragma unroll 1
    for (uint32_t base = 0u; base < num_exp; base += 4u) {
        Nvfp4MmaFrag cur = nxt;
        uint32_t u = base + p;
        if (u + 4u < num_exp) {
            load_exp(u + 4u, nxt);
        }
        float d[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        if (u < num_exp) {
            mma_nvfp4_frag(cur, d);
        }
        s_part[stage][warp][lane][0] = d[0];
        s_part[stage][warp][lane][1] = d[1];
        s_part[stage][warp][lane][2] = d[2];
        s_part[stage][warp][lane][3] = d[3];
        __syncthreads();

        if (warp < 4u) {
            uint32_t uu = base + warp;
            if (uu < num_exp) {
                const Qwen4GpuExpertTask tk = a.gpu_plan->tasks[uu];
                float s2_d = layer_s2[static_cast<uint64_t>(tk.expert_id) * 3u + 2u];
                uint32_t wbase = warp * 4u;
                float s0 = ((s_part[stage][wbase + 0u][lane][0] + s_part[stage][wbase + 1u][lane][0]) +
                            (s_part[stage][wbase + 2u][lane][0] + s_part[stage][wbase + 3u][lane][0])) *
                           s2_d;
                float s1 = ((s_part[stage][wbase + 0u][lane][1] + s_part[stage][wbase + 1u][lane][1]) +
                            (s_part[stage][wbase + 2u][lane][1] + s_part[stage][wbase + 3u][lane][1])) *
                           s2_d;
                float s2 = ((s_part[stage][wbase + 0u][lane][2] + s_part[stage][wbase + 1u][lane][2]) +
                            (s_part[stage][wbase + 2u][lane][2] + s_part[stage][wbase + 3u][lane][2])) *
                           s2_d;
                float s3 = ((s_part[stage][wbase + 0u][lane][3] + s_part[stage][wbase + 1u][lane][3]) +
                            (s_part[stage][wbase + 2u][lane][3] + s_part[stage][wbase + 3u][lane][3])) *
                           s2_d;
                uint32_t n0 = 2u * t;
                uint32_t n1 = 2u * t + 1u;
                if (n0 < tk.assign_cnt) {
                    uint32_t ai = tk.assign_off + n0;
                    uint32_t tok = a.gpu_plan->token_idx[ai];
                    uint32_t ks = a.gpu_plan->topk_slot[ai];
                    float rw = a.gpu_plan->token_weight[ai];
                    s_ybuf[tok][ks][g] = s0 * rw;
                    s_ybuf[tok][ks][g + 8u] = s2 * rw;
                }
                if (n1 < tk.assign_cnt) {
                    uint32_t ai = tk.assign_off + n1;
                    uint32_t tok = a.gpu_plan->token_idx[ai];
                    uint32_t ks = a.gpu_plan->topk_slot[ai];
                    float rw = a.gpu_plan->token_weight[ai];
                    s_ybuf[tok][ks][g] = s1 * rw;
                    s_ybuf[tok][ks][g + 8u] = s3 * rw;
                }
            }
        }
        stage ^= 1u;
    }
    __syncthreads();

    if (tid < tokens * 16u) {
        uint32_t tok = tid >> 4u;
        uint32_t r = tid & 15u;
        uint32_t ch = tile * 16u + r;
        float acc = 0.0f;
#pragma unroll
        for (uint32_t k = 0u; k < QWEN4_TOP_K; ++k) {
            acc += s_ybuf[tok][k][r];
        }
        if (s_has_cpu != 0u) {
            acc += __ldg(a.mb_io_y + static_cast<uint64_t>(tok) * QWEN4_HIDDEN_SIZE + ch);
        }
        float sg = __ldg(reinterpret_cast<const float*>(a.x_mixed) + tok);
        acc =
            fmaf(sg, __bfloat162float(__ldg(a.shared_out + static_cast<uint64_t>(tok) * QWEN4_HIDDEN_SIZE + ch)), acc);
        float block_out = __bfloat162float(__float2bfloat16(acc));
        uint64_t hs_base = static_cast<uint64_t>(tok) * QWEN4_HC_HIDDEN + ch;
#pragma unroll
        for (uint32_t s = 0u; s < QWEN4_HC_COUNT; ++s) {
            float w_inj = __ldg(a.inj_w + static_cast<uint64_t>(tok) * QWEN4_HC_COUNT + s);
            uint64_t hs_idx = hs_base + static_cast<uint64_t>(s) * QWEN4_HIDDEN_SIZE;
            a.h_streams[hs_idx] = __float2bfloat16(__bfloat162float(a.h_streams[hs_idx]) + w_inj * block_out);
        }
    }
}

// Cold-miss inline UVA fetch for 1/32 slice (16 rows of gate/up + 1/32 of down) of a promoted expert.
static __device__ __noinline__ void uva_fetch_m1_tile(const uint8_t* host_weights, const uint8_t* host_scales,
                                                      uint8_t* exp_ptr, uint64_t gid, uint32_t n_tile, uint32_t r0,
                                                      uint32_t tid, uint32_t lane) {
    const uint8_t* sw = host_weights + gid * static_cast<uint64_t>(QWEN4_EXPERT_W_BYTES);
    const uint8_t* ss = host_scales + gid * static_cast<uint64_t>(QWEN4_EXPERT_S_BYTES);

#pragma unroll
    for (uint32_t sub = 0u; sub < 2u; ++sub) {
        uint32_t r = r0 + sub * 8u;
        const uint4* src_gw = reinterpret_cast<const uint4*>(sw + QWEN4_OFF_GATE_W + static_cast<uint64_t>(r) * 1024u);
        const uint4* src_uw = reinterpret_cast<const uint4*>(sw + QWEN4_OFF_UP_W + static_cast<uint64_t>(r) * 1024u);
        uint4* dst_gw = reinterpret_cast<uint4*>(exp_ptr + QWEN4_OFF_GATE_W + static_cast<uint64_t>(r) * 1024u);
        uint4* dst_uw = reinterpret_cast<uint4*>(exp_ptr + QWEN4_OFF_UP_W + static_cast<uint64_t>(r) * 1024u);
        st_global_wt_u4(dst_gw + lane, ld_global_noalloc_u4(src_gw + lane));
        st_global_wt_u4(dst_uw + lane, ld_global_noalloc_u4(src_uw + lane));
        st_global_wt_u4(dst_gw + 32u + lane, ld_global_noalloc_u4(src_gw + 32u + lane));
        st_global_wt_u4(dst_uw + 32u + lane, ld_global_noalloc_u4(src_uw + 32u + lane));

        const uint16_t* src_gs = reinterpret_cast<const uint16_t*>(ss + static_cast<uint64_t>(r) * 128u);
        const uint16_t* src_us = reinterpret_cast<const uint16_t*>(ss + 65536u + static_cast<uint64_t>(r) * 128u);
        uint16_t* dst_gs = reinterpret_cast<uint16_t*>(exp_ptr + QWEN4_OFF_GATE_S + static_cast<uint64_t>(r) * 128u);
        uint16_t* dst_us = reinterpret_cast<uint16_t*>(exp_ptr + QWEN4_OFF_UP_S + static_cast<uint64_t>(r) * 128u);
        uint16_t gs0 = src_gs[lane];
        uint16_t us0 = src_us[lane];
        uint16_t gs1 = src_gs[32u + lane];
        uint16_t us1 = src_us[32u + lane];
        asm volatile("st.global.wt.u16 [%0], %1;" ::"l"(dst_gs + lane), "h"(gs0) : "memory");
        asm volatile("st.global.wt.u16 [%0], %1;" ::"l"(dst_us + lane), "h"(us0) : "memory");
        asm volatile("st.global.wt.u16 [%0], %1;" ::"l"(dst_gs + 32u + lane), "h"(gs1) : "memory");
        asm volatile("st.global.wt.u16 [%0], %1;" ::"l"(dst_us + 32u + lane), "h"(us1) : "memory");
    }

    // Stream 1/32 slice of `down_w` (1024 uint4s = 4/thread) and `down_s` (128 uint4s) into `expert_cache` for down_m1.
    const uint4* src_dw = reinterpret_cast<const uint4*>(sw + QWEN4_OFF_DOWN_W);
    uint4* dst_dw = reinterpret_cast<uint4*>(exp_ptr + QWEN4_OFF_DOWN_W);
    uint32_t d_base = n_tile * 1024u + tid;
#pragma unroll
    for (uint32_t i = 0u; i < 4u; ++i) {
        st_global_wt_u4(dst_dw + d_base + i * 256u, ld_global_noalloc_u4(src_dw + d_base + i * 256u));
    }

    if (tid < 128u) {
        const uint4* src_ds = reinterpret_cast<const uint4*>(ss + 131072u);
        uint4* dst_ds = reinterpret_cast<uint4*>(exp_ptr + QWEN4_OFF_DOWN_S);
        uint32_t s_u4 = n_tile * 128u + tid;
        st_global_wt_u4(dst_ds + s_u4, ld_global_noalloc_u4(src_ds + s_u4));
    }
    __threadfence();
    __syncthreads();
}

// High-occupancy M=1 NVFP4 Gate+Up+SiLU*Up + inline cold-miss UVA gather (`tokens == 1`, eliminates 40 uva launches!).
// 0-conflict `s_x[32][34]` SMEM (eliminates 32x L1TEX replay!), 2 rows/warp pipelined -> 256 CTAs (2 CTAs/SM).
// Grid: (256, 1, 1) (8 experts x 32 tiles of 16 rows = 256 CTAs), Block: (256, 1, 1).
__global__ void __launch_bounds__(256, 2) moe_gpu_nvfp4_gate_up_m1(MoeGpuGateUpM1Args a) {
    __shared__ alignas(16) uint32_t s_x[1][32][34]; // 4,352 B (0 store AND 0 read bank conflicts)

    uint32_t num_exp = a.plan->num_gpu_experts;
    if (num_exp == 0u) {
        return;
    }

    uint32_t tid = threadIdx.x;
    uint32_t warp = tid >> 5u;
    uint32_t lane = tid & 31u;

    constexpr uint32_t kNTile = 16u;
    constexpr uint32_t kNTiles = QWEN4_MOE_INTER / kNTile; // 32
    uint32_t total_units = num_exp * kNTiles;
    if (blockIdx.x >= total_units) {
        return;
    }

    uint32_t num_fetch = a.plan->num_fetch;
    uint32_t num_hits = (num_fetch <= num_exp) ? (num_exp - num_fetch) : 0u;
    const uint4* xr = reinterpret_cast<const uint4*>(a.x_in);
    const float* layer_s2 = a.moe_scale2_dev + static_cast<uint64_t>(a.layer) * QWEN4_NUM_EXPERTS * 3u;

    uint32_t task_idx = blockIdx.x >> 5u;
    uint32_t n_tile = blockIdx.x & 31u;
    const Qwen4GpuExpertTask tk = a.plan->tasks[task_idx];

    uint8_t* exp_ptr =
        a.expert_cache + static_cast<uint64_t>(tk.cache_slot) * static_cast<uint64_t>(QWEN4_EXPERT_BYTES);
    uint32_t r0 = n_tile * kNTile + warp;

    if (a.host_weights != nullptr && task_idx >= num_hits) {
        uint64_t gid = static_cast<uint64_t>(a.layer) * QWEN4_NUM_EXPERTS + tk.expert_id;
        uva_fetch_m1_tile(a.host_weights, a.host_scales, exp_ptr, gid, n_tile, r0, tid, lane);
    }

    // Issue row-0 streaming weights BEFORE loading s_x so DRAM latency overlaps SMEM populate!
    const uint4* gw_p =
        reinterpret_cast<const uint4*>(exp_ptr + QWEN4_OFF_GATE_W + static_cast<uint64_t>(r0) * 1024u) + lane;
    const uint4* uw_p =
        reinterpret_cast<const uint4*>(exp_ptr + QWEN4_OFF_UP_W + static_cast<uint64_t>(r0) * 1024u) + lane;
    const uint16_t* gs_p =
        reinterpret_cast<const uint16_t*>(exp_ptr + QWEN4_OFF_GATE_S + static_cast<uint64_t>(r0) * 128u) + lane;
    const uint16_t* us_p =
        reinterpret_cast<const uint16_t*>(exp_ptr + QWEN4_OFF_UP_S + static_cast<uint64_t>(r0) * 128u) + lane;

    uint4 gw0_0 = ld_cs_256b_u4(gw_p);
    uint4 uw0_0 = ld_cs_256b_u4(uw_p);
    uint4 gw1_0 = ld_cs_256b_u4(gw_p + 32u);
    uint4 uw1_0 = ld_cs_256b_u4(uw_p + 32u);
    uint16_t gs0_0 = __ldg(gs_p);
    uint16_t us0_0 = __ldg(us_p);
    uint16_t gs1_0 = __ldg(gs_p + 32u);
    uint16_t us1_0 = __ldg(us_p + 32u);

    // Coalesced 1-uint4/thread load of x_in into 0-conflict s_x[0][32][34].
    uint4 xv = __ldg(xr + tid);
    uint32_t g_half = tid >> 7u;
    uint32_t in_half = tid & 127u;
    uint32_t dst_lane = in_half >> 2u;
    uint32_t j_base = g_half * 16u + (in_half & 3u) * 4u;
    s_x[0][j_base + 0u][dst_lane] = xv.x;
    s_x[0][j_base + 1u][dst_lane] = xv.y;
    s_x[0][j_base + 2u][dst_lane] = xv.z;
    s_x[0][j_base + 3u][dst_lane] = xv.w;
    __syncthreads();

    // Prefetch row-1 (r0 + 8) BEFORE computing row-0!
    uint4 gw0_1 = ld_cs_256b_u4(gw_p + 512u);
    uint4 uw0_1 = ld_cs_256b_u4(uw_p + 512u);
    uint4 gw1_1 = ld_cs_256b_u4(gw_p + 544u);
    uint4 uw1_1 = ld_cs_256b_u4(uw_p + 544u);
    uint16_t gs0_1 = __ldg(gs_p + 512u);
    uint16_t us0_1 = __ldg(us_p + 512u);
    uint16_t gs1_1 = __ldg(gs_p + 544u);
    uint16_t us1_1 = __ldg(us_p + 544u);

    float ga0[1] = {0.0f}, ua0[1] = {0.0f};
    eval_gate_up_u4_scaled<1>(gw0_0, uw0_0, gs0_0, us0_0, s_x, 0u, lane, ga0, ua0);
    eval_gate_up_u4_scaled<1>(gw1_0, uw1_0, gs1_0, us1_0, s_x, 16u, lane, ga0, ua0);
    float g0 = warp_reduce_sum(ga0[0]);
    float u0 = warp_reduce_sum(ua0[0]);

    float ga1[1] = {0.0f}, ua1[1] = {0.0f};
    eval_gate_up_u4_scaled<1>(gw0_1, uw0_1, gs0_1, us0_1, s_x, 0u, lane, ga1, ua1);
    eval_gate_up_u4_scaled<1>(gw1_1, uw1_1, gs1_1, us1_1, s_x, 16u, lane, ga1, ua1);
    float g1 = warp_reduce_sum(ga1[0]);
    float u1 = warp_reduce_sum(ua1[0]);

    if (lane == 0u) {
        float s2_g = layer_s2[static_cast<uint64_t>(tk.expert_id) * 3u + 0u];
        float s2_u = layer_s2[static_cast<uint64_t>(tk.expert_id) * 3u + 1u];
        uint64_t dst_base = static_cast<uint64_t>(tk.assign_off) * QWEN4_MOE_INTER;
        a.gpu_inter[dst_base + r0] = __float2bfloat16(silu_dev(g0 * s2_g) * (u0 * s2_u));
        a.gpu_inter[dst_base + r0 + 8u] = __float2bfloat16(silu_dev(g1 * s2_g) * (u1 * s2_u));
    }
}

// High-occupancy expert-grouped persistent GPU NVFP4 Gate+Up+SiLU*Up for decode & spec-decode (`tokens = 2..8`).
// Zero-transpose per-lane FP8-scaled GEMV + 2-row software prefetch -> <=64 regs, 4 CTAs/SM = 67% occ!
// Grid: (512, 1, 1), Block: (256, 1, 1).
__global__ void __launch_bounds__(256, 4) moe_gpu_nvfp4_gate_up(MoeGpuGateUpArgs a) {
    __shared__ uint32_t s_task_unit_off[QWEN4_NUM_EXPERTS + 1u];
    __shared__ uint32_t s_warp_tot[9];
    __shared__ alignas(16) uint32_t s_x_bf2[4][32][34]; // 17,408 B (0 store AND 0 read bank conflicts)

    uint32_t num_exp = a.plan->num_gpu_experts;
    if (num_exp == 0u) {
        return;
    }

    uint32_t tid = threadIdx.x;
    uint32_t warp = tid >> 5u;
    uint32_t lane = tid & 31u;

    uint32_t p1_n_tile = (num_exp <= 16u) ? 8u : ((num_exp <= 32u) ? 16u : 32u);
    uint32_t p1_n_tiles = QWEN4_MOE_INTER / p1_n_tile; // 64, 32, or 16

    uint32_t my_units = 0u;
    if (tid < num_exp) {
        uint32_t cnt = a.plan->tasks[tid].assign_cnt;
        uint32_t n_p1 = (cnt + 3u) >> 2u;
        my_units = n_p1 * p1_n_tiles;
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
    uint32_t g_half = tid >> 7u;
    uint32_t in_half = tid & 127u;
    uint32_t dst_lane = in_half >> 2u;
    uint32_t dst_q = in_half & 3u;
    uint32_t j_base = g_half * 16u + dst_q * 4u;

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

        uint32_t p1_m_tile = local_u / p1_n_tiles;
        uint32_t n_tile = local_u % p1_n_tiles;
        uint32_t r_base = n_tile * p1_n_tile;
        uint32_t m_off = p1_m_tile * 4u;
        uint32_t m_cnt = tk.assign_cnt - m_off;
        if (m_cnt > 4u) {
            m_cnt = 4u;
        }
        uint32_t assign_base = tk.assign_off + m_off;

        // Load m_cnt activations (each 2048 bf16 = 256 uint4) into 0-conflict stride-34 s_x_bf2.
        for (uint32_t m = 0u; m < m_cnt; ++m) {
            uint32_t tok = a.plan->token_idx[assign_base + m];
            const uint4* xr = reinterpret_cast<const uint4*>(a.x_in + static_cast<uint64_t>(tok) * QWEN4_HIDDEN_SIZE);
            uint4 v = __ldg(xr + tid);
            s_x_bf2[m][j_base + 0u][dst_lane] = v.x;
            s_x_bf2[m][j_base + 1u][dst_lane] = v.y;
            s_x_bf2[m][j_base + 2u][dst_lane] = v.z;
            s_x_bf2[m][j_base + 3u][dst_lane] = v.w;
        }
        __syncthreads();

        if (m_cnt == 1u) {
            gate_up_gemv_rows<1>(s_x_bf2, gate_w, gate_s, up_w, up_s, s2_g, s2_u, r_base, p1_n_tile, assign_base, warp,
                                 lane, a.gpu_inter);
        } else if (m_cnt == 2u) {
            gate_up_gemv_rows<2>(s_x_bf2, gate_w, gate_s, up_w, up_s, s2_g, s2_u, r_base, p1_n_tile, assign_base, warp,
                                 lane, a.gpu_inter);
        } else {
            gate_up_gemv_rows_compact(s_x_bf2, gate_w, gate_s, up_w, up_s, s2_g, s2_u, r_base, p1_n_tile, assign_base,
                                      m_cnt, warp, lane, a.gpu_inter);
        }
        __syncthreads();
    }
}

// Packed launch struct for fused M=1 `moe_gpu_nvfp4_down_combine_m1` (96 B).
// Fused M=1 NVFP4 Down + Shared Gate + CPU Merge + 4-Stream HC Combine (`tokens == 1`).
// 1 warp/row (2 half-warps x 4 experts, 2-expert software pipeline + `__ldg` scales -> <=63 regs, 8 CTAs/SM!).
// Grid: (512, 1, 1), Block: (128, 1, 1).
__global__ void __launch_bounds__(128, 8) moe_gpu_nvfp4_down_combine_m1(MoeDownCombineM1Args a) {
    __shared__ const uint8_t* s_exp_ptr[QWEN4_TOP_K];
    __shared__ float s_rw[QWEN4_TOP_K];
    __shared__ uint32_t s_inter_off[QWEN4_TOP_K];
    __shared__ uint32_t s_valid_mask;
    __shared__ uint32_t s_has_cpu;

    uint32_t tid = threadIdx.x;
    uint32_t warp = tid >> 5u; // 0..3
    uint32_t lane = tid & 31u; // 0..31
    uint32_t row = blockIdx.x * 4u + warp;
    if (row >= QWEN4_HIDDEN_SIZE) {
        return;
    }

    // 1. Parallel expert table setup on Warp 0 (`lane < 8`, zero serial loop, zero PCIe when 8/8!).
    if (warp == 0u) {
        uint32_t num_exp = a.gpu_plan->num_gpu_experts;
        uint32_t ok_bit = 0u;
        if (lane < QWEN4_TOP_K) {
            const float* layer_s2 = a.moe_scale2_dev + static_cast<uint64_t>(a.layer) * QWEN4_NUM_EXPERTS * 3u;
            if (lane < num_exp) {
                const Qwen4GpuExpertTask tk = a.gpu_plan->tasks[lane];
                uint32_t ai = tk.assign_off;
                uint32_t k_slot = a.gpu_plan->topk_slot[ai];
                if (k_slot < QWEN4_TOP_K) {
                    s_exp_ptr[k_slot] = a.expert_cache + static_cast<uint64_t>(tk.cache_slot) *
                                                             static_cast<uint64_t>(QWEN4_EXPERT_BYTES);
                    float s2_d = layer_s2[static_cast<uint64_t>(tk.expert_id) * 3u + 2u];
                    s_rw[k_slot] = a.gpu_plan->token_weight[ai] * s2_d;
                    s_inter_off[k_slot] = ai * QWEN4_MOE_INTER;
                    ok_bit = (1u << k_slot);
                }
            }
        }
        ok_bit |= __shfl_xor_sync(0xFFFFFFFFu, ok_bit, 1);
        ok_bit |= __shfl_xor_sync(0xFFFFFFFFu, ok_bit, 2);
        ok_bit |= __shfl_xor_sync(0xFFFFFFFFu, ok_bit, 4);
        if (lane == 0u) {
            s_valid_mask = ok_bit;
            s_has_cpu = (num_exp < QWEN4_TOP_K && a.cpu_plan->num_cpu_experts > 0u) ? 1u : 0u;
        }
    }
    __syncthreads();

    uint32_t e_half = lane >> 4u; // 0 or 1
    uint32_t hlane = lane & 15u;  // 0..15 -> 32 K-elements each = 512 K total
    uint32_t vmask = s_valid_mask;
    uint32_t k0 = e_half * 4u;

    uint64_t row_w_off = static_cast<uint64_t>(row) * 256u;
    uint64_t row_s_off = static_cast<uint64_t>(row) * 32u;
    const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);

    uint4 dw_cur = z4;
    uint16_t ds_cur = 0u;
    if ((vmask & (1u << k0)) != 0u) {
        const uint8_t* ep = s_exp_ptr[k0];
        dw_cur = ld_cs_256b_u4(reinterpret_cast<const uint4*>(ep + QWEN4_OFF_DOWN_W + row_w_off) + hlane);
        ds_cur = __ldg(reinterpret_cast<const uint16_t*>(ep + QWEN4_OFF_DOWN_S + row_s_off) + hlane);
    }

    float part_sum = 0.0f;
#pragma unroll
    for (uint32_t j = 0u; j < 4u; ++j) {
        uint32_t k = k0 + j;
        uint4 dw_nxt = z4;
        uint16_t ds_nxt = 0u;
        if (j + 1u < 4u && (vmask & (1u << (k + 1u))) != 0u) {
            const uint8_t* ep_n = s_exp_ptr[k + 1u];
            dw_nxt = ld_cs_256b_u4(reinterpret_cast<const uint4*>(ep_n + QWEN4_OFF_DOWN_W + row_w_off) + hlane);
            ds_nxt = __ldg(reinterpret_cast<const uint16_t*>(ep_n + QWEN4_OFF_DOWN_S + row_s_off) + hlane);
        }
        if ((vmask & (1u << k)) != 0u) {
            const uint4* hr = reinterpret_cast<const uint4*>(a.gpu_inter + s_inter_off[k]);
            uint4 h0 = __ldg(hr + hlane * 4u + 0u);
            uint4 h1 = __ldg(hr + hlane * 4u + 1u);
            uint4 h2 = __ldg(hr + hlane * 4u + 2u);
            uint4 h3 = __ldg(hr + hlane * 4u + 3u);
            float d_val = half_warp_reduce_sum(dot_fp4x32_scaled_fast(dw_cur, ds_cur, h0, h1, h2, h3));
            if (hlane == 0u) {
                part_sum += d_val * s_rw[k];
            }
        }
        dw_cur = dw_nxt;
        ds_cur = ds_nxt;
    }

    float other = __shfl_xor_sync(0xFFFFFFFFu, part_sum, 16);
    float b = 0.0f;
    if (lane == 0u) {
        float sg = __ldg(reinterpret_cast<const float*>(a.x_mixed));
        float acc = part_sum + other;
        if (s_has_cpu != 0u) {
            acc += __ldg(a.mb_io_y + row);
        }
        acc = fmaf(sg, __bfloat162float(__ldg(a.shared_out + row)), acc);
        b = __bfloat162float(__float2bfloat16(acc));
    }
    b = __shfl_sync(0xFFFFFFFFu, b, 0);
    if (lane < QWEN4_HC_COUNT) {
        float w_inj = __ldg(a.inj_w + lane);
        uint64_t idx = static_cast<uint64_t>(lane) * QWEN4_HIDDEN_SIZE + row;
        a.h_streams[idx] = __float2bfloat16(__bfloat162float(a.h_streams[idx]) + w_inj * b);
    }
}

// Ultra-high-occupancy M=1 NVFP4 Down projection (`tokens == 1`, m_cnt == 1 always):
// 1.15 KiB SMEM (`s_h_bf2[1]`), <=48 regs, 4 CTAs/SM = 67% occupancy, `p1_n_tile = 32` -> 512 units = 1 unit/CTA!
// Grid: (512, 1, 1), Block: (256, 1, 1).
__global__ void __launch_bounds__(256, 4) moe_gpu_nvfp4_down_m1(MoeGpuDownArgs a) {
    __shared__ alignas(16) uint32_t s_h_bf2[1][16][18]; // 1,152 B (0 bank conflicts)

    uint32_t num_exp = a.plan->num_gpu_experts;
    if (num_exp == 0u) {
        return;
    }

    uint32_t tid = threadIdx.x;
    uint32_t half_warp = tid >> 4u;
    uint32_t hlane = tid & 15u;

    constexpr uint32_t kNTile = 32u;
    constexpr uint32_t kNTiles = QWEN4_HIDDEN_SIZE / kNTile; // 64
    uint32_t total_units = num_exp * kNTiles;
    if (blockIdx.x >= total_units) {
        return;
    }

    const float* layer_s2 = a.moe_scale2_dev + static_cast<uint64_t>(a.layer) * QWEN4_NUM_EXPERTS * 3u;
    uint32_t u4_idx = tid;
    uint32_t dst_hl = u4_idx >> 2u;
    uint32_t dst_q = u4_idx & 3u;
    uint32_t j_base = dst_q * 4u;

    for (uint32_t unit = blockIdx.x; unit < total_units; unit += gridDim.x) {
        uint32_t task_idx = unit / kNTiles;
        uint32_t n_tile = unit % kNTiles;
        const Qwen4GpuExpertTask tk = a.plan->tasks[task_idx];

        const uint8_t* exp_ptr =
            a.expert_cache + static_cast<uint64_t>(tk.cache_slot) * static_cast<uint64_t>(QWEN4_EXPERT_BYTES);
        const uint8_t* down_w = exp_ptr + QWEN4_OFF_DOWN_W;
        const uint8_t* down_s = exp_ptr + QWEN4_OFF_DOWN_S;
        float s2_d = layer_s2[static_cast<uint64_t>(tk.expert_id) * 3u + 2u];
        uint32_t ai = tk.assign_off;
        uint32_t dst_row[1] = {a.plan->token_idx[ai] * QWEN4_TOP_K + a.plan->topk_slot[ai]};
        float rw_sc[1] = {a.plan->token_weight[ai] * s2_d};

        if (tid < 64u) {
            const uint4* hr = reinterpret_cast<const uint4*>(a.gpu_inter + static_cast<uint64_t>(ai) * QWEN4_MOE_INTER);
            uint4 v = __ldg(hr + u4_idx);
            s_h_bf2[0][j_base + 0u][dst_hl] = v.x;
            s_h_bf2[0][j_base + 1u][dst_hl] = v.y;
            s_h_bf2[0][j_base + 2u][dst_hl] = v.z;
            s_h_bf2[0][j_base + 3u][dst_hl] = v.w;
        }
        __syncthreads();

        uint32_t row0 = n_tile * kNTile + half_warp;
        uint4 dw0 = ld_cs_u4(reinterpret_cast<const uint4*>(down_w + static_cast<uint64_t>(row0) * 256u) + hlane);
        uint16_t ds0 = ld_cs_u16(reinterpret_cast<const uint16_t*>(down_s + static_cast<uint64_t>(row0) * 32u) + hlane);
        finish_down_row<1>(dw0, ds0, s_h_bf2, row0, dst_row, rw_sc, hlane, a.gpu_slot_out);

        uint32_t row1 = row0 + 16u;
        uint4 dw1 = ld_cs_u4(reinterpret_cast<const uint4*>(down_w + static_cast<uint64_t>(row1) * 256u) + hlane);
        uint16_t ds1 = ld_cs_u16(reinterpret_cast<const uint16_t*>(down_s + static_cast<uint64_t>(row1) * 32u) + hlane);
        finish_down_row<1>(dw1, ds1, s_h_bf2, row1, dst_row, rw_sc, hlane, a.gpu_slot_out);
        __syncthreads();
    }
}

// Expert-grouped persistent GPU NVFP4 Down projection for decode & spec-decode (`tokens <= 8`).
// Dedicated Path-1 half-warp GEMV kernel (Path-2 MMA lives exclusively in `moe_gpu_nvfp4_down_prefill`) so
// register usage drops from 204 -> <=80, tripling SM occupancy (3 CTAs/SM, 50% occ).
} // extern "C"

// Helper body for decode `moe_gpu_nvfp4_down` (shared between 2-CTA/SM low-M and 1-CTA/SM m<=4 variants).
template <bool LOW_M_ONLY> __device__ __forceinline__ void moe_gpu_nvfp4_down_impl(MoeGpuDownArgs a) {
    __shared__ uint32_t s_task_unit_off[QWEN4_NUM_EXPERTS + 1u];
    __shared__ uint32_t s_warp_tot[9];
    __shared__ uint32_t s_dst_row[4];
    __shared__ float s_rw[4];
    __shared__ alignas(16) uint32_t s_h_bf2[4][16][18]; // 4,608 B (0 store AND 0 read bank conflicts)

    uint32_t num_exp = a.plan->num_gpu_experts;
    if (num_exp == 0u) {
        return;
    }

    uint32_t tid = threadIdx.x;
    uint32_t half_warp = tid >> 4u;
    uint32_t hlane = tid & 15u;

    uint32_t p1_n_tile = (num_exp <= 32u) ? 32u : 64u;
    uint32_t p1_n_tiles = QWEN4_HIDDEN_SIZE / p1_n_tile; // 64 or 32

    uint32_t my_units = 0u;
    if (tid < num_exp) {
        uint32_t cnt = a.plan->tasks[tid].assign_cnt;
        uint32_t n_p1 = (cnt + 3u) >> 2u;
        my_units = n_p1 * p1_n_tiles;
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
    uint32_t m_ld = tid >> 6u;
    uint32_t u4_idx = tid & 63u;
    uint32_t dst_hl = u4_idx >> 2u;
    uint32_t dst_q = u4_idx & 3u;
    uint32_t j_base = dst_q * 4u;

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

        uint32_t p1_m_tile = local_u / p1_n_tiles;
        uint32_t n_tile = local_u % p1_n_tiles;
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

        // Load m_cnt tokens (64 uint4 each) into 0-conflict stride-18 s_h_bf2.
        if (m_ld < m_cnt) {
            const uint4* hr = reinterpret_cast<const uint4*>(a.gpu_inter + static_cast<uint64_t>(assign_base + m_ld) *
                                                                               QWEN4_MOE_INTER);
            uint4 v = hr[u4_idx];
            s_h_bf2[m_ld][j_base + 0u][dst_hl] = v.x;
            s_h_bf2[m_ld][j_base + 1u][dst_hl] = v.y;
            s_h_bf2[m_ld][j_base + 2u][dst_hl] = v.z;
            s_h_bf2[m_ld][j_base + 3u][dst_hl] = v.w;
        }
        __syncthreads();

        if constexpr (LOW_M_ONLY) {
            if (m_cnt == 1u) {
                down_gemv_rows<1>(s_h_bf2, down_w, down_s, s_dst_row, s_rw, r_base, p1_n_tile, half_warp, hlane,
                                  a.gpu_slot_out);
            } else if (m_cnt == 2u) {
                down_gemv_rows<2>(s_h_bf2, down_w, down_s, s_dst_row, s_rw, r_base, p1_n_tile, half_warp, hlane,
                                  a.gpu_slot_out);
            } else {
                down_gemv_rows_compact(s_h_bf2, down_w, down_s, s_dst_row, s_rw, r_base, p1_n_tile, m_cnt, half_warp,
                                       hlane, a.gpu_slot_out);
            }
        } else {
            if (m_cnt == 1u) {
                down_gemv_rows<1>(s_h_bf2, down_w, down_s, s_dst_row, s_rw, r_base, p1_n_tile, half_warp, hlane,
                                  a.gpu_slot_out);
            } else if (m_cnt == 2u) {
                down_gemv_rows<2>(s_h_bf2, down_w, down_s, s_dst_row, s_rw, r_base, p1_n_tile, half_warp, hlane,
                                  a.gpu_slot_out);
            } else if (m_cnt == 3u) {
                down_gemv_rows<3>(s_h_bf2, down_w, down_s, s_dst_row, s_rw, r_base, p1_n_tile, half_warp, hlane,
                                  a.gpu_slot_out);
            } else {
                down_gemv_rows<4>(s_h_bf2, down_w, down_s, s_dst_row, s_rw, r_base, p1_n_tile, half_warp, hlane,
                                  a.gpu_slot_out);
            }
        }
        __syncthreads();
    }
}

extern "C" {

// High-occupancy 4-CTA/SM decode/spec-decode MoE Down for `tokens = 2..8` (M=1/M=2 + compact M>=3, <=64 regs).
// Grid: (512, 1, 1), Block: (256, 1, 1).
__global__ void __launch_bounds__(256, 4) moe_gpu_nvfp4_down_m2(MoeGpuDownArgs a) {
    moe_gpu_nvfp4_down_impl<true>(a);
}

// High-occupancy decode/spec-decode MoE Down (`tokens >= 2`, 4 CTAs/SM, ld.global.cs streaming weights).
// Grid: (512, 1, 1), Block: (256, 1, 1).
__global__ void __launch_bounds__(256, 4) moe_gpu_nvfp4_down(MoeGpuDownArgs a) {
    moe_gpu_nvfp4_down_impl<true>(a);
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

    const uint8_t* gpu_mask = a.gpu_plan->gpu_slot_mask + static_cast<uint64_t>(t) * QWEN4_TOP_K;
    uint32_t gmask = 0u;
#pragma unroll
    for (uint32_t k = 0u; k < QWEN4_TOP_K; ++k) {
        if (gpu_mask[k] != 0u) {
            gmask |= (1u << k);
        }
    }
    uint32_t has_cpu = (gmask != 0xFFu && a.cpu_plan->num_cpu_experts > 0u) ? 1u : 0u;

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

    uint4 wc0 = ld_cs_256b_u4(w4 + tid);
    uint4 wc1 = ld_cs_256b_u4(w4 + tid + 128u);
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
    uint32_t chunk = blockIdx.y;
    uint32_t num_chunks = gridDim.y;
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

    const uint8_t* gpu_mask = a.gpu_plan->gpu_slot_mask + static_cast<uint64_t>(t) * QWEN4_TOP_K;
    uint32_t gmask = 0u;
#pragma unroll
    for (uint32_t k = 0u; k < QWEN4_TOP_K; ++k) {
        if (gpu_mask[k] != 0u) {
            gmask |= (1u << k);
        }
    }
    uint32_t has_cpu = (gmask != 0xFFu && a.cpu_plan->num_cpu_experts > 0u) ? 1u : 0u;

    if (num_chunks > 1u) {
        // Multi-CTA path (grid = (tokens, 8..16, 1)): 128-256 dims/CTA -> 1 dim/thread coalesced, 100% bit-exact!
        uint32_t dims_per_chunk = QWEN4_HIDDEN_SIZE / num_chunks;
        if (dims_per_chunk <= 256u) {
            if (tid < dims_per_chunk) {
                uint32_t d = chunk * dims_per_chunk + tid;
                float acc = 0.0f;
#pragma unroll
                for (uint32_t k = 0u; k < QWEN4_TOP_K; ++k) {
                    if ((gmask & (1u << k)) != 0u) {
                        acc += a.gpu_slot_out[(static_cast<uint64_t>(t) * QWEN4_TOP_K + k) * QWEN4_HIDDEN_SIZE + d];
                    }
                }
                if (has_cpu != 0u) {
                    acc += a.mb_io_y[static_cast<uint64_t>(t) * QWEN4_HIDDEN_SIZE + d];
                }
                float sh = __bfloat162float(a.shared_out[static_cast<uint64_t>(t) * QWEN4_HIDDEN_SIZE + d]);
                acc = fmaf(sg, sh, acc);
                float bf = __bfloat162float(__float2bfloat16(acc));
                __nv_bfloat16* hs = a.h_streams + static_cast<uint64_t>(t) * QWEN4_HC_HIDDEN;
#pragma unroll
                for (uint32_t s = 0u; s < QWEN4_HC_COUNT; ++s) {
                    float w = a.inj_w[static_cast<uint64_t>(t) * QWEN4_HC_COUNT + s];
                    uint64_t idx = static_cast<uint64_t>(s) * QWEN4_HIDDEN_SIZE + d;
                    hs[idx] = __float2bfloat16(__bfloat162float(hs[idx]) + w * bf);
                }
            }
            return;
        }
        uint32_t d2_base = (chunk * dims_per_chunk) >> 1u;
        uint32_t d2_cnt = dims_per_chunk >> 1u;
        for (uint32_t off = tid; off < d2_cnt; off += 256u) {
            uint32_t d2 = d2_base + off;
            float2 acc = make_float2(0.0f, 0.0f);
#pragma unroll
            for (uint32_t k = 0u; k < QWEN4_TOP_K; ++k) {
                if ((gmask & (1u << k)) != 0u) {
                    const float2* g_ptr = reinterpret_cast<const float2*>(
                        a.gpu_slot_out + (static_cast<uint64_t>(t) * QWEN4_TOP_K + k) * QWEN4_HIDDEN_SIZE);
                    float2 v = g_ptr[d2];
                    acc.x += v.x;
                    acc.y += v.y;
                }
            }
            if (has_cpu != 0u) {
                const float2* c_ptr =
                    reinterpret_cast<const float2*>(a.mb_io_y + static_cast<uint64_t>(t) * QWEN4_HIDDEN_SIZE);
                float2 c = c_ptr[d2];
                acc.x += c.x;
                acc.y += c.y;
            }
            const uint32_t* sh_u32 =
                reinterpret_cast<const uint32_t*>(a.shared_out + static_cast<uint64_t>(t) * QWEN4_HIDDEN_SIZE);
            uint32_t shv = sh_u32[d2];
            acc.x = fmaf(sg, __uint_as_float(shv << 16u), acc.x);
            acc.y = fmaf(sg, __uint_as_float(shv & 0xFFFF0000u), acc.y);
            float2 bf = __bfloat1622float2(__floats2bfloat162_rn(acc.x, acc.y));
            uint32_t* hs2 = reinterpret_cast<uint32_t*>(a.h_streams + static_cast<uint64_t>(t) * QWEN4_HC_HIDDEN);
            constexpr uint32_t kStreamD2 = QWEN4_HIDDEN_SIZE / 2u;
#pragma unroll
            for (uint32_t s = 0u; s < QWEN4_HC_COUNT; ++s) {
                float w = a.inj_w[static_cast<uint64_t>(t) * QWEN4_HC_COUNT + s];
                uint32_t h2 = hs2[s * kStreamD2 + d2];
                float2 hf = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&h2));
                __nv_bfloat162 o2 = __floats2bfloat162_rn(hf.x + w * bf.x, hf.y + w * bf.y);
                hs2[s * kStreamD2 + d2] = *reinterpret_cast<const uint32_t*>(&o2);
            }
        }
        return;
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
