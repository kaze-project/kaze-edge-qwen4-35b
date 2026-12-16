#include "qwen4_moe_common.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <math.h>
#include <stdint.h>
#include <string.h>

namespace {

__device__ __forceinline__ float2 u32_to_bf16x2_f32(uint32_t u) {
    __nv_bfloat162 b2;
    memcpy(&b2, &u, sizeof(u));
    return __bfloat1622float2(b2);
}

__device__ __forceinline__ uint32_t f32x2_to_bf16x2_u32(float a, float b) {
    __nv_bfloat162 b2 = __floats2bfloat162_rn(a, b);
    uint32_t u;
    memcpy(&u, &b2, sizeof(u));
    return u;
}

__device__ __forceinline__ float fp8_e4m3_to_f32(uint8_t b) {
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

__device__ __forceinline__ float warp_reduce_sum(float v) {
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        v += __shfl_down_sync(0xFFFFFFFFu, v, offset);
    }
    return v;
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
    float out = 0.0f;
    if (warp == 0u) {
        out = (lane < 8u) ? smem[lane] : 0.0f;
        out = warp_reduce_sum(out);
        if (lane == 0u) {
            smem[0] = out;
        }
    }
    __syncthreads();
    float res = smem[0];
    __syncthreads();
    return res;
}

__device__ __forceinline__ float silu_dev(float x) {
    return x / (1.0f + expf(-x));
}

__device__ __forceinline__ float sigmoid_dev(float x) {
    return 1.0f / (1.0f + expf(-x));
}

__device__ __forceinline__ uint64_t l2_evict_first_pol() {
    uint64_t pol = 0ULL;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800 &&                                                                  \
    (__CUDACC_VER_MAJOR__ > 13 || (__CUDACC_VER_MAJOR__ == 13 && __CUDACC_VER_MINOR__ >= 4))
    asm("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol));
#endif
    return pol;
}

__device__ __forceinline__ uint4 ld_cs_u4(const uint4* ptr) {
    uint4 out;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800 &&                                                                  \
    (__CUDACC_VER_MAJOR__ > 13 || (__CUDACC_VER_MAJOR__ == 13 && __CUDACC_VER_MINOR__ >= 4))
    uint64_t pol = l2_evict_first_pol();
    asm volatile("ld.global.nc.L1::no_allocate.L2::cache_hint.L2::256B.v4.u32 {%0, %1, %2, %3}, [%4], %5;"
                 : "=r"(out.x), "=r"(out.y), "=r"(out.z), "=r"(out.w)
                 : "l"(ptr), "l"(pol));
#elif defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("ld.global.cs.L2::256B.v4.u32 {%0, %1, %2, %3}, [%4];"
                 : "=r"(out.x), "=r"(out.y), "=r"(out.z), "=r"(out.w)
                 : "l"(ptr));
#else
    asm volatile("ld.global.cs.v4.b32 {%0, %1, %2, %3}, [%4];"
                 : "=r"(out.x), "=r"(out.y), "=r"(out.z), "=r"(out.w)
                 : "l"(ptr));
#endif
    return out;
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

__device__ __forceinline__ void cp_async_wait_1() {
    asm volatile("cp.async.wait_group 1;" : : : "memory");
}

__device__ __forceinline__ void cp_async_wait_2() {
    asm volatile("cp.async.wait_group 2;" : : : "memory");
}

__device__ __forceinline__ void ldmatrix_x4_b16(uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3,
                                                const void* smem_ptr) {
    uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
                 : "r"(smem_addr)
                 : "memory");
}

__device__ __forceinline__ void ldmatrix_x2_b16(uint32_t& r0, uint32_t& r1, const void* smem_ptr) {
    uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0, %1}, [%2];"
                 : "=r"(r0), "=r"(r1)
                 : "r"(smem_addr)
                 : "memory");
}

__device__ __forceinline__ void mma_m16n8k16_bf16_acc(float& d0, float& d1, float& d2, float& d3, uint32_t a0,
                                                      uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
    asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__device__ __forceinline__ void mma_m16n8k32_s8_acc(int32_t& d0, int32_t& d1, int32_t& d2, int32_t& d3, uint32_t a0,
                                                    uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
    asm("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
        : "+r"(d0), "+r"(d1), "+r"(d2), "+r"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__device__ __forceinline__ uint32_t quant_f32x4_to_i8x4(float f0, float f1, float f2, float f3, float inv_sc) {
    auto q1 = [inv_sc](float x) -> uint32_t {
        float s = fmaxf(-127.0f, fminf(127.0f, x * inv_sc));
        int32_t q = __float2int_rn(s);
        return static_cast<uint32_t>(q) & 0xFFu;
    };
    return q1(f0) | (q1(f1) << 8u) | (q1(f2) << 16u) | (q1(f3) << 24u);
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

__device__ __forceinline__ float warp_reduce_max_all(float v) {
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, offset));
    }
    return v;
}

__device__ __forceinline__ float block_reduce_max_256(float v, float* smem) {
    uint32_t tid = threadIdx.x;
    uint32_t lane = tid & 31u;
    uint32_t warp = tid >> 5u;
    v = warp_reduce_max_all(v);
    if (lane == 0u) {
        smem[warp] = v;
    }
    __syncthreads();
    if (warp == 0u) {
        float acc = (lane < 8u) ? smem[lane] : 0.0f;
        acc = warp_reduce_max_all(acc);
        if (lane == 0u) {
            smem[0] = acc;
        }
    }
    __syncthreads();
    float res = smem[0];
    __syncthreads();
    return res;
}

__device__ __forceinline__ uint16_t f32x2_to_fp8x2_u16(float lo, float hi) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    uint16_t packed;
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(packed) : "f"(hi), "f"(lo));
    return packed;
#else
    auto cvt1 = [](float x) -> uint8_t {
        uint32_t bits = __float_as_uint(x);
        uint32_t sign = (bits >> 24u) & 0x80u;
        float ax = fabsf(x);
        if (ax >= 448.0f) {
            return static_cast<uint8_t>(sign | 0x7Eu);
        }
        if (ax < 0.0009765625f) {
            return static_cast<uint8_t>(sign);
        }
        uint32_t ab = __float_as_uint(ax);
        int exp = static_cast<int>((ab >> 23u) & 0xFFu) - 127;
        uint32_t mant = ab & 0x7FFFFFu;
        if (exp < -6) {
            uint32_t sig = (0x800000u | mant) >> static_cast<uint32_t>(-6 - exp);
            uint32_t q = (sig + 0x400000u) >> 23u;
            return static_cast<uint8_t>(sign | (q & 0x7Fu));
        }
        uint32_t e_f = static_cast<uint32_t>(exp + 7);
        uint32_t round_bit = (mant >> 19u) & 1u;
        uint32_t sticky = (mant & 0x7FFFFu) != 0u ? 1u : 0u;
        uint32_t m_f = mant >> 20u;
        if (round_bit && (sticky || (m_f & 1u))) {
            m_f += 1u;
            if (m_f == 8u) {
                m_f = 0u;
                e_f += 1u;
            }
        }
        uint32_t res = (e_f << 3u) | m_f;
        if (res > 0x7Eu) {
            res = 0x7Eu;
        }
        return static_cast<uint8_t>(sign | res);
    };
    return static_cast<uint16_t>(cvt1(lo)) | (static_cast<uint16_t>(cvt1(hi)) << 8u);
#endif
}

__device__ __forceinline__ uint2 bf16x8_u4_to_fp8x8_u2(uint4 v, float inv_sc) {
    float2 f0 = u32_to_bf16x2_f32(v.x);
    float2 f1 = u32_to_bf16x2_f32(v.y);
    float2 f2 = u32_to_bf16x2_f32(v.z);
    float2 f3 = u32_to_bf16x2_f32(v.w);
    uint32_t p0 = static_cast<uint32_t>(f32x2_to_fp8x2_u16(f0.x * inv_sc, f0.y * inv_sc)) |
                  (static_cast<uint32_t>(f32x2_to_fp8x2_u16(f1.x * inv_sc, f1.y * inv_sc)) << 16u);
    uint32_t p1 = static_cast<uint32_t>(f32x2_to_fp8x2_u16(f2.x * inv_sc, f2.y * inv_sc)) |
                  (static_cast<uint32_t>(f32x2_to_fp8x2_u16(f3.x * inv_sc, f3.y * inv_sc)) << 16u);
    return make_uint2(p0, p1);
}

__device__ __forceinline__ float max_abs_bf16x8_u4(uint4 v) {
    float2 f0 = u32_to_bf16x2_f32(v.x);
    float2 f1 = u32_to_bf16x2_f32(v.y);
    float2 f2 = u32_to_bf16x2_f32(v.z);
    float2 f3 = u32_to_bf16x2_f32(v.w);
    float m0 = fmaxf(fmaxf(fabsf(f0.x), fabsf(f0.y)), fmaxf(fabsf(f1.x), fabsf(f1.y)));
    float m1 = fmaxf(fmaxf(fabsf(f2.x), fabsf(f2.y)), fmaxf(fabsf(f3.x), fabsf(f3.y)));
    return fmaxf(m0, m1);
}

__device__ __forceinline__ void unpack_fp8x8_to_f32x8(uint2 v, float f[8]) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    uint32_t h01, h23, h45, h67;
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h01) : "h"(static_cast<uint16_t>(v.x & 0xFFFFu)));
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h23) : "h"(static_cast<uint16_t>(v.x >> 16u)));
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h45) : "h"(static_cast<uint16_t>(v.y & 0xFFFFu)));
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h67) : "h"(static_cast<uint16_t>(v.y >> 16u)));
    __half2 p0, p1, p2, p3;
    memcpy(&p0, &h01, sizeof(p0));
    memcpy(&p1, &h23, sizeof(p1));
    memcpy(&p2, &h45, sizeof(p2));
    memcpy(&p3, &h67, sizeof(p3));
    float2 f0 = __half22float2(p0);
    float2 f1 = __half22float2(p1);
    float2 f2 = __half22float2(p2);
    float2 f3 = __half22float2(p3);
    f[0] = f0.x;
    f[1] = f0.y;
    f[2] = f1.x;
    f[3] = f1.y;
    f[4] = f2.x;
    f[5] = f2.y;
    f[6] = f3.x;
    f[7] = f3.y;
#else
    f[0] = fp8_e4m3_to_f32(static_cast<uint8_t>(v.x & 0xFFu));
    f[1] = fp8_e4m3_to_f32(static_cast<uint8_t>((v.x >> 8u) & 0xFFu));
    f[2] = fp8_e4m3_to_f32(static_cast<uint8_t>((v.x >> 16u) & 0xFFu));
    f[3] = fp8_e4m3_to_f32(static_cast<uint8_t>((v.x >> 24u) & 0xFFu));
    f[4] = fp8_e4m3_to_f32(static_cast<uint8_t>(v.y & 0xFFu));
    f[5] = fp8_e4m3_to_f32(static_cast<uint8_t>((v.y >> 8u) & 0xFFu));
    f[6] = fp8_e4m3_to_f32(static_cast<uint8_t>((v.y >> 16u) & 0xFFu));
    f[7] = fp8_e4m3_to_f32(static_cast<uint8_t>((v.y >> 24u) & 0xFFu));
#endif
}

template <bool F32_OUT, bool HC_COMBINE>
__device__ __forceinline__ void
gemm_bf16_fp8_m8_impl(const __nv_bfloat16* __restrict__ x, const uint8_t* __restrict__ w_fp8,
                      const float* __restrict__ w_scale, void* __restrict__ out, const float* __restrict__ inj_w,
                      uint32_t tokens, uint32_t n_rows, uint32_t k_dim) {
    // 16 KiB SMEM: double-buffered [8 tokens, 8 uint32 (16 BF16), 32 lanes] -> 0 bank conflicts!
    __shared__ uint32_t s_x[2][8][8][32];
    __shared__ __nv_bfloat16 s_out[8][8];

    if (tokens == 0u || tokens > 8u) {
        return;
    }
    uint32_t tid = threadIdx.x;
    uint32_t warp = tid >> 5u;
    uint32_t lane = tid & 31u;
    uint32_t r0 = blockIdx.x * 8u + warp;
    bool row_valid = (r0 < n_rows);

    uint32_t k_blocks = k_dim >> 9u; // k_dim / 512 (every target/draft GEMM has K % 512 == 0)
    uint64_t k_u4 = static_cast<uint64_t>(k_dim) >> 3u;
    const uint4* w_r0 = reinterpret_cast<const uint4*>(w_fp8 + static_cast<uint64_t>(r0) * k_dim);
    const uint4* x4 = reinterpret_cast<const uint4*>(x);

    float acc[8];
#pragma unroll
    for (uint32_t m = 0u; m < 8u; ++m) {
        acc[m] = 0.0f;
    }

    uint4 w_cur = row_valid ? ld_cs_u4(w_r0 + lane) : make_uint4(0u, 0u, 0u, 0u);
    if (warp < tokens) {
        const uint4* xr = x4 + static_cast<uint64_t>(warp) * k_u4;
        uint4 xlo = __ldg(xr + lane * 2u);
        uint4 xhi = __ldg(xr + lane * 2u + 1u);
        s_x[0][warp][0][lane] = xlo.x;
        s_x[0][warp][1][lane] = xlo.y;
        s_x[0][warp][2][lane] = xlo.z;
        s_x[0][warp][3][lane] = xlo.w;
        s_x[0][warp][4][lane] = xhi.x;
        s_x[0][warp][5][lane] = xhi.y;
        s_x[0][warp][6][lane] = xhi.z;
        s_x[0][warp][7][lane] = xhi.w;
    }
    __syncthreads();

    uint32_t cur = 0u;
#pragma unroll 1
    for (uint32_t kb = 0u; kb < k_blocks; ++kb) {
        uint32_t nxt = cur ^ 1u;
        uint4 w_nxt = make_uint4(0u, 0u, 0u, 0u);
        if (kb + 1u < k_blocks) {
            if (row_valid) {
                w_nxt = ld_cs_u4(w_r0 + static_cast<uint64_t>(kb + 1u) * 32u + lane);
            }
            if (warp < tokens) {
                const uint4* xr = x4 + static_cast<uint64_t>(warp) * k_u4 + static_cast<uint64_t>(kb + 1u) * 64u;
                uint4 xlo = __ldg(xr + lane * 2u);
                uint4 xhi = __ldg(xr + lane * 2u + 1u);
                s_x[nxt][warp][0][lane] = xlo.x;
                s_x[nxt][warp][1][lane] = xlo.y;
                s_x[nxt][warp][2][lane] = xlo.z;
                s_x[nxt][warp][3][lane] = xlo.w;
                s_x[nxt][warp][4][lane] = xhi.x;
                s_x[nxt][warp][5][lane] = xhi.y;
                s_x[nxt][warp][6][lane] = xhi.z;
                s_x[nxt][warp][7][lane] = xhi.w;
            }
        }
        float wlo[8];
        float whi[8];
        unpack_fp8x8_to_f32x8(make_uint2(w_cur.x, w_cur.y), wlo);
        unpack_fp8x8_to_f32x8(make_uint2(w_cur.z, w_cur.w), whi);

        if (tokens == 8u) {
#pragma unroll
            for (uint32_t m = 0u; m < 8u; ++m) {
                uint4 xlo =
                    make_uint4(s_x[cur][m][0][lane], s_x[cur][m][1][lane], s_x[cur][m][2][lane], s_x[cur][m][3][lane]);
                uint4 xhi =
                    make_uint4(s_x[cur][m][4][lane], s_x[cur][m][5][lane], s_x[cur][m][6][lane], s_x[cur][m][7][lane]);
                acc[m] += dot_f8_u4(wlo, xlo) + dot_f8_u4(whi, xhi);
            }
        } else if (tokens == 7u) {
#pragma unroll
            for (uint32_t m = 0u; m < 7u; ++m) {
                uint4 xlo =
                    make_uint4(s_x[cur][m][0][lane], s_x[cur][m][1][lane], s_x[cur][m][2][lane], s_x[cur][m][3][lane]);
                uint4 xhi =
                    make_uint4(s_x[cur][m][4][lane], s_x[cur][m][5][lane], s_x[cur][m][6][lane], s_x[cur][m][7][lane]);
                acc[m] += dot_f8_u4(wlo, xlo) + dot_f8_u4(whi, xhi);
            }
        } else if (tokens == 1u) {
            uint4 xlo =
                make_uint4(s_x[cur][0][0][lane], s_x[cur][0][1][lane], s_x[cur][0][2][lane], s_x[cur][0][3][lane]);
            uint4 xhi =
                make_uint4(s_x[cur][0][4][lane], s_x[cur][0][5][lane], s_x[cur][0][6][lane], s_x[cur][0][7][lane]);
            acc[0] += dot_f8_u4(wlo, xlo) + dot_f8_u4(whi, xhi);
        } else {
#pragma unroll
            for (uint32_t m = 0u; m < 8u; ++m) {
                if (m < tokens) {
                    uint4 xlo = make_uint4(s_x[cur][m][0][lane], s_x[cur][m][1][lane], s_x[cur][m][2][lane],
                                           s_x[cur][m][3][lane]);
                    uint4 xhi = make_uint4(s_x[cur][m][4][lane], s_x[cur][m][5][lane], s_x[cur][m][6][lane],
                                           s_x[cur][m][7][lane]);
                    acc[m] += dot_f8_u4(wlo, xlo) + dot_f8_u4(whi, xhi);
                }
            }
        }
        w_cur = w_nxt;
        cur = nxt;
        if (kb + 1u < k_blocks) {
            __syncthreads();
        }
    }

    float sc = row_valid ? __ldg(w_scale + r0) : 0.0f;
    if constexpr (HC_COMBINE) {
#pragma unroll
        for (uint32_t m = 0u; m < 8u; ++m) {
            if (m < tokens) {
                float t0 = warp_reduce_sum(acc[m]) * sc;
                if (lane == 0u) {
                    s_out[m][warp] = __float2bfloat16(t0);
                }
            }
        }
        __syncthreads();
        if (tid < tokens * 32u) {
            uint32_t m = tid >> 5u;
            uint32_t s = (tid >> 3u) & 3u;
            uint32_t d_off = tid & 7u;
            float w_inj = inj_w[static_cast<uint64_t>(m) * 4u + s];
            uint64_t hs_idx =
                static_cast<uint64_t>(m) * 8192u + static_cast<uint64_t>(s) * 2048u + blockIdx.x * 8u + d_off;
            __nv_bfloat16* hs = reinterpret_cast<__nv_bfloat16*>(out);
            float h = __bfloat162float(hs[hs_idx]);
            float b = __bfloat162float(s_out[m][d_off]);
            hs[hs_idx] = __float2bfloat16(h + w_inj * b);
        }
    } else if (row_valid) {
#pragma unroll
        for (uint32_t m = 0u; m < 8u; ++m) {
            if (m < tokens) {
                float t0 = warp_reduce_sum(acc[m]) * sc;
                if (lane == 0u) {
                    uint64_t out_idx = static_cast<uint64_t>(m) * n_rows + r0;
                    if constexpr (F32_OUT) {
                        reinterpret_cast<float*>(out)[out_idx] = t0;
                    } else {
                        reinterpret_cast<__nv_bfloat16*>(out)[out_idx] = __float2bfloat16(t0);
                    }
                }
            }
        }
    }
}

__device__ __forceinline__ uint4 ld_cs_256b_u4(const uint4* ptr) {
    return ld_cs_u4(ptr);
}

__device__ __forceinline__ float dot_i8x4_bf16x4(uint32_t w, uint32_t x01, uint32_t x23) {
    uint32_t xu = w ^ 0x80808080u;
    constexpr float kBias = 8388736.0f;
    float w0 = __uint_as_float(__byte_perm(xu, 0x4B000000u, 0x7650u)) - kBias;
    float w1 = __uint_as_float(__byte_perm(xu, 0x4B000000u, 0x7651u)) - kBias;
    float w2 = __uint_as_float(__byte_perm(xu, 0x4B000000u, 0x7652u)) - kBias;
    float w3 = __uint_as_float(__byte_perm(xu, 0x4B000000u, 0x7653u)) - kBias;
    float f0 = __uint_as_float(x01 << 16u);
    float f1 = __uint_as_float(x01 & 0xFFFF0000u);
    float f2 = __uint_as_float(x23 << 16u);
    float f3 = __uint_as_float(x23 & 0xFFFF0000u);
    return fmaf(w0, f0, w1 * f1) + fmaf(w2, f2, w3 * f3);
}

__device__ __forceinline__ float dot_i8x16_bf16x16(uint4 w, uint4 x_lo, uint4 x_hi) {
    float s0 = dot_i8x4_bf16x4(w.x, x_lo.x, x_lo.y);
    float s1 = dot_i8x4_bf16x4(w.y, x_lo.z, x_lo.w);
    float s2 = dot_i8x4_bf16x4(w.z, x_hi.x, x_hi.y);
    float s3 = dot_i8x4_bf16x4(w.w, x_hi.z, x_hi.w);
    return (s0 + s1) + (s2 + s3);
}

__device__ __forceinline__ float dot_bf16x8_u4(uint4 a, uint4 b) {
    float s0 = fmaf(__uint_as_float(a.x << 16u), __uint_as_float(b.x << 16u),
                    __uint_as_float(a.x & 0xFFFF0000u) * __uint_as_float(b.x & 0xFFFF0000u));
    float s1 = fmaf(__uint_as_float(a.y << 16u), __uint_as_float(b.y << 16u),
                    __uint_as_float(a.y & 0xFFFF0000u) * __uint_as_float(b.y & 0xFFFF0000u));
    float s2 = fmaf(__uint_as_float(a.z << 16u), __uint_as_float(b.z << 16u),
                    __uint_as_float(a.z & 0xFFFF0000u) * __uint_as_float(b.z & 0xFFFF0000u));
    float s3 = fmaf(__uint_as_float(a.w << 16u), __uint_as_float(b.w << 16u),
                    __uint_as_float(a.w & 0xFFFF0000u) * __uint_as_float(b.w & 0xFFFF0000u));
    return (s0 + s1) + (s2 + s3);
}

__device__ __forceinline__ float half_warp_reduce_sum(float v) {
#pragma unroll
    for (int offset = 8; offset > 0; offset >>= 1) {
        v += __shfl_down_sync(0xFFFFFFFFu, v, offset, 16);
    }
    return v;
}

__device__ __forceinline__ void unpack_i8x4_to_bf16x2_pair(uint32_t w, uint32_t& lo_bf2, uint32_t& hi_bf2) {
    uint32_t x = w ^ 0x80808080u;
    constexpr float kBias = 8388736.0f;
    float f0 = __uint_as_float(__byte_perm(x, 0x4B000000u, 0x7650u)) - kBias;
    float f1 = __uint_as_float(__byte_perm(x, 0x4B000000u, 0x7651u)) - kBias;
    float f2 = __uint_as_float(__byte_perm(x, 0x4B000000u, 0x7652u)) - kBias;
    float f3 = __uint_as_float(__byte_perm(x, 0x4B000000u, 0x7653u)) - kBias;
    // Every int8 in [-128, 127] is exact in FP32 with all 16 low mantissa bits == 0 -> PRMT top-16 packing is exact
    // BF16x2.
    lo_bf2 = __byte_perm(__float_as_uint(f0), __float_as_uint(f1), 0x7632u);
    hi_bf2 = __byte_perm(__float_as_uint(f2), __float_as_uint(f3), 0x7632u);
}

// Compute 64-K dot-product chunk of 16 Q8_0 rows x 8 BF16 tokens via 4 Tensor Core `mma.m16n8k16` instructions.
__device__ __forceinline__ void mma_q8_bf16_k64_acc(float& d0, float& d1, float& d2, float& d3, uint4 w_r0, uint4 w_r1,
                                                    uint4 x_lo, uint4 x_hi) {
    uint32_t a0, a1, a2, a3;
    unpack_i8x4_to_bf16x2_pair(w_r0.x, a0, a2);
    unpack_i8x4_to_bf16x2_pair(w_r1.x, a1, a3);
    mma_m16n8k16_bf16_acc(d0, d1, d2, d3, a0, a1, a2, a3, x_lo.x, x_lo.y);
    unpack_i8x4_to_bf16x2_pair(w_r0.y, a0, a2);
    unpack_i8x4_to_bf16x2_pair(w_r1.y, a1, a3);
    mma_m16n8k16_bf16_acc(d0, d1, d2, d3, a0, a1, a2, a3, x_lo.z, x_lo.w);
    unpack_i8x4_to_bf16x2_pair(w_r0.z, a0, a2);
    unpack_i8x4_to_bf16x2_pair(w_r1.z, a1, a3);
    mma_m16n8k16_bf16_acc(d0, d1, d2, d3, a0, a1, a2, a3, x_hi.x, x_hi.y);
    unpack_i8x4_to_bf16x2_pair(w_r0.w, a0, a2);
    unpack_i8x4_to_bf16x2_pair(w_r1.w, a1, a3);
    mma_m16n8k16_bf16_acc(d0, d1, d2, d3, a0, a1, a2, a3, x_hi.z, x_hi.w);
}

// Every finite FP8 E4M3FN value is 100% bit-exact in both FP16 and BF16 -> 0.0 ULP unpack to BF16x2 for Tensor Core
// MMA!
__device__ __forceinline__ void unpack_fp8x4_to_bf16x2_pair(uint32_t q, uint32_t& lo_bf2, uint32_t& hi_bf2) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    uint32_t h01, h23;
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h01) : "h"(static_cast<uint16_t>(q & 0xFFFFu)));
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h23) : "h"(static_cast<uint16_t>(q >> 16u)));
    __half2 hh01, hh23;
    memcpy(&hh01, &h01, sizeof(h01));
    memcpy(&hh23, &h23, sizeof(h23));
    float2 f01 = __half22float2(hh01);
    float2 f23 = __half22float2(hh23);
    lo_bf2 = f32x2_to_bf16x2_u32(f01.x, f01.y);
    hi_bf2 = f32x2_to_bf16x2_u32(f23.x, f23.y);
#else
    float f0 = fp8_e4m3_to_f32(static_cast<uint8_t>(q & 0xFFu));
    float f1 = fp8_e4m3_to_f32(static_cast<uint8_t>((q >> 8u) & 0xFFu));
    float f2 = fp8_e4m3_to_f32(static_cast<uint8_t>((q >> 16u) & 0xFFu));
    float f3 = fp8_e4m3_to_f32(static_cast<uint8_t>((q >> 24u) & 0xFFu));
    lo_bf2 = f32x2_to_bf16x2_u32(f0, f1);
    hi_bf2 = f32x2_to_bf16x2_u32(f2, f3);
#endif
}

__device__ __forceinline__ void mma_fp8_bf16_k64_acc(float& d0, float& d1, float& d2, float& d3, uint4 w_r0, uint4 w_r1,
                                                     uint4 x_lo, uint4 x_hi) {
    uint32_t a0, a1, a2, a3;
    unpack_fp8x4_to_bf16x2_pair(w_r0.x, a0, a2);
    unpack_fp8x4_to_bf16x2_pair(w_r1.x, a1, a3);
    mma_m16n8k16_bf16_acc(d0, d1, d2, d3, a0, a1, a2, a3, x_lo.x, x_lo.y);
    unpack_fp8x4_to_bf16x2_pair(w_r0.y, a0, a2);
    unpack_fp8x4_to_bf16x2_pair(w_r1.y, a1, a3);
    mma_m16n8k16_bf16_acc(d0, d1, d2, d3, a0, a1, a2, a3, x_lo.z, x_lo.w);
    unpack_fp8x4_to_bf16x2_pair(w_r0.z, a0, a2);
    unpack_fp8x4_to_bf16x2_pair(w_r1.z, a1, a3);
    mma_m16n8k16_bf16_acc(d0, d1, d2, d3, a0, a1, a2, a3, x_hi.x, x_hi.y);
    unpack_fp8x4_to_bf16x2_pair(w_r0.w, a0, a2);
    unpack_fp8x4_to_bf16x2_pair(w_r1.w, a1, a3);
    mma_m16n8k16_bf16_acc(d0, d1, d2, d3, a0, a1, a2, a3, x_hi.z, x_hi.w);
}

// 512B-coalesced W8A16 BF16 Tensor Core MMA GEMM for per-row FP8 E4M3FN (`M = 1..8`, `K % 512 == 0`, 16 rows/CTA).
// Grid: (ceil_div(N, 16), 1, 1), Block: (256, 1, 1).
template <bool F32_OUT>
__device__ __forceinline__ void gemm_bf16_fp8_m8_mma_impl(const __nv_bfloat16* __restrict__ x,
                                                          const uint8_t* __restrict__ w_fp8,
                                                          const float* __restrict__ w_scale, void* __restrict__ out,
                                                          uint32_t tokens, uint32_t n_rows, uint32_t k_dim) {
    __shared__ alignas(16) union {
        struct {
            uint4 w[16][32]; // 8,192 B (16 rows x 512 fp8, XOR-swizzled)
            uint4 x[8][64];  // 8,192 B (8 tokens x 512 bf16, XOR-swizzled)
        } st;
        float red[8][8][16]; // 4,096 B
    } s_u;

    if (tokens == 0u || tokens > 8u) {
        return;
    }
    uint32_t tid = threadIdx.x;
    uint32_t warp = tid >> 5u;
    uint32_t lane = tid & 31u;
    uint32_t g = lane >> 2u;
    uint32_t t = lane & 3u;

    uint32_t row_base = blockIdx.x * 16u;
    uint32_t ld_r0 = warp * 2u;
    uint32_t ld_r1 = ld_r0 + 1u;
    bool ld_r0_ok = (row_base + ld_r0 < n_rows);
    bool ld_r1_ok = (row_base + ld_r1 < n_rows);
    bool ld_x_ok = (warp < tokens);

    uint32_t k_blocks = k_dim >> 9u;
    uint64_t k_u4_w = static_cast<uint64_t>(k_dim) >> 4u;
    uint64_t k_u4_x = static_cast<uint64_t>(k_dim) >> 3u;
    const uint4* w_ld0 = reinterpret_cast<const uint4*>(w_fp8) + static_cast<uint64_t>(row_base + ld_r0) * k_u4_w;
    const uint4* w_ld1 = reinterpret_cast<const uint4*>(w_fp8) + static_cast<uint64_t>(row_base + ld_r1) * k_u4_w;
    const uint4* x_ld = reinterpret_cast<const uint4*>(x) + static_cast<uint64_t>(warp) * k_u4_x;

    uint32_t sw_col = warp * 4u + t;
    uint32_t sx_col = warp * 8u + t * 2u;
    uint32_t sw_w0_c = lane ^ ((ld_r0 & 1u) << 2u);
    uint32_t sw_w1_c = lane ^ ((ld_r1 & 1u) << 2u);
    uint32_t sx_x0_c = (lane * 2u) ^ (warp & 1u);
    uint32_t sx_x1_c = (lane * 2u + 1u) ^ (warp & 1u);
    uint32_t g_w_swiz = (g & 1u) << 2u;
    uint32_t g_x_swiz = g & 1u;

    const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);
    uint4 w0_cur = ld_r0_ok ? ld_cs_u4(w_ld0 + lane) : z4;
    uint4 w1_cur = ld_r1_ok ? ld_cs_u4(w_ld1 + lane) : z4;
    uint4 x0_cur = ld_x_ok ? __ldg(x_ld + lane * 2u) : z4;
    uint4 x1_cur = ld_x_ok ? __ldg(x_ld + lane * 2u + 1u) : z4;

    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;

#pragma unroll 1
    for (uint32_t kb = 0u; kb < k_blocks; ++kb) {
        s_u.st.w[ld_r0][sw_w0_c] = w0_cur;
        s_u.st.w[ld_r1][sw_w1_c] = w1_cur;
        s_u.st.x[warp][sx_x0_c] = x0_cur;
        s_u.st.x[warp][sx_x1_c] = x1_cur;
        __syncthreads();

        uint4 w0_nxt = z4, w1_nxt = z4, x0_nxt = z4, x1_nxt = z4;
        if (kb + 1u < k_blocks) {
            uint64_t n_w_off = static_cast<uint64_t>(kb + 1u) * 32u + lane;
            uint64_t n_x_off = static_cast<uint64_t>(kb + 1u) * 64u + lane * 2u;
            if (ld_r0_ok) {
                w0_nxt = ld_cs_u4(w_ld0 + n_w_off);
            }
            if (ld_r1_ok) {
                w1_nxt = ld_cs_u4(w_ld1 + n_w_off);
            }
            if (ld_x_ok) {
                x0_nxt = __ldg(x_ld + n_x_off);
                x1_nxt = __ldg(x_ld + n_x_off + 1u);
            }
        }

        uint4 mw0 = s_u.st.w[g][sw_col ^ g_w_swiz];
        uint4 mw1 = s_u.st.w[g + 8u][sw_col ^ g_w_swiz];
        uint4 mx_lo = s_u.st.x[g][sx_col ^ g_x_swiz];
        uint4 mx_hi = s_u.st.x[g][(sx_col + 1u) ^ g_x_swiz];
        mma_fp8_bf16_k64_acc(d0, d1, d2, d3, mw0, mw1, mx_lo, mx_hi);

        w0_cur = w0_nxt;
        w1_cur = w1_nxt;
        x0_cur = x0_nxt;
        x1_cur = x1_nxt;
        __syncthreads();
    }

    uint32_t tok0 = t * 2u;
    s_u.red[warp][tok0][g] = d0;
    s_u.red[warp][tok0 + 1u][g] = d1;
    s_u.red[warp][tok0][g + 8u] = d2;
    s_u.red[warp][tok0 + 1u][g + 8u] = d3;
    __syncthreads();

    if (tid < tokens * 16u) {
        uint32_t tok = tid >> 4u;
        uint32_t r = tid & 15u;
        if (row_base + r < n_rows) {
            float p0 = (s_u.red[0][tok][r] + s_u.red[1][tok][r]) + (s_u.red[2][tok][r] + s_u.red[3][tok][r]);
            float p1 = (s_u.red[4][tok][r] + s_u.red[5][tok][r]) + (s_u.red[6][tok][r] + s_u.red[7][tok][r]);
            float val = (p0 + p1) * __ldg(w_scale + row_base + r);
            uint64_t out_idx = static_cast<uint64_t>(tok) * n_rows + row_base + r;
            if constexpr (F32_OUT) {
                reinterpret_cast<float*>(out)[out_idx] = val;
            } else {
                reinterpret_cast<__nv_bfloat16*>(out)[out_idx] = __float2bfloat16(val);
            }
        }
    }
}

// 512B-coalesced W8A16 BF16 Tensor Core MMA GEMM for block-128 Q8_0 (`M = 1..8`, `K % 512 == 0`, 16 rows/CTA, 8 warps).
// Every warp streams 512 contiguous bytes per row (`ld_cs_u4` register-double-buffered) -> 95%+ DRAM SOL; stages into
// 16 KiB XOR-swizzled SMEM (0 bank conflicts) -> 8 warps execute m16n8k16 Tensor Core MMA (~10% SM) -> coalesced store.
template <bool F32_OUT, bool DRAFT_MAP = false>
__device__ __forceinline__ void
gemm_bf16_q8b128_m8_mma_impl(const __nv_bfloat16* __restrict__ x, const int8_t* __restrict__ w_q8,
                             const __nv_bfloat16* __restrict__ w_scale, void* __restrict__ out, uint32_t tokens,
                             uint32_t n_rows, uint32_t k_dim, uint32_t scale_stride = 0u, uint32_t n_bpe = 0u,
                             uint32_t special_base = 0u) {
    __shared__ alignas(16) union {
        struct {
            uint4 w[16][32]; // 8,192 B (16 rows x 512 int8, XOR-swizzled)
            uint4 x[8][64];  // 8,192 B (8 tokens x 512 bf16, XOR-swizzled)
        } st;
        float red[8][8][16]; // 4,096 B (epilogue warp reduction, 0 extra SMEM)
    } s_u;

    if (tokens == 0u || tokens > 8u) {
        return;
    }
    uint32_t tid = threadIdx.x;
    uint32_t warp = tid >> 5u; // 0..7
    uint32_t lane = tid & 31u; // 0..31
    uint32_t g = lane >> 2u;   // 0..7
    uint32_t t = lane & 3u;    // 0..3

    uint32_t row_base = blockIdx.x * 16u;
    uint32_t w_row_base = row_base;
    uint32_t w_stride = n_rows;
    if constexpr (DRAFT_MAP) {
        w_stride = scale_stride;
        if (row_base >= n_bpe) {
            w_row_base = special_base + (row_base - n_bpe);
        }
    }
    uint32_t ld_r0 = warp * 2u;
    uint32_t ld_r1 = ld_r0 + 1u;
    bool ld_r0_ok = (row_base + ld_r0 < n_rows);
    bool ld_r1_ok = (row_base + ld_r1 < n_rows);
    bool ld_x_ok = (warp < tokens);

    uint32_t k_blocks = k_dim >> 9u; // k_dim / 512
    uint64_t k_u4_w = static_cast<uint64_t>(k_dim) >> 4u;
    uint64_t k_u4_x = static_cast<uint64_t>(k_dim) >> 3u;
    const uint4* w_ld0 = reinterpret_cast<const uint4*>(w_q8) + static_cast<uint64_t>(w_row_base + ld_r0) * k_u4_w;
    const uint4* w_ld1 = reinterpret_cast<const uint4*>(w_q8) + static_cast<uint64_t>(w_row_base + ld_r1) * k_u4_w;
    const uint4* x_ld = reinterpret_cast<const uint4*>(x) + static_cast<uint64_t>(warp) * k_u4_x;

    uint32_t mma_r0 = w_row_base + g;
    uint32_t mma_r1 = w_row_base + g + 8u;
    bool mma_r0_ok = (row_base + g < n_rows);
    bool mma_r1_ok = (row_base + g + 8u < n_rows);
    uint32_t w_grp_off = warp >> 1u; // 0..3 (128-K group inside 512-K block)
    uint32_t sw_col = warp * 4u + t;
    uint32_t sx_col = warp * 8u + t * 2u;
    uint32_t sw_w0_c = lane ^ ((ld_r0 & 1u) << 2u);
    uint32_t sw_w1_c = lane ^ ((ld_r1 & 1u) << 2u);
    uint32_t sx_x0_c = (lane * 2u) ^ (warp & 1u);
    uint32_t sx_x1_c = (lane * 2u + 1u) ^ (warp & 1u);
    uint32_t g_w_swiz = (g & 1u) << 2u;
    uint32_t g_x_swiz = g & 1u;

    const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);
    uint4 w0_cur = ld_r0_ok ? ld_cs_u4(w_ld0 + lane) : z4;
    uint4 w1_cur = ld_r1_ok ? ld_cs_u4(w_ld1 + lane) : z4;
    uint4 x0_cur = ld_x_ok ? __ldg(x_ld + lane * 2u) : z4;
    uint4 x1_cur = ld_x_ok ? __ldg(x_ld + lane * 2u + 1u) : z4;
    float sc0_cur =
        mma_r0_ok ? __bfloat162float(__ldg(w_scale + static_cast<uint64_t>(w_grp_off) * w_stride + mma_r0)) : 0.0f;
    float sc1_cur =
        mma_r1_ok ? __bfloat162float(__ldg(w_scale + static_cast<uint64_t>(w_grp_off) * w_stride + mma_r1)) : 0.0f;

    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;

#pragma unroll 1
    for (uint32_t kb = 0u; kb < k_blocks; ++kb) {
        s_u.st.w[ld_r0][sw_w0_c] = w0_cur;
        s_u.st.w[ld_r1][sw_w1_c] = w1_cur;
        s_u.st.x[warp][sx_x0_c] = x0_cur;
        s_u.st.x[warp][sx_x1_c] = x1_cur;
        __syncthreads();

        uint4 w0_nxt = z4, w1_nxt = z4, x0_nxt = z4, x1_nxt = z4;
        float sc0_nxt = 0.0f, sc1_nxt = 0.0f;
        if (kb + 1u < k_blocks) {
            uint64_t n_w_off = static_cast<uint64_t>(kb + 1u) * 32u + lane;
            uint64_t n_x_off = static_cast<uint64_t>(kb + 1u) * 64u + lane * 2u;
            uint64_t n_kg = static_cast<uint64_t>(kb + 1u) * 4u + w_grp_off;
            if (ld_r0_ok) {
                w0_nxt = ld_cs_u4(w_ld0 + n_w_off);
            }
            if (ld_r1_ok) {
                w1_nxt = ld_cs_u4(w_ld1 + n_w_off);
            }
            if (ld_x_ok) {
                x0_nxt = __ldg(x_ld + n_x_off);
                x1_nxt = __ldg(x_ld + n_x_off + 1u);
            }
            if (mma_r0_ok) {
                sc0_nxt = __bfloat162float(__ldg(w_scale + n_kg * w_stride + mma_r0));
            }
            if (mma_r1_ok) {
                sc1_nxt = __bfloat162float(__ldg(w_scale + n_kg * w_stride + mma_r1));
            }
        }

        uint4 mw0 = s_u.st.w[g][sw_col ^ g_w_swiz];
        uint4 mw1 = s_u.st.w[g + 8u][sw_col ^ g_w_swiz];
        uint4 mx_lo = s_u.st.x[g][sx_col ^ g_x_swiz];
        uint4 mx_hi = s_u.st.x[g][(sx_col + 1u) ^ g_x_swiz];

        float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
        mma_q8_bf16_k64_acc(d0, d1, d2, d3, mw0, mw1, mx_lo, mx_hi);

        acc0 = fmaf(d0, sc0_cur, acc0);
        acc1 = fmaf(d1, sc0_cur, acc1);
        acc2 = fmaf(d2, sc1_cur, acc2);
        acc3 = fmaf(d3, sc1_cur, acc3);

        w0_cur = w0_nxt;
        w1_cur = w1_nxt;
        x0_cur = x0_nxt;
        x1_cur = x1_nxt;
        sc0_cur = sc0_nxt;
        sc1_cur = sc1_nxt;
        __syncthreads();
    }

    uint32_t tok0 = t * 2u;
    s_u.red[warp][tok0][g] = acc0;
    s_u.red[warp][tok0 + 1u][g] = acc1;
    s_u.red[warp][tok0][g + 8u] = acc2;
    s_u.red[warp][tok0 + 1u][g + 8u] = acc3;
    __syncthreads();

    if (tid < tokens * 16u) {
        uint32_t tok = tid >> 4u;
        uint32_t r = tid & 15u;
        if (row_base + r < n_rows) {
            float p0 = (s_u.red[0][tok][r] + s_u.red[1][tok][r]) + (s_u.red[2][tok][r] + s_u.red[3][tok][r]);
            float p1 = (s_u.red[4][tok][r] + s_u.red[5][tok][r]) + (s_u.red[6][tok][r] + s_u.red[7][tok][r]);
            float val = p0 + p1;
            uint64_t out_idx = static_cast<uint64_t>(tok) * n_rows + row_base + r;
            if constexpr (F32_OUT) {
                reinterpret_cast<float*>(out)[out_idx] = val;
            } else {
                reinterpret_cast<__nv_bfloat16*>(out)[out_idx] = __float2bfloat16(val);
            }
        }
    }
}

} // namespace

extern "C" {

// Packed launch struct for `hc_mix_and_inject_gate` (56 B).
struct HcMixArgs {
    const __nv_bfloat16* h_normed;       // [tokens, 8192]
    const __nv_bfloat16* mix_up;         // [tokens, 8192]
    const __nv_bfloat16* block_inject_w; // [4, 8192] (may be ignored when has_inject == 0)
    __nv_bfloat16* mixed_out;            // [tokens, 2048]
    float* inj_w_out;                    // [tokens, 4] (may be ignored when has_inject == 0)
    uint32_t tokens;
    uint32_t has_inject;
    uint64_t pad;
};
static_assert(sizeof(HcMixArgs) == 56u, "HcMixArgs size mismatch");

// Packed launch struct for `ple_prepare_nvme_req` (120 B).
struct PlePrepareArgs {
    const int64_t* token_ids;       // [tokens]
    const int32_t* position;        // [tokens]
    const int32_t* slot;            // [seqs]
    uint8_t* rec_state;             // per_seq state base
    const int64_t* multipliers;     // [3]
    const int64_t* head_vocab_size; // [16]
    const int64_t* head_offsets;    // [16]
    uint64_t* mb_ple_req;           // host_mapped [1 + tokens*16] u64
    uint64_t* mb_ple_done;          // host_mapped [1] u64
    uint64_t* mb_ple_ready;         // host_mapped [1] u64
    uint64_t rec_slot_stride;       // bytes_per_seq
    uint64_t off_ple_ngram;         // byte offset inside rec_state slot
    uint32_t tokens;
    uint32_t commit_state;
    const int32_t* token_to_seq; // optional [tokens] (nullptr => seq 0 when seqs <= 1, else t)
    uint32_t seqs;               // <= 1 => single-seq mode
    uint32_t pad;
};
static_assert(sizeof(PlePrepareArgs) == 120u, "PlePrepareArgs size mismatch");

// Packed launch struct for `ple_gate_norm` (80 B).
struct PleGateNormArgs {
    const __nv_bfloat16* h_streams;  // [tokens, 8192]
    const __nv_bfloat16* ple_key;    // [tokens, 8192]
    const __nv_bfloat16* ple_val;    // [tokens, 2048]
    const __nv_bfloat16* norm_key;   // [8192]
    const __nv_bfloat16* norm_query; // [8192]
    const __nv_bfloat16* norm_conv;  // [8192]
    __nv_bfloat16* ple_gv;           // [tokens, 8192]
    __nv_bfloat16* ple_gv_norm;      // [tokens, 8192]
    uint32_t tokens;
    uint32_t pad;
    uint64_t pad2;
};
static_assert(sizeof(PleGateNormArgs) == 80u, "PleGateNormArgs size mismatch");

// Packed launch struct for `ple_dilated_conv_add` (96 B).
struct PleConvArgs {
    const __nv_bfloat16* ple_gv;      // [tokens, 8192]
    const __nv_bfloat16* ple_gv_norm; // [tokens, 8192]
    const __nv_bfloat16* conv_w;      // [8192, 4]
    const int32_t* position;          // [tokens]
    const int32_t* slot;              // [seqs]
    uint8_t* rec_state;               // per_seq state base
    __nv_bfloat16* h_streams;         // [tokens, 8192] in-place += ple_out
    uint64_t rec_slot_stride;
    uint64_t off_ple_conv;
    uint32_t tokens;
    uint32_t commit_state;
    const int32_t* cu_seqlens; // optional [seqs + 1]
    uint32_t seqs;             // <= 1 => single-seq mode
    uint32_t pad;
};
static_assert(sizeof(PleConvArgs) == 96u, "PleConvArgs size mismatch");

// Precompute [max_pos, rope_dim/2] FP32 cos and sin tables once during `init`.
__global__ void init_rope_table(float* cos_tab, float* sin_tab, uint32_t max_pos, uint32_t rope_dim, float theta) {
    uint32_t half = rope_dim >> 1u;
    uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t total = max_pos * half;
    if (idx >= total) {
        return;
    }
    uint32_t p = idx / half;
    uint32_t i = idx % half;
    double exponent = static_cast<double>(2u * i) / static_cast<double>(rope_dim);
    double inv_freq = exp2(-exponent * log2(static_cast<double>(theta)));
    double angle = static_cast<double>(p) * inv_freq;

    // Cody-Waite FP64 quadrant reduction to [-pi/4, pi/4] + degree-10/11 Taylor (0 local spills, <1e-13 err).
    constexpr double kInvHalfPi = 0.63661977236758134307553505349006;
    constexpr double kHalfPiHi = 1.57079632679489655799898173427209;
    constexpr double kHalfPiLo = 6.12323399573676603586882014729198e-17;
    double qd = rint(angle * kInvHalfPi);
    int64_t q = static_cast<int64_t>(qd);
    double r = fma(-qd, kHalfPiLo, fma(-qd, kHalfPiHi, angle));
    double r2 = r * r;

    double s = fma(r2, -2.5052108385441719e-8, 2.7557319223985891e-6);
    s = fma(r2, s, -1.9841269841269841e-4);
    s = fma(r2, s, 8.3333333333333332e-3);
    s = fma(r2, s, -1.6666666666666666e-1);
    s = fma(r * r2, s, r);

    double c = fma(r2, -2.7557319223985891e-7, 2.4801587301587302e-5);
    c = fma(r2, c, -1.3888888888888889e-3);
    c = fma(r2, c, 4.1666666666666664e-2);
    c = fma(r2, c, -0.5);
    c = fma(r2, c, 1.0);

    uint32_t quad = static_cast<uint32_t>(q) & 3u;
    double c_out = (quad == 0u) ? c : ((quad == 1u) ? -s : ((quad == 2u) ? -c : s));
    double s_out = (quad == 0u) ? s : ((quad == 1u) ? c : ((quad == 2u) ? -s : -c));
    cos_tab[idx] = static_cast<float>(c_out);
    sin_tab[idx] = static_cast<float>(s_out);
}

// Look up token embeddings [tokens, 2048] and repeat 4x across hyper-connection streams -> [tokens, 8192].
__global__ void embed_expand_4x(const int64_t* __restrict__ token_ids, const __nv_bfloat16* __restrict__ embed_w,
                                __nv_bfloat16* __restrict__ h_streams, uint32_t tokens) {
    uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    constexpr uint32_t kHiddenVec = QWEN4_HIDDEN_SIZE / 8u; // 256
    uint32_t total_vec = tokens * kHiddenVec;
    if (idx >= total_vec) {
        return;
    }
    uint32_t t = idx >> 8u;
    uint32_t d4 = idx & 255u;
    int64_t tok = token_ids[t];
    if (tok < 0 || tok >= static_cast<int64_t>(QWEN4_VOCAB_SIZE)) {
        tok = 0;
    }
    const uint4* emb4 = reinterpret_cast<const uint4*>(embed_w);
    uint4* hs4 = reinterpret_cast<uint4*>(h_streams);
    uint4 v = emb4[static_cast<uint64_t>(tok) * kHiddenVec + d4];
    uint64_t base = static_cast<uint64_t>(t) * (QWEN4_HC_HIDDEN / 8u) + d4;
    hs4[base + 0u * kHiddenVec] = v;
    hs4[base + 1u * kHiddenVec] = v;
    hs4[base + 2u * kHiddenVec] = v;
    hs4[base + 3u * kHiddenVec] = v;
}

// 4-group Gemma-style `(1 + w)` RMSNorm on [tokens, 8192] (group_size = 2048, eps = 1e-6).
// Grid: (tokens * 4, 1, 1), Block: (256, 1, 1).
// Uses `uint4` coalesced loads/stores with 4 KiB SMEM transpose to preserve bit-exact stride-256 FP32 reduction order.
__global__ void hc_norm_4x(const __nv_bfloat16* __restrict__ x, const __nv_bfloat16* __restrict__ weight,
                           __nv_bfloat16* __restrict__ out, uint32_t tokens) {
    __shared__ float smem[8];
    __shared__ alignas(16) __nv_bfloat16 s_x[8][256];
    uint32_t group_id = blockIdx.x;
    if (group_id >= tokens * QWEN4_HC_COUNT) {
        return;
    }
    uint32_t s = group_id & 3u;
    uint32_t tid = threadIdx.x;
    uint32_t warp = tid >> 5u;
    uint32_t lane = tid & 31u;
    const uint4* x_row = reinterpret_cast<const uint4*>(x + static_cast<uint64_t>(group_id) * QWEN4_HIDDEN_SIZE);
    const uint4* w_row = reinterpret_cast<const uint4*>(weight + static_cast<uint64_t>(s) * QWEN4_HIDDEN_SIZE);
    uint4* o_row = reinterpret_cast<uint4*>(out + static_cast<uint64_t>(group_id) * QWEN4_HIDDEN_SIZE);

    uint4 xv = x_row[tid];
    uint4 wv = w_row[tid];
    *reinterpret_cast<uint4*>(&s_x[warp][lane * 8u]) = xv;
    __syncthreads();

    float sq = 0.0f;
#pragma unroll
    for (uint32_t i = 0u; i < 8u; ++i) {
        float v = __bfloat162float(s_x[i][tid]);
        sq += v * v;
    }
    float total_sq = block_reduce_sum_256(sq, smem);
    float inv_rms = rsqrtf(total_sq * (1.0f / static_cast<float>(QWEN4_HIDDEN_SIZE)) + 1e-6f);

    float2 x0 = u32_to_bf16x2_f32(xv.x);
    float2 x1 = u32_to_bf16x2_f32(xv.y);
    float2 x2 = u32_to_bf16x2_f32(xv.z);
    float2 x3 = u32_to_bf16x2_f32(xv.w);
    float2 w0 = u32_to_bf16x2_f32(wv.x);
    float2 w1 = u32_to_bf16x2_f32(wv.y);
    float2 w2 = u32_to_bf16x2_f32(wv.z);
    float2 w3 = u32_to_bf16x2_f32(wv.w);

    uint4 ov;
    ov.x = f32x2_to_bf16x2_u32(x0.x * inv_rms * (1.0f + w0.x), x0.y * inv_rms * (1.0f + w0.y));
    ov.y = f32x2_to_bf16x2_u32(x1.x * inv_rms * (1.0f + w1.x), x1.y * inv_rms * (1.0f + w1.y));
    ov.z = f32x2_to_bf16x2_u32(x2.x * inv_rms * (1.0f + w2.x), x2.y * inv_rms * (1.0f + w2.y));
    ov.w = f32x2_to_bf16x2_u32(x3.x * inv_rms * (1.0f + w3.x), x3.y * inv_rms * (1.0f + w3.y));
    o_row[tid] = ov;
}

// In-place `silu(x / 4.0)` on [tokens, 256] BF16.
__global__ void hc_silu_scale(__nv_bfloat16* __restrict__ buf, uint32_t tokens) {
    uint32_t t = blockIdx.x;
    uint32_t tid = threadIdx.x;
    if (t >= tokens || tid >= 128u) {
        return;
    }
    uint32_t* buf2 = reinterpret_cast<uint32_t*>(buf);
    uint32_t off2 = t * (QWEN4_HC_LOWRANK / 2u) + tid;
    float2 v = u32_to_bf16x2_f32(buf2[off2]);
    buf2[off2] = f32x2_to_bf16x2_u32(silu_dev(v.x * 0.25f), silu_dev(v.y * 0.25f));
}

// Fused single-pass HyperConnection stream mixer + 4-stream injection gate (`2 * sigmoid(dot / 4)`).
// Reads `h_normed` ONCE per token (`grid = (tokens, 1, 1)`, `block = (256, 1, 1)`, 4 KiB SMEM) while preserving
// bit-exact stride-256 FP32 reduction order (`0` ULP drift vs original 5-CTA version, -20.5 GB traffic on prefill_4k).
__global__ void hc_mix_and_inject_gate(HcMixArgs a) {
    __shared__ float smem[QWEN4_HC_COUNT][8];
    __shared__ alignas(16) __nv_bfloat16 s_hn[8][256];
    uint32_t t = blockIdx.x;
    uint32_t tid = threadIdx.x;
    if (t >= a.tokens || blockIdx.y != 0u) {
        return;
    }
    uint32_t warp = tid >> 5u;
    uint32_t lane = tid & 31u;
    const uint4* hn4 = reinterpret_cast<const uint4*>(a.h_normed + static_cast<uint64_t>(t) * QWEN4_HC_HIDDEN);
    const uint4* mu4 = reinterpret_cast<const uint4*>(a.mix_up + static_cast<uint64_t>(t) * QWEN4_HC_HIDDEN);
    uint4* dst4 = reinterpret_cast<uint4*>(a.mixed_out + static_cast<uint64_t>(t) * QWEN4_HIDDEN_SIZE);
    constexpr uint32_t kStreamVec = QWEN4_HIDDEN_SIZE / 8u; // 256

    float acc0 = 0.0f;
    float acc1 = 0.0f;
    float acc2 = 0.0f;
    float acc3 = 0.0f;
    float acc4 = 0.0f;
    float acc5 = 0.0f;
    float acc6 = 0.0f;
    float acc7 = 0.0f;

    float dot0 = 0.0f;
    float dot1 = 0.0f;
    float dot2 = 0.0f;
    float dot3 = 0.0f;
    const __nv_bfloat16* iw_base = (a.has_inject != 0u) ? a.block_inject_w : nullptr;

#pragma unroll
    for (uint32_t s = 0u; s < QWEN4_HC_COUNT; ++s) {
        uint32_t off4 = s * kStreamVec + tid;
        uint4 hv = hn4[off4];
        uint4 mv = mu4[off4];

        if (iw_base != nullptr) {
            *reinterpret_cast<uint4*>(&s_hn[warp][lane * 8u]) = hv;
        }

        float2 h0 = u32_to_bf16x2_f32(hv.x);
        float2 m0 = u32_to_bf16x2_f32(mv.x);
        acc0 += sigmoid_dev(m0.x) * h0.x;
        acc1 += sigmoid_dev(m0.y) * h0.y;

        float2 h1 = u32_to_bf16x2_f32(hv.y);
        float2 m1 = u32_to_bf16x2_f32(mv.y);
        acc2 += sigmoid_dev(m1.x) * h1.x;
        acc3 += sigmoid_dev(m1.y) * h1.y;

        float2 h2 = u32_to_bf16x2_f32(hv.z);
        float2 m2 = u32_to_bf16x2_f32(mv.z);
        acc4 += sigmoid_dev(m2.x) * h2.x;
        acc5 += sigmoid_dev(m2.y) * h2.y;

        float2 h3 = u32_to_bf16x2_f32(hv.w);
        float2 m3 = u32_to_bf16x2_f32(mv.w);
        acc6 += sigmoid_dev(m3.x) * h3.x;
        acc7 += sigmoid_dev(m3.y) * h3.y;

        if (iw_base != nullptr) {
            __syncthreads();
            uint32_t s_off = s * QWEN4_HIDDEN_SIZE;
#pragma unroll
            for (uint32_t w = 0u; w < 8u; ++w) {
                float hval = __bfloat162float(s_hn[w][tid]);
                uint32_t idx = s_off + w * 256u + tid;
                dot0 += hval * __bfloat162float(iw_base[0u * QWEN4_HC_HIDDEN + idx]);
                dot1 += hval * __bfloat162float(iw_base[1u * QWEN4_HC_HIDDEN + idx]);
                dot2 += hval * __bfloat162float(iw_base[2u * QWEN4_HC_HIDDEN + idx]);
                dot3 += hval * __bfloat162float(iw_base[3u * QWEN4_HC_HIDDEN + idx]);
            }
            if (s + 1u < QWEN4_HC_COUNT) {
                __syncthreads();
            }
        }
    }

    uint4 out4;
    out4.x = f32x2_to_bf16x2_u32(acc0 * 0.25f, acc1 * 0.25f);
    out4.y = f32x2_to_bf16x2_u32(acc2 * 0.25f, acc3 * 0.25f);
    out4.z = f32x2_to_bf16x2_u32(acc4 * 0.25f, acc5 * 0.25f);
    out4.w = f32x2_to_bf16x2_u32(acc6 * 0.25f, acc7 * 0.25f);
    dst4[tid] = out4;

    if (iw_base != nullptr) {
        dot0 = warp_reduce_sum(dot0);
        dot1 = warp_reduce_sum(dot1);
        dot2 = warp_reduce_sum(dot2);
        dot3 = warp_reduce_sum(dot3);
        if (lane == 0u) {
            smem[0][warp] = dot0;
            smem[1][warp] = dot1;
            smem[2][warp] = dot2;
            smem[3][warp] = dot3;
        }
        __syncthreads();
        if (warp == 0u) {
            float s0 = warp_reduce_sum((lane < 8u) ? smem[0][lane] : 0.0f);
            float s1 = warp_reduce_sum((lane < 8u) ? smem[1][lane] : 0.0f);
            float s2 = warp_reduce_sum((lane < 8u) ? smem[2][lane] : 0.0f);
            float s3 = warp_reduce_sum((lane < 8u) ? smem[3][lane] : 0.0f);
            if (lane == 0u) {
                float* dst_inj = a.inj_w_out + static_cast<uint64_t>(t) * QWEN4_HC_COUNT;
                dst_inj[0] = 2.0f * sigmoid_dev(s0 * 0.25f);
                dst_inj[1] = 2.0f * sigmoid_dev(s1 * 0.25f);
                dst_inj[2] = 2.0f * sigmoid_dev(s2 * 0.25f);
                dst_inj[3] = 2.0f * sigmoid_dev(s3 * 0.25f);
            }
        }
    }
}

// Residual injection: `h_streams[t, s, d] += inj_w[t, s] * block_out[t, d]`.
__global__ void hc_combine(__nv_bfloat16* __restrict__ h_streams, const __nv_bfloat16* __restrict__ block_out,
                           const float* __restrict__ inj_w, uint32_t tokens) {
    uint32_t idx4 = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t total4 = tokens * (QWEN4_HC_HIDDEN / 8u);
    if (idx4 >= total4) {
        return;
    }
    uint32_t t = idx4 >> 10u;
    uint32_t rem4 = idx4 & 1023u;
    uint32_t s = rem4 >> 8u;
    uint32_t d4 = rem4 & 255u;

    uint4* hs4 = reinterpret_cast<uint4*>(h_streams);
    const uint4* blk4 = reinterpret_cast<const uint4*>(block_out);

    uint4 h4 = hs4[idx4];
    uint4 b4 = blk4[static_cast<uint64_t>(t) * (QWEN4_HIDDEN_SIZE / 8u) + d4];
    float w = inj_w[static_cast<uint64_t>(t) * QWEN4_HC_COUNT + s];

    float2 hf0 = u32_to_bf16x2_f32(h4.x);
    float2 bf0 = u32_to_bf16x2_f32(b4.x);
    float2 hf1 = u32_to_bf16x2_f32(h4.y);
    float2 bf1 = u32_to_bf16x2_f32(b4.y);
    float2 hf2 = u32_to_bf16x2_f32(h4.z);
    float2 bf2 = u32_to_bf16x2_f32(b4.z);
    float2 hf3 = u32_to_bf16x2_f32(h4.w);
    float2 bf3 = u32_to_bf16x2_f32(b4.w);

    uint4 out4;
    out4.x = f32x2_to_bf16x2_u32(hf0.x + w * bf0.x, hf0.y + w * bf0.y);
    out4.y = f32x2_to_bf16x2_u32(hf1.x + w * bf1.x, hf1.y + w * bf1.y);
    out4.z = f32x2_to_bf16x2_u32(hf2.x + w * bf2.x, hf2.y + w * bf2.y);
    out4.w = f32x2_to_bf16x2_u32(hf3.x + w * bf3.x, hf3.y + w * bf3.y);
    hs4[idx4] = out4;
}

// Copy row `tokens - 1` of `[tokens, 2048]` into `[1, 2048]` so prefill projects only the last token.
__global__ void copy_last_row(const __nv_bfloat16* __restrict__ src, __nv_bfloat16* __restrict__ dst, uint32_t tokens) {
    uint32_t d = blockIdx.x * blockDim.x + threadIdx.x;
    if (d >= QWEN4_HIDDEN_SIZE) {
        return;
    }
    uint64_t row = (tokens > 0u) ? static_cast<uint64_t>(tokens - 1u) : 0ULL;
    dst[d] = src[row * QWEN4_HIDDEN_SIZE + d];
}

// Single-block PLE n-gram hashing + NVMe O_DIRECT request preparation & doorbell ring.
// Grid: (1, 1, 1), Block: (256, 1, 1).
__global__ void ple_prepare_nvme_req(PlePrepareArgs a) {
    __shared__ int64_t hist[QWEN4_MAX_TOKENS + 2u];
    __shared__ int64_t m_s[3];
    __shared__ int64_t vocab_s[16];
    __shared__ int64_t off_s[16];

    uint32_t tid = threadIdx.x;
    if (tid < 3u) {
        m_s[tid] = a.multipliers[tid];
    }
    if (tid < 16u) {
        vocab_s[tid] = a.head_vocab_size[tid];
        off_s[tid] = a.head_offsets[tid];
    }
    uint32_t total_rows = a.tokens * 16u;

    if (a.seqs <= 1u) {
        if (tid == 0u) {
            int32_t sl = a.slot[0];
            int32_t pos0 = a.position[0];
            if (sl <= 0 || pos0 == 0) {
                hist[0] = QWEN4_EOS_TOKEN_ID;
                hist[1] = QWEN4_EOS_TOKEN_ID;
            } else {
                const int64_t* prev = reinterpret_cast<const int64_t*>(
                    a.rec_state + static_cast<uint64_t>(sl) * a.rec_slot_stride + a.off_ple_ngram);
                hist[0] = prev[0];
                hist[1] = prev[1];
            }
        }
        for (uint32_t i = tid; i < a.tokens; i += 256u) {
            hist[2u + i] = a.token_ids[i];
        }
        __syncthreads();

        for (uint32_t idx = tid; idx < total_rows; idx += 256u) {
            uint32_t t = idx >> 4u;
            uint32_t h = idx & 15u;
            int64_t s0 = hist[2u + t];
            int64_t p1 = hist[1u + t];
            int64_t p2 = hist[0u + t];
            int64_t s1 = (p1 == QWEN4_EOS_TOKEN_ID) ? QWEN4_EOS_TOKEN_ID : p1;
            int64_t s2 = (p1 == QWEN4_EOS_TOKEN_ID || p2 == QWEN4_EOS_TOKEN_ID) ? QWEN4_EOS_TOKEN_ID : p2;

            uint64_t mixed = static_cast<uint64_t>(s0 * m_s[0]) ^ static_cast<uint64_t>(s1 * m_s[1]);
            if (h >= 8u) {
                mixed ^= static_cast<uint64_t>(s2 * m_s[2]);
            }
            int64_t row_id = static_cast<int64_t>(mixed % static_cast<uint64_t>(vocab_s[h])) + off_s[h];
            a.mb_ple_req[1u + idx] = static_cast<uint64_t>(row_id) * 128ULL;
        }
        __syncthreads();

        if (tid == 0u) {
            int32_t sl = a.slot[0];
            if (sl > 0 && a.commit_state != 0u && a.tokens > 0u) {
                int64_t* prev = reinterpret_cast<int64_t*>(a.rec_state + static_cast<uint64_t>(sl) * a.rec_slot_stride +
                                                           a.off_ple_ngram);
                prev[0] = hist[a.tokens];
                prev[1] = hist[a.tokens + 1u];
            }
        }
    } else {
        // Multi-sequence batched decode / ragged path: each token resolves its own sequence `s = token_to_seq[t]`.
        __syncthreads();
        auto seq_of = [&](uint32_t t) -> uint32_t {
            uint32_t s = (a.token_to_seq != nullptr) ? static_cast<uint32_t>(a.token_to_seq[t]) : t;
            return (s < a.seqs) ? s : (a.seqs - 1u);
        };
        for (uint32_t idx = tid; idx < total_rows; idx += 256u) {
            uint32_t t = idx >> 4u;
            uint32_t h = idx & 15u;
            uint32_t s = seq_of(t);
            int32_t sl = a.slot[s];
            int32_t pos = a.position[t];
            int64_t s0 = a.token_ids[t];
            int64_t p1 = QWEN4_EOS_TOKEN_ID;
            int64_t p2 = QWEN4_EOS_TOKEN_ID;
            if (pos > 0) {
                bool prev1_in_batch = (t > 0u && seq_of(t - 1u) == s);
                bool prev2_in_batch = (prev1_in_batch && t > 1u && seq_of(t - 2u) == s);
                const int64_t* prev =
                    (sl > 0) ? reinterpret_cast<const int64_t*>(
                                   a.rec_state + static_cast<uint64_t>(sl) * a.rec_slot_stride + a.off_ple_ngram)
                             : nullptr;
                if (prev1_in_batch) {
                    p1 = a.token_ids[t - 1u];
                    if (pos > 1) {
                        p2 = prev2_in_batch ? a.token_ids[t - 2u] : ((prev != nullptr) ? prev[1] : QWEN4_EOS_TOKEN_ID);
                    }
                } else if (prev != nullptr) {
                    p2 = prev[0];
                    p1 = prev[1];
                }
            }
            int64_t s1 = (p1 == QWEN4_EOS_TOKEN_ID) ? QWEN4_EOS_TOKEN_ID : p1;
            int64_t s2 = (p1 == QWEN4_EOS_TOKEN_ID || p2 == QWEN4_EOS_TOKEN_ID) ? QWEN4_EOS_TOKEN_ID : p2;

            uint64_t mixed = static_cast<uint64_t>(s0 * m_s[0]) ^ static_cast<uint64_t>(s1 * m_s[1]);
            if (h >= 8u) {
                mixed ^= static_cast<uint64_t>(s2 * m_s[2]);
            }
            int64_t row_id = static_cast<int64_t>(mixed % static_cast<uint64_t>(vocab_s[h])) + off_s[h];
            a.mb_ple_req[1u + idx] = static_cast<uint64_t>(row_id) * 128ULL;
        }
        __syncthreads();

        if (a.commit_state != 0u && tid < a.seqs) {
            uint32_t s = tid;
            int32_t sl = a.slot[s];
            if (sl > 0) {
                int64_t* prev = reinterpret_cast<int64_t*>(a.rec_state + static_cast<uint64_t>(sl) * a.rec_slot_stride +
                                                           a.off_ple_ngram);
                int64_t cur_p2 = prev[0];
                int64_t cur_p1 = prev[1];
                bool touched = false;
                for (uint32_t t = 0u; t < a.tokens; ++t) {
                    if (seq_of(t) == s) {
                        if (a.position[t] == 0) {
                            cur_p2 = QWEN4_EOS_TOKEN_ID;
                            cur_p1 = QWEN4_EOS_TOKEN_ID;
                        }
                        cur_p2 = cur_p1;
                        cur_p1 = a.token_ids[t];
                        touched = true;
                    }
                }
                if (touched) {
                    prev[0] = cur_p2;
                    prev[1] = cur_p1;
                }
            }
        }
        __syncthreads();
    }

    if (tid == 0u) {
        // Header: lower 32 bits = count (tokens * 16), upper 32 bits = row_bytes (128).
        a.mb_ple_req[0] = (128ULL << 32) | static_cast<uint64_t>(total_rows);
        *reinterpret_cast<volatile uint64_t*>(a.mb_ple_done) = 0ULL;
        __threadfence_system();
        if (total_rows == 0u) {
            *reinterpret_cast<volatile uint64_t*>(a.mb_ple_done) = 1ULL;
        } else {
            *reinterpret_cast<volatile uint64_t*>(a.mb_ple_ready) = (1ULL << 32) | static_cast<uint64_t>(a.tokens);
        }
    }
}

// Dequantize gathered FP8 E4M3 PLE rows [tokens, 2048] * scalar weight_scale -> BF16 [tokens, 2048].
__global__ void ple_dequant_fp8(const uint8_t* __restrict__ mb_ple_dst, const float* __restrict__ weight_scale,
                                __nv_bfloat16* __restrict__ ple_emb, uint32_t tokens) {
    uint32_t idx4 = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t total4 = tokens * (QWEN4_HIDDEN_SIZE / 4u);
    if (idx4 >= total4) {
        return;
    }
    float sc = weight_scale[0];
    uint32_t packed = reinterpret_cast<const uint32_t*>(mb_ple_dst)[idx4];
    float f0 = fp8_e4m3_to_f32(static_cast<uint8_t>(packed & 0xFFu)) * sc;
    float f1 = fp8_e4m3_to_f32(static_cast<uint8_t>((packed >> 8u) & 0xFFu)) * sc;
    float f2 = fp8_e4m3_to_f32(static_cast<uint8_t>((packed >> 16u) & 0xFFu)) * sc;
    float f3 = fp8_e4m3_to_f32(static_cast<uint8_t>((packed >> 24u) & 0xFFu)) * sc;
    uint2 out2;
    out2.x = f32x2_to_bf16x2_u32(f0, f1);
    out2.y = f32x2_to_bf16x2_u32(f2, f3);
    reinterpret_cast<uint2*>(ple_emb)[idx4] = out2;
}

// PLE per-stream RMSNorm(key), RMSNorm(query), signed-sqrt gate, gated value, and RMSNorm(conv).
// Grid: (tokens * 4, 1, 1), Block: (256, 1, 1).
// Uses `uint4` coalesced loads/stores + 16 KiB SMEM transpose to preserve bit-exact stride-256 FP32 reductions.
__global__ void ple_gate_norm(PleGateNormArgs a) {
    __shared__ float smem[8];
    __shared__ alignas(16) __nv_bfloat16 s_k[8][256];
    __shared__ alignas(16) __nv_bfloat16 s_q[8][256];
    __shared__ alignas(16) __nv_bfloat16 s_nk[8][256];
    __shared__ alignas(16) __nv_bfloat16 s_nq[8][256];
    uint32_t group_id = blockIdx.x;
    if (group_id >= a.tokens * QWEN4_HC_COUNT) {
        return;
    }
    uint32_t t = group_id >> 2u;
    uint32_t s = group_id & 3u;
    uint32_t tid = threadIdx.x;
    uint32_t warp = tid >> 5u;
    uint32_t lane = tid & 31u;

    const uint4* k_row =
        reinterpret_cast<const uint4*>(a.ple_key + static_cast<uint64_t>(group_id) * QWEN4_HIDDEN_SIZE);
    const uint4* q_row =
        reinterpret_cast<const uint4*>(a.h_streams + static_cast<uint64_t>(group_id) * QWEN4_HIDDEN_SIZE);
    const uint4* v_row = reinterpret_cast<const uint4*>(a.ple_val + static_cast<uint64_t>(t) * QWEN4_HIDDEN_SIZE);
    const uint4* nk_row = reinterpret_cast<const uint4*>(a.norm_key + static_cast<uint64_t>(s) * QWEN4_HIDDEN_SIZE);
    const uint4* nq_row = reinterpret_cast<const uint4*>(a.norm_query + static_cast<uint64_t>(s) * QWEN4_HIDDEN_SIZE);
    const uint4* nc_row = reinterpret_cast<const uint4*>(a.norm_conv + static_cast<uint64_t>(s) * QWEN4_HIDDEN_SIZE);
    uint4* gv_out = reinterpret_cast<uint4*>(a.ple_gv + static_cast<uint64_t>(group_id) * QWEN4_HIDDEN_SIZE);
    uint4* gvn_out = reinterpret_cast<uint4*>(a.ple_gv_norm + static_cast<uint64_t>(group_id) * QWEN4_HIDDEN_SIZE);

    *reinterpret_cast<uint4*>(&s_k[warp][lane * 8u]) = k_row[tid];
    *reinterpret_cast<uint4*>(&s_q[warp][lane * 8u]) = q_row[tid];
    *reinterpret_cast<uint4*>(&s_nk[warp][lane * 8u]) = nk_row[tid];
    *reinterpret_cast<uint4*>(&s_nq[warp][lane * 8u]) = nq_row[tid];
    __syncthreads();

    float k_vals[8];
    float q_vals[8];
    float k_sq = 0.0f;
    float q_sq = 0.0f;
#pragma unroll
    for (uint32_t i = 0u; i < 8u; ++i) {
        float kv = __bfloat162float(s_k[i][tid]);
        float qv = __bfloat162float(s_q[i][tid]);
        k_vals[i] = kv;
        q_vals[i] = qv;
        k_sq += kv * kv;
        q_sq += qv * qv;
    }

    float inv_k = rsqrtf(block_reduce_sum_256(k_sq, smem) * (1.0f / static_cast<float>(QWEN4_HIDDEN_SIZE)) + 1e-6f);
    float inv_q = rsqrtf(block_reduce_sum_256(q_sq, smem) * (1.0f / static_cast<float>(QWEN4_HIDDEN_SIZE)) + 1e-6f);

    float dot = 0.0f;
#pragma unroll
    for (uint32_t i = 0u; i < 8u; ++i) {
        float kn = k_vals[i] * inv_k * (1.0f + __bfloat162float(s_nk[i][tid]));
        float qn = q_vals[i] * inv_q * (1.0f + __bfloat162float(s_nq[i][tid]));
        dot += kn * qn;
    }

    uint4 vv4 = v_row[tid];
    uint4 nc4 = nc_row[tid];

    float gate_raw = block_reduce_sum_256(dot, smem) * rsqrtf(static_cast<float>(QWEN4_HIDDEN_SIZE));
    float sign = (gate_raw > 0.0f) ? 1.0f : ((gate_raw < 0.0f) ? -1.0f : 0.0f);
    float gate_scaled = sqrtf(fmaxf(fabsf(gate_raw), 1e-6f)) * sign;
    float sig_g = sigmoid_dev(gate_scaled);

    float2 v0 = u32_to_bf16x2_f32(vv4.x);
    float2 v1 = u32_to_bf16x2_f32(vv4.y);
    float2 v2 = u32_to_bf16x2_f32(vv4.z);
    float2 v3 = u32_to_bf16x2_f32(vv4.w);

    uint4 gvp;
    gvp.x = f32x2_to_bf16x2_u32(sig_g * v0.x, sig_g * v0.y);
    gvp.y = f32x2_to_bf16x2_u32(sig_g * v1.x, sig_g * v1.y);
    gvp.z = f32x2_to_bf16x2_u32(sig_g * v2.x, sig_g * v2.y);
    gvp.w = f32x2_to_bf16x2_u32(sig_g * v3.x, sig_g * v3.y);
    gv_out[tid] = gvp;

    *reinterpret_cast<uint4*>(&s_k[warp][lane * 8u]) = gvp;
    __syncthreads();

    float gv_sq = 0.0f;
#pragma unroll
    for (uint32_t i = 0u; i < 8u; ++i) {
        float gvf = __bfloat162float(s_k[i][tid]);
        gv_sq += gvf * gvf;
    }
    float inv_gv = rsqrtf(block_reduce_sum_256(gv_sq, smem) * (1.0f / static_cast<float>(QWEN4_HIDDEN_SIZE)) + 1e-6f);

    float2 g0 = u32_to_bf16x2_f32(gvp.x);
    float2 g1 = u32_to_bf16x2_f32(gvp.y);
    float2 g2 = u32_to_bf16x2_f32(gvp.z);
    float2 g3 = u32_to_bf16x2_f32(gvp.w);
    float2 nc0 = u32_to_bf16x2_f32(nc4.x);
    float2 nc1 = u32_to_bf16x2_f32(nc4.y);
    float2 nc2 = u32_to_bf16x2_f32(nc4.z);
    float2 nc3 = u32_to_bf16x2_f32(nc4.w);

    uint4 gvn;
    gvn.x = f32x2_to_bf16x2_u32(g0.x * inv_gv * (1.0f + nc0.x), g0.y * inv_gv * (1.0f + nc0.y));
    gvn.y = f32x2_to_bf16x2_u32(g1.x * inv_gv * (1.0f + nc1.x), g1.y * inv_gv * (1.0f + nc1.y));
    gvn.z = f32x2_to_bf16x2_u32(g2.x * inv_gv * (1.0f + nc2.x), g2.y * inv_gv * (1.0f + nc2.y));
    gvn.w = f32x2_to_bf16x2_u32(g3.x * inv_gv * (1.0f + nc3.x), g3.y * inv_gv * (1.0f + nc3.y));
    gvn_out[tid] = gvn;
}

// PLE dilated causal depthwise conv1d (kernel_size=4, dilation=3, state_len=9) + SiLU + add into h_streams.
// Grid: (32, seqs, 1), Block: (256, 1, 1) -> 1 thread per channel in 0..8191 per sequence.
__global__ void ple_dilated_conv_add(PleConvArgs a) {
    uint32_t ch = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t num_seqs = (a.seqs > 0u) ? a.seqs : 1u;
    uint32_t s = blockIdx.y;
    if (ch >= QWEN4_HC_HIDDEN || s >= num_seqs) {
        return;
    }

    uint32_t t_start = 0u;
    uint32_t t_end = a.tokens;
    if (num_seqs > 1u) {
        t_start = (a.cu_seqlens != nullptr) ? static_cast<uint32_t>(a.cu_seqlens[s]) : s;
        t_end = (a.cu_seqlens != nullptr) ? static_cast<uint32_t>(a.cu_seqlens[s + 1u]) : (s + 1u);
        if (t_end > a.tokens) {
            t_end = a.tokens;
        }
    }
    if (t_start >= t_end) {
        return;
    }

    int32_t sl = a.slot[s];
    int32_t pos0 = a.position[t_start];
    __nv_bfloat16* st = (sl > 0) ? reinterpret_cast<__nv_bfloat16*>(
                                       a.rec_state + static_cast<uint64_t>(sl) * a.rec_slot_stride + a.off_ple_conv)
                                 : nullptr;

    float ring[9];
#pragma unroll
    for (uint32_t k = 0u; k < 9u; ++k) {
        ring[k] =
            (st != nullptr && pos0 > 0) ? __bfloat162float(st[static_cast<uint64_t>(k) * QWEN4_HC_HIDDEN + ch]) : 0.0f;
    }

    uint2 cw2 = reinterpret_cast<const uint2*>(a.conv_w)[ch];
    float2 w01 = u32_to_bf16x2_f32(cw2.x);
    float2 w23 = u32_to_bf16x2_f32(cw2.y);
    float w0 = w01.x; // tap -9
    float w1 = w01.y; // tap -6
    float w2 = w23.x; // tap -3
    float w3 = w23.y; // tap 0

    for (uint32_t t = t_start; t < t_end; ++t) {
        uint64_t idx = static_cast<uint64_t>(t) * QWEN4_HC_HIDDEN + ch;
        float x_cur = __bfloat162float(a.ple_gv_norm[idx]);
        float conv = w0 * ring[0] + w1 * ring[3] + w2 * ring[6] + w3 * x_cur;
        float act = silu_dev(conv);
        float gv = __bfloat162float(a.ple_gv[idx]);
        float h = __bfloat162float(a.h_streams[idx]);
        a.h_streams[idx] = __float2bfloat16(h + gv + act);

#pragma unroll
        for (uint32_t k = 0u; k < 8u; ++k) {
            ring[k] = ring[k + 1u];
        }
        ring[8] = x_cur;
    }

    if (st != nullptr && a.commit_state != 0u) {
#pragma unroll
        for (uint32_t k = 0u; k < 9u; ++k) {
            st[static_cast<uint64_t>(k) * QWEN4_HC_HIDDEN + ch] = __float2bfloat16(ring[k]);
        }
    }
}

// Elementwise `out[i] = silu(gate[i]) * up[i]` in BF16.
__global__ void silu_mul_bf16(const __nv_bfloat16* __restrict__ gate, const __nv_bfloat16* __restrict__ up,
                              __nv_bfloat16* __restrict__ out, uint32_t total) {
    uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (((total & 3u) == 0u) &&
        (((reinterpret_cast<uintptr_t>(gate) | reinterpret_cast<uintptr_t>(up) | reinterpret_cast<uintptr_t>(out)) &
          7u) == 0u)) {
        uint32_t total4 = total >> 2u;
        if (idx >= total4) {
            return;
        }
        uint2 g2 = reinterpret_cast<const uint2*>(gate)[idx];
        uint2 u2 = reinterpret_cast<const uint2*>(up)[idx];
        float2 gf0 = u32_to_bf16x2_f32(g2.x);
        float2 uf0 = u32_to_bf16x2_f32(u2.x);
        float2 gf1 = u32_to_bf16x2_f32(g2.y);
        float2 uf1 = u32_to_bf16x2_f32(u2.y);
        uint2 o2;
        o2.x = f32x2_to_bf16x2_u32(silu_dev(gf0.x) * uf0.x, silu_dev(gf0.y) * uf0.y);
        o2.y = f32x2_to_bf16x2_u32(silu_dev(gf1.x) * uf1.x, silu_dev(gf1.y) * uf1.y);
        reinterpret_cast<uint2*>(out)[idx] = o2;
        return;
    }
    if (idx >= total) {
        return;
    }
    float g = __bfloat162float(gate[idx]);
    float u = __bfloat162float(up[idx]);
    out[idx] = __float2bfloat16(silu_dev(g) * u);
}

// Row-wise `out[t, d] = silu(gate_up[t, d]) * gate_up[t, inter + d]` for concatenated [tokens, 2 * inter] BF16.
// Grid: (ceil_div(tokens * inter / 4, 256), 1, 1) when 4-aligned, Block: (256, 1, 1).
__global__ void silu_mul_bf16_interleaved(const __nv_bfloat16* __restrict__ gate_up, __nv_bfloat16* __restrict__ out,
                                          uint32_t tokens, uint32_t inter) {
    uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (((inter & 3u) == 0u) &&
        (((reinterpret_cast<uintptr_t>(gate_up) | reinterpret_cast<uintptr_t>(out)) & 7u) == 0u)) {
        uint32_t inter4 = inter >> 2u;
        uint32_t total4 = tokens * inter4;
        if (idx >= total4) {
            return;
        }
        uint32_t t = idx / inter4;
        uint32_t d4 = idx - t * inter4;
        const uint2* gu2 = reinterpret_cast<const uint2*>(gate_up) + static_cast<uint64_t>(t) * (2u * inter4);
        uint2 g2 = gu2[d4];
        uint2 u2 = gu2[inter4 + d4];
        float2 gf0 = u32_to_bf16x2_f32(g2.x);
        float2 uf0 = u32_to_bf16x2_f32(u2.x);
        float2 gf1 = u32_to_bf16x2_f32(g2.y);
        float2 uf1 = u32_to_bf16x2_f32(u2.y);
        uint2 o2;
        o2.x = f32x2_to_bf16x2_u32(silu_dev(gf0.x) * uf0.x, silu_dev(gf0.y) * uf0.y);
        o2.y = f32x2_to_bf16x2_u32(silu_dev(gf1.x) * uf1.x, silu_dev(gf1.y) * uf1.y);
        reinterpret_cast<uint2*>(out)[idx] = o2;
        return;
    }
    uint32_t total = tokens * inter;
    if (idx >= total) {
        return;
    }
    uint32_t t = idx / inter;
    uint32_t d = idx - t * inter;
    const __nv_bfloat16* row = gate_up + static_cast<uint64_t>(t) * (2u * inter);
    float g = __bfloat162float(row[d]);
    float u = __bfloat162float(row[inter + d]);
    out[idx] = __float2bfloat16(silu_dev(g) * u);
}

// Zero-initialize a small `u32` carry buffer once during `init`.
__global__ void init_zero_u32(uint32_t* buf, uint32_t n) {
    uint32_t stride = gridDim.x * blockDim.x;
    for (uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x; idx < n; idx += stride) {
        buf[idx] = 0u;
    }
}

// Packed launch struct for `hc_down_silu_inj_mma_sk8` (64 B).
struct HcDownInjArgs {
    const __nv_bfloat16* x;              // [tokens, 8192]
    const __nv_bfloat16* w_down;         // [256, 8192]
    const __nv_bfloat16* block_inject_w; // [4, 8192] (ignored when has_inject == 0)
    __nv_bfloat16* hc_low_out;           // [tokens, 256]
    float* inj_w_out;                    // [tokens, 4] (ignored when has_inject == 0)
    float* scratch_part;                 // [33, 8, 8, 8] f32 split-K partials
    uint32_t* scratch_cnt;               // [33] u32 self-resetting completion counters (zero-initialized)
    uint32_t tokens;                     // 1..8
    uint32_t has_inject;                 // 0 or 1
};
static_assert(sizeof(HcDownInjArgs) == 64u, "HcDownInjArgs size mismatch");

// Fused HyperConnection down-projection + BF16 silu(x / 4) + optional 4-stream injection gate (`2 * sigmoid(dot / 4)`).
// Zero-SMEM-W/X direct-register Tensor Core MMA (`m16n8k16`), 16 rows/CTA, split-K=16, 16 warps/CTA (32 K/warp, no
// K-loop). Grid: (17, 16, 1) when has_inject == 1, or (16, 16, 1) when has_inject == 0. Block: (512, 1, 1).
__global__ void __launch_bounds__(512, 2) hc_down_silu_inj_mma_sk8(HcDownInjArgs a) {
    __shared__ float s_red[16][8][20]; // 10,240 B (0 bank conflicts on warp scatter)
    __shared__ uint32_t s_is_last;

    uint32_t n_tile = blockIdx.x;
    if (a.tokens == 0u || a.tokens > 8u || (n_tile == 16u && a.has_inject == 0u)) {
        return;
    }
    uint32_t tid = threadIdx.x;
    uint32_t warp = tid >> 5u; // 0..15
    uint32_t lane = tid & 31u; // 0..31
    uint32_t g = lane >> 2u;   // 0..7
    uint32_t t = lane & 3u;    // 0..3

    uint32_t k_blk = blockIdx.y; // 0..15 (512 K each)
    uint32_t k_u4_off = k_blk * 64u + warp * 4u + t;

    const bool is_inj = (n_tile == 16u);
    const uint4* w_base = reinterpret_cast<const uint4*>(
        is_inj ? a.block_inject_w : (a.w_down + static_cast<uint64_t>(n_tile * 16u) * 8192u));
    const uint4* x4 = reinterpret_cast<const uint4*>(a.x);
    const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);

    uint4 w_r0 = (!is_inj || g < 4u) ? ld_cs_u4(w_base + static_cast<uint64_t>(g) * 1024u + k_u4_off) : z4;
    uint4 w_r1 = (!is_inj) ? ld_cs_u4(w_base + static_cast<uint64_t>(g + 8u) * 1024u + k_u4_off) : z4;
    uint4 x_r = (g < a.tokens) ? __ldg(x4 + static_cast<uint64_t>(g) * 1024u + k_u4_off) : z4;

    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
    mma_m16n8k16_bf16_acc(d0, d1, d2, d3, w_r0.x, w_r1.x, w_r0.y, w_r1.y, x_r.x, x_r.y);
    mma_m16n8k16_bf16_acc(d0, d1, d2, d3, w_r0.z, w_r1.z, w_r0.w, w_r1.w, x_r.z, x_r.w);

    uint32_t tok0 = t * 2u;
    s_red[warp][tok0][g] = d0;
    s_red[warp][tok0 + 1u][g] = d1;
    s_red[warp][tok0][g + 8u] = d2;
    s_red[warp][tok0 + 1u][g + 8u] = d3;
    __syncthreads();

    float* part_tile = a.scratch_part + static_cast<uint64_t>(n_tile) * 2048u; // [16, 128]
    if (tid < a.tokens * 16u) {
        uint32_t tok = tid >> 4u;
        uint32_t r = tid & 15u;
        float s0 = (s_red[0][tok][r] + s_red[1][tok][r]) + (s_red[2][tok][r] + s_red[3][tok][r]);
        float s1 = (s_red[4][tok][r] + s_red[5][tok][r]) + (s_red[6][tok][r] + s_red[7][tok][r]);
        float s2 = (s_red[8][tok][r] + s_red[9][tok][r]) + (s_red[10][tok][r] + s_red[11][tok][r]);
        float s3 = (s_red[12][tok][r] + s_red[13][tok][r]) + (s_red[14][tok][r] + s_red[15][tok][r]);
        part_tile[k_blk * 128u + tid] = (s0 + s1) + (s2 + s3);
    }
    __threadfence();
    __syncthreads();
    if (tid == 0u) {
        uint32_t old = atomicAdd(&a.scratch_cnt[n_tile], 1u);
        s_is_last = (old == 15u) ? 1u : 0u;
    }
    __syncthreads();

    if (s_is_last != 0u) {
        if (tid == 0u) {
            a.scratch_cnt[n_tile] = 0u;
        }
        if (tid < a.tokens * 16u) {
            uint32_t tok = tid >> 4u;
            uint32_t r = tid & 15u;
            float p0 = (part_tile[0u * 128u + tid] + part_tile[1u * 128u + tid]) +
                       (part_tile[2u * 128u + tid] + part_tile[3u * 128u + tid]);
            float p1 = (part_tile[4u * 128u + tid] + part_tile[5u * 128u + tid]) +
                       (part_tile[6u * 128u + tid] + part_tile[7u * 128u + tid]);
            float p2 = (part_tile[8u * 128u + tid] + part_tile[9u * 128u + tid]) +
                       (part_tile[10u * 128u + tid] + part_tile[11u * 128u + tid]);
            float p3 = (part_tile[12u * 128u + tid] + part_tile[13u * 128u + tid]) +
                       (part_tile[14u * 128u + tid] + part_tile[15u * 128u + tid]);
            float tot = (p0 + p1) + (p2 + p3);
            if (!is_inj) {
                float xb = __bfloat162float(__float2bfloat16(tot));
                a.hc_low_out[static_cast<uint64_t>(tok) * 256u + n_tile * 16u + r] =
                    __float2bfloat16(silu_dev(xb * 0.25f));
            } else if (r < 4u) {
                a.inj_w_out[static_cast<uint64_t>(tok) * 4u + r] = 2.0f * sigmoid_dev(tot * 0.25f);
            }
        }
    }
}

// Fused HyperConnection up-projection [tokens, 256] @ [8192, 256]^T + sigmoid * h_normed stream mix -> [tokens, 2048].
// Zero-SMEM-W/X direct-register MMA (`m16n8k16`, X as A, W as B), 8 dims/CTA, 2 CTAs/SM x 16 warps (66.7% occ, 7 KiB
// SMEM). Grid: (256, 1, 1), Block: (512, 1, 1).
__global__ void __launch_bounds__(512, 2)
    hc_up_mix_mma_g256(const __nv_bfloat16* __restrict__ hc_low, const __nv_bfloat16* __restrict__ w_up,
                       const __nv_bfloat16* __restrict__ h_normed, __nv_bfloat16* __restrict__ mixed_out,
                       uint32_t tokens) {
    __shared__ float s_red[4][4][8][12]; // 6,144 B (stride 12, 0 bank conflicts on scatter)
    __shared__ float s_mix[4][8][8];     // 1,024 B

    if (tokens == 0u || tokens > 8u) {
        return;
    }
    uint32_t tid = threadIdx.x;
    uint32_t warp = tid >> 5u; // 0..15
    uint32_t lane = tid & 31u; // 0..31
    uint32_t s = warp >> 2u;   // 0..3 (stream)
    uint32_t ks = warp & 3u;   // 0..3 (64-K slice = 8 uint4s)
    uint32_t g = lane >> 2u;   // 0..7
    uint32_t t = lane & 3u;    // 0..3
    uint32_t d_base = blockIdx.x * 8u;

    const uint4* w_s = reinterpret_cast<const uint4*>(w_up + static_cast<uint64_t>(s * 2048u + d_base) * 256u);
    const uint4* x4 = reinterpret_cast<const uint4*>(hc_low);
    const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);
    uint32_t k0 = ks * 8u + t;

    uint4 w0 = ld_cs_u4(w_s + static_cast<uint64_t>(g) * 32u + k0);
    uint4 w1 = ld_cs_u4(w_s + static_cast<uint64_t>(g) * 32u + k0 + 4u);
    uint4 x0 = (g < tokens) ? __ldg(x4 + static_cast<uint64_t>(g) * 32u + k0) : z4;
    uint4 x1 = (g < tokens) ? __ldg(x4 + static_cast<uint64_t>(g) * 32u + k0 + 4u) : z4;

    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
    mma_m16n8k16_bf16_acc(d0, d1, d2, d3, x0.x, 0u, x0.y, 0u, w0.x, w0.y);
    mma_m16n8k16_bf16_acc(d0, d1, d2, d3, x0.z, 0u, x0.w, 0u, w0.z, w0.w);
    mma_m16n8k16_bf16_acc(d0, d1, d2, d3, x1.x, 0u, x1.y, 0u, w1.x, w1.y);
    mma_m16n8k16_bf16_acc(d0, d1, d2, d3, x1.z, 0u, x1.w, 0u, w1.z, w1.w);

    s_red[s][ks][g][t * 2u] = d0;
    s_red[s][ks][g][t * 2u + 1u] = d1;
    __syncthreads();

    if (tid < tokens * 32u) {
        uint32_t tok = tid >> 5u;
        uint32_t st = (tid >> 3u) & 3u;
        uint32_t r = tid & 7u;
        float tot = (s_red[st][0][tok][r] + s_red[st][1][tok][r]) + (s_red[st][2][tok][r] + s_red[st][3][tok][r]);
        float hn = __bfloat162float(
            h_normed[static_cast<uint64_t>(tok) * 8192u + static_cast<uint64_t>(st) * 2048u + d_base + r]);
        s_mix[st][tok][r] = sigmoid_dev(__bfloat162float(__float2bfloat16(tot))) * hn;
    }
    __syncthreads();

    if (tid < tokens * 8u) {
        uint32_t tok = tid >> 3u;
        uint32_t r = tid & 7u;
        float acc = ((s_mix[0][tok][r] + s_mix[1][tok][r]) + s_mix[2][tok][r]) + s_mix[3][tok][r];
        mixed_out[static_cast<uint64_t>(tok) * 2048u + d_base + r] = __float2bfloat16(acc * 0.25f);
    }
}

// Packed launch struct for `hc_down_silu_inj_q8b128` (72 B).
struct HcDownQ8Args {
    const __nv_bfloat16* x;              // [tokens, 8192]
    const int8_t* w_down_q8;             // [256, 8192]
    const __nv_bfloat16* w_down_scale;   // [64, 256] (BF16)
    const __nv_bfloat16* block_inject_w; // [4, 8192] (BF16, ignored when has_inject == 0)
    __nv_bfloat16* hc_low_out;           // [tokens, 256]
    float* inj_w_out;                    // [tokens, 4] (ignored when has_inject == 0)
    float* scratch_part;                 // [17, 2048] f32 split-K partials
    uint32_t* scratch_cnt;               // [33] u32 self-resetting completion counters
    uint32_t tokens;                     // 1..8
    uint32_t has_inject;                 // 0 or 1
};
static_assert(sizeof(HcDownQ8Args) == 72u, "HcDownQ8Args size mismatch");

// Fused Q8_0 block-128 HyperConnection down-projection + BF16 silu(x / 4) + optional BF16 4-stream injection gate.
// 512B-coalesced full-warp `ld_cs_u4` -> 16 KiB XOR-swizzled SMEM -> 8-warp `m16n8k16` MMA (16 rows x 512-K
// split-K=16). Grid: (17, 16, 1) when has_inject == 1, (16, 16, 1) when has_inject == 0; Block: (256, 1, 1).
__global__ void __launch_bounds__(256, 4) hc_down_silu_inj_q8b128(HcDownQ8Args a) {
    __shared__ alignas(16) union {
        struct {
            uint4 w[16][32]; // 8,192 B (16 rows x 512 int8, XOR-swizzled)
            uint4 x[8][64];  // 8,192 B (8 tokens x 512 bf16, XOR-swizzled)
        } st;
        float red[8][8][16]; // 4,096 B
    } s_u;
    __shared__ uint32_t s_is_last;

    uint32_t n_tile = blockIdx.x;
    if (a.tokens == 0u || a.tokens > 8u || (n_tile == 16u && a.has_inject == 0u)) {
        return;
    }
    uint32_t tid = threadIdx.x;
    uint32_t warp = tid >> 5u; // 0..7
    uint32_t lane = tid & 31u;
    uint32_t g = lane >> 2u;
    uint32_t t = lane & 3u;
    uint32_t k_blk = blockIdx.y; // 0..15 (512 K each)
    const bool is_inj = (n_tile == 16u);
    const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);

    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
    if (!is_inj) {
        uint32_t row_base = n_tile * 16u;
        uint32_t ld_r0 = warp * 2u;
        uint32_t ld_r1 = ld_r0 + 1u;
        const uint4* w_base = reinterpret_cast<const uint4*>(a.w_down_q8) + static_cast<uint64_t>(row_base) * 512u;
        const uint4* x4 = reinterpret_cast<const uint4*>(a.x);
        s_u.st.w[ld_r0][lane] = ld_cs_u4(w_base + static_cast<uint64_t>(ld_r0) * 512u + k_blk * 32u + lane);
        s_u.st.w[ld_r1][lane ^ 4u] = ld_cs_u4(w_base + static_cast<uint64_t>(ld_r1) * 512u + k_blk * 32u + lane);
        bool ld_x_ok = (warp < a.tokens);
        const uint4* x_row = x4 + static_cast<uint64_t>(warp) * 1024u + k_blk * 64u;
        s_u.st.x[warp][(lane * 2u) ^ (warp & 1u)] = ld_x_ok ? __ldg(x_row + lane * 2u) : z4;
        s_u.st.x[warp][(lane * 2u + 1u) ^ (warp & 1u)] = ld_x_ok ? __ldg(x_row + lane * 2u + 1u) : z4;
        __syncthreads();

        uint32_t kg = k_blk * 4u + (warp >> 1u);
        float sc0 = __bfloat162float(__ldg(a.w_down_scale + static_cast<uint64_t>(kg) * 256u + row_base + g));
        float sc1 = __bfloat162float(__ldg(a.w_down_scale + static_cast<uint64_t>(kg) * 256u + row_base + g + 8u));
        uint32_t g_w_swiz = (g & 1u) << 2u;
        uint32_t g_x_swiz = g & 1u;
        uint4 mw0 = s_u.st.w[g][(warp * 4u + t) ^ g_w_swiz];
        uint4 mw1 = s_u.st.w[g + 8u][(warp * 4u + t) ^ g_w_swiz];
        uint32_t sx_c = warp * 8u + t * 2u;
        uint4 mx_lo = s_u.st.x[g][sx_c ^ g_x_swiz];
        uint4 mx_hi = s_u.st.x[g][(sx_c + 1u) ^ g_x_swiz];
        mma_q8_bf16_k64_acc(d0, d1, d2, d3, mw0, mw1, mx_lo, mx_hi);
        d0 *= sc0;
        d1 *= sc0;
        d2 *= sc1;
        d3 *= sc1;
        __syncthreads();
    } else {
        const uint4* w_inj = reinterpret_cast<const uint4*>(a.block_inject_w);
        const uint4* x4 = reinterpret_cast<const uint4*>(a.x);
        uint32_t k0 = k_blk * 64u + warp * 8u + t;
        uint4 w0 = (g < 4u) ? ld_cs_u4(w_inj + static_cast<uint64_t>(g) * 1024u + k0) : z4;
        uint4 w1 = (g < 4u) ? ld_cs_u4(w_inj + static_cast<uint64_t>(g) * 1024u + k0 + 4u) : z4;
        uint4 x0 = (g < a.tokens) ? __ldg(x4 + static_cast<uint64_t>(g) * 1024u + k0) : z4;
        uint4 x1 = (g < a.tokens) ? __ldg(x4 + static_cast<uint64_t>(g) * 1024u + k0 + 4u) : z4;
        mma_m16n8k16_bf16_acc(d0, d1, d2, d3, w0.x, 0u, w0.y, 0u, x0.x, x0.y);
        mma_m16n8k16_bf16_acc(d0, d1, d2, d3, w0.z, 0u, w0.w, 0u, x0.z, x0.w);
        mma_m16n8k16_bf16_acc(d0, d1, d2, d3, w1.x, 0u, w1.y, 0u, x1.x, x1.y);
        mma_m16n8k16_bf16_acc(d0, d1, d2, d3, w1.z, 0u, w1.w, 0u, x1.z, x1.w);
    }

    uint32_t tok0 = t * 2u;
    s_u.red[warp][tok0][g] = d0;
    s_u.red[warp][tok0 + 1u][g] = d1;
    s_u.red[warp][tok0][g + 8u] = d2;
    s_u.red[warp][tok0 + 1u][g + 8u] = d3;
    __syncthreads();

    float* part_tile = a.scratch_part + static_cast<uint64_t>(n_tile) * 2048u;
    if (tid < a.tokens * 16u) {
        uint32_t tok = tid >> 4u;
        uint32_t r = tid & 15u;
        float s0 = (s_u.red[0][tok][r] + s_u.red[1][tok][r]) + (s_u.red[2][tok][r] + s_u.red[3][tok][r]);
        float s1 = (s_u.red[4][tok][r] + s_u.red[5][tok][r]) + (s_u.red[6][tok][r] + s_u.red[7][tok][r]);
        part_tile[k_blk * 128u + tid] = s0 + s1;
    }
    __threadfence();
    __syncthreads();
    if (tid == 0u) {
        uint32_t old = atomicAdd(&a.scratch_cnt[n_tile], 1u);
        s_is_last = (old == 15u) ? 1u : 0u;
    }
    __syncthreads();

    if (s_is_last != 0u) {
        if (tid == 0u) {
            a.scratch_cnt[n_tile] = 0u;
        }
        if (tid < a.tokens * 16u) {
            uint32_t tok = tid >> 4u;
            uint32_t r = tid & 15u;
            float p0 = (__ldcg(part_tile + 0u * 128u + tid) + __ldcg(part_tile + 1u * 128u + tid)) +
                       (__ldcg(part_tile + 2u * 128u + tid) + __ldcg(part_tile + 3u * 128u + tid));
            float p1 = (__ldcg(part_tile + 4u * 128u + tid) + __ldcg(part_tile + 5u * 128u + tid)) +
                       (__ldcg(part_tile + 6u * 128u + tid) + __ldcg(part_tile + 7u * 128u + tid));
            float p2 = (__ldcg(part_tile + 8u * 128u + tid) + __ldcg(part_tile + 9u * 128u + tid)) +
                       (__ldcg(part_tile + 10u * 128u + tid) + __ldcg(part_tile + 11u * 128u + tid));
            float p3 = (__ldcg(part_tile + 12u * 128u + tid) + __ldcg(part_tile + 13u * 128u + tid)) +
                       (__ldcg(part_tile + 14u * 128u + tid) + __ldcg(part_tile + 15u * 128u + tid));
            float tot = (p0 + p1) + (p2 + p3);
            if (!is_inj) {
                float xb = __bfloat162float(__float2bfloat16(tot));
                a.hc_low_out[static_cast<uint64_t>(tok) * 256u + n_tile * 16u + r] =
                    __float2bfloat16(silu_dev(xb * 0.25f));
            } else if (r < 4u) {
                a.inj_w_out[static_cast<uint64_t>(tok) * 4u + r] = 2.0f * sigmoid_dev(tot * 0.25f);
            }
        }
    }
}

// Packed launch struct for `hc_norm_down_silu_inj_q8b128_m1` (72 B).
struct HcNormDownQ8Args {
    const __nv_bfloat16* h_streams;      // [1, 8192]
    const __nv_bfloat16* hc_norm_w;      // [8192]
    const int8_t* w_down_q8;             // [256, 8192]
    const __nv_bfloat16* w_down_scale;   // [64, 256] (BF16)
    const __nv_bfloat16* block_inject_w; // [4, 8192] (may be nullptr when has_inject == 0)
    __nv_bfloat16* h_normed;             // [1, 8192] (written by blockIdx.x == 0 for hc_up_mix)
    __nv_bfloat16* hc_low_out;           // [1, 256]
    float* inj_w_out;                    // [1, 4] (may be nullptr when has_inject == 0)
    uint32_t has_inject;
    uint32_t pad;
};
static_assert(sizeof(HcNormDownQ8Args) == 72u, "HcNormDownQ8Args size mismatch");

// Fused M=1 `hc_norm_4x` + Q8_0 b128 `hc_down_silu_inj` (Grid=256 = 2 CTAs/SM = 66.7% occ, 1 row/CTA):
// Grid: (256, 1, 1), Block: (512, 1, 1).
__global__ void __launch_bounds__(512, 2) hc_norm_down_silu_inj_q8b128_m1(HcNormDownQ8Args a) {
    __shared__ float s_red[16];
    __shared__ float s_red2[16];
    __shared__ float s_red3[16];

    uint32_t row = blockIdx.x;
    if (row >= 256u) {
        return;
    }

    uint32_t tid = threadIdx.x;
    uint32_t warp = tid >> 5u;   // 0..15 (4 warps per stream)
    uint32_t lane = tid & 31u;   // 0..31
    uint32_t s = tid >> 7u;      // 0..3
    uint32_t s_tid = tid & 127u; // 0..127 -> 16 elems each = 2048/stream
    uint32_t k = s * 2048u + s_tid * 16u;
    const bool do_inj = (a.has_inject != 0u && row < QWEN4_HC_COUNT);

    // 1. Issue streaming Q8 weight + inject-weight loads FIRST so DRAM completely hides behind RMSNorm.
    const uint4* wr = reinterpret_cast<const uint4*>(a.w_down_q8) + static_cast<uint64_t>(row) * 512u;
    uint4 w_v = ld_cs_256b_u4(wr + tid);
    float sc = __bfloat162float(__ldg(a.w_down_scale + static_cast<uint64_t>(k >> 7u) * 256u + row));
    uint4 wi0 = make_uint4(0u, 0u, 0u, 0u);
    uint4 wi1 = make_uint4(0u, 0u, 0u, 0u);
    if (do_inj) {
        const uint4* wi = reinterpret_cast<const uint4*>(a.block_inject_w) + static_cast<uint64_t>(row) * 1024u;
        wi0 = ld_cs_256b_u4(wi + (k >> 3u));
        wi1 = ld_cs_256b_u4(wi + (k >> 3u) + 1u);
    }

    // 2. Per-stream RMSNorm `inv_rms` (16 warps -> 4 warps/stream).
    const uint4* hs4 = reinterpret_cast<const uint4*>(a.h_streams);
    const uint4* nw4 = reinterpret_cast<const uint4*>(a.hc_norm_w);
    uint4 x0 = __ldg(hs4 + (k >> 3u));
    uint4 x1 = __ldg(hs4 + (k >> 3u) + 1u);
    auto sum_sq_u4 = [](uint4 v) -> float {
        float2 f0 = u32_to_bf16x2_f32(v.x);
        float2 f1 = u32_to_bf16x2_f32(v.y);
        float2 f2 = u32_to_bf16x2_f32(v.z);
        float2 f3 = u32_to_bf16x2_f32(v.w);
        return (fmaf(f0.x, f0.x, f0.y * f0.y) + fmaf(f1.x, f1.x, f1.y * f1.y)) +
               (fmaf(f2.x, f2.x, f2.y * f2.y) + fmaf(f3.x, f3.x, f3.y * f3.y));
    };
    float sq = warp_reduce_sum(sum_sq_u4(x0) + sum_sq_u4(x1));
    if (lane == 0u) {
        s_red[warp] = sq;
    }
    __syncthreads();
    float s_sq = (s_red[s * 4u + 0u] + s_red[s * 4u + 1u]) + (s_red[s * 4u + 2u] + s_red[s * 4u + 3u]);
    float inv_rms = rsqrtf(s_sq * (1.0f / static_cast<float>(QWEN4_HIDDEN_SIZE)) + 1e-6f);

    auto norm_u4 = [inv_rms](uint4 xv, uint4 wv) -> uint4 {
        float2 a0 = u32_to_bf16x2_f32(xv.x);
        float2 a1 = u32_to_bf16x2_f32(xv.y);
        float2 a2 = u32_to_bf16x2_f32(xv.z);
        float2 a3 = u32_to_bf16x2_f32(xv.w);
        float2 w0 = u32_to_bf16x2_f32(wv.x);
        float2 w1 = u32_to_bf16x2_f32(wv.y);
        float2 w2 = u32_to_bf16x2_f32(wv.z);
        float2 w3 = u32_to_bf16x2_f32(wv.w);
        uint4 ov;
        ov.x = f32x2_to_bf16x2_u32(a0.x * inv_rms * (1.0f + w0.x), a0.y * inv_rms * (1.0f + w0.y));
        ov.y = f32x2_to_bf16x2_u32(a1.x * inv_rms * (1.0f + w1.x), a1.y * inv_rms * (1.0f + w1.y));
        ov.z = f32x2_to_bf16x2_u32(a2.x * inv_rms * (1.0f + w2.x), a2.y * inv_rms * (1.0f + w2.y));
        ov.w = f32x2_to_bf16x2_u32(a3.x * inv_rms * (1.0f + w3.x), a3.y * inv_rms * (1.0f + w3.y));
        return ov;
    };
    x0 = norm_u4(x0, __ldg(nw4 + (k >> 3u)));
    x1 = norm_u4(x1, __ldg(nw4 + (k >> 3u) + 1u));

    if (row == 0u) {
        uint4* hn4 = reinterpret_cast<uint4*>(a.h_normed);
        hn4[k >> 3u] = x0;
        hn4[(k >> 3u) + 1u] = x1;
    }

    float acc = warp_reduce_sum(dot_i8x16_bf16x16(w_v, x0, x1) * sc);
    if (lane == 0u) {
        s_red2[warp] = acc;
    }
    if (do_inj) {
        float i0 = warp_reduce_sum(dot_bf16x8_u4(wi0, x0) + dot_bf16x8_u4(wi1, x1));
        if (lane == 0u) {
            s_red3[warp] = i0;
        }
    }
    __syncthreads();
    if (tid == 0u) {
        float tot = (((s_red2[0] + s_red2[1]) + (s_red2[2] + s_red2[3])) +
                     ((s_red2[4] + s_red2[5]) + (s_red2[6] + s_red2[7]))) +
                    (((s_red2[8] + s_red2[9]) + (s_red2[10] + s_red2[11])) +
                     ((s_red2[12] + s_red2[13]) + (s_red2[14] + s_red2[15])));
        float xb = __bfloat162float(__float2bfloat16(tot));
        a.hc_low_out[row] = __float2bfloat16(silu_dev(xb * 0.25f));
        if (do_inj) {
            float itot = (((s_red3[0] + s_red3[1]) + (s_red3[2] + s_red3[3])) +
                          ((s_red3[4] + s_red3[5]) + (s_red3[6] + s_red3[7]))) +
                         (((s_red3[8] + s_red3[9]) + (s_red3[10] + s_red3[11])) +
                          ((s_red3[12] + s_red3[13]) + (s_red3[14] + s_red3[15])));
            a.inj_w_out[row] = 2.0f * sigmoid_dev(itot * 0.25f);
        }
    }
}

// High-occupancy M=1 Q8_0 b128 HyperConnection up-projection + 4-stream sigmoid mix (`tokens == 1`).
// 2 dims/CTA x 2 warps/dim (1 warp per 2 streams -> 1024 CTAs = 8 CTAs/SM = 66.7% occ, 8 B SMEM, 1 barrier!),
// prefetching `h_normed` alongside `w_up_q8` & BF16 `w_up_scale`. Grid: (1024, 1, 1), Block: (128, 1, 1).
__global__ void __launch_bounds__(128, 8)
    hc_up_mix_q8b128_m1(const __nv_bfloat16* __restrict__ hc_low, const int8_t* __restrict__ w_up_q8,
                        const __nv_bfloat16* __restrict__ w_up_scale, const __nv_bfloat16* __restrict__ h_normed,
                        __nv_bfloat16* __restrict__ mixed_out) {
    __shared__ float s_part[2];

    uint32_t warp = threadIdx.x >> 5u; // 0..3
    uint32_t lane = threadIdx.x & 31u; // 0..31
    uint32_t d_loc = warp >> 1u;       // 0..1
    uint32_t s_grp = warp & 1u;        // 0 -> streams 0,1; 1 -> streams 2,3
    uint32_t d = blockIdx.x * 2u + d_loc;
    if (d >= QWEN4_HIDDEN_SIZE) {
        return;
    }

    uint32_t s_sub = lane >> 4u; // 0 or 1
    uint32_t hlane = lane & 15u; // 0..15 -> 16 int8 each = 256 B coalesced row
    uint32_t s = s_grp * 2u + s_sub;
    uint32_t kg = hlane >> 3u; // 0 or 1 (block-128 scale group)

    const uint4* w4 = reinterpret_cast<const uint4*>(w_up_q8);
    uint4 w = ld_cs_256b_u4(w4 + static_cast<uint64_t>(s * QWEN4_HIDDEN_SIZE + d) * 16u + hlane);
    float sc = __bfloat162float(__ldg(w_up_scale + static_cast<uint64_t>(kg) * 8192u + s * QWEN4_HIDDEN_SIZE + d));
    float hn =
        (hlane == 0u) ? __bfloat162float(__ldg(h_normed + static_cast<uint64_t>(s) * QWEN4_HIDDEN_SIZE + d)) : 0.0f;

    const uint4* x4 = reinterpret_cast<const uint4*>(hc_low);
    uint4 x0 = __ldg(x4 + hlane * 2u);
    uint4 x1 = __ldg(x4 + hlane * 2u + 1u);

    float acc = half_warp_reduce_sum(dot_i8x16_bf16x16(w, x0, x1) * sc);
    float part = (hlane == 0u) ? (sigmoid_dev(__bfloat162float(__float2bfloat16(acc))) * hn) : 0.0f;
    float other = __shfl_xor_sync(0xFFFFFFFFu, part, 16);
    float pair_sum = part + other;
    if (s_grp == 1u && lane == 0u) {
        s_part[d_loc] = pair_sum;
    }
    __syncthreads();
    if (s_grp == 0u && lane == 0u) {
        mixed_out[d] = __float2bfloat16((pair_sum + s_part[d_loc]) * 0.25f);
    }
}

// Fused Q8_0 block-128 HyperConnection up-projection [tokens, 256] @ [8192, 256]^T + sigmoid * h_normed stream mix.
// 1-wave (128 CTAs x 16 dims/CTA), 100% 512B-coalesced `ld_cs_u4` (2 rows/warp = 512B!), 2-stream-parallel 8-warp MMA.
// Grid: (128, 1, 1), Block: (256, 1, 1).
__global__ void __launch_bounds__(256, 4)
    hc_up_mix_q8b128(const __nv_bfloat16* __restrict__ hc_low, const int8_t* __restrict__ w_up_q8,
                     const __nv_bfloat16* __restrict__ w_up_scale, const __nv_bfloat16* __restrict__ h_normed,
                     __nv_bfloat16* __restrict__ mixed_out, uint32_t tokens) {
    __shared__ alignas(16) uint4 s_x[8][32];     // 4,096 B (8 tokens x 256 bf16, XOR-swizzled)
    __shared__ alignas(16) uint4 s_w[2][16][16]; // 8,192 B (2 streams x 16 rows x 256 int8, XOR-swizzled)
    __shared__ float s_red[2][4][8][16];         // 4,096 B (2 streams x 4 K-warps x 8 tokens x 16 rows)

    if (tokens == 0u || tokens > 8u) {
        return;
    }
    uint32_t tid = threadIdx.x;
    uint32_t warp = tid >> 5u; // 0..7
    uint32_t lane = tid & 31u;
    uint32_t g = lane >> 2u;
    uint32_t t = lane & 3u;
    uint32_t d_base = blockIdx.x * 16u;

    const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);
    const uint4* x4 = reinterpret_cast<const uint4*>(hc_low);
    const uint4* w4 = reinterpret_cast<const uint4*>(w_up_q8);

    s_x[warp][lane ^ (warp & 1u)] = (warp < tokens) ? __ldg(x4 + static_cast<uint64_t>(warp) * 32u + lane) : z4;
    uint4 w0_cur = ld_cs_u4(w4 + static_cast<uint64_t>(0u * 2048u + d_base) * 16u + tid);
    uint4 w1_cur = ld_cs_u4(w4 + static_cast<uint64_t>(1u * 2048u + d_base) * 16u + tid);

    uint32_t ld_r = tid >> 4u;
    uint32_t ld_c = (tid & 15u) ^ ((ld_r & 1u) << 2u);
    uint32_t p = warp >> 2u;
    uint32_t ks = warp & 3u;
    uint32_t kg = ks >> 1u;
    uint32_t sw_col = ks * 4u + t;
    uint32_t g_w_swiz = (g & 1u) << 2u;
    uint32_t sx_col = ks * 8u + t * 2u;
    uint32_t g_x_swiz = g & 1u;
    uint32_t tok0 = t * 2u;

    float mix_acc = 0.0f;

#pragma unroll
    for (uint32_t pair = 0u; pair < 2u; ++pair) {
        s_w[0][ld_r][ld_c] = w0_cur;
        s_w[1][ld_r][ld_c] = w1_cur;
        __syncthreads();

        uint4 w0_nxt = z4, w1_nxt = z4;
        if (pair == 0u) {
            w0_nxt = ld_cs_u4(w4 + static_cast<uint64_t>(2u * 2048u + d_base) * 16u + tid);
            w1_nxt = ld_cs_u4(w4 + static_cast<uint64_t>(3u * 2048u + d_base) * 16u + tid);
        }

        uint4 mw0 = s_w[p][g][sw_col ^ g_w_swiz];
        uint4 mw1 = s_w[p][g + 8u][sw_col ^ g_w_swiz];
        uint4 mx_lo = s_x[g][sx_col ^ g_x_swiz];
        uint4 mx_hi = s_x[g][(sx_col + 1u) ^ g_x_swiz];

        float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
        mma_q8_bf16_k64_acc(d0, d1, d2, d3, mw0, mw1, mx_lo, mx_hi);

        uint32_t s_cur = pair * 2u + p;
        uint32_t row0 = s_cur * 2048u + d_base + g;
        float sc0 = __bfloat162float(__ldg(w_up_scale + static_cast<uint64_t>(kg) * 8192u + row0));
        float sc1 = __bfloat162float(__ldg(w_up_scale + static_cast<uint64_t>(kg) * 8192u + row0 + 8u));
        s_red[p][ks][tok0][g] = d0 * sc0;
        s_red[p][ks][tok0 + 1u][g] = d1 * sc0;
        s_red[p][ks][tok0][g + 8u] = d2 * sc1;
        s_red[p][ks][tok0 + 1u][g + 8u] = d3 * sc1;
        __syncthreads();

        if (tid < tokens * 16u) {
            uint32_t tok = tid >> 4u;
            uint32_t r = tid & 15u;
            float tot0 = (s_red[0][0][tok][r] + s_red[0][1][tok][r]) + (s_red[0][2][tok][r] + s_red[0][3][tok][r]);
            float tot1 = (s_red[1][0][tok][r] + s_red[1][1][tok][r]) + (s_red[1][2][tok][r] + s_red[1][3][tok][r]);
            uint64_t h_base =
                static_cast<uint64_t>(tok) * 8192u + static_cast<uint64_t>(pair * 2u) * 2048u + d_base + r;
            float hn0 = __bfloat162float(__ldg(h_normed + h_base));
            float hn1 = __bfloat162float(__ldg(h_normed + h_base + 2048u));
            mix_acc += sigmoid_dev(__bfloat162float(__float2bfloat16(tot0))) * hn0 +
                       sigmoid_dev(__bfloat162float(__float2bfloat16(tot1))) * hn1;
        }
        w0_cur = w0_nxt;
        w1_cur = w1_nxt;
    }

    if (tid < tokens * 16u) {
        uint32_t tok = tid >> 4u;
        uint32_t r = tid & 15u;
        mixed_out[static_cast<uint64_t>(tok) * 2048u + d_base + r] = __float2bfloat16(mix_acc * 0.25f);
    }
}

// Fused attention output projection [tokens, 4096] @ [2048, 4096]^T + 4-stream HyperConnection residual combine.
// Double-buffered SMEM X (`s_x[2]`), 1 row/warp, 8 rows/CTA -> 256 CTAs (2 CTAs/SM, ~93% VRAM SOL).
// Grid: (256, 1, 1), Block: (256, 1, 1).
__global__ void out_proj_hc_combine_bf16(const __nv_bfloat16* __restrict__ x, const __nv_bfloat16* __restrict__ w,
                                         __nv_bfloat16* __restrict__ h_streams, const float* __restrict__ inj_w,
                                         uint32_t tokens) {
    __shared__ uint32_t s_x[2][8][4][32];
    __shared__ __nv_bfloat16 s_out[8][8];

    if (tokens == 0u || tokens > 8u) {
        return;
    }
    uint32_t tid = threadIdx.x;
    uint32_t warp = tid >> 5u;
    uint32_t lane = tid & 31u;
    uint32_t r0 = blockIdx.x * 8u + warp;

    const uint4* w_r0 = reinterpret_cast<const uint4*>(w + static_cast<uint64_t>(r0) * 4096u);
    const uint4* x4 = reinterpret_cast<const uint4*>(x);

    float a0[8];
#pragma unroll
    for (uint32_t m = 0u; m < 8u; ++m) {
        a0[m] = 0.0f;
    }

    uint4 w0_cur = ld_cs_u4(w_r0 + lane);
    if (warp < tokens) {
        uint4 xv = __ldg(x4 + static_cast<uint64_t>(warp) * 512u + lane);
        s_x[0][warp][0][lane] = xv.x;
        s_x[0][warp][1][lane] = xv.y;
        s_x[0][warp][2][lane] = xv.z;
        s_x[0][warp][3][lane] = xv.w;
    }
    __syncthreads();

    uint32_t cur = 0u;
#pragma unroll 1
    for (uint32_t kb = 0u; kb < 16u; ++kb) {
        uint32_t nxt = cur ^ 1u;
        uint4 w0_nxt;
        if (kb + 1u < 16u) {
            w0_nxt = ld_cs_u4(w_r0 + (kb + 1u) * 32u + lane);
            if (warp < tokens) {
                uint4 xv = __ldg(x4 + static_cast<uint64_t>(warp) * 512u + (kb + 1u) * 32u + lane);
                s_x[nxt][warp][0][lane] = xv.x;
                s_x[nxt][warp][1][lane] = xv.y;
                s_x[nxt][warp][2][lane] = xv.z;
                s_x[nxt][warp][3][lane] = xv.w;
            }
        }
        float wf0[8];
        unpack_u4_f32(w0_cur, wf0);
        if (tokens == 8u) {
#pragma unroll
            for (uint32_t m = 0u; m < 8u; ++m) {
                uint4 xv =
                    make_uint4(s_x[cur][m][0][lane], s_x[cur][m][1][lane], s_x[cur][m][2][lane], s_x[cur][m][3][lane]);
                a0[m] += dot_f8_u4(wf0, xv);
            }
        } else {
#pragma unroll
            for (uint32_t m = 0u; m < 8u; ++m) {
                if (m < tokens) {
                    uint4 xv = make_uint4(s_x[cur][m][0][lane], s_x[cur][m][1][lane], s_x[cur][m][2][lane],
                                          s_x[cur][m][3][lane]);
                    a0[m] += dot_f8_u4(wf0, xv);
                }
            }
        }
        w0_cur = w0_nxt;
        cur = nxt;
        if (kb + 1u < 16u) {
            __syncthreads();
        }
    }

#pragma unroll
    for (uint32_t m = 0u; m < 8u; ++m) {
        if (m < tokens) {
            float t0 = warp_reduce_sum(a0[m]);
            if (lane == 0u) {
                s_out[m][warp] = __float2bfloat16(t0);
            }
        }
    }
    __syncthreads();

    if (tid < tokens * 32u) {
        uint32_t m = tid >> 5u;
        uint32_t s = (tid >> 3u) & 3u;
        uint32_t d_off = tid & 7u;
        float w_inj = inj_w[static_cast<uint64_t>(m) * 4u + s];
        uint64_t hs_idx = static_cast<uint64_t>(m) * 8192u + static_cast<uint64_t>(s) * 2048u + blockIdx.x * 8u + d_off;
        float h = __bfloat162float(h_streams[hs_idx]);
        float b = __bfloat162float(s_out[m][d_off]);
        h_streams[hs_idx] = __float2bfloat16(h + w_inj * b);
    }
}

// Initialize a 1-element F32 constant buffer to `1.0f` during `init` (for `extern:cublaslt_fp8_tn` scalar scales).
__global__ void init_one_f32(float* buf) {
    if (blockIdx.x == 0u && threadIdx.x == 0u) {
        buf[0] = 1.0f;
    }
}

// Startup `derive: true` 1-pass UVA quantizer: row-wise BF16 [N, K] (`ram_pool`) -> FP8 E4M3FN [N, K] + F32 scale [N].
// Grid: (1024, 1, 1) grid-stride over 8-row tiles, Block: (256, 1, 1). Requires `K % 256 == 0`.
// - `K <= 512`: 8 warps process 8 rows concurrently purely in registers (0 SMEM, 1 read over PCIe UVA).
// - `512 < K <= 10240`: 256 threads cooperate row-by-row with 20 KiB SMEM staging (1 read over PCIe UVA).
__global__ void derive_bf16_to_fp8_rowwise(const __nv_bfloat16* __restrict__ src, uint8_t* __restrict__ dst_fp8,
                                           float* __restrict__ dst_scale, uint32_t n_rows, uint32_t k_dim) {
    __shared__ uint4 s_row[1280]; // 20,480 B = 10,240 BF16 elements
    __shared__ float s_red[8];

    uint32_t tid = threadIdx.x;
    uint32_t warp = tid >> 5u;
    uint32_t lane = tid & 31u;
    uint32_t k_u4 = k_dim >> 3u;

    if (k_dim <= 512u) {
        for (uint32_t row_base = blockIdx.x * 8u; row_base < n_rows; row_base += gridDim.x * 8u) {
            uint32_t row = row_base + warp;
            if (row < n_rows) {
                const uint4* s4 = reinterpret_cast<const uint4*>(src + static_cast<uint64_t>(row) * k_dim);
                uint2* d2 = reinterpret_cast<uint2*>(dst_fp8 + static_cast<uint64_t>(row) * k_dim);
                uint4 v0 = s4[lane];
                uint4 v1 = (k_u4 > 32u) ? s4[32u + lane] : make_uint4(0u, 0u, 0u, 0u);
                float amax = max_abs_bf16x8_u4(v0);
                if (k_u4 > 32u) {
                    amax = fmaxf(amax, max_abs_bf16x8_u4(v1));
                }
                amax = warp_reduce_max_all(amax);
                float sc = (amax > 0.0f) ? (amax * (1.0f / 448.0f)) : 0.0f;
                float inv = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
                if (lane == 0u) {
                    dst_scale[row] = sc;
                }
                d2[lane] = bf16x8_u4_to_fp8x8_u2(v0, inv);
                if (k_u4 > 32u) {
                    d2[32u + lane] = bf16x8_u4_to_fp8x8_u2(v1, inv);
                }
            }
        }
        return;
    }

    for (uint32_t row_base = blockIdx.x * 8u; row_base < n_rows; row_base += gridDim.x * 8u) {
        for (uint32_t r = 0u; r < 8u; ++r) {
            uint32_t row = row_base + r;
            if (row >= n_rows) {
                break;
            }
            const uint4* s4 = reinterpret_cast<const uint4*>(src + static_cast<uint64_t>(row) * k_dim);
            uint2* d2 = reinterpret_cast<uint2*>(dst_fp8 + static_cast<uint64_t>(row) * k_dim);
            float amax = 0.0f;
            if (k_u4 <= 1280u) {
                for (uint32_t i = tid; i < k_u4; i += 256u) {
                    uint4 v = s4[i];
                    s_row[i] = v;
                    amax = fmaxf(amax, max_abs_bf16x8_u4(v));
                }
                amax = block_reduce_max_256(amax, s_red);
                float sc = (amax > 0.0f) ? (amax * (1.0f / 448.0f)) : 0.0f;
                float inv = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
                if (tid == 0u) {
                    dst_scale[row] = sc;
                }
                for (uint32_t i = tid; i < k_u4; i += 256u) {
                    d2[i] = bf16x8_u4_to_fp8x8_u2(s_row[i], inv);
                }
            } else {
                for (uint32_t i = tid; i < k_u4; i += 256u) {
                    amax = fmaxf(amax, max_abs_bf16x8_u4(s4[i]));
                }
                amax = block_reduce_max_256(amax, s_red);
                float sc = (amax > 0.0f) ? (amax * (1.0f / 448.0f)) : 0.0f;
                float inv = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
                if (tid == 0u) {
                    dst_scale[row] = sc;
                }
                for (uint32_t i = tid; i < k_u4; i += 256u) {
                    d2[i] = bf16x8_u4_to_fp8x8_u2(s4[i], inv);
                }
            }
            __syncthreads();
        }
    }
}

// Chunk-invariant per-token dynamic BF16 [M, K] -> FP8 E4M3FN [M, K] + F32 scale [M] for prefill `cublaslt_fp8_tn`.
// Grid: (clamp(M, 16, MAX_TOKENS), 1, 1), Block: (256, 1, 1). Zeroes padded rows `row >= M`.
__global__ void quant_bf16_to_fp8_rowwise(const __nv_bfloat16* __restrict__ x_bf16, uint8_t* __restrict__ x_fp8,
                                          float* __restrict__ a_scale, uint32_t m_rows, uint32_t k_dim) {
    __shared__ uint4 s_row[1280]; // 20,480 B
    __shared__ float s_red[8];

    uint32_t row = blockIdx.x;
    uint32_t tid = threadIdx.x;
    uint32_t k_u4 = k_dim >> 3u;
    uint2* d2 = reinterpret_cast<uint2*>(x_fp8 + static_cast<uint64_t>(row) * k_dim);
    if (row >= m_rows) {
        uint2 z = make_uint2(0u, 0u);
        for (uint32_t i = tid; i < k_u4; i += 256u) {
            d2[i] = z;
        }
        if (tid == 0u) {
            a_scale[row] = 0.0f;
        }
        return;
    }
    const uint4* s4 = reinterpret_cast<const uint4*>(x_bf16 + static_cast<uint64_t>(row) * k_dim);

    float amax = 0.0f;
    if (k_u4 <= 1280u) {
        for (uint32_t i = tid; i < k_u4; i += 256u) {
            uint4 v = s4[i];
            s_row[i] = v;
            amax = fmaxf(amax, max_abs_bf16x8_u4(v));
        }
        amax = block_reduce_max_256(amax, s_red);
        float sc = (amax > 0.0f) ? (amax * (1.0f / 448.0f)) : 0.0f;
        float inv = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
        if (tid == 0u) {
            a_scale[row] = sc;
        }
        for (uint32_t i = tid; i < k_u4; i += 256u) {
            d2[i] = bf16x8_u4_to_fp8x8_u2(s_row[i], inv);
        }
    } else {
        for (uint32_t i = tid; i < k_u4; i += 256u) {
            amax = fmaxf(amax, max_abs_bf16x8_u4(s4[i]));
        }
        amax = block_reduce_max_256(amax, s_red);
        float sc = (amax > 0.0f) ? (amax * (1.0f / 448.0f)) : 0.0f;
        float inv = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
        if (tid == 0u) {
            a_scale[row] = sc;
        }
        for (uint32_t i = tid; i < k_u4; i += 256u) {
            d2[i] = bf16x8_u4_to_fp8x8_u2(s4[i], inv);
        }
    }
}

// In-place `c[m, n] = bf16(float(c[m, n]) * a_scale[m] * w_scale[n])` epilogue for per-row/per-token FP8 prefill GEMM.
// Grid: (ceil_div(M * (N / 8), 256), 1, 1), Block: (256, 1, 1). Requires `N % 8 == 0`.
__global__ void bf16_mul_row_col_scale(__nv_bfloat16* __restrict__ c, const float* __restrict__ a_scale,
                                       const float* __restrict__ w_scale, uint32_t m_rows, uint32_t n_cols) {
    uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t n8 = n_cols >> 3u;
    uint32_t total8 = m_rows * n8;
    if (idx >= total8) {
        return;
    }
    uint32_t m = idx / n8;
    uint32_t c8 = idx - m * n8;
    float sa = __ldg(a_scale + m);
    const float4* ws4 = reinterpret_cast<const float4*>(w_scale);
    float4 w0 = __ldg(ws4 + c8 * 2u);
    float4 w1 = __ldg(ws4 + c8 * 2u + 1u);
    uint4* c4 = reinterpret_cast<uint4*>(c);
    uint4 cv = c4[idx];
    float2 f0 = u32_to_bf16x2_f32(cv.x);
    float2 f1 = u32_to_bf16x2_f32(cv.y);
    float2 f2 = u32_to_bf16x2_f32(cv.z);
    float2 f3 = u32_to_bf16x2_f32(cv.w);
    uint4 out;
    out.x = f32x2_to_bf16x2_u32(f0.x * sa * w0.x, f0.y * sa * w0.y);
    out.y = f32x2_to_bf16x2_u32(f1.x * sa * w0.z, f1.y * sa * w0.w);
    out.z = f32x2_to_bf16x2_u32(f2.x * sa * w1.x, f2.y * sa * w1.y);
    out.w = f32x2_to_bf16x2_u32(f3.x * sa * w1.z, f3.y * sa * w1.w);
    c4[idx] = out;
}

// 512B-coalesced W8A16 FP8 E4M3FN Tensor Core MMA GEMM (`M = 1..8`, `K % 512 == 0`, BF16 output): 16 rows/CTA.
// Grid: (ceil_div(N, 16), 1, 1), Block: (256, 1, 1).
__global__ void __launch_bounds__(256, 4)
    gemm_bf16_fp8_m8_tn(const __nv_bfloat16* __restrict__ x, const uint8_t* __restrict__ w_fp8,
                        const float* __restrict__ w_scale, __nv_bfloat16* __restrict__ out, uint32_t tokens,
                        uint32_t n_rows, uint32_t k_dim) {
    gemm_bf16_fp8_m8_mma_impl<false>(x, w_fp8, w_scale, out, tokens, n_rows, k_dim);
}

// 512B-coalesced W8A16 FP8 E4M3FN Tensor Core MMA GEMM (`M = 1..8`, `K % 512 == 0`, FP32 output): 16 rows/CTA.
// Grid: (ceil_div(N, 16), 1, 1), Block: (256, 1, 1).
__global__ void __launch_bounds__(256, 4)
    gemm_bf16_fp8_m8_tn_f32(const __nv_bfloat16* __restrict__ x, const uint8_t* __restrict__ w_fp8,
                            const float* __restrict__ w_scale, float* __restrict__ out, uint32_t tokens,
                            uint32_t n_rows, uint32_t k_dim) {
    gemm_bf16_fp8_m8_mma_impl<true>(x, w_fp8, w_scale, out, tokens, n_rows, k_dim);
}

// Fused per-row FP8 E4M3FN gate_up [tokens, K] @ [2*inter, K]^T + silu(gate)*up (`M = 1..8`, `K % 512 == 0`).
// 8 (gate, up) pairs = 16 rows/CTA packed into ONE `m16n8k16` MMA (rows 0..7 = gate, rows 8..15 = up), 16 KiB SMEM.
// Grid: (ceil_div(inter, 8), 1, 1), Block: (256, 1, 1).
__global__ void __launch_bounds__(256, 4)
    gemm_bf16_fp8_m8_silu_mul(const __nv_bfloat16* __restrict__ x, const uint8_t* __restrict__ w_fp8,
                              const float* __restrict__ w_scale, __nv_bfloat16* __restrict__ out, uint32_t tokens,
                              uint32_t inter, uint32_t k_dim) {
    __shared__ alignas(16) union {
        struct {
            uint4 w[16][32]; // 8,192 B (rows 0..7 = gate, rows 8..15 = up)
            uint4 x[8][64];  // 8,192 B
        } st;
        float red[8][8][16]; // 4,096 B (r 0..7 = gate, r 8..15 = up)
    } s_u;

    if (tokens == 0u || tokens > 8u) {
        return;
    }
    uint32_t tid = threadIdx.x;
    uint32_t warp = tid >> 5u;
    uint32_t lane = tid & 31u;
    uint32_t g = lane >> 2u;
    uint32_t t = lane & 3u;

    uint32_t d_base = blockIdx.x * 8u;
    uint32_t ld_r0 = warp * 2u;
    uint32_t ld_r1 = ld_r0 + 1u;
    uint32_t src_r0 = (ld_r0 < 8u) ? (d_base + ld_r0) : (inter + d_base + (ld_r0 - 8u));
    uint32_t src_r1 = (ld_r1 < 8u) ? (d_base + ld_r1) : (inter + d_base + (ld_r1 - 8u));
    bool ld_r0_ok = (d_base + (ld_r0 & 7u) < inter);
    bool ld_r1_ok = (d_base + (ld_r1 & 7u) < inter);
    bool ld_x_ok = (warp < tokens);

    uint32_t k_blocks = k_dim >> 9u;
    uint64_t k_u4_w = static_cast<uint64_t>(k_dim) >> 4u;
    uint64_t k_u4_x = static_cast<uint64_t>(k_dim) >> 3u;
    const uint4* w_ld0 = reinterpret_cast<const uint4*>(w_fp8) + static_cast<uint64_t>(src_r0) * k_u4_w;
    const uint4* w_ld1 = reinterpret_cast<const uint4*>(w_fp8) + static_cast<uint64_t>(src_r1) * k_u4_w;
    const uint4* x_ld = reinterpret_cast<const uint4*>(x) + static_cast<uint64_t>(warp) * k_u4_x;

    uint32_t sw_col = warp * 4u + t;
    uint32_t sx_col = warp * 8u + t * 2u;
    uint32_t sw_w0_c = lane ^ ((ld_r0 & 1u) << 2u);
    uint32_t sw_w1_c = lane ^ ((ld_r1 & 1u) << 2u);
    uint32_t sx_x0_c = (lane * 2u) ^ (warp & 1u);
    uint32_t sx_x1_c = (lane * 2u + 1u) ^ (warp & 1u);
    uint32_t g_w_swiz = (g & 1u) << 2u;
    uint32_t g_x_swiz = g & 1u;

    const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);
    uint4 w0_cur = ld_r0_ok ? ld_cs_u4(w_ld0 + lane) : z4;
    uint4 w1_cur = ld_r1_ok ? ld_cs_u4(w_ld1 + lane) : z4;
    uint4 x0_cur = ld_x_ok ? __ldg(x_ld + lane * 2u) : z4;
    uint4 x1_cur = ld_x_ok ? __ldg(x_ld + lane * 2u + 1u) : z4;

    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;

#pragma unroll 1
    for (uint32_t kb = 0u; kb < k_blocks; ++kb) {
        s_u.st.w[ld_r0][sw_w0_c] = w0_cur;
        s_u.st.w[ld_r1][sw_w1_c] = w1_cur;
        s_u.st.x[warp][sx_x0_c] = x0_cur;
        s_u.st.x[warp][sx_x1_c] = x1_cur;
        __syncthreads();

        uint4 w0_nxt = z4, w1_nxt = z4, x0_nxt = z4, x1_nxt = z4;
        if (kb + 1u < k_blocks) {
            uint64_t n_w_off = static_cast<uint64_t>(kb + 1u) * 32u + lane;
            uint64_t n_x_off = static_cast<uint64_t>(kb + 1u) * 64u + lane * 2u;
            if (ld_r0_ok) {
                w0_nxt = ld_cs_u4(w_ld0 + n_w_off);
            }
            if (ld_r1_ok) {
                w1_nxt = ld_cs_u4(w_ld1 + n_w_off);
            }
            if (ld_x_ok) {
                x0_nxt = __ldg(x_ld + n_x_off);
                x1_nxt = __ldg(x_ld + n_x_off + 1u);
            }
        }

        uint4 mw0 = s_u.st.w[g][sw_col ^ g_w_swiz];
        uint4 mw1 = s_u.st.w[g + 8u][sw_col ^ g_w_swiz];
        uint4 mx_lo = s_u.st.x[g][sx_col ^ g_x_swiz];
        uint4 mx_hi = s_u.st.x[g][(sx_col + 1u) ^ g_x_swiz];
        mma_fp8_bf16_k64_acc(d0, d1, d2, d3, mw0, mw1, mx_lo, mx_hi);

        w0_cur = w0_nxt;
        w1_cur = w1_nxt;
        x0_cur = x0_nxt;
        x1_cur = x1_nxt;
        __syncthreads();
    }

    uint32_t tok0 = t * 2u;
    s_u.red[warp][tok0][g] = d0;
    s_u.red[warp][tok0 + 1u][g] = d1;
    s_u.red[warp][tok0][g + 8u] = d2;
    s_u.red[warp][tok0 + 1u][g + 8u] = d3;
    __syncthreads();

    if (tid < tokens * 8u) {
        uint32_t tok = tid >> 3u;
        uint32_t r = tid & 7u;
        if (d_base + r < inter) {
            float g0 = (s_u.red[0][tok][r] + s_u.red[1][tok][r]) + (s_u.red[2][tok][r] + s_u.red[3][tok][r]);
            float g1 = (s_u.red[4][tok][r] + s_u.red[5][tok][r]) + (s_u.red[6][tok][r] + s_u.red[7][tok][r]);
            float u0 = (s_u.red[0][tok][r + 8u] + s_u.red[1][tok][r + 8u]) +
                       (s_u.red[2][tok][r + 8u] + s_u.red[3][tok][r + 8u]);
            float u1 = (s_u.red[4][tok][r + 8u] + s_u.red[5][tok][r + 8u]) +
                       (s_u.red[6][tok][r + 8u] + s_u.red[7][tok][r + 8u]);
            float gb = __bfloat162float(__float2bfloat16((g0 + g1) * __ldg(w_scale + d_base + r)));
            float ub = __bfloat162float(__float2bfloat16((u0 + u1) * __ldg(w_scale + inter + d_base + r)));
            out[static_cast<uint64_t>(tok) * inter + d_base + r] = __float2bfloat16(silu_dev(gb) * ub);
        }
    }
}

// Fused FP8 attention output projection [tokens, 4096] @ [2048, 4096]^T + 4-stream HyperConnection residual combine.
// Grid: (256, 1, 1), Block: (256, 1, 1).
__global__ void out_proj_hc_combine_fp8(const __nv_bfloat16* __restrict__ x, const uint8_t* __restrict__ w_fp8,
                                        const float* __restrict__ w_scale, __nv_bfloat16* __restrict__ h_streams,
                                        const float* __restrict__ inj_w, uint32_t tokens) {
    gemm_bf16_fp8_m8_impl<false, true>(x, w_fp8, w_scale, h_streams, inj_w, tokens, QWEN4_HIDDEN_SIZE, 4096u);
}

// Startup `derive: true` 1-pass UVA quantizer: block-128 BF16 [N, K] (`ram_pool`) -> INT8 [N, K] + F32 scale [K/128,
// N]. Coalesced [K/128, N] scale layout gives 32/32 B/sector L2 reads in both decode W8A16 and prefill INT8 MMA.
// Grid: (1024, 1, 1) grid-stride over 128-element groups (8 warps/CTA), Block: (256, 1, 1). Requires `K % 128 == 0`.
__global__ void derive_bf16_to_q8b128(const __nv_bfloat16* __restrict__ src, int8_t* __restrict__ dst_q8,
                                      __nv_bfloat16* __restrict__ dst_scale, uint32_t n_rows, uint32_t k_dim) {
    uint32_t tid = threadIdx.x;
    uint32_t warp = tid >> 5u;
    uint32_t lane = tid & 31u;
    uint32_t num_g = k_dim >> 7u;
    uint64_t total_g = static_cast<uint64_t>(n_rows) * static_cast<uint64_t>(num_g);
    uint64_t stride = static_cast<uint64_t>(gridDim.x) * 8u;
    const uint2* s2 = reinterpret_cast<const uint2*>(src);
    uint32_t* d4 = reinterpret_cast<uint32_t*>(dst_q8);

    for (uint64_t g = static_cast<uint64_t>(blockIdx.x) * 8u + warp; g < total_g; g += stride) {
        uint2 raw = s2[g * 32u + lane];
        float2 f01 = u32_to_bf16x2_f32(raw.x);
        float2 f23 = u32_to_bf16x2_f32(raw.y);
        float amax = fmaxf(fmaxf(fabsf(f01.x), fabsf(f01.y)), fmaxf(fabsf(f23.x), fabsf(f23.y)));
        amax = warp_reduce_max_all(amax);
        float sc_raw = (amax > 0.0f) ? (amax * (1.0f / 127.0f)) : 0.0f;
        __nv_bfloat16 sc_bf = __float2bfloat16(sc_raw);
        float sc = __bfloat162float(sc_bf);
        float inv = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
        if (lane == 0u) {
            uint64_t row = g / num_g;
            uint64_t kg = g - row * num_g;
            dst_scale[kg * n_rows + row] = sc_bf;
        }
        d4[g * 32u + lane] = quant_f32x4_to_i8x4(f01.x, f01.y, f23.x, f23.y, inv);
    }
}

// Chunk-invariant per-token, per-128-K-group dynamic BF16 [M, K] -> INT8 [M, K] + coalesced F32 scale [K/128, M].
// Grid: (M, 1, 1), Block: (256, 1, 1). Requires `K % 128 == 0`.
__global__ void quant_bf16_to_q8b128(const __nv_bfloat16* __restrict__ x_bf16, int8_t* __restrict__ x_q8,
                                     float* __restrict__ a_scale, uint32_t m_rows, uint32_t k_dim) {
    uint32_t row = blockIdx.x;
    if (row >= m_rows) {
        return;
    }
    uint32_t tid = threadIdx.x;
    uint32_t warp = tid >> 5u;
    uint32_t lane = tid & 31u;
    uint32_t num_g = k_dim >> 7u;
    const uint2* s2 = reinterpret_cast<const uint2*>(x_bf16 + static_cast<uint64_t>(row) * k_dim);
    uint32_t* d4 = reinterpret_cast<uint32_t*>(x_q8 + static_cast<uint64_t>(row) * k_dim);

    for (uint32_t g = warp; g < num_g; g += 8u) {
        uint2 raw = s2[g * 32u + lane];
        float2 f01 = u32_to_bf16x2_f32(raw.x);
        float2 f23 = u32_to_bf16x2_f32(raw.y);
        float amax = fmaxf(fmaxf(fabsf(f01.x), fabsf(f01.y)), fmaxf(fabsf(f23.x), fabsf(f23.y)));
        amax = warp_reduce_max_all(amax);
        float sc = (amax > 0.0f) ? (amax * (1.0f / 127.0f)) : 0.0f;
        float inv = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
        if (lane == 0u) {
            a_scale[static_cast<uint64_t>(g) * m_rows + row] = sc;
        }
        d4[g * 32u + lane] = quant_f32x4_to_i8x4(f01.x, f01.y, f23.x, f23.y, inv);
    }
}

// Zero-SMEM, zero-barrier M=1 streaming Q8_0 b128 GEMV (`tokens == 1`, `K % 512 == 0`, BF16 output).
// 2 rows/warp (reuses L1 `x0/x1` across 2 rows, 2x 512B `ld.global.cs.L2::256B` in flight!), 8 rows/CTA.
// Grid: (ceil_div(N, 8), 1, 1), Block: (128, 1, 1).
__global__ void __launch_bounds__(128, 6)
    gemm_bf16_q8b128_m1_tn(const __nv_bfloat16* __restrict__ x, const int8_t* __restrict__ w_q8,
                           const __nv_bfloat16* __restrict__ w_scale, __nv_bfloat16* __restrict__ out, uint32_t tokens,
                           uint32_t n_rows, uint32_t k_dim) {
    (void)tokens;
    uint32_t warp = threadIdx.x >> 5u;
    uint32_t lane = threadIdx.x & 31u;
    uint32_t r0 = blockIdx.x * 8u + warp * 2u;
    uint32_t r1 = r0 + 1u;
    if (r0 >= n_rows) {
        return;
    }
    bool r1_ok = (r1 < n_rows);

    uint32_t k_blocks = k_dim >> 9u;
    uint64_t k_u4_w = static_cast<uint64_t>(k_dim) >> 4u;
    const uint4* w_row0 = reinterpret_cast<const uint4*>(w_q8) + static_cast<uint64_t>(r0) * k_u4_w;
    const uint4* w_row1 = reinterpret_cast<const uint4*>(w_q8) + static_cast<uint64_t>(r1) * k_u4_w;
    const uint4* x4 = reinterpret_cast<const uint4*>(x);
    uint32_t kg_lane = lane >> 3u;
    const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);

    uint4 w0_cur = ld_cs_256b_u4(w_row0 + lane);
    uint4 w1_cur = r1_ok ? ld_cs_256b_u4(w_row1 + lane) : z4;
    float sc0_cur = __bfloat162float(__ldg(w_scale + static_cast<uint64_t>(kg_lane) * n_rows + r0));
    float sc1_cur = r1_ok ? __bfloat162float(__ldg(w_scale + static_cast<uint64_t>(kg_lane) * n_rows + r1)) : 0.0f;
    float acc0 = 0.0f;
    float acc1 = 0.0f;

#pragma unroll 1
    for (uint32_t kb = 0u; kb < k_blocks; ++kb) {
        uint4 w0_nxt = z4, w1_nxt = z4;
        float sc0_nxt = 0.0f, sc1_nxt = 0.0f;
        if (kb + 1u < k_blocks) {
            uint64_t nw = static_cast<uint64_t>(kb + 1u) * 32u + lane;
            uint64_t nk = static_cast<uint64_t>((kb + 1u) * 4u + kg_lane) * n_rows;
            w0_nxt = ld_cs_256b_u4(w_row0 + nw);
            sc0_nxt = __bfloat162float(__ldg(w_scale + nk + r0));
            if (r1_ok) {
                w1_nxt = ld_cs_256b_u4(w_row1 + nw);
                sc1_nxt = __bfloat162float(__ldg(w_scale + nk + r1));
            }
        }
        uint64_t x_off = static_cast<uint64_t>(kb) * 64u + lane * 2u;
        uint4 x0 = __ldg(x4 + x_off);
        uint4 x1 = __ldg(x4 + x_off + 1u);
        acc0 = fmaf(dot_i8x16_bf16x16(w0_cur, x0, x1), sc0_cur, acc0);
        acc1 = fmaf(dot_i8x16_bf16x16(w1_cur, x0, x1), sc1_cur, acc1);
        w0_cur = w0_nxt;
        w1_cur = w1_nxt;
        sc0_cur = sc0_nxt;
        sc1_cur = sc1_nxt;
    }

    acc0 = warp_reduce_sum(acc0);
    acc1 = warp_reduce_sum(acc1);
    if (lane == 0u) {
        out[r0] = __float2bfloat16(acc0);
        if (r1_ok) {
            out[r1] = __float2bfloat16(acc1);
        }
    }
}

// High-occupancy zero-SMEM, zero-barrier M=1 streaming Q8_0 b128 GEMV (`1` row/warp, <=48 regs -> 10 CTAs/SM = 83%
// occ!). Eliminates the 1.26-wave tail on N=10304 (2576 CTAs / 1280 per wave = 2.01 waves!) with 2-ahead evict_first
// prefetch. Grid: (ceil_div(N, 4), 1, 1), Block: (128, 1, 1).
__global__ void __launch_bounds__(128, 10)
    gemm_bf16_q8b128_m1_tn_r1(const __nv_bfloat16* __restrict__ x, const int8_t* __restrict__ w_q8,
                              const __nv_bfloat16* __restrict__ w_scale, __nv_bfloat16* __restrict__ out,
                              uint32_t tokens, uint32_t n_rows, uint32_t k_dim) {
    (void)tokens;
    uint32_t warp = threadIdx.x >> 5u;
    uint32_t lane = threadIdx.x & 31u;
    uint32_t row = blockIdx.x * 4u + warp;
    if (row >= n_rows) {
        return;
    }

    uint32_t k_blocks = k_dim >> 9u;
    uint64_t k_u4_w = static_cast<uint64_t>(k_dim) >> 4u;
    const uint4* w_row = reinterpret_cast<const uint4*>(w_q8) + static_cast<uint64_t>(row) * k_u4_w;
    const uint4* x4 = reinterpret_cast<const uint4*>(x);
    uint32_t kg_lane = lane >> 3u;
    const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);

    uint4 w_cur = ld_cs_256b_u4(w_row + lane);
    float sc_cur = __bfloat162float(__ldg(w_scale + static_cast<uint64_t>(kg_lane) * n_rows + row));
    float acc = 0.0f;

#pragma unroll 1
    for (uint32_t kb = 0u; kb < k_blocks; ++kb) {
        uint4 w_nxt = z4;
        float sc_nxt = 0.0f;
        if (kb + 1u < k_blocks) {
            w_nxt = ld_cs_256b_u4(w_row + static_cast<uint64_t>(kb + 1u) * 32u + lane);
            sc_nxt = __bfloat162float(__ldg(w_scale + static_cast<uint64_t>((kb + 1u) * 4u + kg_lane) * n_rows + row));
        }
        uint64_t x_off = static_cast<uint64_t>(kb) * 64u + lane * 2u;
        uint4 x0 = __ldg(x4 + x_off);
        uint4 x1 = __ldg(x4 + x_off + 1u);
        acc = fmaf(dot_i8x16_bf16x16(w_cur, x0, x1), sc_cur, acc);
        w_cur = w_nxt;
        sc_cur = sc_nxt;
    }

    acc = warp_reduce_sum(acc);
    if (lane == 0u) {
        out[row] = __float2bfloat16(acc);
    }
}

// High-occupancy zero-SMEM, zero-barrier M=1 streaming Q8_0 b128 LM-head GEMV (FP32 output, 1 row/warp, <=48 regs!).
// Eliminates SMEM + 8 barriers + 7/8 wasted MMA rows on `M=1` `w.lm_head` (`248320 x 2048` Q8_0).
// Grid: (ceil_div(N, 4), 1, 1), Block: (128, 1, 1).
__global__ void __launch_bounds__(128, 10)
    gemm_bf16_q8b128_m1_tn_f32(const __nv_bfloat16* __restrict__ x, const int8_t* __restrict__ w_q8,
                               const __nv_bfloat16* __restrict__ w_scale, float* __restrict__ out, uint32_t tokens,
                               uint32_t n_rows, uint32_t k_dim) {
    (void)tokens;
    uint32_t warp = threadIdx.x >> 5u;
    uint32_t lane = threadIdx.x & 31u;
    uint32_t row = blockIdx.x * 4u + warp;
    if (row >= n_rows) {
        return;
    }

    uint32_t k_blocks = k_dim >> 9u;
    uint64_t k_u4_w = static_cast<uint64_t>(k_dim) >> 4u;
    const uint4* w_row = reinterpret_cast<const uint4*>(w_q8) + static_cast<uint64_t>(row) * k_u4_w;
    const uint4* x4 = reinterpret_cast<const uint4*>(x);
    uint32_t kg_lane = lane >> 3u;
    const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);

    uint4 w_cur = ld_cs_256b_u4(w_row + lane);
    float sc_cur = __bfloat162float(__ldg(w_scale + static_cast<uint64_t>(kg_lane) * n_rows + row));
    float acc = 0.0f;

#pragma unroll 1
    for (uint32_t kb = 0u; kb < k_blocks; ++kb) {
        uint4 w_nxt = z4;
        float sc_nxt = 0.0f;
        if (kb + 1u < k_blocks) {
            w_nxt = ld_cs_256b_u4(w_row + static_cast<uint64_t>(kb + 1u) * 32u + lane);
            sc_nxt = __bfloat162float(__ldg(w_scale + static_cast<uint64_t>((kb + 1u) * 4u + kg_lane) * n_rows + row));
        }
        uint64_t x_off = static_cast<uint64_t>(kb) * 64u + lane * 2u;
        uint4 x0 = __ldg(x4 + x_off);
        uint4 x1 = __ldg(x4 + x_off + 1u);
        acc = fmaf(dot_i8x16_bf16x16(w_cur, x0, x1), sc_cur, acc);
        w_cur = w_nxt;
        sc_cur = sc_nxt;
    }

    acc = warp_reduce_sum(acc);
    if (lane == 0u) {
        out[row] = acc;
    }
}

// High-occupancy M=1 streaming Q8_0 b128 shared-MoE gate_up + silu(gate)*up (`tokens == 1`, `K % 2048 == 0`).
// 1 (gate, up) pair per CTA, 8 warps/CTA (4 warps gate + 4 warps up -> 512 CTAs = 4 CTAs/SM = 66.7% occ, 1.0 wave!).
// Grid: (inter, 1, 1), Block: (256, 1, 1).
__global__ void __launch_bounds__(256, 4)
    gemm_bf16_q8b128_m1_silu_mul(const __nv_bfloat16* __restrict__ x, const int8_t* __restrict__ w_q8,
                                 const __nv_bfloat16* __restrict__ w_scale, __nv_bfloat16* __restrict__ out,
                                 uint32_t tokens, uint32_t inter, uint32_t k_dim) {
    (void)tokens;
    __shared__ float s_red[8];

    uint32_t d = blockIdx.x;
    if (d >= inter) {
        return;
    }
    uint32_t warp = threadIdx.x >> 5u; // 0..3 = gate quarters; 4..7 = up quarters
    uint32_t lane = threadIdx.x & 31u;
    uint32_t is_up = warp >> 2u; // 0 = gate, 1 = up
    uint32_t k_qtr = warp & 3u;  // 0..3
    uint32_t row = is_up * inter + d;
    uint32_t n_total = inter * 2u;

    uint32_t qtr_blocks = k_dim >> 11u; // K=2048 -> 1 block of 512 per warp!
    uint32_t kb0 = k_qtr * qtr_blocks;
    uint64_t k_u4_w = static_cast<uint64_t>(k_dim) >> 4u;
    const uint4* w_row = reinterpret_cast<const uint4*>(w_q8) + static_cast<uint64_t>(row) * k_u4_w;
    const uint4* x4 = reinterpret_cast<const uint4*>(x);
    uint32_t kg_lane = lane >> 3u;

    float acc = 0.0f;
    for (uint32_t i = 0u; i < qtr_blocks; ++i) {
        uint32_t kb = kb0 + i;
        uint4 w_cur = ld_cs_256b_u4(w_row + static_cast<uint64_t>(kb) * 32u + lane);
        float sc_cur = __bfloat162float(__ldg(w_scale + static_cast<uint64_t>(kb * 4u + kg_lane) * n_total + row));
        uint64_t x_off = static_cast<uint64_t>(kb) * 64u + lane * 2u;
        uint4 x0 = __ldg(x4 + x_off);
        uint4 x1 = __ldg(x4 + x_off + 1u);
        acc = fmaf(dot_i8x16_bf16x16(w_cur, x0, x1), sc_cur, acc);
    }

    acc = warp_reduce_sum(acc);
    if (lane == 0u) {
        s_red[warp] = acc;
    }
    __syncthreads();
    if (threadIdx.x == 0u) {
        float gb = __bfloat162float(__float2bfloat16((s_red[0] + s_red[1]) + (s_red[2] + s_red[3])));
        float ub = __bfloat162float(__float2bfloat16((s_red[4] + s_red[5]) + (s_red[6] + s_red[7])));
        out[d] = __float2bfloat16(silu_dev(gb) * ub);
    }
}

// W8A16 BF16 Tensor Core MMA Q8_0 block-128 GEMM (`M = 1..8`, `K % 128 == 0`, BF16 output).
// 512B-coalesced W8A16 BF16 Tensor Core MMA Q8_0 block-128 GEMM (`M = 1..8`, `K % 512 == 0`, BF16 output).
// Grid: (ceil_div(N, 16), 1, 1), Block: (256, 1, 1).
__global__ void __launch_bounds__(256, 4)
    gemm_bf16_q8b128_m8_tn(const __nv_bfloat16* __restrict__ x, const int8_t* __restrict__ w_q8,
                           const __nv_bfloat16* __restrict__ w_scale, __nv_bfloat16* __restrict__ out, uint32_t tokens,
                           uint32_t n_rows, uint32_t k_dim) {
    gemm_bf16_q8b128_m8_mma_impl<false>(x, w_q8, w_scale, out, tokens, n_rows, k_dim);
}

// 512B-coalesced W8A16 BF16 Tensor Core MMA Q8_0 block-128 GEMM (`M = 1..8`, `K % 512 == 0`, FP32 output — `lm_head`).
// Grid: (ceil_div(N, 16), 1, 1), Block: (256, 1, 1).
__global__ void __launch_bounds__(256, 4)
    gemm_bf16_q8b128_m8_tn_f32(const __nv_bfloat16* __restrict__ x, const int8_t* __restrict__ w_q8,
                               const __nv_bfloat16* __restrict__ w_scale, float* __restrict__ out, uint32_t tokens,
                               uint32_t n_rows, uint32_t k_dim) {
    gemm_bf16_q8b128_m8_mma_impl<true>(x, w_q8, w_scale, out, tokens, n_rows, k_dim);
}

// Zero-extra-VRAM DFlash2 draft-vocabulary head: evaluates `n_bpe` (multiple of 16) leading BPE rows
// `[0..n_bpe)` + `special_cnt` special rows `[special_base..special_base+special_cnt)` directly from
// full `w.lm_head` (`scale_stride = 248320`) into contiguous `[tokens, n_bpe + special_cnt]` FP32 logits.
// Grid: (ceil_div(n_bpe + special_cnt, 16), 1, 1), Block: (256, 1, 1).
__global__ void __launch_bounds__(256, 4)
    gemm_bf16_q8b128_m8_draft_head_f32(const __nv_bfloat16* __restrict__ x, const int8_t* __restrict__ w_q8,
                                       const __nv_bfloat16* __restrict__ w_scale, float* __restrict__ out,
                                       uint32_t tokens, uint32_t n_bpe, uint32_t special_base, uint32_t special_cnt,
                                       uint32_t full_vocab, uint32_t k_dim) {
    gemm_bf16_q8b128_m8_mma_impl<true, true>(x, w_q8, w_scale, out, tokens, n_bpe + special_cnt, k_dim, full_vocab,
                                             n_bpe, special_base);
}

// Fused Q8_0 block-128 shared-MoE gate_up [tokens, K] @ [2*inter, K]^T + silu(gate)*up (`M = 1..8`, `K % 512 == 0`).
// 4 (gate, up) pairs = 8 rows/CTA -> 128 CTAs light up ALL 128 SMs! 12 KiB SMEM, 1 weight load/warp, <=48 regs!
// Grid: (ceil_div(inter, 4), 1, 1), Block: (256, 1, 1).
__global__ void __launch_bounds__(256, 4)
    gemm_bf16_q8b128_m8_silu_mul(const __nv_bfloat16* __restrict__ x, const int8_t* __restrict__ w_q8,
                                 const __nv_bfloat16* __restrict__ w_scale, __nv_bfloat16* __restrict__ out,
                                 uint32_t tokens, uint32_t inter, uint32_t k_dim) {
    __shared__ alignas(16) union {
        struct {
            uint4 w[8][32]; // 4,096 B (rows 0..3 = gate, rows 4..7 = up)
            uint4 x[8][64]; // 8,192 B
        } st;
        float red[8][8][8]; // 2,048 B
    } s_u;

    if (tokens == 0u || tokens > 8u) {
        return;
    }
    uint32_t tid = threadIdx.x;
    uint32_t warp = tid >> 5u; // 0..7
    uint32_t lane = tid & 31u;
    uint32_t g = lane >> 2u; // 0..7 (0..3 gate, 4..7 up)
    uint32_t t = lane & 3u;

    uint32_t d_base = blockIdx.x * 4u;
    uint32_t n_total = inter * 2u;
    uint32_t src_r = (warp < 4u) ? (d_base + warp) : (inter + d_base + (warp - 4u));
    bool ld_r_ok = (d_base + (warp & 3u) < inter);
    bool ld_x_ok = (warp < tokens);

    uint32_t k_blocks = k_dim >> 9u;
    uint64_t k_u4_w = static_cast<uint64_t>(k_dim) >> 4u;
    uint64_t k_u4_x = static_cast<uint64_t>(k_dim) >> 3u;
    const uint4* w_ld = reinterpret_cast<const uint4*>(w_q8) + static_cast<uint64_t>(src_r) * k_u4_w;
    const uint4* x_ld = reinterpret_cast<const uint4*>(x) + static_cast<uint64_t>(warp) * k_u4_x;

    uint32_t mma_r = (g < 4u) ? (d_base + g) : (inter + d_base + (g - 4u));
    bool mma_ok = (d_base + (g & 3u) < inter);
    uint32_t w_grp_off = warp >> 1u;
    uint32_t sw_col = warp * 4u + t;
    uint32_t sx_col = warp * 8u + t * 2u;
    uint32_t sw_w_c = lane ^ ((warp & 1u) << 2u);
    uint32_t sx_x0_c = (lane * 2u) ^ (warp & 1u);
    uint32_t sx_x1_c = (lane * 2u + 1u) ^ (warp & 1u);
    uint32_t g_w_swiz = (g & 1u) << 2u;
    uint32_t g_x_swiz = g & 1u;

    const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);
    uint4 w_cur = ld_r_ok ? ld_cs_u4(w_ld + lane) : z4;
    uint4 x0_cur = ld_x_ok ? __ldg(x_ld + lane * 2u) : z4;
    uint4 x1_cur = ld_x_ok ? __ldg(x_ld + lane * 2u + 1u) : z4;
    float sc_cur =
        mma_ok ? __bfloat162float(__ldg(w_scale + static_cast<uint64_t>(w_grp_off) * n_total + mma_r)) : 0.0f;

    float acc0 = 0.0f, acc1 = 0.0f;

#pragma unroll 1
    for (uint32_t kb = 0u; kb < k_blocks; ++kb) {
        s_u.st.w[warp][sw_w_c] = w_cur;
        s_u.st.x[warp][sx_x0_c] = x0_cur;
        s_u.st.x[warp][sx_x1_c] = x1_cur;
        __syncthreads();

        uint4 w_nxt = z4, x0_nxt = z4, x1_nxt = z4;
        float sc_nxt = 0.0f;
        if (kb + 1u < k_blocks) {
            uint64_t n_w_off = static_cast<uint64_t>(kb + 1u) * 32u + lane;
            uint64_t n_x_off = static_cast<uint64_t>(kb + 1u) * 64u + lane * 2u;
            uint64_t n_kg = static_cast<uint64_t>(kb + 1u) * 4u + w_grp_off;
            if (ld_r_ok) {
                w_nxt = ld_cs_u4(w_ld + n_w_off);
            }
            if (ld_x_ok) {
                x0_nxt = __ldg(x_ld + n_x_off);
                x1_nxt = __ldg(x_ld + n_x_off + 1u);
            }
            if (mma_ok) {
                sc_nxt = __bfloat162float(__ldg(w_scale + n_kg * n_total + mma_r));
            }
        }

        uint4 mw0 = s_u.st.w[g][sw_col ^ g_w_swiz];
        uint4 mx_lo = s_u.st.x[g][sx_col ^ g_x_swiz];
        uint4 mx_hi = s_u.st.x[g][(sx_col + 1u) ^ g_x_swiz];

        float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
        mma_q8_bf16_k64_acc(d0, d1, d2, d3, mw0, z4, mx_lo, mx_hi);
        acc0 = fmaf(d0, sc_cur, acc0);
        acc1 = fmaf(d1, sc_cur, acc1);

        w_cur = w_nxt;
        x0_cur = x0_nxt;
        x1_cur = x1_nxt;
        sc_cur = sc_nxt;
        __syncthreads();
    }

    uint32_t tok0 = t * 2u;
    s_u.red[warp][tok0][g] = acc0;
    s_u.red[warp][tok0 + 1u][g] = acc1;
    __syncthreads();

    if (tid < tokens * 4u) {
        uint32_t tok = tid >> 2u;
        uint32_t r = tid & 3u;
        if (d_base + r < inter) {
            float g0 = (s_u.red[0][tok][r] + s_u.red[1][tok][r]) + (s_u.red[2][tok][r] + s_u.red[3][tok][r]);
            float g1 = (s_u.red[4][tok][r] + s_u.red[5][tok][r]) + (s_u.red[6][tok][r] + s_u.red[7][tok][r]);
            float u0 = (s_u.red[0][tok][r + 4u] + s_u.red[1][tok][r + 4u]) +
                       (s_u.red[2][tok][r + 4u] + s_u.red[3][tok][r + 4u]);
            float u1 = (s_u.red[4][tok][r + 4u] + s_u.red[5][tok][r + 4u]) +
                       (s_u.red[6][tok][r + 4u] + s_u.red[7][tok][r + 4u]);
            float gb = __bfloat162float(__float2bfloat16(g0 + g1));
            float ub = __bfloat162float(__float2bfloat16(u0 + u1));
            out[static_cast<uint64_t>(tok) * inter + d_base + r] = __float2bfloat16(silu_dev(gb) * ub);
        }
    }
}

// Zero-SMEM, zero-barrier M=1 Q8_0 b128 attention out_proj [1, 4096] @ [2048, 4096]^T + 4-stream HC combine.
// 1 row/warp x 4 rows/CTA -> 512 CTAs = 4 CTAs/SM, 0 B SMEM, 0 barriers, 2-ahead cs.L2::256B weight prefetch!
// Grid: (512, 1, 1), Block: (128, 1, 1).
__global__ void __launch_bounds__(128, 8)
    out_proj_hc_combine_q8b128_m1(const __nv_bfloat16* __restrict__ x, const int8_t* __restrict__ w_q8,
                                  const __nv_bfloat16* __restrict__ w_scale, __nv_bfloat16* __restrict__ h_streams,
                                  const float* __restrict__ inj_w) {
    uint32_t warp = threadIdx.x >> 5u;
    uint32_t lane = threadIdx.x & 31u;
    uint32_t row = blockIdx.x * 4u + warp;
    if (row >= QWEN4_HIDDEN_SIZE) {
        return;
    }

    const uint4* w_row = reinterpret_cast<const uint4*>(w_q8) + static_cast<uint64_t>(row) * 256u;
    const uint4* x4 = reinterpret_cast<const uint4*>(x);
    uint32_t kg_lane = lane >> 3u;
    const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);

    uint4 w0 = ld_cs_256b_u4(w_row + lane);
    __nv_bfloat16 sc0 = __ldg(w_scale + static_cast<uint64_t>(kg_lane) * QWEN4_HIDDEN_SIZE + row);
    uint4 w1 = ld_cs_256b_u4(w_row + 32u + lane);
    __nv_bfloat16 sc1 = __ldg(w_scale + static_cast<uint64_t>(4u + kg_lane) * QWEN4_HIDDEN_SIZE + row);

    float acc = 0.0f;
#pragma unroll 1
    for (uint32_t kb = 0u; kb < 8u; ++kb) {
        uint4 w_nxt = z4;
        __nv_bfloat16 sc_nxt = __ushort_as_bfloat16(0u);
        if (kb + 2u < 8u) {
            w_nxt = ld_cs_256b_u4(w_row + static_cast<uint64_t>(kb + 2u) * 32u + lane);
            sc_nxt = __ldg(w_scale + static_cast<uint64_t>((kb + 2u) * 4u + kg_lane) * QWEN4_HIDDEN_SIZE + row);
        }
        uint64_t x_off = static_cast<uint64_t>(kb) * 64u + lane * 2u;
        uint4 x0 = __ldg(x4 + x_off);
        uint4 x1 = __ldg(x4 + x_off + 1u);
        acc = fmaf(dot_i8x16_bf16x16(w0, x0, x1), __bfloat162float(sc0), acc);
        w0 = w1;
        sc0 = sc1;
        w1 = w_nxt;
        sc1 = sc_nxt;
    }

    acc = warp_reduce_sum(acc);
    float b = __bfloat162float(__float2bfloat16(__shfl_sync(0xFFFFFFFFu, acc, 0)));
    if (lane < QWEN4_HC_COUNT) {
        float w_inj = __ldg(inj_w + lane);
        uint64_t idx = static_cast<uint64_t>(lane) * QWEN4_HIDDEN_SIZE + row;
        h_streams[idx] = __float2bfloat16(__bfloat162float(h_streams[idx]) + w_inj * b);
    }
}

// Fused Q8_0 block-128 attention output projection [tokens, 4096] @ [2048, 4096]^T + 4-stream HC residual combine.
// 512B-coalesced full-warp `ld_cs_u4` -> 24 KiB XOR-swizzled SMEM -> 16-warp `m16n8k16` MMA (X as A, W as B, 8
// rows/CTA, 2 CTAs/SM x 16 warps = 66.7% occ + CTA barrier overlap!). Grid: (256, 1, 1), Block: (512, 1, 1).
__global__ void __launch_bounds__(512, 2)
    out_proj_hc_combine_q8b128(const __nv_bfloat16* __restrict__ x, const int8_t* __restrict__ w_q8,
                               const __nv_bfloat16* __restrict__ w_scale, __nv_bfloat16* __restrict__ h_streams,
                               const float* __restrict__ inj_w, uint32_t tokens) {
    __shared__ alignas(16) union {
        struct {
            uint4 w[8][64];  // 8,192 B (8 rows x 1024 int8, XOR-swizzled)
            uint4 x[8][128]; // 16,384 B (8 tokens x 1024 bf16, XOR-swizzled)
        } st;
        struct {
            float red[16][8][8]; // 4,096 B
            __nv_bfloat16 out[8][8];
        } ep;
    } s_u;

    if (tokens == 0u || tokens > 8u) {
        return;
    }
    uint32_t tid = threadIdx.x;
    uint32_t warp = tid >> 5u; // 0..15
    uint32_t lane = tid & 31u;
    uint32_t g = lane >> 2u;
    uint32_t t = lane & 3u;

    uint32_t row_base = blockIdx.x * 8u;
    uint32_t ld_row = warp >> 1u; // 0..7
    uint32_t ld_half = warp & 1u; // 0..1 (512B half of 1024B block)
    const uint4* w_ld = reinterpret_cast<const uint4*>(w_q8) + static_cast<uint64_t>(row_base + ld_row) * 256u;

    uint32_t x_tok = warp & 7u;
    uint32_t x_half = warp >> 3u; // 0..1 (512 bf16 = 64 uint4s per half)
    bool ld_x_ok = (x_tok < tokens);
    const uint4* x_ld = reinterpret_cast<const uint4*>(x) + static_cast<uint64_t>(x_tok) * 512u;

    uint32_t w_grp_off = warp >> 1u; // 0..7 (128-K scale group inside 1024-K block)
    uint32_t r_sc0 = row_base + t * 2u;
    uint32_t r_sc1 = r_sc0 + 1u;
    uint32_t sw_w_swiz = (ld_row & 1u) << 2u;
    uint32_t sx_x_swiz = x_tok & 1u;
    uint32_t g_w_swiz = (g & 1u) << 2u;
    uint32_t g_x_swiz = g & 1u;
    const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);

    uint4 w_cur = ld_cs_u4(w_ld + ld_half * 32u + lane);
    uint4 x0_cur = ld_x_ok ? __ldg(x_ld + x_half * 64u + lane * 2u) : z4;
    uint4 x1_cur = ld_x_ok ? __ldg(x_ld + x_half * 64u + lane * 2u + 1u) : z4;
    float sc0_cur = __bfloat162float(__ldg(w_scale + static_cast<uint64_t>(w_grp_off) * QWEN4_HIDDEN_SIZE + r_sc0));
    float sc1_cur = __bfloat162float(__ldg(w_scale + static_cast<uint64_t>(w_grp_off) * QWEN4_HIDDEN_SIZE + r_sc1));

    float acc0 = 0.0f, acc1 = 0.0f;

#pragma unroll
    for (uint32_t kb = 0u; kb < 4u; ++kb) {
        s_u.st.w[ld_row][(ld_half * 32u + lane) ^ sw_w_swiz] = w_cur;
        s_u.st.x[x_tok][(x_half * 64u + lane * 2u) ^ sx_x_swiz] = x0_cur;
        s_u.st.x[x_tok][(x_half * 64u + lane * 2u + 1u) ^ sx_x_swiz] = x1_cur;
        __syncthreads();

        uint4 w_nxt = z4, x0_nxt = z4, x1_nxt = z4;
        float sc0_nxt = 0.0f, sc1_nxt = 0.0f;
        if (kb + 1u < 4u) {
            w_nxt = ld_cs_u4(w_ld + (kb + 1u) * 64u + ld_half * 32u + lane);
            if (ld_x_ok) {
                uint64_t nx = static_cast<uint64_t>(kb + 1u) * 128u + x_half * 64u + lane * 2u;
                x0_nxt = __ldg(x_ld + nx);
                x1_nxt = __ldg(x_ld + nx + 1u);
            }
            uint64_t n_kg = static_cast<uint64_t>(kb + 1u) * 8u + w_grp_off;
            sc0_nxt = __bfloat162float(__ldg(w_scale + n_kg * QWEN4_HIDDEN_SIZE + r_sc0));
            sc1_nxt = __bfloat162float(__ldg(w_scale + n_kg * QWEN4_HIDDEN_SIZE + r_sc1));
        }

        uint4 mw = s_u.st.w[g][(warp * 4u + t) ^ g_w_swiz];
        uint32_t sx_c = warp * 8u + t * 2u;
        uint4 mx_lo = s_u.st.x[g][sx_c ^ g_x_swiz];
        uint4 mx_hi = s_u.st.x[g][(sx_c + 1u) ^ g_x_swiz];

        float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
        uint32_t b0, b1;
        unpack_i8x4_to_bf16x2_pair(mw.x, b0, b1);
        mma_m16n8k16_bf16_acc(d0, d1, d2, d3, mx_lo.x, 0u, mx_lo.y, 0u, b0, b1);
        unpack_i8x4_to_bf16x2_pair(mw.y, b0, b1);
        mma_m16n8k16_bf16_acc(d0, d1, d2, d3, mx_lo.z, 0u, mx_lo.w, 0u, b0, b1);
        unpack_i8x4_to_bf16x2_pair(mw.z, b0, b1);
        mma_m16n8k16_bf16_acc(d0, d1, d2, d3, mx_hi.x, 0u, mx_hi.y, 0u, b0, b1);
        unpack_i8x4_to_bf16x2_pair(mw.w, b0, b1);
        mma_m16n8k16_bf16_acc(d0, d1, d2, d3, mx_hi.z, 0u, mx_hi.w, 0u, b0, b1);

        acc0 = fmaf(d0, sc0_cur, acc0);
        acc1 = fmaf(d1, sc1_cur, acc1);

        w_cur = w_nxt;
        x0_cur = x0_nxt;
        x1_cur = x1_nxt;
        sc0_cur = sc0_nxt;
        sc1_cur = sc1_nxt;
        __syncthreads();
    }

    s_u.ep.red[warp][g][t * 2u] = acc0;
    s_u.ep.red[warp][g][t * 2u + 1u] = acc1;
    __syncthreads();

    if (tid < tokens * 8u) {
        uint32_t tok = tid >> 3u;
        uint32_t r = tid & 7u;
        float s0 = (s_u.ep.red[0][tok][r] + s_u.ep.red[1][tok][r]) + (s_u.ep.red[2][tok][r] + s_u.ep.red[3][tok][r]);
        float s1 = (s_u.ep.red[4][tok][r] + s_u.ep.red[5][tok][r]) + (s_u.ep.red[6][tok][r] + s_u.ep.red[7][tok][r]);
        float s2 = (s_u.ep.red[8][tok][r] + s_u.ep.red[9][tok][r]) + (s_u.ep.red[10][tok][r] + s_u.ep.red[11][tok][r]);
        float s3 =
            (s_u.ep.red[12][tok][r] + s_u.ep.red[13][tok][r]) + (s_u.ep.red[14][tok][r] + s_u.ep.red[15][tok][r]);
        s_u.ep.out[tok][r] = __float2bfloat16((s0 + s1) + (s2 + s3));
    }
    __syncthreads();

    if (tid < tokens * 32u) {
        uint32_t tok = tid >> 5u;
        uint32_t s = (tid >> 3u) & 3u;
        uint32_t r = tid & 7u;
        float w_inj = __ldg(inj_w + static_cast<uint64_t>(tok) * 4u + s);
        uint64_t hs_idx = static_cast<uint64_t>(tok) * 8192u + static_cast<uint64_t>(s) * 2048u + row_base + r;
        float h = __bfloat162float(h_streams[hs_idx]);
        float b = __bfloat162float(s_u.ep.out[tok][r]);
        h_streams[hs_idx] = __float2bfloat16(h + w_inj * b);
    }
}

__device__ __forceinline__ float fast_i2f_b128(int32_t c) {
    // Bit-exact IEEE-754 int32->float for |c| <= 128*127*127 = 2,064,512 < 2^22 via full-rate IADD3+FADD (0 XU I2F!).
    return __uint_as_float(0x4B400000u + static_cast<uint32_t>(c)) - 12582912.0f;
}

// Prefill block-128 INT8 Tensor Core GEMM (`mma.sync.aligned.m16n8k32.s32.s8.s8.s32`, 660 TOPS peak on sm_89!).
// Tile BM=64, BN=64, BK=128 (exactly 1 Q8_0 scale group), 4 warps (2x2), double-buffered XOR-swizzled SMEM (33 KiB).
// 100% chunk-invariant across all M >= 1 (`grid = [ceil_div(N, 64), ceil_div(M, 64), 1]`, `block = [128, 1, 1]`).
__global__ void __launch_bounds__(128, 2)
    gemm_q8b128_prefill_mma(const int8_t* __restrict__ a_q8, const float* __restrict__ a_scale,
                            const int8_t* __restrict__ b_q8, const __nv_bfloat16* __restrict__ b_scale,
                            __nv_bfloat16* __restrict__ c_out, uint32_t m_rows, uint32_t n_rows, uint32_t k_dim) {
    alignas(16) __shared__ uint4 s_a[2][64][8]; // 16 KiB (64 rows x 128 bytes)
    alignas(16) __shared__ uint4 s_b[2][64][8]; // 16 KiB (64 rows x 128 bytes)
    __shared__ float s_asc[2][64];
    __shared__ float s_bsc[2][64];

    uint32_t n_base = blockIdx.x * 64u;
    uint32_t m_base = blockIdx.y * 64u;
    if (m_base >= m_rows || n_base >= n_rows) {
        return;
    }

    uint32_t tid = threadIdx.x;
    uint32_t warp = tid >> 5u; // 0..3
    uint32_t lane = tid & 31u; // 0..31
    uint32_t wm = warp >> 1u;  // 0..1 (32 M-rows per warp)
    uint32_t wn = warp & 1u;   // 0..1 (32 N-cols per warp)
    uint32_t num_g = k_dim >> 7u;

    uint32_t cp_r0 = tid >> 3u; // 0..15
    uint32_t cp_c = tid & 7u;   // 0..7 (16B chunks in BK=128)

    auto issue_group = [&](uint32_t kg, uint32_t buf) {
        uint64_t k_off = static_cast<uint64_t>(kg) * 128u;
#pragma unroll
        for (uint32_t it = 0u; it < 4u; ++it) {
            uint32_t r = cp_r0 + it * 16u;
            uint32_t sc = cp_c ^ (r & 7u);
            uint32_t gm = m_base + r;
            if (gm < m_rows) {
                cp_async_cg_16(&s_a[buf][r][sc], a_q8 + static_cast<uint64_t>(gm) * k_dim + k_off + cp_c * 16u);
            } else {
                s_a[buf][r][sc] = make_uint4(0u, 0u, 0u, 0u);
            }
            uint32_t gn = n_base + r;
            if (gn < n_rows) {
                cp_async_cg_16(&s_b[buf][r][sc], b_q8 + static_cast<uint64_t>(gn) * k_dim + k_off + cp_c * 16u);
            } else {
                s_b[buf][r][sc] = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        if (tid < 64u) {
            uint32_t gm = m_base + tid;
            s_asc[buf][tid] = (gm < m_rows) ? __ldg(a_scale + static_cast<uint64_t>(kg) * m_rows + gm) : 0.0f;
        } else {
            uint32_t r = tid - 64u;
            uint32_t gn = n_base + r;
            s_bsc[buf][r] =
                (gn < n_rows) ? __bfloat162float(__ldg(b_scale + static_cast<uint64_t>(kg) * n_rows + gn)) : 0.0f;
        }
        cp_async_commit();
    };

    float acc[2][4][4];
#pragma unroll
    for (uint32_t mi = 0u; mi < 2u; ++mi) {
#pragma unroll
        for (uint32_t ni = 0u; ni < 4u; ++ni) {
            acc[mi][ni][0] = 0.0f;
            acc[mi][ni][1] = 0.0f;
            acc[mi][ni][2] = 0.0f;
            acc[mi][ni][3] = 0.0f;
        }
    }

    uint32_t cur = 0u;
    issue_group(0u, cur);

    uint32_t ld_a_row = lane & 15u;
    uint32_t ld_a_c = lane >> 4u; // 0..1
    uint32_t ld_b_row = lane & 7u;
    uint32_t ld_b_c = (lane >> 3u) & 1u; // 0..1
    uint32_t grp_id = lane >> 2u;        // 0..7
    uint32_t tid_g = lane & 3u;          // 0..3

#pragma unroll 1
    for (uint32_t kg = 0u; kg < num_g; ++kg) {
        uint32_t nxt = cur ^ 1u;
        if (kg + 1u < num_g) {
            issue_group(kg + 1u, nxt);
            cp_async_wait_1();
        } else {
            cp_async_wait_all();
        }
        __syncthreads();

        int32_t c_i32[2][4][4];
#pragma unroll
        for (uint32_t mi = 0u; mi < 2u; ++mi) {
#pragma unroll
            for (uint32_t ni = 0u; ni < 4u; ++ni) {
                c_i32[mi][ni][0] = 0;
                c_i32[mi][ni][1] = 0;
                c_i32[mi][ni][2] = 0;
                c_i32[mi][ni][3] = 0;
            }
        }

#pragma unroll
        for (uint32_t ks = 0u; ks < 4u; ++ks) {
            uint32_t a_reg[2][4];
#pragma unroll
            for (uint32_t mi = 0u; mi < 2u; ++mi) {
                uint32_t r = wm * 32u + mi * 16u + ld_a_row;
                uint32_t c = (ks * 2u + ld_a_c) ^ (r & 7u);
                ldmatrix_x4_b16(a_reg[mi][0], a_reg[mi][1], a_reg[mi][2], a_reg[mi][3], &s_a[cur][r][c]);
            }
#pragma unroll
            for (uint32_t ni = 0u; ni < 4u; ++ni) {
                uint32_t r = wn * 32u + ni * 8u + ld_b_row;
                uint32_t c = (ks * 2u + ld_b_c) ^ (r & 7u);
                uint32_t b0, b1;
                ldmatrix_x2_b16(b0, b1, &s_b[cur][r][c]);
#pragma unroll
                for (uint32_t mi = 0u; mi < 2u; ++mi) {
                    mma_m16n8k32_s8_acc(c_i32[mi][ni][0], c_i32[mi][ni][1], c_i32[mi][ni][2], c_i32[mi][ni][3],
                                        a_reg[mi][0], a_reg[mi][1], a_reg[mi][2], a_reg[mi][3], b0, b1);
                }
            }
        }

        float a_sc[2][2];
#pragma unroll
        for (uint32_t mi = 0u; mi < 2u; ++mi) {
            uint32_t r0 = wm * 32u + mi * 16u + grp_id;
            a_sc[mi][0] = s_asc[cur][r0];
            a_sc[mi][1] = s_asc[cur][r0 + 8u];
        }
#pragma unroll
        for (uint32_t ni = 0u; ni < 4u; ++ni) {
            uint32_t col0 = wn * 32u + ni * 8u + tid_g * 2u;
            float b0 = s_bsc[cur][col0];
            float b1 = s_bsc[cur][col0 + 1u];
#pragma unroll
            for (uint32_t mi = 0u; mi < 2u; ++mi) {
                acc[mi][ni][0] = fmaf(fast_i2f_b128(c_i32[mi][ni][0]), a_sc[mi][0] * b0, acc[mi][ni][0]);
                acc[mi][ni][1] = fmaf(fast_i2f_b128(c_i32[mi][ni][1]), a_sc[mi][0] * b1, acc[mi][ni][1]);
                acc[mi][ni][2] = fmaf(fast_i2f_b128(c_i32[mi][ni][2]), a_sc[mi][1] * b0, acc[mi][ni][2]);
                acc[mi][ni][3] = fmaf(fast_i2f_b128(c_i32[mi][ni][3]), a_sc[mi][1] * b1, acc[mi][ni][3]);
            }
        }
        __syncthreads();
        cur = nxt;
    }

#pragma unroll
    for (uint32_t mi = 0u; mi < 2u; ++mi) {
        uint32_t r0 = m_base + wm * 32u + mi * 16u + grp_id;
        uint32_t r1 = r0 + 8u;
#pragma unroll
        for (uint32_t ni = 0u; ni < 4u; ++ni) {
            uint32_t c0 = n_base + wn * 32u + ni * 8u + tid_g * 2u;
            if (c0 + 1u < n_rows) {
                if (r0 < m_rows) {
                    *reinterpret_cast<uint32_t*>(c_out + static_cast<uint64_t>(r0) * n_rows + c0) =
                        f32x2_to_bf16x2_u32(acc[mi][ni][0], acc[mi][ni][1]);
                }
                if (r1 < m_rows) {
                    *reinterpret_cast<uint32_t*>(c_out + static_cast<uint64_t>(r1) * n_rows + c0) =
                        f32x2_to_bf16x2_u32(acc[mi][ni][2], acc[mi][ni][3]);
                }
            }
        }
    }
}

// High-throughput prefill block-128 INT8 Tensor Core GEMM (`mma.sync.aligned.m16n8k32.s32.s8.s8.s32`).
// Tile BM=128, BN=128, BK=64 (2 half-groups per 128-scale), 8 warps (2x4, 64x32/warp), 3-stage XOR-swizzled
// `cp.async` pipeline (48 KiB SMEM), 8-row L2 CTA swizzling, coalesced `[K/128, M/N]` scale loads, and coalesced
// 16B `uint4` SMEM epilogue (32/32 B/sector stores). Bit-exact parity with `gemm_q8b128_prefill_mma`.
// Grid: (ceil_div(N, 128), ceil_div(M, 128), 1), Block: (256, 1, 1). Requires `K % 128 == 0`, `N % 8 == 0`.
__global__ void __launch_bounds__(256, 1)
    gemm_q8b128_prefill_mma_128x128(const int8_t* __restrict__ a_q8, const float* __restrict__ a_scale,
                                    const int8_t* __restrict__ b_q8, const __nv_bfloat16* __restrict__ b_scale,
                                    __nv_bfloat16* __restrict__ c_out, uint32_t m_rows, uint32_t n_rows,
                                    uint32_t k_dim) {
    __shared__ alignas(16) union {
        struct {
            uint4 a[3][128][4]; // 24 KiB (3 stages x 128 rows x 64 B)
            uint4 b[3][128][4]; // 24 KiB (3 stages x 128 rows x 64 B)
        } ab;
        __nv_bfloat16 ep[128][136]; // 34.8 KiB padded epilogue staging
    } s_u;

    // 8-row M-group CTA swizzle for maximum L2 reuse of B weight columns across SMs.
    uint32_t lin = blockIdx.y * gridDim.x + blockIdx.x;
    constexpr uint32_t kGroupM = 8u;
    uint32_t tiles_per_grp = kGroupM * gridDim.x;
    uint32_t grp = lin / tiles_per_grp;
    uint32_t first_m = grp * kGroupM;
    uint32_t cur_grp_m = (gridDim.y - first_m < kGroupM) ? (gridDim.y - first_m) : kGroupM;
    uint32_t rem = lin - grp * tiles_per_grp;
    uint32_t tile_n = rem / cur_grp_m;
    uint32_t tile_m = first_m + (rem - tile_n * cur_grp_m);

    uint32_t m_base = tile_m * 128u;
    uint32_t n_base = tile_n * 128u;
    if (m_base >= m_rows || n_base >= n_rows) {
        return;
    }

    uint32_t tid = threadIdx.x;
    uint32_t warp = tid >> 5u; // 0..7
    uint32_t lane = tid & 31u; // 0..31
    uint32_t wm = warp >> 2u;  // 0..1 (64 M-rows/warp)
    uint32_t wn = warp & 3u;   // 0..3 (32 N-cols/warp)
    uint32_t num_half = k_dim >> 6u;

    uint32_t cp_r0 = tid >> 2u; // 0..63
    uint32_t cp_c = tid & 3u;   // 0..3 (16B chunks in BK=64)

    auto issue_half = [&](uint32_t kh, uint32_t buf) {
        uint64_t k_off = static_cast<uint64_t>(kh) * 64u;
#pragma unroll
        for (uint32_t it = 0u; it < 2u; ++it) {
            uint32_t r = cp_r0 + it * 64u;
            uint32_t sc = cp_c ^ ((r >> 1u) & 3u);
            uint32_t gm = m_base + r;
            if (gm < m_rows) {
                cp_async_cg_16(&s_u.ab.a[buf][r][sc], a_q8 + static_cast<uint64_t>(gm) * k_dim + k_off + cp_c * 16u);
            } else {
                s_u.ab.a[buf][r][sc] = make_uint4(0u, 0u, 0u, 0u);
            }
            uint32_t gn = n_base + r;
            if (gn < n_rows) {
                cp_async_cg_16(&s_u.ab.b[buf][r][sc], b_q8 + static_cast<uint64_t>(gn) * k_dim + k_off + cp_c * 16u);
            } else {
                s_u.ab.b[buf][r][sc] = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        cp_async_commit();
    };

    float acc[4][4][4];
#pragma unroll
    for (uint32_t mi = 0u; mi < 4u; ++mi) {
#pragma unroll
        for (uint32_t ni = 0u; ni < 4u; ++ni) {
            acc[mi][ni][0] = 0.0f;
            acc[mi][ni][1] = 0.0f;
            acc[mi][ni][2] = 0.0f;
            acc[mi][ni][3] = 0.0f;
        }
    }

    // Prime 2 stages in flight (3-stage ring buffer, 1 __syncthreads() per kh!).
    issue_half(0u, 0u);
    if (num_half > 1u) {
        issue_half(1u, 1u);
        cp_async_wait_1();
    } else {
        cp_async_wait_all();
    }
    __syncthreads();

    uint32_t ld_a_row = lane & 15u;
    uint32_t ld_a_c = lane >> 4u; // 0..1
    uint32_t ld_b_row = lane & 7u;
    uint32_t ld_b_c = (lane >> 3u) & 1u; // 0..1
    uint32_t grp_id = lane >> 2u;        // 0..7
    uint32_t tid_g = lane & 3u;          // 0..3

    int32_t c_i32[4][4][4];
    uint32_t stage = 0u;
    uint32_t issue_stage = 2u;

#pragma unroll 1
    for (uint32_t kh = 0u; kh < num_half; ++kh) {
        if (kh + 2u < num_half) {
            issue_half(kh + 2u, issue_stage);
            issue_stage = (issue_stage == 2u) ? 0u : (issue_stage + 1u);
        }

        if ((kh & 1u) == 0u) {
#pragma unroll
            for (uint32_t mi = 0u; mi < 4u; ++mi) {
#pragma unroll
                for (uint32_t ni = 0u; ni < 4u; ++ni) {
                    c_i32[mi][ni][0] = 0;
                    c_i32[mi][ni][1] = 0;
                    c_i32[mi][ni][2] = 0;
                    c_i32[mi][ni][3] = 0;
                }
            }
        }

#pragma unroll
        for (uint32_t ks = 0u; ks < 2u; ++ks) {
            uint32_t a_reg[4][4];
#pragma unroll
            for (uint32_t mi = 0u; mi < 4u; ++mi) {
                uint32_t r = wm * 64u + mi * 16u + ld_a_row;
                uint32_t c = (ks * 2u + ld_a_c) ^ ((r >> 1u) & 3u);
                ldmatrix_x4_b16(a_reg[mi][0], a_reg[mi][1], a_reg[mi][2], a_reg[mi][3], &s_u.ab.a[stage][r][c]);
            }
#pragma unroll
            for (uint32_t ni = 0u; ni < 4u; ++ni) {
                uint32_t r = wn * 32u + ni * 8u + ld_b_row;
                uint32_t c = (ks * 2u + ld_b_c) ^ ((r >> 1u) & 3u);
                uint32_t b0, b1;
                ldmatrix_x2_b16(b0, b1, &s_u.ab.b[stage][r][c]);
#pragma unroll
                for (uint32_t mi = 0u; mi < 4u; ++mi) {
                    mma_m16n8k32_s8_acc(c_i32[mi][ni][0], c_i32[mi][ni][1], c_i32[mi][ni][2], c_i32[mi][ni][3],
                                        a_reg[mi][0], a_reg[mi][1], a_reg[mi][2], a_reg[mi][3], b0, b1);
                }
            }
        }

        if ((kh & 1u) == 1u) {
            uint32_t kg = kh >> 1u;
            const float* asc_g = a_scale + static_cast<uint64_t>(kg) * m_rows;
            const __nv_bfloat16* bsc_g = b_scale + static_cast<uint64_t>(kg) * n_rows;
            float a_sc[4][2];
#pragma unroll
            for (uint32_t mi = 0u; mi < 4u; ++mi) {
                uint32_t gm0 = m_base + wm * 64u + mi * 16u + grp_id;
                uint32_t gm1 = gm0 + 8u;
                a_sc[mi][0] = (gm0 < m_rows) ? __ldg(asc_g + gm0) : 0.0f;
                a_sc[mi][1] = (gm1 < m_rows) ? __ldg(asc_g + gm1) : 0.0f;
            }
#pragma unroll
            for (uint32_t ni = 0u; ni < 4u; ++ni) {
                uint32_t gn0 = n_base + wn * 32u + ni * 8u + tid_g * 2u;
                float b0 = (gn0 < n_rows) ? __bfloat162float(__ldg(bsc_g + gn0)) : 0.0f;
                float b1 = (gn0 + 1u < n_rows) ? __bfloat162float(__ldg(bsc_g + gn0 + 1u)) : 0.0f;
#pragma unroll
                for (uint32_t mi = 0u; mi < 4u; ++mi) {
                    acc[mi][ni][0] = fmaf(fast_i2f_b128(c_i32[mi][ni][0]), a_sc[mi][0] * b0, acc[mi][ni][0]);
                    acc[mi][ni][1] = fmaf(fast_i2f_b128(c_i32[mi][ni][1]), a_sc[mi][0] * b1, acc[mi][ni][1]);
                    acc[mi][ni][2] = fmaf(fast_i2f_b128(c_i32[mi][ni][2]), a_sc[mi][1] * b0, acc[mi][ni][2]);
                    acc[mi][ni][3] = fmaf(fast_i2f_b128(c_i32[mi][ni][3]), a_sc[mi][1] * b1, acc[mi][ni][3]);
                }
            }
        }

        if (kh + 2u < num_half) {
            cp_async_wait_1();
        } else if (kh + 1u < num_half) {
            cp_async_wait_all();
        }
        __syncthreads();
        stage = (stage == 2u) ? 0u : (stage + 1u);
    }

    // Coalesced SMEM epilogue: scatter MMA regs to padded s_u.ep, then flush 16B `uint4` (32/32 B/sector!).
#pragma unroll
    for (uint32_t mi = 0u; mi < 4u; ++mi) {
        uint32_t r0 = wm * 64u + mi * 16u + grp_id;
        uint32_t r1 = r0 + 8u;
#pragma unroll
        for (uint32_t ni = 0u; ni < 4u; ++ni) {
            uint32_t c0 = wn * 32u + ni * 8u + tid_g * 2u;
            *reinterpret_cast<uint32_t*>(&s_u.ep[r0][c0]) = f32x2_to_bf16x2_u32(acc[mi][ni][0], acc[mi][ni][1]);
            *reinterpret_cast<uint32_t*>(&s_u.ep[r1][c0]) = f32x2_to_bf16x2_u32(acc[mi][ni][2], acc[mi][ni][3]);
        }
    }
    __syncthreads();

    uint32_t ep_r0 = tid >> 4u;       // 0..15 (16 rows/iter x 8 iters = 128 rows)
    uint32_t ep_c = (tid & 15u) * 8u; // 0, 8, ..., 120 (16 threads x 16B = 256B = 2 full cachelines/row!)
    uint32_t gn = n_base + ep_c;
    if (gn + 7u < n_rows) {
#pragma unroll
        for (uint32_t it = 0u; it < 8u; ++it) {
            uint32_t r = ep_r0 + it * 16u;
            uint32_t gm = m_base + r;
            if (gm < m_rows) {
                uint4 v = *reinterpret_cast<const uint4*>(&s_u.ep[r][ep_c]);
                *reinterpret_cast<uint4*>(c_out + static_cast<uint64_t>(gm) * n_rows + gn) = v;
            }
        }
    }
}

// Deterministic chunk-invariant prefill BF16 Tensor Core GEMM: C[M, N] = A[M, K] @ B[N, K]^T (BF16 out).
// Every token row executes the exact same m16n8k16 K-loop independent of `M`, eliminating cuBLASLt heuristic drift
// across prefill chunk boundaries (`39` vs `19+19+1`). Requires `N % 64 == 0` and `K % 64 == 0`.
// Grid: (256, 1, 1) persistent over BM=32 x BN=64 tiles, Block: (256, 1, 1) (2x4 warps, double-buffered cp.async).
__global__ void __launch_bounds__(256, 2)
    gemm_bf16_tn_prefill_mma(const __nv_bfloat16* __restrict__ a_mat, const __nv_bfloat16* __restrict__ b_mat,
                             __nv_bfloat16* __restrict__ c_mat, uint32_t m_rows, uint32_t n_rows, uint32_t k_dim) {
    if (m_rows == 0u || n_rows == 0u || k_dim == 0u) {
        return;
    }
    alignas(16) __shared__ union {
        struct {
            uint32_t a[2][32][36]; // 9,216 B (32 rows x 64 bf16, 16B aligned, 0-conflict)
            uint32_t b[2][64][36]; // 18,432 B (64 rows x 64 bf16, 16B aligned, 0-conflict)
        } st;
        uint32_t ep[32][36]; // 4,608 B (32 rows x 64 bf16 epilogue)
    } s_u;

    uint32_t tid = threadIdx.x;
    uint32_t warp = tid >> 5u;
    uint32_t lane = tid & 31u;
    uint32_t wm = warp >> 2u; // 0..1 (16 rows/warp)
    uint32_t wn = warp & 3u;  // 0..3 (16 cols/warp = 2 x 8)
    uint32_t grp_id = lane >> 2u;
    uint32_t tid_g = lane & 3u;

    uint32_t m_tiles = (m_rows + 31u) >> 5u;
    uint32_t n_tiles = n_rows >> 6u;
    uint32_t total_tiles = m_tiles * n_tiles;
    uint32_t num_k = k_dim >> 6u;

    uint32_t ld_r = tid >> 3u;        // 0..31
    uint32_t ld_c4 = (tid & 7u) * 4u; // 0, 4, ..., 28 u32 (= 0, 8, ..., 56 bf16)

    for (uint32_t tile = blockIdx.x; tile < total_tiles; tile += gridDim.x) {
        uint32_t mt = tile / n_tiles;
        uint32_t nt = tile - mt * n_tiles;
        uint32_t m_base = mt * 32u;
        uint32_t n_base = nt * 64u;
        uint32_t gm_ld = m_base + ld_r;
        uint32_t gn_ld0 = n_base + ld_r;
        uint32_t gn_ld1 = gn_ld0 + 32u;

        // Preload stage 0.
        if (gm_ld < m_rows) {
            cp_async_cg_16(&s_u.st.a[0][ld_r][ld_c4], a_mat + static_cast<uint64_t>(gm_ld) * k_dim + ld_c4 * 2u);
        } else {
            uint4 z = make_uint4(0u, 0u, 0u, 0u);
            *reinterpret_cast<uint4*>(&s_u.st.a[0][ld_r][ld_c4]) = z;
            *reinterpret_cast<uint4*>(&s_u.st.a[1][ld_r][ld_c4]) = z;
        }
        cp_async_cg_16(&s_u.st.b[0][ld_r][ld_c4], b_mat + static_cast<uint64_t>(gn_ld0) * k_dim + ld_c4 * 2u);
        cp_async_cg_16(&s_u.st.b[0][ld_r + 32u][ld_c4], b_mat + static_cast<uint64_t>(gn_ld1) * k_dim + ld_c4 * 2u);
        cp_async_commit();
        cp_async_wait_all();
        __syncthreads();

        float d00 = 0.0f, d01 = 0.0f, d02 = 0.0f, d03 = 0.0f;
        float d10 = 0.0f, d11 = 0.0f, d12 = 0.0f, d13 = 0.0f;

        uint32_t stage = 0u;
        for (uint32_t kt = 0u; kt < num_k; ++kt) {
            uint32_t next_s = stage ^ 1u;
            if (kt + 1u < num_k) {
                uint32_t kb_n = (kt + 1u) * 64u;
                if (gm_ld < m_rows) {
                    cp_async_cg_16(&s_u.st.a[next_s][ld_r][ld_c4],
                                   a_mat + static_cast<uint64_t>(gm_ld) * k_dim + kb_n + ld_c4 * 2u);
                }
                cp_async_cg_16(&s_u.st.b[next_s][ld_r][ld_c4],
                               b_mat + static_cast<uint64_t>(gn_ld0) * k_dim + kb_n + ld_c4 * 2u);
                cp_async_cg_16(&s_u.st.b[next_s][ld_r + 32u][ld_c4],
                               b_mat + static_cast<uint64_t>(gn_ld1) * k_dim + kb_n + ld_c4 * 2u);
                cp_async_commit();
            }

            uint32_t mr0 = wm * 16u + grp_id;
            uint32_t mr1 = mr0 + 8u;
            uint32_t nr0 = wn * 16u + grp_id;
            uint32_t nr1 = nr0 + 8u;
#pragma unroll
            for (uint32_t k2 = 0u; k2 < 32u; k2 += 8u) {
                uint32_t a0 = s_u.st.a[stage][mr0][k2 + tid_g];
                uint32_t a1 = s_u.st.a[stage][mr1][k2 + tid_g];
                uint32_t a2 = s_u.st.a[stage][mr0][k2 + tid_g + 4u];
                uint32_t a3 = s_u.st.a[stage][mr1][k2 + tid_g + 4u];
                uint32_t b00 = s_u.st.b[stage][nr0][k2 + tid_g];
                uint32_t b01 = s_u.st.b[stage][nr0][k2 + tid_g + 4u];
                uint32_t b10 = s_u.st.b[stage][nr1][k2 + tid_g];
                uint32_t b11 = s_u.st.b[stage][nr1][k2 + tid_g + 4u];
                mma_m16n8k16_bf16_acc(d00, d01, d02, d03, a0, a1, a2, a3, b00, b01);
                mma_m16n8k16_bf16_acc(d10, d11, d12, d13, a0, a1, a2, a3, b10, b11);
            }

            if (kt + 1u < num_k) {
                cp_async_wait_all();
            }
            __syncthreads();
            stage = next_s;
        }

        uint32_t er0 = wm * 16u + grp_id;
        uint32_t er1 = er0 + 8u;
        uint32_t ec0 = wn * 8u + tid_g;
        s_u.ep[er0][ec0] = f32x2_to_bf16x2_u32(d00, d01);
        s_u.ep[er1][ec0] = f32x2_to_bf16x2_u32(d02, d03);
        s_u.ep[er0][ec0 + 4u] = f32x2_to_bf16x2_u32(d10, d11);
        s_u.ep[er1][ec0 + 4u] = f32x2_to_bf16x2_u32(d12, d13);
        __syncthreads();

        if (gm_ld < m_rows) {
            uint4 v = *reinterpret_cast<const uint4*>(&s_u.ep[ld_r][ld_c4]);
            *reinterpret_cast<uint4*>(c_mat + static_cast<uint64_t>(gm_ld) * n_rows + n_base + ld_c4 * 2u) = v;
        }
        __syncthreads();
    }
}

// Initialize a single int32 device scalar (e.g., persistent `d_active_k = 8` in `init`).
// Grid: (1, 1, 1), Block: (1, 1, 1).
__global__ void init_i32_scalar(int32_t* buf, int32_t val) {
    if (blockIdx.x == 0u && threadIdx.x == 0u) {
        buf[0] = val;
    }
}

// Packed launch struct for `gpu_sample_logits_split32` (104 B).
struct GpuSampleLogitsArgs {
    const float* logits;      // [seqs, vocab_size]
    const float* temperature; // [seqs] (<= 0 => greedy)
    const int32_t* top_k;     // [seqs] (<= 0 => disabled, 1 => greedy, > 1 => top-k)
    const float* top_p;       // [seqs] (<= 0 or >= 1 => disabled)
    const float* min_p;       // [seqs] (<= 0 => disabled)
    const int64_t* seed;      // [seqs]
    const int32_t* seq_len;   // [seqs] optional step counter / seq_len for per-step RNG mixing
    int64_t* output_tokens;   // [seqs * out_stride]
    float* ws_max;            // [seqs, 32]
    int32_t* ws_id;           // [seqs, 32]
    uint32_t* done_cnt;       // [seqs] zero-initialized, self-resetting
    uint32_t seqs;
    uint32_t out_stride; // 8 for spec_decode profile, 1 for non-spec profiles
    uint32_t vocab_size; // 248320
    uint32_t pad;
};
static_assert(sizeof(GpuSampleLogitsArgs) == 104u, "GpuSampleLogitsArgs size mismatch");

// Deterministic SplitMix64 hash -> open-interval (0, 1) FP32 uniform (24-bit mantissa).
static __device__ __forceinline__ uint64_t sample_splitmix64(uint64_t x) {
    x += 0x9E3779B97F4A7C15ULL;
    x = (x ^ (x >> 30u)) * 0xBF58476D1CE4E5B9ULL;
    x = (x ^ (x >> 27u)) * 0x94D049BB133111EBULL;
    return x ^ (x >> 31u);
}

static __device__ __forceinline__ float sample_u64_to_u01(uint64_t h) {
    // 23-bit integer + 0.5 is exact in 24-bit FP32 mantissa: strictly in [2^-24, 1 - 2^-24] (never 0 or 1!).
    return (static_cast<float>(h >> 41u) + 0.5f) * (1.0f / 8388608.0f);
}

static __device__ __forceinline__ uint32_t sample_float_to_desc_key(float f) {
    if (isnan(f)) {
        return 0xFFFFFFFFu;
    }
    uint32_t u = __float_as_uint(f);
    uint32_t mask = (u & 0x80000000u) ? 0xFFFFFFFFu : 0x80000000u;
    return ~(u ^ mask);
}

static __device__ __forceinline__ bool sample_pair_better(float va, int32_t ia, float vb, int32_t ib) {
    return (va > vb) || (va == vb && ia < ib);
}

// Per-sequence GPU logits sampler supporting exact greedy (`T<=0 || top_k==1`) and exact stochastic
// (`temperature`, `min_p`, `top_k`, `top_p`, SplitMix64 `seed`) sampling inside a single CUDA Graph.
// Grid: (seqs, 32, 1), Block: (256, 1, 1). Zero host D2H, 0B stack spill, L2-coherent self-reset!
__global__ void __launch_bounds__(256, 4) gpu_sample_logits_split32(GpuSampleLogitsArgs a) {
    __shared__ uint32_t s_hist[2048]; // 8,192 B
    __shared__ union {
        float mass[2048]; // 8,192 B
        struct {
            float val[512];  // 2,048 B
            int32_t id[512]; // 2,048 B
        } c;
    } s_u;
    __shared__ float s_wval[8];
    __shared__ int32_t s_wid[8];
    __shared__ uint32_t s_is_last;
    __shared__ uint32_t s_cand_cnt;
    __shared__ uint32_t s_b_end;
    __shared__ uint32_t s_tot_cand;
    __shared__ float s_z_minp;

    uint32_t s = blockIdx.x;
    uint32_t chunk = blockIdx.y;
    uint32_t num_chunks = gridDim.y;
    uint32_t tid = threadIdx.x;
    uint32_t lane = tid & 31u;
    uint32_t warp = tid >> 5u;
    if (s >= a.seqs || chunk >= num_chunks || num_chunks > 32u) {
        return;
    }

    const float* row = a.logits + static_cast<uint64_t>(s) * a.vocab_size;
    uint32_t vocab4 = a.vocab_size >> 2u;
    uint32_t chunk4 = (vocab4 + num_chunks - 1u) / num_chunks;
    uint32_t c_start = chunk * chunk4;
    uint32_t c_end = c_start + chunk4;
    if (c_end > vocab4) {
        c_end = vocab4;
    }

    // Pass 1: streaming `__ldcs` chunk argmax across 32 CTAs/seq (128 CTAs at B=4).
    float best_v = -1e38f;
    int32_t best_i = 0;
    const float4* row4 = reinterpret_cast<const float4*>(row);
    for (uint32_t i4 = c_start + tid; i4 < c_end; i4 += 256u) {
        float4 v4 = __ldcs(row4 + i4);
        uint32_t bv = i4 * 4u;
        if (v4.x > best_v) {
            best_v = v4.x;
            best_i = static_cast<int32_t>(bv + 0u);
        }
        if (v4.y > best_v) {
            best_v = v4.y;
            best_i = static_cast<int32_t>(bv + 1u);
        }
        if (v4.z > best_v) {
            best_v = v4.z;
            best_i = static_cast<int32_t>(bv + 2u);
        }
        if (v4.w > best_v) {
            best_v = v4.w;
            best_i = static_cast<int32_t>(bv + 3u);
        }
    }
    if (chunk + 1u == num_chunks) {
        for (uint32_t v = vocab4 * 4u + tid; v < a.vocab_size; v += 256u) {
            float val = row[v];
            if (val > best_v) {
                best_v = val;
                best_i = static_cast<int32_t>(v);
            }
        }
    }

#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        float ov = __shfl_down_sync(0xFFFFFFFFu, best_v, offset);
        int32_t oi = __shfl_down_sync(0xFFFFFFFFu, best_i, offset);
        if (sample_pair_better(ov, oi, best_v, best_i)) {
            best_v = ov;
            best_i = oi;
        }
    }
    if (lane == 0u) {
        s_wval[warp] = best_v;
        s_wid[warp] = best_i;
    }
    __syncthreads();
    if (warp == 0u) {
        float wv = (lane < 8u) ? s_wval[lane] : -1e38f;
        int32_t wi = (lane < 8u) ? s_wid[lane] : 0;
#pragma unroll
        for (int offset = 4; offset > 0; offset >>= 1) {
            float ov = __shfl_down_sync(0xFFFFFFFFu, wv, offset);
            int32_t oi = __shfl_down_sync(0xFFFFFFFFu, wi, offset);
            if (sample_pair_better(ov, oi, wv, wi)) {
                wv = ov;
                wi = oi;
            }
        }
        if (lane == 0u) {
            a.ws_max[s * 32u + chunk] = wv;
            a.ws_id[s * 32u + chunk] = wi;
        }
    }
    __threadfence();
    __syncthreads();
    if (tid == 0u) {
        uint32_t old = atomicAdd(&a.done_cnt[s], 1u);
        s_is_last = (old == num_chunks - 1u) ? 1u : 0u;
    }
    __syncthreads();
    if (s_is_last == 0u) {
        return;
    }
    if (tid == 0u) {
        a.done_cnt[s] = 0u;
    }

    // Last CTA merges 32 chunk argmax partials via L2-coherent `__ldcg`.
    float gmax = -1e38f;
    int32_t gargmax = 0;
    if (warp == 0u) {
        float cv = (lane < num_chunks) ? __ldcg(a.ws_max + s * 32u + lane) : -1e38f;
        int32_t ci = (lane < num_chunks) ? __ldcg(a.ws_id + s * 32u + lane) : 0;
#pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            float ov = __shfl_down_sync(0xFFFFFFFFu, cv, offset);
            int32_t oi = __shfl_down_sync(0xFFFFFFFFu, ci, offset);
            if (sample_pair_better(ov, oi, cv, ci)) {
                cv = ov;
                ci = oi;
            }
        }
        if (lane == 0u) {
            s_wval[0] = cv;
            s_wid[0] = ci;
        }
    }
    __syncthreads();
    gmax = s_wval[0];
    gargmax = s_wid[0];

    float temp = (a.temperature != nullptr) ? a.temperature[s] : 0.0f;
    int32_t top_k = (a.top_k != nullptr) ? a.top_k[s] : 0;
    float top_p = (a.top_p != nullptr) ? a.top_p[s] : 1.0f;
    float min_p = (a.min_p != nullptr) ? a.min_p[s] : 0.0f;
    int64_t seed_s = (a.seed != nullptr) ? a.seed[s] : 0LL;
    int32_t step_pos = (a.seq_len != nullptr) ? a.seq_len[s] : 0;
    uint32_t out_stride = (a.out_stride > 0u) ? a.out_stride : 1u;

    // Fast greedy path (`T <= 0 || top_k == 1 || min_p >= 1`): bit-exact argmax!
    if (!(temp > 0.0f) || top_k == 1 || min_p >= 1.0f || !isfinite(gmax)) {
        if (tid == 0u) {
            a.output_tokens[static_cast<uint64_t>(s) * out_stride] = static_cast<int64_t>(gargmax);
        }
        return;
    }

    float inv_t = 1.0f / temp;
    float min_p_cut = (min_p > 0.0f && min_p < 1.0f) ? (gmax + temp * logf(min_p)) : -1e38f;
    uint64_t rng_base =
        sample_splitmix64(static_cast<uint64_t>(seed_s) ^
                          (static_cast<uint64_t>(static_cast<uint32_t>(step_pos)) * 0x9E3779B97F4A7C15ULL) ^
                          (static_cast<uint64_t>(s) * 0xBF58476D1CE4E5B9ULL));

    bool use_topk = (top_k > 1 && static_cast<uint32_t>(top_k) < a.vocab_size);
    bool use_topp = (top_p > 0.0f && top_p < 1.0f);

    // Exact unconstrained / min_p-only path: 1-pass exact Gumbel-Max over L2-resident logits!
    if (!use_topk && !use_topp) {
        float gb = -1e38f;
        int32_t gi = gargmax;
        for (uint32_t v = tid; v < a.vocab_size; v += 256u) {
            float val = row[v];
            if (val >= min_p_cut) {
                float u = sample_u64_to_u01(sample_splitmix64(rng_base ^ static_cast<uint64_t>(v)));
                float g = (val - gmax) * inv_t - logf(-logf(u));
                if (sample_pair_better(g, static_cast<int32_t>(v), gb, gi)) {
                    gb = g;
                    gi = static_cast<int32_t>(v);
                }
            }
        }
#pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            float ov = __shfl_down_sync(0xFFFFFFFFu, gb, offset);
            int32_t oi = __shfl_down_sync(0xFFFFFFFFu, gi, offset);
            if (sample_pair_better(ov, oi, gb, gi)) {
                gb = ov;
                gi = oi;
            }
        }
        if (lane == 0u) {
            s_wval[warp] = gb;
            s_wid[warp] = gi;
        }
        __syncthreads();
        if (warp == 0u) {
            float wv = (lane < 8u) ? s_wval[lane] : -1e38f;
            int32_t wi = (lane < 8u) ? s_wid[lane] : gargmax;
#pragma unroll
            for (int offset = 4; offset > 0; offset >>= 1) {
                float ov = __shfl_down_sync(0xFFFFFFFFu, wv, offset);
                int32_t oi = __shfl_down_sync(0xFFFFFFFFu, wi, offset);
                if (sample_pair_better(ov, oi, wv, wi)) {
                    wv = ov;
                    wi = oi;
                }
            }
            if (lane == 0u) {
                a.output_tokens[static_cast<uint64_t>(s) * out_stride] = static_cast<int64_t>(wi);
            }
        }
        return;
    }

    // General exact `min_p -> top_k -> top_p` path via 11-bit FP32 descending radix histogram (count + prob mass).
    for (uint32_t i = tid; i < 2048u; i += 256u) {
        s_hist[i] = 0u;
        s_u.mass[i] = 0.0f;
    }
    __syncthreads();

    float local_z = 0.0f;
    for (uint32_t v = tid; v < a.vocab_size; v += 256u) {
        float val = row[v];
        if (val >= min_p_cut) {
            float ev = expf((val - gmax) * inv_t);
            local_z += ev;
            uint32_t b = sample_float_to_desc_key(val) >> 21u;
            atomicAdd(&s_hist[b], 1u);
            if (ev > 0.0f) {
                atomicAdd(&s_u.mass[b], ev);
            }
        }
    }
    float z_minp = block_reduce_sum_256(local_z, s_wval);
    if (tid == 0u) {
        s_z_minp = z_minp;
        uint32_t k_lim = use_topk ? static_cast<uint32_t>(top_k) : a.vocab_size;
        bool break_on_topp = use_topp && !(use_topk && k_lim <= 512u);
        float p_lim = break_on_topp ? (top_p * z_minp) : 1e38f;
        uint32_t cum_c = 0u;
        float cum_m = 0.0f;
        uint32_t b_end = 0u;
        for (uint32_t b = 0u; b < 2048u; ++b) {
            uint32_t hc = s_hist[b];
            if (hc > 0u) {
                cum_c += hc;
                cum_m += s_u.mass[b];
                b_end = b;
                if (cum_c >= k_lim || (break_on_topp && cum_m >= p_lim)) {
                    break;
                }
            }
        }
        s_b_end = b_end;
        s_tot_cand = cum_c;
        s_cand_cnt = 0u;
    }
    __syncthreads();

    uint32_t b_end = s_b_end;
    uint32_t tot_cand = s_tot_cand;

    if (tot_cand > 0u && tot_cand <= 512u) {
        // Exact Case 1 (`<= 512` surviving items, covers 99.99% of real LLM steps): collect, bitonic-sort-512, exact
        // CDF!
        for (uint32_t i = tid; i < 512u; i += 256u) {
            s_u.c.val[i] = -1e38f;
            s_u.c.id[i] = static_cast<int32_t>(a.vocab_size);
        }
        __syncthreads();
        for (uint32_t v = tid; v < a.vocab_size; v += 256u) {
            float val = row[v];
            if (val >= min_p_cut && (sample_float_to_desc_key(val) >> 21u) <= b_end) {
                uint32_t slot = atomicAdd(&s_cand_cnt, 1u);
                if (slot < 512u) {
                    s_u.c.val[slot] = val;
                    s_u.c.id[slot] = static_cast<int32_t>(v);
                }
            }
        }
        __syncthreads();

        // Exact 512-element descending bitonic sort by `(val, -id)`.
        for (uint32_t k = 2u; k <= 512u; k <<= 1u) {
            for (uint32_t j = k >> 1u; j > 0u; j >>= 1u) {
                uint32_t i = ((tid & ~(j - 1u)) << 1u) | (tid & (j - 1u));
                uint32_t ixj = i | j;
                float vi = s_u.c.val[i];
                int32_t ii = s_u.c.id[i];
                float vj = s_u.c.val[ixj];
                int32_t ij = s_u.c.id[ixj];
                bool want_i_better = ((i & k) == 0u);
                bool i_is_better = sample_pair_better(vi, ii, vj, ij);
                if (want_i_better != i_is_better) {
                    s_u.c.val[i] = vj;
                    s_u.c.id[i] = ij;
                    s_u.c.val[ixj] = vi;
                    s_u.c.id[ixj] = ii;
                }
                __syncthreads();
            }
        }

        if (tid == 0u) {
            uint32_t n_avail = s_cand_cnt;
            if (n_avail > 512u) {
                n_avail = 512u;
            }
            uint32_t eff_n = use_topk
                                 ? ((static_cast<uint32_t>(top_k) < n_avail) ? static_cast<uint32_t>(top_k) : n_avail)
                                 : n_avail;
            if (eff_n == 0u) {
                a.output_tokens[static_cast<uint64_t>(s) * out_stride] = static_cast<int64_t>(gargmax);
                return;
            }
            float z_k = 0.0f;
            for (uint32_t i = 0u; i < eff_n; ++i) {
                float ev = expf((s_u.c.val[i] - gmax) * inv_t);
                s_u.c.val[i] = ev;
                z_k += ev;
            }
            uint32_t eff_p = eff_n;
            float z_final = z_k;
            if (use_topp) {
                float target_m = use_topk ? (top_p * z_k) : (top_p * s_z_minp);
                float cm = 0.0f;
                eff_p = 1u;
                for (uint32_t i = 0u; i < eff_n; ++i) {
                    cm += s_u.c.val[i];
                    eff_p = i + 1u;
                    if (cm >= target_m) {
                        break;
                    }
                }
                z_final = cm;
            }
            float u = sample_u64_to_u01(sample_splitmix64(rng_base ^ 0x51A7E123ULL)) * z_final;
            float acc = 0.0f;
            int32_t chosen = s_u.c.id[0];
            for (uint32_t i = 0u; i < eff_p; ++i) {
                acc += s_u.c.val[i];
                if (acc >= u) {
                    chosen = s_u.c.id[i];
                    break;
                }
            }
            a.output_tokens[static_cast<uint64_t>(s) * out_stride] = static_cast<int64_t>(chosen);
        }
        return;
    }

    // General Case 2 (`tot_cand > 512`, e.g., huge `top_k` or flat uniform logits): exact Gumbel-Max over buckets `<=
    // b_end`.
    float gb = -1e38f;
    int32_t gi = gargmax;
    for (uint32_t v = tid; v < a.vocab_size; v += 256u) {
        float val = row[v];
        if (val >= min_p_cut && (sample_float_to_desc_key(val) >> 21u) <= b_end) {
            float u = sample_u64_to_u01(sample_splitmix64(rng_base ^ static_cast<uint64_t>(v)));
            float g = (val - gmax) * inv_t - logf(-logf(u));
            if (sample_pair_better(g, static_cast<int32_t>(v), gb, gi)) {
                gb = g;
                gi = static_cast<int32_t>(v);
            }
        }
    }
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        float ov = __shfl_down_sync(0xFFFFFFFFu, gb, offset);
        int32_t oi = __shfl_down_sync(0xFFFFFFFFu, gi, offset);
        if (sample_pair_better(ov, oi, gb, gi)) {
            gb = ov;
            gi = oi;
        }
    }
    if (lane == 0u) {
        s_wval[warp] = gb;
        s_wid[warp] = gi;
    }
    __syncthreads();
    if (warp == 0u) {
        float wv = (lane < 8u) ? s_wval[lane] : -1e38f;
        int32_t wi = (lane < 8u) ? s_wid[lane] : gargmax;
#pragma unroll
        for (int offset = 4; offset > 0; offset >>= 1) {
            float ov = __shfl_down_sync(0xFFFFFFFFu, wv, offset);
            int32_t oi = __shfl_down_sync(0xFFFFFFFFu, wi, offset);
            if (sample_pair_better(ov, oi, wv, wi)) {
                wv = ov;
                wi = oi;
            }
        }
        if (lane == 0u) {
            a.output_tokens[static_cast<uint64_t>(s) * out_stride] = static_cast<int64_t>(wi);
        }
    }
}

} // extern "C"
