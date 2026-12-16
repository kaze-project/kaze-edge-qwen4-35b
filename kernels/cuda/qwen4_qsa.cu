#include "qwen4_moe_common.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <math.h>
#include <stdint.h>
#include <string.h>

namespace {

constexpr uint32_t kQsaQHeads = 16u;
constexpr uint32_t kQsaKvHeads = 2u;
constexpr uint32_t kQsaHeadDim = 256u;
constexpr uint32_t kQsaRopeDim = 64u;
constexpr uint32_t kQsaRopeHalf = 32u;
constexpr uint32_t kQsaPageTokens = 16u;
constexpr uint32_t kQsaIdxHeads = 4u;
constexpr uint32_t kQsaIdxDim = 128u;
constexpr uint32_t kQsaCompressRatio = 4u;
constexpr uint32_t kQsaGroupBudget = 512u; // 2048 tokens / 4
constexpr uint32_t kQsaRadixCandCap = 2048u;
constexpr uint32_t kQsaRadixMultiCandCap = 4096u;
// Per-token workspace layout in `radix_ws` ([8, 12832] u32 = 401 KiB total, 100% L2-resident):
//   [0..2047]      hist1[2048]
//   [2048..4095]   hist2[2048]
//   [4096..8191]   cand_key[4096]
//   [8192..12287]  cand_idx[4096]
//   [12288..12799] dst[512]
//   [12800..12815] meta[16] (0:p1_done, 1:b1, 2:c1, 3:rem1, 4:write_cnt, 5:cand_cnt, 6:p2_done)
constexpr uint32_t kQsaRadixWsHist2Off = 2048u;
constexpr uint32_t kQsaRadixWsCandKeyOff = 4096u;
constexpr uint32_t kQsaRadixWsCandIdxOff = 8192u;
constexpr uint32_t kQsaRadixWsDstOff = 12288u;
constexpr uint32_t kQsaRadixWsMetaOff = 12800u;
constexpr uint32_t kQsaRadixWsStrideU32 = 12832u;
constexpr uint32_t kQsaFp8GrpSize = 32u;
constexpr uint32_t kQsaFp8NumGrps = kQsaHeadDim / kQsaFp8GrpSize;                                         // 8
constexpr uint64_t kFp8DataPageBytes = static_cast<uint64_t>(kQsaPageTokens) * kQsaKvHeads * kQsaHeadDim; // 8,192 B
constexpr uint64_t kFp8ScalePageBytes =
    static_cast<uint64_t>(kQsaPageTokens) * kQsaKvHeads * kQsaFp8NumGrps * sizeof(__half); // 512 B
constexpr uint64_t kFp8HalfPageBytes = kFp8DataPageBytes + kFp8ScalePageBytes;             // 8,704 B
constexpr uint64_t kQ4DataPageBytes =
    static_cast<uint64_t>(kQsaPageTokens) * kQsaKvHeads * (kQsaHeadDim >> 1u); // 4,096 B
constexpr uint64_t kQ4HalfPageBytes = kQ4DataPageBytes + kFp8ScalePageBytes;   // 4,608 B
constexpr uint64_t kK8V4LayerPageBytes = kFp8HalfPageBytes + kQ4HalfPageBytes; // 13,312 B (13 KiB)
constexpr int kKvModeBf16 = 0;
constexpr int kKvModeFp8 = 1;
constexpr int kKvModeQ8 = 2;
constexpr int kKvModeK8V4 = 3;
constexpr uint64_t kIdxGroupsPerPageConst = kQsaPageTokens / kQsaCompressRatio;          // 4
constexpr uint64_t kIdxFp8DataPageBytes = kIdxGroupsPerPageConst * kQsaIdxDim;           // 512 B
constexpr uint64_t kIdxFp8ScalePageBytes = kIdxGroupsPerPageConst * sizeof(float);       // 16 B
constexpr uint64_t kIdxFp8LayerPageBytes = kIdxFp8DataPageBytes + kIdxFp8ScalePageBytes; // 528 B (16B aligned)

__device__ __forceinline__ uint8_t f32_to_fp8_e4m3_dev(float x) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    uint16_t packed;
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(packed) : "f"(0.0f), "f"(x));
    return static_cast<uint8_t>(packed & 0xFFu);
#else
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
#endif
}

__device__ __forceinline__ float2 fp8x2_to_f32x2_dev(uint16_t packed) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    uint32_t h2_bits;
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h2_bits) : "h"(packed));
    __half2 h2;
    memcpy(&h2, &h2_bits, sizeof(h2));
    return __half22float2(h2);
#else
    auto dec = [](uint8_t v) -> float {
        float s = (v & 0x80u) ? -1.0f : 1.0f;
        uint32_t e = (v >> 3u) & 0xFu;
        uint32_t m = v & 0x7u;
        if (e == 0u) {
            return s * (static_cast<float>(m) * 0.001953125f);
        }
        if (e == 15u && m == 7u) {
            return 0.0f;
        }
        return s * ldexpf(1.0f + static_cast<float>(m) * 0.125f, static_cast<int>(e) - 7);
    };
    return make_float2(dec(static_cast<uint8_t>(packed & 0xFFu)), dec(static_cast<uint8_t>(packed >> 8u)));
#endif
}

__device__ __forceinline__ uint32_t fp8x2_to_f16x2_u32(uint16_t packed) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    uint32_t h2_bits;
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h2_bits) : "h"(packed));
    return h2_bits;
#else
    float2 f = fp8x2_to_f32x2_dev(packed);
    __half2 h2 = __floats2half2_rn(f.x, f.y);
    uint32_t out;
    memcpy(&out, &h2, sizeof(out));
    return out;
#endif
}

__device__ __forceinline__ uint4 unpack_fp8x8_to_bf16x8(uint2 raw, float sc) {
    float2 f0 = fp8x2_to_f32x2_dev(static_cast<uint16_t>(raw.x & 0xFFFFu));
    float2 f1 = fp8x2_to_f32x2_dev(static_cast<uint16_t>(raw.x >> 16u));
    float2 f2 = fp8x2_to_f32x2_dev(static_cast<uint16_t>(raw.y & 0xFFFFu));
    float2 f3 = fp8x2_to_f32x2_dev(static_cast<uint16_t>(raw.y >> 16u));
    __nv_bfloat162 b0 = __floats2bfloat162_rn(f0.x * sc, f0.y * sc);
    __nv_bfloat162 b1 = __floats2bfloat162_rn(f1.x * sc, f1.y * sc);
    __nv_bfloat162 b2 = __floats2bfloat162_rn(f2.x * sc, f2.y * sc);
    __nv_bfloat162 b3 = __floats2bfloat162_rn(f3.x * sc, f3.y * sc);
    uint4 out;
    memcpy(&out.x, &b0, sizeof(b0));
    memcpy(&out.y, &b1, sizeof(b1));
    memcpy(&out.z, &b2, sizeof(b2));
    memcpy(&out.w, &b3, sizeof(b3));
    return out;
}

// Fast bit-exact PRMT-FP32 Q8_0 dequant (0 slow I2F.S8): `u = v + 128`, `float(0x4B000000 | u) - 8388736.0f == v`.
__device__ __forceinline__ uint4 unpack_q8x8_to_bf16x8(uint2 raw, float sc) {
    uint32_t ux = raw.x ^ 0x80808080u;
    uint32_t uy = raw.y ^ 0x80808080u;
    constexpr uint32_t kMagic = 0x4B000000u; // 8388608.0f (LSB = 1.0)
    constexpr float kBias = 8388736.0f;      // 8388608.0f + 128.0f
    float f0 = (__uint_as_float(__byte_perm(ux, kMagic, 0x7650u)) - kBias) * sc;
    float f1 = (__uint_as_float(__byte_perm(ux, kMagic, 0x7651u)) - kBias) * sc;
    float f2 = (__uint_as_float(__byte_perm(ux, kMagic, 0x7652u)) - kBias) * sc;
    float f3 = (__uint_as_float(__byte_perm(ux, kMagic, 0x7653u)) - kBias) * sc;
    float f4 = (__uint_as_float(__byte_perm(uy, kMagic, 0x7650u)) - kBias) * sc;
    float f5 = (__uint_as_float(__byte_perm(uy, kMagic, 0x7651u)) - kBias) * sc;
    float f6 = (__uint_as_float(__byte_perm(uy, kMagic, 0x7652u)) - kBias) * sc;
    float f7 = (__uint_as_float(__byte_perm(uy, kMagic, 0x7653u)) - kBias) * sc;
    __nv_bfloat162 b0 = __floats2bfloat162_rn(f0, f1);
    __nv_bfloat162 b1 = __floats2bfloat162_rn(f2, f3);
    __nv_bfloat162 b2 = __floats2bfloat162_rn(f4, f5);
    __nv_bfloat162 b3 = __floats2bfloat162_rn(f6, f7);
    uint4 out;
    memcpy(&out.x, &b0, sizeof(b0));
    memcpy(&out.y, &b1, sizeof(b1));
    memcpy(&out.z, &b2, sizeof(b2));
    memcpy(&out.w, &b3, sizeof(b3));
    return out;
}

// Fast bit-exact PRMT-FP32 Q4_0 dequant: `nib in [0..15]`, `float(0x4B000000 | nib) - 8388616.0f == nib - 8`.
__device__ __forceinline__ uint4 unpack_q4x8_to_bf16x8(uint32_t raw, float sc) {
    uint32_t e = raw & 0x0F0F0F0Fu;
    uint32_t o = (raw >> 4u) & 0x0F0F0F0Fu;
    uint32_t lo4 = __byte_perm(e, o, 0x5140u);
    uint32_t hi4 = __byte_perm(e, o, 0x7362u);
    constexpr uint32_t kMagic = 0x4B000000u;
    constexpr float kBias = 8388616.0f; // 8388608.0f + 8.0f
    float f0 = (__uint_as_float(__byte_perm(lo4, kMagic, 0x7650u)) - kBias) * sc;
    float f1 = (__uint_as_float(__byte_perm(lo4, kMagic, 0x7651u)) - kBias) * sc;
    float f2 = (__uint_as_float(__byte_perm(lo4, kMagic, 0x7652u)) - kBias) * sc;
    float f3 = (__uint_as_float(__byte_perm(lo4, kMagic, 0x7653u)) - kBias) * sc;
    float f4 = (__uint_as_float(__byte_perm(hi4, kMagic, 0x7650u)) - kBias) * sc;
    float f5 = (__uint_as_float(__byte_perm(hi4, kMagic, 0x7651u)) - kBias) * sc;
    float f6 = (__uint_as_float(__byte_perm(hi4, kMagic, 0x7652u)) - kBias) * sc;
    float f7 = (__uint_as_float(__byte_perm(hi4, kMagic, 0x7653u)) - kBias) * sc;
    __nv_bfloat162 b0 = __floats2bfloat162_rn(f0, f1);
    __nv_bfloat162 b1 = __floats2bfloat162_rn(f2, f3);
    __nv_bfloat162 b2 = __floats2bfloat162_rn(f4, f5);
    __nv_bfloat162 b3 = __floats2bfloat162_rn(f6, f7);
    uint4 out;
    memcpy(&out.x, &b0, sizeof(b0));
    memcpy(&out.y, &b1, sizeof(b1));
    memcpy(&out.z, &b2, sizeof(b2));
    memcpy(&out.w, &b3, sizeof(b3));
    return out;
}

__device__ __forceinline__ uint8_t quant_q8_dev(float x, float inv_sc) {
    int32_t q = __float2int_rn(x * inv_sc);
    if (q > 127) {
        q = 127;
    }
    if (q < -127) {
        q = -127;
    }
    return static_cast<uint8_t>(static_cast<int8_t>(q));
}

__device__ __forceinline__ float sigmoid_dev(float x) {
    return 1.0f / (1.0f + expf(-x));
}

// Exact IEEE-754 FP64 inverse frequencies `10000000^(-2*i/64)` for QSA partial RoPE (0 exp2 ops).
__constant__ double kQsaInvFreq[kQsaRopeHalf] = {
    0x1.0000000000000p+0,  0x1.3566562253c7ep-1,  0x1.75f034d79e965p-2,  0x1.c3f06b4e265cfp-3,  0x1.111aedafb9a9dp-3,
    0x1.4a12ad8379eb8p-4,  0x1.8eec7def5d56ep-5,  0x1.e222ec75094e1p-6,  0x1.235a71c5ee5ccp-6,  0x1.6020a364b1287p-7,
    0x1.a99428b3d26b3p-8,  0x1.012cfaad0da14p-8,  0x1.36d219065ac0ep-9,  0x1.77a7d87ee61b5p-10, 0x1.c603c39630444p-11,
    0x1.125c04ab2d71fp-11, 0x1.4b96be9c2da2dp-12, 0x1.90c181b38fe26p-13, 0x1.e459c57e28a4dp-14, 0x1.24b0fd0e890d3p-14,
    0x1.61bea2721385fp-15, 0x1.ab88830de4ad7p-16, 0x1.025b57369650ep-16, 0x1.383f8796f72adp-17, 0x1.7961810874aa5p-18,
    0x1.c8198c91f9fd6p-19, 0x1.139e9527f9655p-19, 0x1.4d1c97f4e952bp-20, 0x1.9298ace36f12ap-21, 0x1.e69338f8adcd1p-22,
    0x1.26091b11c8665p-22, 0x1.635e883bbc818p-23,
};

// Fast 0-spill on-the-fly RoPE: exact FP64 Cody-Waite quadrant reduction (4 FP64 ops, 0 exp2) + FP32 degree-7/8 Taylor
// (<3e-7 err at 1M).
__device__ __forceinline__ void rope_cos_sin_qsa_f64(uint32_t pos, uint32_t pair_idx, float& c_out, float& s_out) {
    double angle = static_cast<double>(pos) * kQsaInvFreq[pair_idx];
    constexpr double kInvHalfPi = 0.63661977236758134307553505349006;
    constexpr double kHalfPiHi = 1.57079632679489655799898173427209;
    constexpr double kHalfPiLo = 6.12323399573676603586882014729198e-17;
    double qd = rint(angle * kInvHalfPi);
    int64_t q = static_cast<int64_t>(qd);
    float r = static_cast<float>(fma(-qd, kHalfPiLo, fma(-qd, kHalfPiHi, angle)));
    float r2 = r * r;

    float s = fmaf(r2, -1.98412698e-4f, 8.33333377e-3f);
    s = fmaf(r2, s, -1.66666672e-1f);
    s = fmaf(r * r2, s, r);

    float c = fmaf(r2, 2.48015876e-5f, -1.38888892e-3f);
    c = fmaf(r2, c, 4.16666679e-2f);
    c = fmaf(r2, c, -0.5f);
    c = fmaf(r2, c, 1.0f);

    uint32_t quad = static_cast<uint32_t>(q) & 3u;
    c_out = (quad == 0u) ? c : ((quad == 1u) ? -s : ((quad == 2u) ? -c : s));
    s_out = (quad == 0u) ? s : ((quad == 1u) ? c : ((quad == 2u) ? -s : -c));
}

__device__ __forceinline__ float2 bf16x2_u32_to_float2(uint32_t raw) {
    __nv_bfloat162 b;
    memcpy(&b, &raw, sizeof(b));
    return __bfloat1622float2(b);
}

__device__ __forceinline__ void cp_async_cg_16(void* smem_ptr, const void* gmem_ptr) {
    uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" : : "r"(smem_addr), "l"(gmem_ptr) : "memory");
}

__device__ __forceinline__ void cp_async_ca_16(void* smem_ptr, const void* gmem_ptr) {
    uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("cp.async.ca.shared.global [%0], [%1], 16;" : : "r"(smem_addr), "l"(gmem_ptr) : "memory");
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

__device__ __forceinline__ void ldmatrix_x4_b16(uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3,
                                                const void* smem_ptr) {
    uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
                 : "r"(smem_addr)
                 : "memory");
}

__device__ __forceinline__ void ldmatrix_x4_trans_b16(uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3,
                                                      const void* smem_ptr) {
    uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];"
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

__device__ __forceinline__ void mma_m16n8k16_f16_acc(float& d0, float& d1, float& d2, float& d3, uint32_t a0,
                                                     uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
    asm("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__device__ __forceinline__ float warp_reduce_max_all(float v) {
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, offset));
    }
    return v;
}

__device__ __forceinline__ float block_reduce_max_128(float v, float* smem) {
    uint32_t tid = threadIdx.x;
    uint32_t lane = tid & 31u;
    uint32_t warp = tid >> 5u;
    v = warp_reduce_max_all(v);
    if (lane == 0u) {
        smem[warp] = v;
    }
    __syncthreads();
    if (warp == 0u) {
        float acc = (lane < 4u) ? smem[lane] : 0.0f;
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

__device__ __forceinline__ float warp_reduce_sum(float v) {
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        v += __shfl_down_sync(0xFFFFFFFFu, v, offset);
    }
    return v;
}

__device__ __forceinline__ uint32_t warp_scan_inclusive_u32(uint32_t v, uint32_t lane) {
#pragma unroll
    for (int offset = 1; offset < 32; offset <<= 1) {
        uint32_t n = __shfl_up_sync(0xFFFFFFFFu, v, offset);
        if (lane >= static_cast<uint32_t>(offset)) {
            v += n;
        }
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

__device__ __forceinline__ float block_reduce_sum_128(float v, float* smem) {
    uint32_t tid = threadIdx.x;
    uint32_t lane = tid & 31u;
    uint32_t warp = tid >> 5u;
    v = warp_reduce_sum(v);
    if (lane == 0u) {
        smem[warp] = v;
    }
    __syncthreads();
    if (warp == 0u) {
        float acc = (lane < 4u) ? smem[lane] : 0.0f;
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

__device__ __forceinline__ uint32_t float_to_sortable_u32(float f) {
    uint32_t u = __float_as_uint(f);
    return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}

// Quarter-warp (8 lanes x 16 dims = 128 dims -> 4 groups/warp, 3-step butterfly SHFL) indexer scorer.
__device__ __forceinline__ float score_one_idx_group_q8(uint4 klo, uint4 khi, const float q0[16], const float q1[16],
                                                        const float q2[16], const float q3[16]) {
    float2 a0 = bf16x2_u32_to_float2(klo.x);
    float2 a1 = bf16x2_u32_to_float2(klo.y);
    float2 a2 = bf16x2_u32_to_float2(klo.z);
    float2 a3 = bf16x2_u32_to_float2(klo.w);

    float d0 = q0[0] * a0.x + q0[1] * a0.y + q0[2] * a1.x + q0[3] * a1.y + q0[4] * a2.x + q0[5] * a2.y + q0[6] * a3.x +
               q0[7] * a3.y;
    float d1 = q1[0] * a0.x + q1[1] * a0.y + q1[2] * a1.x + q1[3] * a1.y + q1[4] * a2.x + q1[5] * a2.y + q1[6] * a3.x +
               q1[7] * a3.y;
    float d2 = q2[0] * a0.x + q2[1] * a0.y + q2[2] * a1.x + q2[3] * a1.y + q2[4] * a2.x + q2[5] * a2.y + q2[6] * a3.x +
               q2[7] * a3.y;
    float d3 = q3[0] * a0.x + q3[1] * a0.y + q3[2] * a1.x + q3[3] * a1.y + q3[4] * a2.x + q3[5] * a2.y + q3[6] * a3.x +
               q3[7] * a3.y;

    float2 b0 = bf16x2_u32_to_float2(khi.x);
    float2 b1 = bf16x2_u32_to_float2(khi.y);
    float2 b2 = bf16x2_u32_to_float2(khi.z);
    float2 b3 = bf16x2_u32_to_float2(khi.w);

    d0 += q0[8] * b0.x + q0[9] * b0.y + q0[10] * b1.x + q0[11] * b1.y + q0[12] * b2.x + q0[13] * b2.y + q0[14] * b3.x +
          q0[15] * b3.y;
    d1 += q1[8] * b0.x + q1[9] * b0.y + q1[10] * b1.x + q1[11] * b1.y + q1[12] * b2.x + q1[13] * b2.y + q1[14] * b3.x +
          q1[15] * b3.y;
    d2 += q2[8] * b0.x + q2[9] * b0.y + q2[10] * b1.x + q2[11] * b1.y + q2[12] * b2.x + q2[13] * b2.y + q2[14] * b3.x +
          q2[15] * b3.y;
    d3 += q3[8] * b0.x + q3[9] * b0.y + q3[10] * b1.x + q3[11] * b1.y + q3[12] * b2.x + q3[13] * b2.y + q3[14] * b3.x +
          q3[15] * b3.y;

    // 3-step quarter-warp butterfly reduction (8 lanes = 128 dims -> 4 groups per warp!).
#pragma unroll
    for (int offset = 4; offset > 0; offset >>= 1) {
        d0 += __shfl_down_sync(0xFFFFFFFFu, d0, offset);
        d1 += __shfl_down_sync(0xFFFFFFFFu, d1, offset);
        d2 += __shfl_down_sync(0xFFFFFFFFu, d2, offset);
        d3 += __shfl_down_sync(0xFFFFFFFFu, d3, offset);
    }

    float total =
        ((d0 > 0.0f) ? d0 : 0.0f) + ((d1 > 0.0f) ? d1 : 0.0f) + ((d2 > 0.0f) ? d2 : 0.0f) + ((d3 > 0.0f) ? d3 : 0.0f);
    constexpr float kInvSqrt128 = 0.08838834764831845f;
    return total * kInvSqrt128;
}

__device__ __forceinline__ void warp_agg_hist_add(uint32_t* s_hist, uint32_t bin, bool valid, uint32_t lane) {
    uint32_t key = valid ? bin : 0xFFFFFFFFu;
    uint32_t peers = __match_any_sync(0xFFFFFFFFu, key);
    if (valid && lane == static_cast<uint32_t>(__ffs(peers) - 1)) {
        atomicAdd(&s_hist[bin], static_cast<uint32_t>(__popc(peers)));
    }
}

__device__ __forceinline__ void radix_find_bucket_256(const uint32_t* s_hist, uint32_t num_bins, uint32_t rem_k,
                                                      uint32_t* s_warp_sum, uint32_t* s_out_b, uint32_t* s_out_c,
                                                      uint32_t* s_out_rem) {
    uint32_t tid = threadIdx.x;
    uint32_t lane = tid & 31u;
    uint32_t warp = tid >> 5u;
    uint32_t stride = num_bins >> 8u; // 8 for 2048 bins, 4 for 1024 bins
    uint32_t hi = num_bins - 1u - tid * stride;

    uint32_t my_sum = 0u;
    for (uint32_t k = 0u; k < stride; ++k) {
        my_sum += s_hist[hi - k];
    }

    uint32_t w_incl = warp_scan_inclusive_u32(my_sum, lane);
    if (lane == 31u) {
        s_warp_sum[warp] = w_incl;
    }
    __syncthreads();

    if (warp == 0u) {
        uint32_t wv = (lane < 8u) ? s_warp_sum[lane] : 0u;
        uint32_t scanned = warp_scan_inclusive_u32(wv, lane);
        if (lane < 8u) {
            s_warp_sum[lane] = scanned;
        }
    }
    __syncthreads();

    uint32_t warp_base = (warp > 0u) ? s_warp_sum[warp - 1u] : 0u;
    uint32_t incl = warp_base + w_incl;
    uint32_t excl = incl - my_sum;

    if (excl < rem_k && incl >= rem_k) {
        uint32_t acc = excl;
        for (uint32_t k = 0u; k < stride; ++k) {
            uint32_t b = hi - k;
            uint32_t c = s_hist[b];
            if (acc + c >= rem_k) {
                *s_out_b = b;
                *s_out_c = c;
                *s_out_rem = rem_k - acc;
                break;
            }
            acc += c;
        }
    }
    __syncthreads();
}

__device__ __forceinline__ void radix_find_bucket_512(const uint32_t* s_hist, uint32_t num_bins, uint32_t rem_k,
                                                      uint32_t* s_warp_sum, uint32_t* s_out_b, uint32_t* s_out_c,
                                                      uint32_t* s_out_rem) {
    uint32_t tid = threadIdx.x;
    uint32_t lane = tid & 31u;
    uint32_t warp = tid >> 5u;
    uint32_t stride = num_bins >> 9u; // 4 for 2048 bins, 2 for 1024 bins
    uint32_t hi = num_bins - 1u - tid * stride;

    uint32_t my_sum = 0u;
    for (uint32_t k = 0u; k < stride; ++k) {
        my_sum += s_hist[hi - k];
    }

    uint32_t w_incl = warp_scan_inclusive_u32(my_sum, lane);
    if (lane == 31u) {
        s_warp_sum[warp] = w_incl;
    }
    __syncthreads();

    if (warp == 0u) {
        uint32_t wv = (lane < 16u) ? s_warp_sum[lane] : 0u;
        uint32_t scanned = warp_scan_inclusive_u32(wv, lane);
        if (lane < 16u) {
            s_warp_sum[lane] = scanned;
        }
    }
    __syncthreads();

    uint32_t warp_base = (warp > 0u) ? s_warp_sum[warp - 1u] : 0u;
    uint32_t incl = warp_base + w_incl;
    uint32_t excl = incl - my_sum;

    if (excl < rem_k && incl >= rem_k) {
        uint32_t acc = excl;
        for (uint32_t k = 0u; k < stride; ++k) {
            uint32_t b = hi - k;
            uint32_t c = s_hist[b];
            if (acc + c >= rem_k) {
                *s_out_b = b;
                *s_out_c = c;
                *s_out_rem = rem_k - acc;
                break;
            }
            acc += c;
        }
    }
    __syncthreads();
}

__device__ __forceinline__ int32_t warp_bitonic_step(int32_t v, uint32_t j, uint32_t lane, bool asc) {
    int32_t other = __shfl_xor_sync(0xFFFFFFFFu, v, static_cast<int>(j));
    bool keep_min = ((lane & j) == 0u) == asc;
    return keep_min ? ((v < other) ? v : other) : ((v > other) ? v : other);
}

// Merge a 64-element bitonic sequence held as (x0, x1) across 32 lanes (stages j = 32, 16, 8, 4, 2, 1) in registers.
__device__ __forceinline__ void warp_bitonic_merge64(int32_t& x0, int32_t& x1, uint32_t lane, bool asc) {
    if ((x0 > x1) == asc) {
        int32_t tmp = x0;
        x0 = x1;
        x1 = tmp;
    }
#pragma unroll
    for (uint32_t j = 16u; j > 0u; j >>= 1u) {
        x0 = warp_bitonic_step(x0, j, lane, asc);
        x1 = warp_bitonic_step(x1, j, lane, asc);
    }
}

__device__ __forceinline__ float dot_bf16x8(uint4 kv, const float q_reg[8]) {
    float2 p0 = bf16x2_u32_to_float2(kv.x);
    float2 p1 = bf16x2_u32_to_float2(kv.y);
    float2 p2 = bf16x2_u32_to_float2(kv.z);
    float2 p3 = bf16x2_u32_to_float2(kv.w);
    return q_reg[0] * p0.x + q_reg[1] * p0.y + q_reg[2] * p1.x + q_reg[3] * p1.y + q_reg[4] * p2.x + q_reg[5] * p2.y +
           q_reg[6] * p3.x + q_reg[7] * p3.y;
}

__device__ __forceinline__ void acc_bf16x8(float acc[8], uint4 vv, float w) {
    float2 p0 = bf16x2_u32_to_float2(vv.x);
    float2 p1 = bf16x2_u32_to_float2(vv.y);
    float2 p2 = bf16x2_u32_to_float2(vv.z);
    float2 p3 = bf16x2_u32_to_float2(vv.w);
    acc[0] += w * p0.x;
    acc[1] += w * p0.y;
    acc[2] += w * p1.x;
    acc[3] += w * p1.y;
    acc[4] += w * p2.x;
    acc[5] += w * p2.y;
    acc[6] += w * p3.x;
    acc[7] += w * p3.y;
}

__device__ __forceinline__ void group4_softmax_accum(float d0, float d1, float d2, float d3, uint4 v0, uint4 v1,
                                                     uint4 v2, uint4 v3, float& m_w, float& l_w, float acc[8]) {
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        d0 += __shfl_down_sync(0xFFFFFFFFu, d0, offset);
        d1 += __shfl_down_sync(0xFFFFFFFFu, d1, offset);
        d2 += __shfl_down_sync(0xFFFFFFFFu, d2, offset);
        d3 += __shfl_down_sync(0xFFFFFFFFu, d3, offset);
    }
    float s0 = __shfl_sync(0xFFFFFFFFu, d0, 0);
    float s1 = __shfl_sync(0xFFFFFFFFu, d1, 0);
    float s2 = __shfl_sync(0xFFFFFFFFu, d2, 0);
    float s3 = __shfl_sync(0xFFFFFFFFu, d3, 0);

    float m_grp = fmaxf(fmaxf(s0, s1), fmaxf(s2, s3));
    if (m_grp > m_w || l_w == 0.0f) {
        float exp_old = (l_w > 0.0f) ? expf(m_w - m_grp) : 0.0f;
        m_w = m_grp;
        l_w *= exp_old;
#pragma unroll
        for (uint32_t i = 0u; i < 8u; ++i) {
            acc[i] *= exp_old;
        }
    }
    float p0 = expf(s0 - m_w);
    float p1 = expf(s1 - m_w);
    float p2 = expf(s2 - m_w);
    float p3 = expf(s3 - m_w);
    l_w += (p0 + p1) + (p2 + p3);
    acc_bf16x8(acc, v0, p0);
    acc_bf16x8(acc, v1, p1);
    acc_bf16x8(acc, v2, p2);
    acc_bf16x8(acc, v3, p3);
}

__device__ __forceinline__ bool qsa_page_table_is_populated(const uint32_t* page_table, uint32_t pt_stride,
                                                            uint32_t seqs, uint32_t s, uint32_t seq_len_s) {
    if (page_table == nullptr || pt_stride == 0u) {
        return false;
    }
    uint32_t num_seqs = (seqs > 0u) ? seqs : 1u;
    if (seq_len_s > kQsaPageTokens && pt_stride > 1u) {
        uint64_t row = static_cast<uint64_t>(s) * pt_stride;
        return page_table[row] != page_table[row + 1u];
    }
    if (num_seqs > 1u) {
        for (uint32_t k = 0u; k < num_seqs; ++k) {
            uint64_t row = static_cast<uint64_t>(k) * pt_stride;
            if (page_table[row] != 0u || (pt_stride > 1u && page_table[row + 1u] != 0u)) {
                return true;
            }
        }
        return false;
    }
    return true;
}

__device__ __forceinline__ uint64_t qsa_resolve_phys_page(bool pt_pop, const uint32_t* page_table, uint32_t pt_stride,
                                                          uint32_t seqs, uint32_t s, int32_t sl, uint64_t lp) {
    if (pt_pop) {
        return static_cast<uint64_t>(page_table[static_cast<uint64_t>(s) * pt_stride + lp]);
    }
    if (seqs <= 1u) {
        return lp;
    }
    uint32_t slot_idx = (sl > 0) ? static_cast<uint32_t>(sl - 1) : s;
    return lp * static_cast<uint64_t>(seqs) + static_cast<uint64_t>(slot_idx % seqs);
}

} // namespace

extern "C" {

// Packed launch struct for `qsa_qk_norm_rope_cache` (152 B).
struct QsaPrepArgs {
    const __nv_bfloat16* q_and_gate; // [tokens, qg_stride] (default 8192 = 16*512)
    const __nv_bfloat16* k_in;       // [tokens, kv_stride] (default 512 = 2*256)
    const __nv_bfloat16* v_in;       // [tokens, kv_stride] (default 512 = 2*256)
    const __nv_bfloat16* q_norm_w;   // [256]
    const __nv_bfloat16* k_norm_w;   // [256]
    const int32_t* position;         // [tokens]
    const int32_t* slot;             // [seqs]
    void* kv_cache;                  // paged_tokens vram_vmm state base
    void* kv_host;                   // paged_tokens host_pinned backing base
    const uint64_t* kv_cap;          // [1] live kv_cache VRAM bytes (fill: state_capacity)
    __nv_bfloat16* q_out;            // [tokens, 16, 256]
    __nv_bfloat16* gate_out;         // [tokens, 16, 256]
    uint32_t qsa_layer_idx;
    uint32_t num_qsa_layers;
    uint32_t tokens;
    uint32_t max_context;
    uint32_t qg_stride;          // 0 => 8192; 9856 => fused qsa_qkv_idx
    uint32_t kv_stride;          // 0 => 512; 9856 => fused qsa_qkv_idx
    const int32_t* token_to_seq; // optional [tokens]
    const int32_t* seq_len;      // optional [seqs]
    const uint32_t* page_table;  // optional [seqs, pt_stride]
    uint32_t seqs;               // <= 1 => single-seq mode
    uint32_t pt_stride;
};
static_assert(sizeof(QsaPrepArgs) == 152u, "QsaPrepArgs size mismatch");

// Packed launch struct for `qsa_indexer_update_k` / `qsa_indexer_update_k_fp8` (144 B).
struct QsaIdxUpdateArgs {
    const __nv_bfloat16* idx_qk;    // [tokens, idx_stride] (512 Q + 128 K at offset 0)
    const __nv_bfloat16* k_norm_w;  // [128]
    const int32_t* position;        // [tokens]
    const int32_t* slot;            // [seqs]
    uint8_t* rec_state;             // per_seq state base (for tail_k only)
    void* idx_cache;                // paged_tokens idx_cache vram_vmm base (BF16 or FP8)
    void* idx_host;                 // paged_tokens idx_host ram_pool base (BF16 or FP8)
    const uint64_t* idx_cap;        // [1] live idx_cache VRAM bytes (fill: state_capacity)
    __nv_bfloat16* spec_qsa_idx_qk; // optional [num_qsa, 8, 640] (nullptr when not staging)
    uint64_t rec_slot_stride;
    uint64_t off_idx_tail_k;
    uint32_t qsa_layer_idx;
    uint32_t num_qsa_layers;
    uint32_t max_comp_groups;
    uint32_t tokens;
    uint32_t commit_state;
    uint32_t idx_stride;        // 0 => 640; 9856 => fused qsa_qkv_idx
    const int32_t* cu_seqlens;  // optional [seqs + 1]
    const int32_t* seq_len;     // optional [seqs]
    const uint32_t* page_table; // optional [seqs, pt_stride]
    uint32_t seqs;              // <= 1 => single-seq mode
    uint32_t pt_stride;
};
static_assert(sizeof(QsaIdxUpdateArgs) == 144u, "QsaIdxUpdateArgs size mismatch");

// Packed launch struct for `qsa_indexer_score_*` (136 B).
struct QsaIdxScoreArgs {
    const __nv_bfloat16* idx_qk;   // [tokens, idx_stride]
    const __nv_bfloat16* q_norm_w; // [128]
    const int32_t* position;       // [tokens]
    const int32_t* slot;           // [seqs]
    const void* idx_cache;         // paged_tokens idx_cache vram_vmm base (BF16 or FP8)
    const void* idx_host;          // paged_tokens idx_host ram_pool base (BF16 or FP8)
    const uint64_t* idx_cap;       // [1] live idx_cache VRAM bytes (fill: state_capacity)
    float* scores_ws;              // [8, max_comp_groups] FP32
    int32_t* topk_groups;          // [tokens, 512]
    int32_t* topk_counts;          // [tokens] (0 => dense causal, 512 => sparse)
    uint32_t qsa_layer_idx;
    uint32_t num_qsa_layers;
    uint32_t max_comp_groups;
    uint32_t tokens;
    uint32_t idx_stride;         // 0 => 640; 9856 => fused qsa_qkv_idx
    uint32_t seqs;               // <= 1 => single-seq mode
    const int32_t* token_to_seq; // optional [tokens]
    const int32_t* seq_len;      // optional [seqs]
    const uint32_t* page_table;  // optional [seqs, pt_stride]
    uint32_t pt_stride;
    uint32_t scores_ws_rows; // 0 => 8 (legacy [8, max_comp_groups]), else [scores_ws_rows, max_comp_groups]
};
static_assert(sizeof(QsaIdxScoreArgs) == 136u, "QsaIdxScoreArgs size mismatch");

// Packed launch struct for `qsa_sparse_gqa_attn_and_gate` (128 B).
struct QsaAttnArgs {
    const __nv_bfloat16* q_in;    // [tokens, 16, 256]
    const __nv_bfloat16* gate_in; // [tokens, 16, 256]
    const void* kv_cache;         // paged_tokens kv_cache vram_vmm base
    const void* kv_host;          // paged_tokens kv_host ram_pool base
    const uint64_t* kv_cap;       // [1] live kv_cache VRAM bytes
    const int32_t* position;      // [tokens]
    const int32_t* slot;          // [seqs]
    const int32_t* topk_groups;   // [tokens, 512]
    const int32_t* topk_counts;   // [tokens]
    __nv_bfloat16* attn_out;      // [tokens, 16, 256]
    uint32_t qsa_layer_idx;
    uint32_t num_qsa_layers;
    uint32_t tokens;
    uint32_t max_context;
    const int32_t* token_to_seq; // optional [tokens]
    const int32_t* seq_len;      // optional [seqs]
    const uint32_t* page_table;  // optional [seqs, pt_stride]
    uint32_t seqs;               // <= 1 => single-seq mode
    uint32_t pt_stride;
};
static_assert(sizeof(QsaAttnArgs) == 128u, "QsaAttnArgs size mismatch");

// Packed launch struct for `qsa_sparse_gqa_attn_mma` & `qsa_sparse_gqa_prefill_mma` (144 B).
struct QsaAttnMmaArgs {
    const __nv_bfloat16* q_in;    // [tokens, 16, 256]
    const __nv_bfloat16* gate_in; // [tokens, 16, 256]
    const void* kv_cache;         // paged_tokens kv_cache vram_vmm base
    const void* kv_host;          // paged_tokens kv_host ram_pool base
    const uint64_t* kv_cap;       // [1] live kv_cache VRAM bytes
    const int32_t* position;      // [tokens]
    const int32_t* slot;          // [seqs]
    const int32_t* topk_groups;   // [tokens, 512]
    const int32_t* topk_counts;   // [tokens]
    __nv_bfloat16* attn_out;      // [tokens, 16, 256]
    float* partial_acc;           // [tokens * split_k, 16, 256] (used when gridDim.z > 1)
    float* partial_ml;            // [tokens * split_k, 16, 2]   (used when gridDim.z > 1)
    uint32_t qsa_layer_idx;
    uint32_t num_qsa_layers;
    uint32_t tokens;
    uint32_t max_context;
    const int32_t* token_to_seq; // optional [tokens]
    const int32_t* seq_len;      // optional [seqs]
    const uint32_t* page_table;  // optional [seqs, pt_stride]
    uint32_t seqs;               // <= 1 => single-seq mode
    uint32_t pt_stride;
};
static_assert(sizeof(QsaAttnMmaArgs) == 144u, "QsaAttnMmaArgs size mismatch");

// Packed launch struct for `qsa_sparse_gqa_reduce_gate` (40 B).
struct QsaReduceGateArgs {
    const float* partial_acc;     // [tokens * split_k, 16, 256]
    const float* partial_ml;      // [tokens * split_k, 16, 2]
    const __nv_bfloat16* gate_in; // [tokens, 16, 256]
    __nv_bfloat16* attn_out;      // [tokens, 16, 256]
    uint32_t tokens;
    uint32_t split_k;
};
static_assert(sizeof(QsaReduceGateArgs) == 40u, "QsaReduceGateArgs size mismatch");

} // extern "C"

template <int KV_MODE> __device__ __forceinline__ void qsa_qk_norm_rope_cache_impl(QsaPrepArgs a) {
    __shared__ float smem[256];
    __shared__ float s_cos[kQsaRopeHalf];
    __shared__ float s_sin[kQsaRopeHalf];
    __shared__ float red[8];
    uint32_t t = blockIdx.x;
    uint32_t h_blk = blockIdx.y;
    uint32_t d = threadIdx.x;
    if (t >= a.tokens || h_blk >= (kQsaQHeads + kQsaKvHeads)) {
        return;
    }

    int32_t p = a.position[t];
    if (p < 0) {
        p = 0;
    }
    if (static_cast<uint32_t>(p) >= a.max_context) {
        p = static_cast<int32_t>(a.max_context - 1u);
    }

    if (d < kQsaRopeHalf) {
        float c, s;
        rope_cos_sin_qsa_f64(static_cast<uint32_t>(p), d, c, s);
        s_cos[d] = c;
        s_sin[d] = s;
    }

    if (h_blk < kQsaQHeads) {
        uint32_t h = h_blk;
        uint32_t qg_s = (a.qg_stride != 0u) ? a.qg_stride : (kQsaQHeads * 2u * kQsaHeadDim);
        uint64_t qg_base = static_cast<uint64_t>(t) * qg_s + static_cast<uint64_t>(h) * (2u * kQsaHeadDim);
        float qv = __bfloat162float(a.q_and_gate[qg_base + d]);
        a.gate_out[(static_cast<uint64_t>(t) * kQsaQHeads + h) * kQsaHeadDim + d] =
            a.q_and_gate[qg_base + kQsaHeadDim + d];

        float sum_sq = block_reduce_sum_256(qv * qv, red);
        float inv_rms = rsqrtf(sum_sq * (1.0f / static_cast<float>(kQsaHeadDim)) + 1e-6f);
        float qn = __bfloat162float(__float2bfloat16(qv * inv_rms * (1.0f + __bfloat162float(a.q_norm_w[d]))));
        smem[d] = qn;
        __syncthreads();

        float out_v = qn;
        if (d < kQsaRopeDim) {
            uint32_t pair_idx = (d < kQsaRopeHalf) ? d : (d - kQsaRopeHalf);
            float c = s_cos[pair_idx];
            float s = s_sin[pair_idx];
            out_v = (d < kQsaRopeHalf) ? (qn * c - smem[d + kQsaRopeHalf] * s) : (qn * c + smem[pair_idx] * s);
        }
        a.q_out[(static_cast<uint64_t>(t) * kQsaQHeads + h) * kQsaHeadDim + d] = __float2bfloat16(out_v);
    } else {
        uint32_t kh = h_blk - kQsaQHeads;
        uint32_t kv_s = (a.kv_stride != 0u) ? a.kv_stride : (kQsaKvHeads * kQsaHeadDim);
        uint64_t kv_in_off = static_cast<uint64_t>(t) * kv_s + static_cast<uint64_t>(kh) * kQsaHeadDim + d;
        float kv = __bfloat162float(a.k_in[kv_in_off]);
        __nv_bfloat16 vv = a.v_in[kv_in_off];

        float sum_sq = block_reduce_sum_256(kv * kv, red);
        float inv_rms = rsqrtf(sum_sq * (1.0f / static_cast<float>(kQsaHeadDim)) + 1e-6f);
        float kn = __bfloat162float(__float2bfloat16(kv * inv_rms * (1.0f + __bfloat162float(a.k_norm_w[d]))));
        smem[d] = kn;
        __syncthreads();

        float out_k = kn;
        if (d < kQsaRopeDim) {
            uint32_t pair_idx = (d < kQsaRopeHalf) ? d : (d - kQsaRopeHalf);
            float c = s_cos[pair_idx];
            float s = s_sin[pair_idx];
            out_k = (d < kQsaRopeHalf) ? (kn * c - smem[d + kQsaRopeHalf] * s) : (kn * c + smem[pair_idx] * s);
        }

        uint32_t num_seqs = (a.seqs > 0u) ? a.seqs : 1u;
        uint32_t seq_idx =
            (num_seqs > 1u) ? ((a.token_to_seq != nullptr) ? static_cast<uint32_t>(a.token_to_seq[t]) : t) : 0u;
        if (seq_idx >= num_seqs) {
            seq_idx = num_seqs - 1u;
        }
        int32_t sl = a.slot[seq_idx];
        if (sl > 0) {
            uint32_t seq_len_s =
                (a.seq_len != nullptr) ? static_cast<uint32_t>(a.seq_len[seq_idx]) : static_cast<uint32_t>(p + 1);
            bool pt_pop = qsa_page_table_is_populated(a.page_table, a.pt_stride, num_seqs, seq_idx, seq_len_s);
            uint64_t page = qsa_resolve_phys_page(pt_pop, a.page_table, a.pt_stride, num_seqs, seq_idx, sl,
                                                  static_cast<uint64_t>(p) >> 4u);
            uint64_t off = static_cast<uint64_t>(p) & 15u;
            if constexpr (KV_MODE == kKvModeBf16) {
                constexpr uint64_t kVPageOffset = static_cast<uint64_t>(kQsaPageTokens) * kQsaKvHeads * kQsaHeadDim;
                uint64_t page_stride = static_cast<uint64_t>(a.num_qsa_layers) * (2ULL * kVPageOffset);
                uint64_t page_bytes = page_stride * sizeof(__nv_bfloat16);
                uint64_t live_vram_pages = (a.kv_cap != nullptr) ? (a.kv_cap[0] / page_bytes) : 0xFFFFFFFFFFFFFFFFULL;
                __nv_bfloat16* kv_tier =
                    (page < live_vram_pages)
                        ? (reinterpret_cast<__nv_bfloat16*>(a.kv_cache) + page * page_stride)
                        : (reinterpret_cast<__nv_bfloat16*>(a.kv_host) + (page - live_vram_pages) * page_stride);
                uint64_t layer_off = static_cast<uint64_t>(a.qsa_layer_idx) * (2ULL * kVPageOffset);
                uint64_t elem_in_kv = (off * kQsaKvHeads + kh) * kQsaHeadDim + d;
                kv_tier[layer_off + elem_in_kv] = __float2bfloat16(out_k);
                kv_tier[layer_off + kVPageOffset + elem_in_kv] = vv;
            } else {
                // Per-32-dim group quantized KV (each warp == 1 exact 32-dim group!):
                //   kKvModeFp8  -> FP8 E4M3FN K & V + FP16 scales (170 KiB/page)
                //   kKvModeQ8   -> symmetric Q8_0 (int8 [-127..127]) K & V + FP16 scales (170 KiB/page)
                //   kKvModeK8V4 -> symmetric Q8_0 K + symmetric int4 [-7..7] V + FP16 scales (130 KiB/page)
                uint32_t grp = d >> 5u;
                uint32_t lane = d & 31u;
                float kf = __bfloat162float(__float2bfloat16(out_k));
                float vf = __bfloat162float(vv);
                float k_max = fabsf(kf);
                float v_max = fabsf(vf);
#pragma unroll
                for (int offset = 16; offset > 0; offset >>= 1) {
                    k_max = fmaxf(k_max, __shfl_xor_sync(0xFFFFFFFFu, k_max, offset));
                    v_max = fmaxf(v_max, __shfl_xor_sync(0xFFFFFFFFu, v_max, offset));
                }
                constexpr float kInvKMax = (KV_MODE == kKvModeFp8) ? (1.0f / 448.0f) : (1.0f / 127.0f);
                constexpr float kInvVMax = (KV_MODE == kKvModeFp8)
                                               ? (1.0f / 448.0f)
                                               : ((KV_MODE == kKvModeK8V4) ? (1.0f / 7.0f) : (1.0f / 127.0f));
                __half k_sc_h = __float2half_rn(k_max * kInvKMax);
                __half v_sc_h = __float2half_rn(v_max * kInvVMax);
                float k_sc_f = __half2float(k_sc_h);
                float v_sc_f = __half2float(v_sc_h);
                if (k_max > 0.0f && k_sc_f == 0.0f) {
                    k_sc_h = __ushort_as_half(1u);
                    k_sc_f = __half2float(k_sc_h);
                }
                if (v_max > 0.0f && v_sc_f == 0.0f) {
                    v_sc_h = __ushort_as_half(1u);
                    v_sc_f = __half2float(v_sc_h);
                }
                float k_inv = (k_sc_f > 0.0f) ? (1.0f / k_sc_f) : 0.0f;
                float v_inv = (v_sc_f > 0.0f) ? (1.0f / v_sc_f) : 0.0f;

                constexpr uint64_t kLayerPageBytes =
                    (KV_MODE == kKvModeK8V4) ? kK8V4LayerPageBytes : (2ULL * kFp8HalfPageBytes);
                uint64_t page_bytes = static_cast<uint64_t>(a.num_qsa_layers) * kLayerPageBytes;
                uint64_t live_vram_pages = (a.kv_cap != nullptr) ? (a.kv_cap[0] / page_bytes) : 0xFFFFFFFFFFFFFFFFULL;
                uint8_t* kv_tier =
                    (page < live_vram_pages)
                        ? (reinterpret_cast<uint8_t*>(a.kv_cache) + page * page_bytes)
                        : (reinterpret_cast<uint8_t*>(a.kv_host) + (page - live_vram_pages) * page_bytes);
                uint8_t* layer_base = kv_tier + static_cast<uint64_t>(a.qsa_layer_idx) * kLayerPageBytes;
                uint64_t row_idx = off * kQsaKvHeads + kh;

                if constexpr (KV_MODE == kKvModeFp8) {
                    layer_base[row_idx * kQsaHeadDim + d] = f32_to_fp8_e4m3_dev(kf * k_inv);
                    layer_base[kFp8HalfPageBytes + row_idx * kQsaHeadDim + d] = f32_to_fp8_e4m3_dev(vf * v_inv);
                    if (lane == 0u) {
                        reinterpret_cast<__half*>(layer_base + kFp8DataPageBytes)[row_idx * kQsaFp8NumGrps + grp] =
                            k_sc_h;
                        reinterpret_cast<__half*>(layer_base + kFp8HalfPageBytes +
                                                  kFp8DataPageBytes)[row_idx * kQsaFp8NumGrps + grp] = v_sc_h;
                    }
                } else if constexpr (KV_MODE == kKvModeQ8) {
                    layer_base[row_idx * kQsaHeadDim + d] = quant_q8_dev(kf, k_inv);
                    layer_base[kFp8HalfPageBytes + row_idx * kQsaHeadDim + d] = quant_q8_dev(vf, v_inv);
                    if (lane == 0u) {
                        reinterpret_cast<__half*>(layer_base + kFp8DataPageBytes)[row_idx * kQsaFp8NumGrps + grp] =
                            k_sc_h;
                        reinterpret_cast<__half*>(layer_base + kFp8HalfPageBytes +
                                                  kFp8DataPageBytes)[row_idx * kQsaFp8NumGrps + grp] = v_sc_h;
                    }
                } else {
                    layer_base[row_idx * kQsaHeadDim + d] = quant_q8_dev(kf, k_inv);
                    int32_t vq = __float2int_rn(vf * v_inv);
                    if (vq > 7) {
                        vq = 7;
                    }
                    if (vq < -7) {
                        vq = -7;
                    }
                    uint32_t vnib = static_cast<uint32_t>(vq + 8);
                    uint32_t vnib_hi = __shfl_down_sync(0xFFFFFFFFu, vnib, 1);
                    if ((d & 1u) == 0u) {
                        layer_base[kFp8HalfPageBytes + row_idx * (kQsaHeadDim >> 1u) + (d >> 1u)] =
                            static_cast<uint8_t>(vnib | (vnib_hi << 4u));
                    }
                    if (lane == 0u) {
                        reinterpret_cast<__half*>(layer_base + kFp8DataPageBytes)[row_idx * kQsaFp8NumGrps + grp] =
                            k_sc_h;
                        reinterpret_cast<__half*>(layer_base + kFp8HalfPageBytes +
                                                  kQ4DataPageBytes)[row_idx * kQsaFp8NumGrps + grp] = v_sc_h;
                    }
                }
            }
        }
    }
}

extern "C" {

// Fused Q/gate split, (1+w) QK RMSNorm, partial RoPE (64/256), and paged BF16 KV cache append.
// Grid: (tokens, 18, 1), Block: (256, 1, 1).
__global__ void qsa_qk_norm_rope_cache(QsaPrepArgs a) {
    qsa_qk_norm_rope_cache_impl<kKvModeBf16>(a);
}

// Fused Q/gate split, (1+w) QK RMSNorm, partial RoPE (64/256), and paged FP8 E4M3FN KV cache append.
__global__ void qsa_qk_norm_rope_cache_fp8(QsaPrepArgs a) {
    qsa_qk_norm_rope_cache_impl<kKvModeFp8>(a);
}

// Fused Q/gate split, (1+w) QK RMSNorm, partial RoPE (64/256), and paged Q8_0 (k8v8) KV cache append.
__global__ void qsa_qk_norm_rope_cache_q8(QsaPrepArgs a) {
    qsa_qk_norm_rope_cache_impl<kKvModeQ8>(a);
}

// Fused Q/gate split, (1+w) QK RMSNorm, partial RoPE (64/256), and paged K8V4 KV cache append.
__global__ void qsa_qk_norm_rope_cache_k8v4(QsaPrepArgs a) {
    qsa_qk_norm_rope_cache_impl<kKvModeK8V4>(a);
}

// Device-adaptive-K wrappers for `qsa_qk_norm_rope_cache_*` (`spec_decode` single-graph adaptive draft shaping).
__global__ void qsa_qk_norm_rope_cache_ak(QsaPrepArgs a, const int32_t* active_k) {
    if (active_k != nullptr) {
        int32_t ak = active_k[0];
        if (ak >= 1 && static_cast<uint32_t>(ak) < a.tokens) {
            a.tokens = static_cast<uint32_t>(ak);
        }
    }
    qsa_qk_norm_rope_cache_impl<kKvModeBf16>(a);
}
__global__ void qsa_qk_norm_rope_cache_fp8_ak(QsaPrepArgs a, const int32_t* active_k) {
    if (active_k != nullptr) {
        int32_t ak = active_k[0];
        if (ak >= 1 && static_cast<uint32_t>(ak) < a.tokens) {
            a.tokens = static_cast<uint32_t>(ak);
        }
    }
    qsa_qk_norm_rope_cache_impl<kKvModeFp8>(a);
}
__global__ void qsa_qk_norm_rope_cache_q8_ak(QsaPrepArgs a, const int32_t* active_k) {
    if (active_k != nullptr) {
        int32_t ak = active_k[0];
        if (ak >= 1 && static_cast<uint32_t>(ak) < a.tokens) {
            a.tokens = static_cast<uint32_t>(ak);
        }
    }
    qsa_qk_norm_rope_cache_impl<kKvModeQ8>(a);
}
__global__ void qsa_qk_norm_rope_cache_k8v4_ak(QsaPrepArgs a, const int32_t* active_k) {
    if (active_k != nullptr) {
        int32_t ak = active_k[0];
        if (ak >= 1 && static_cast<uint32_t>(ak) < a.tokens) {
            a.tokens = static_cast<uint32_t>(ak);
        }
    }
    qsa_qk_norm_rope_cache_impl<kKvModeK8V4>(a);
}

} // extern "C"

template <bool FP8_IDX> __device__ __forceinline__ void qsa_indexer_update_k_impl(QsaIdxUpdateArgs a) {
    __shared__ float smem[128];
    __shared__ float s_cos[kQsaRopeHalf];
    __shared__ float s_sin[kQsaRopeHalf];
    __shared__ float red[4];
    __shared__ uint32_t s_contig_ok;
    uint32_t d = threadIdx.x;
    uint32_t stride = (a.idx_stride != 0u) ? a.idx_stride : 640u;
    uint32_t num_seqs = (a.seqs > 0u) ? a.seqs : 1u;
    uint32_t seq_idx = blockIdx.x;
    if (seq_idx >= num_seqs) {
        return;
    }
    uint32_t t_start = 0u;
    uint32_t t_end = a.tokens;
    if (num_seqs > 1u) {
        t_start = (a.cu_seqlens != nullptr) ? static_cast<uint32_t>(a.cu_seqlens[seq_idx]) : seq_idx;
        t_end = (a.cu_seqlens != nullptr) ? static_cast<uint32_t>(a.cu_seqlens[seq_idx + 1u]) : (seq_idx + 1u);
        if (t_end > a.tokens) {
            t_end = a.tokens;
        }
    }
    if (t_start >= t_end) {
        return;
    }
    if (seq_idx == 0u && a.spec_qsa_idx_qk != nullptr) {
        __nv_bfloat16* dst_l = a.spec_qsa_idx_qk + static_cast<uint64_t>(a.qsa_layer_idx) * 8u * 640u;
        uint32_t st_toks = (a.tokens < 8u) ? a.tokens : 8u;
        for (uint32_t st = 0u; st < st_toks; ++st) {
            dst_l[static_cast<uint64_t>(st) * 640u + 512u + d] =
                a.idx_qk[static_cast<uint64_t>(st) * stride + 512u + d];
        }
    }
    int32_t sl = a.slot[seq_idx];
    if (sl <= 0) {
        return;
    }

    uint32_t seq_len_s = (a.seq_len != nullptr) ? static_cast<uint32_t>(a.seq_len[seq_idx])
                                                : static_cast<uint32_t>(a.position[t_end - 1u] + 1);
    bool pt_pop = qsa_page_table_is_populated(a.page_table, a.pt_stride, num_seqs, seq_idx, seq_len_s);

    uint8_t* slot_base = a.rec_state + static_cast<uint64_t>(sl) * a.rec_slot_stride;
    __nv_bfloat16* tail_k = reinterpret_cast<__nv_bfloat16*>(slot_base + a.off_idx_tail_k) +
                            static_cast<uint64_t>(a.qsa_layer_idx) * kQsaCompressRatio * kQsaIdxDim;

    constexpr uint64_t kIdxGroupsPerPage = kQsaPageTokens / kQsaCompressRatio; // 4
    uint64_t idx_page_stride = static_cast<uint64_t>(a.num_qsa_layers) * kIdxGroupsPerPage * kQsaIdxDim;
    uint64_t fp8_page_bytes = static_cast<uint64_t>(a.num_qsa_layers) * kIdxFp8LayerPageBytes;
    uint64_t idx_page_bytes = FP8_IDX ? fp8_page_bytes : (idx_page_stride * sizeof(__nv_bfloat16));
    uint64_t live_idx_pages = (a.idx_cap != nullptr) ? (a.idx_cap[0] / idx_page_bytes) : 0xFFFFFFFFFFFFFFFFULL;
    uint64_t idx_layer_off = static_cast<uint64_t>(a.qsa_layer_idx) * kIdxGroupsPerPage * kQsaIdxDim;
    uint64_t fp8_layer_off = static_cast<uint64_t>(a.qsa_layer_idx) * kIdxFp8LayerPageBytes;

    auto idx_group_dst = [&](uint32_t g) -> __nv_bfloat16* {
        uint64_t page = qsa_resolve_phys_page(pt_pop, a.page_table, a.pt_stride, num_seqs, seq_idx, sl,
                                              static_cast<uint64_t>(g) >> 2u);
        uint64_t sub_g = static_cast<uint64_t>(g) & 3u;
        __nv_bfloat16* base =
            (page < live_idx_pages)
                ? (reinterpret_cast<__nv_bfloat16*>(a.idx_cache) + page * idx_page_stride)
                : (reinterpret_cast<__nv_bfloat16*>(a.idx_host) + (page - live_idx_pages) * idx_page_stride);
        return base + idx_layer_off + sub_g * kQsaIdxDim;
    };

    auto idx_fp8_layer_dst = [&](uint32_t g) -> uint8_t* {
        uint64_t page = qsa_resolve_phys_page(pt_pop, a.page_table, a.pt_stride, num_seqs, seq_idx, sl,
                                              static_cast<uint64_t>(g) >> 2u);
        uint8_t* base = (page < live_idx_pages)
                            ? (reinterpret_cast<uint8_t*>(a.idx_cache) + page * fp8_page_bytes)
                            : (reinterpret_cast<uint8_t*>(a.idx_host) + (page - live_idx_pages) * fp8_page_bytes);
        return base + fp8_layer_off;
    };

    float k_norm_w = 1.0f + __bfloat162float(a.k_norm_w[d]);
    int32_t pos0 = a.position[t_start];
    float t0 = (pos0 > 0) ? __bfloat162float(tail_k[0u * kQsaIdxDim + d]) : 0.0f;
    float t1 = (pos0 > 0) ? __bfloat162float(tail_k[1u * kQsaIdxDim + d]) : 0.0f;
    float t2 = (pos0 > 0) ? __bfloat162float(tail_k[2u * kQsaIdxDim + d]) : 0.0f;
    float t3 = (pos0 > 0) ? __bfloat162float(tail_k[3u * kQsaIdxDim + d]) : 0.0f;

    auto process_scalar_token = [&](uint32_t t) {
        int32_t p = a.position[t];
        if (p < 0) {
            return;
        }
        uint32_t slot_in_grp = static_cast<uint32_t>(p) & 3u;
        float raw_k = __bfloat162float(a.idx_qk[static_cast<uint64_t>(t) * stride + 512u + d]);
        if (slot_in_grp == 0u) {
            t0 = raw_k;
        } else if (slot_in_grp == 1u) {
            t1 = raw_k;
        } else if (slot_in_grp == 2u) {
            t2 = raw_k;
        } else {
            t3 = raw_k;
            uint32_t g = static_cast<uint32_t>(p) >> 2u;
            if (g < a.max_comp_groups) {
                float mean_k = __bfloat162float(__float2bfloat16(0.25f * (((t0 + t1) + t2) + t3)));
                float sum_sq = block_reduce_sum_128(mean_k * mean_k, red);
                float inv_rms = rsqrtf(sum_sq * (1.0f / static_cast<float>(kQsaIdxDim)) + 1e-6f);
                float kn = __bfloat162float(__float2bfloat16(mean_k * inv_rms * k_norm_w));
                smem[d] = kn;
                uint32_t p_start = g * kQsaCompressRatio;
                if (d < kQsaRopeHalf) {
                    float c, s;
                    rope_cos_sin_qsa_f64(p_start, d, c, s);
                    s_cos[d] = c;
                    s_sin[d] = s;
                }
                __syncthreads();

                float out_k = kn;
                if (d < kQsaRopeDim) {
                    uint32_t pair_idx = (d < kQsaRopeHalf) ? d : (d - kQsaRopeHalf);
                    float c = s_cos[pair_idx];
                    float s = s_sin[pair_idx];
                    out_k = (d < kQsaRopeHalf) ? (kn * c - smem[d + kQsaRopeHalf] * s) : (kn * c + smem[pair_idx] * s);
                }
                if constexpr (!FP8_IDX) {
                    idx_group_dst(g)[d] = __float2bfloat16(out_k);
                } else {
                    float amax = block_reduce_max_128(fabsf(out_k), red);
                    float sc = (amax > 0.0f) ? fmaxf(amax * (1.0f / 448.0f), 1e-30f) : 0.0f;
                    float inv_sc = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
                    uint8_t* layer_base = idx_fp8_layer_dst(g);
                    uint32_t sub_g = g & 3u;
                    layer_base[static_cast<uint64_t>(sub_g) * kQsaIdxDim + d] = f32_to_fp8_e4m3_dev(out_k * inv_sc);
                    if (d == 0u) {
                        reinterpret_cast<float*>(layer_base + kIdxFp8DataPageBytes)[sub_g] = sc;
                    }
                }
                __syncthreads();
            }
        }
    };

    // Process any leading tokens before a 4-aligned non-negative position.
    uint32_t t = t_start;
    while (t < t_end) {
        int32_t p = a.position[t];
        if (p >= 0 && (static_cast<uint32_t>(p) & 3u) == 0u) {
            break;
        }
        process_scalar_token(t);
        ++t;
    }

    // Fast path: 4 warps process 4 full 4-token groups in parallel (zero intra-group barriers).
    uint32_t rem_toks = t_end - t;
    uint32_t n_fast_grps = rem_toks >> 2u;
    if (n_fast_grps > 0u) {
        int32_t p_base = a.position[t];
        uint32_t fast_toks = n_fast_grps << 2u;
        if (d == 0u) {
            s_contig_ok = 1u;
        }
        __syncthreads();
        for (uint32_t i = d; i < fast_toks; i += 128u) {
            if (a.position[t + i] != p_base + static_cast<int32_t>(i)) {
                s_contig_ok = 0u;
            }
        }
        __syncthreads();

        if (s_contig_ok != 0u) {
            uint32_t warp = d >> 5u;
            uint32_t lane = d & 31u;
            float w0 = 1.0f + __bfloat162float(a.k_norm_w[0u + lane]);
            float w1 = 1.0f + __bfloat162float(a.k_norm_w[32u + lane]);
            float w2 = 1.0f + __bfloat162float(a.k_norm_w[64u + lane]);
            float w3 = 1.0f + __bfloat162float(a.k_norm_w[96u + lane]);
            uint32_t g_base = static_cast<uint32_t>(p_base) >> 2u;

            for (uint32_t gi = warp; gi < n_fast_grps; gi += 4u) {
                uint32_t g = g_base + gi;
                if (g < a.max_comp_groups) {
                    uint32_t tb = t + gi * 4u;
                    const __nv_bfloat16* r0 = a.idx_qk + static_cast<uint64_t>(tb + 0u) * stride + 512u;
                    const __nv_bfloat16* r1 = a.idx_qk + static_cast<uint64_t>(tb + 1u) * stride + 512u;
                    const __nv_bfloat16* r2 = a.idx_qk + static_cast<uint64_t>(tb + 2u) * stride + 512u;
                    const __nv_bfloat16* r3 = a.idx_qk + static_cast<uint64_t>(tb + 3u) * stride + 512u;

                    float m0 = __bfloat162float(
                        __float2bfloat16(0.25f * (((__bfloat162float(r0[0u + lane]) + __bfloat162float(r1[0u + lane])) +
                                                   __bfloat162float(r2[0u + lane])) +
                                                  __bfloat162float(r3[0u + lane]))));
                    float m1 = __bfloat162float(__float2bfloat16(
                        0.25f * (((__bfloat162float(r0[32u + lane]) + __bfloat162float(r1[32u + lane])) +
                                  __bfloat162float(r2[32u + lane])) +
                                 __bfloat162float(r3[32u + lane]))));
                    float m2 = __bfloat162float(__float2bfloat16(
                        0.25f * (((__bfloat162float(r0[64u + lane]) + __bfloat162float(r1[64u + lane])) +
                                  __bfloat162float(r2[64u + lane])) +
                                 __bfloat162float(r3[64u + lane]))));
                    float m3 = __bfloat162float(__float2bfloat16(
                        0.25f * (((__bfloat162float(r0[96u + lane]) + __bfloat162float(r1[96u + lane])) +
                                  __bfloat162float(r2[96u + lane])) +
                                 __bfloat162float(r3[96u + lane]))));

                    float rq0 = warp_reduce_sum(m0 * m0);
                    float rq1 = warp_reduce_sum(m1 * m1);
                    float rq2 = warp_reduce_sum(m2 * m2);
                    float rq3 = warp_reduce_sum(m3 * m3);
                    // Matches exact `block_reduce_sum_128` 4-lane butterfly order: (r0 + r2) + (r1 + r3).
                    float sum_sq = __shfl_sync(0xFFFFFFFFu, (rq0 + rq2) + (rq1 + rq3), 0);
                    float inv_rms = rsqrtf(sum_sq * (1.0f / static_cast<float>(kQsaIdxDim)) + 1e-6f);

                    float kn0 = __bfloat162float(__float2bfloat16(m0 * inv_rms * w0));
                    float kn1 = __bfloat162float(__float2bfloat16(m1 * inv_rms * w1));
                    float kn2 = __bfloat162float(__float2bfloat16(m2 * inv_rms * w2));
                    float kn3 = __bfloat162float(__float2bfloat16(m3 * inv_rms * w3));

                    uint32_t p_start = g * kQsaCompressRatio;
                    float c, s;
                    rope_cos_sin_qsa_f64(p_start, lane, c, s);
                    float out0 = kn0 * c - kn1 * s;
                    float out1 = kn1 * c + kn0 * s;

                    if constexpr (!FP8_IDX) {
                        __nv_bfloat16* dst_g = idx_group_dst(g);
                        dst_g[0u + lane] = __float2bfloat16(out0);
                        dst_g[32u + lane] = __float2bfloat16(out1);
                        dst_g[64u + lane] = __float2bfloat16(kn2);
                        dst_g[96u + lane] = __float2bfloat16(kn3);
                    } else {
                        float amax = fmaxf(fmaxf(fabsf(out0), fabsf(out1)), fmaxf(fabsf(kn2), fabsf(kn3)));
                        amax = warp_reduce_max_all(amax);
                        float sc = (amax > 0.0f) ? fmaxf(amax * (1.0f / 448.0f), 1e-30f) : 0.0f;
                        float inv_sc = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
                        uint8_t* layer_base = idx_fp8_layer_dst(g);
                        uint32_t sub_g = g & 3u;
                        uint8_t* dst_q = layer_base + static_cast<uint64_t>(sub_g) * kQsaIdxDim;
                        dst_q[0u + lane] = f32_to_fp8_e4m3_dev(out0 * inv_sc);
                        dst_q[32u + lane] = f32_to_fp8_e4m3_dev(out1 * inv_sc);
                        dst_q[64u + lane] = f32_to_fp8_e4m3_dev(kn2 * inv_sc);
                        dst_q[96u + lane] = f32_to_fp8_e4m3_dev(kn3 * inv_sc);
                        if (lane == 0u) {
                            reinterpret_cast<float*>(layer_base + kIdxFp8DataPageBytes)[sub_g] = sc;
                        }
                    }
                }
            }

            // Refresh `t0..t3` to the last fast group's raw keys for exact `tail_k` state parity.
            uint32_t tb_last = t + fast_toks - 4u;
            t0 = __bfloat162float(a.idx_qk[static_cast<uint64_t>(tb_last + 0u) * stride + 512u + d]);
            t1 = __bfloat162float(a.idx_qk[static_cast<uint64_t>(tb_last + 1u) * stride + 512u + d]);
            t2 = __bfloat162float(a.idx_qk[static_cast<uint64_t>(tb_last + 2u) * stride + 512u + d]);
            t3 = __bfloat162float(a.idx_qk[static_cast<uint64_t>(tb_last + 3u) * stride + 512u + d]);
            t += fast_toks;
            __syncthreads();
        }
    }

    for (; t < t_end; ++t) {
        process_scalar_token(t);
    }

    if (a.commit_state != 0u) {
        tail_k[0u * kQsaIdxDim + d] = __float2bfloat16(t0);
        tail_k[1u * kQsaIdxDim + d] = __float2bfloat16(t1);
        tail_k[2u * kQsaIdxDim + d] = __float2bfloat16(t2);
        tail_k[3u * kQsaIdxDim + d] = __float2bfloat16(t3);
    }
}

extern "C" {

// Update QSA compressed 4-token key groups (BF16) and tail. Grid: (1, 1, 1), Block: (128, 1, 1).
__global__ void qsa_indexer_update_k(QsaIdxUpdateArgs a) {
    qsa_indexer_update_k_impl<false>(a);
}

// Update QSA compressed 4-token key groups (per-128-dim FP8 E4M3FN + FP32 scale) and tail.
// Grid: (1, 1, 1), Block: (128, 1, 1).
__global__ void qsa_indexer_update_k_fp8(QsaIdxUpdateArgs a) {
    qsa_indexer_update_k_impl<true>(a);
}

// Helper to determine dynamic row stride and whether `scores_ws` (`[8, max_comp_groups]`) fits all `tokens` rows.
__device__ __forceinline__ void compute_idx_scores_layout(const QsaIdxScoreArgs& a, uint32_t& row_stride,
                                                          bool& fits_ws) {
    if (a.tokens <= 8u) {
        row_stride = a.max_comp_groups;
        fits_ws = true;
        return;
    }
    uint32_t max_cg = 0u;
    for (uint32_t i = 0u; i < a.tokens; ++i) {
        int32_t p = a.position[i];
        uint32_t cg = (p >= 0) ? (static_cast<uint32_t>(p + 1) >> 2u) : 0u;
        if (cg > a.max_comp_groups) {
            cg = a.max_comp_groups;
        }
        if (cg > max_cg) {
            max_cg = cg;
        }
    }
    if (max_cg <= kQsaGroupBudget) {
        row_stride = max_cg;
        fits_ws = true;
        return;
    }
    row_stride = (max_cg + 3u) & ~3u;
    if (row_stride > a.max_comp_groups) {
        row_stride = a.max_comp_groups;
    }
    uint64_t ws_rows = (a.scores_ws_rows != 0u) ? static_cast<uint64_t>(a.scores_ws_rows) : 8ULL;
    uint64_t cap_floats = ws_rows * static_cast<uint64_t>(a.max_comp_groups);
    fits_ws = (static_cast<uint64_t>(a.tokens) * static_cast<uint64_t>(row_stride) <= cap_floats);
}

// Register-accelerated deterministic ascending bitonic sort of `s_dst[0..511]` (256 active threads = 8 warps).
// Writes the final k=512 stage directly to `dst[0..511]` with zero extra SMEM round-trip.
__device__ __forceinline__ void bitonic_sort_512_256(int32_t* s_dst, int32_t* dst, uint32_t tid) {
    uint32_t warp_id = tid >> 5u;
    uint32_t lane = tid & 31u;
    uint32_t w_base = warp_id * 64u;
    if (tid < 256u) {
        int32_t x0 = s_dst[w_base + lane];
        int32_t x1 = s_dst[w_base + 32u + lane];
#pragma unroll
        for (uint32_t k = 2u; k <= 16u; k <<= 1u) {
            bool asc_sub = ((lane & k) == 0u);
#pragma unroll
            for (uint32_t j = k >> 1u; j > 0u; j >>= 1u) {
                x0 = warp_bitonic_step(x0, j, lane, asc_sub);
                x1 = warp_bitonic_step(x1, j, lane, asc_sub);
            }
        }
#pragma unroll
        for (uint32_t j = 16u; j > 0u; j >>= 1u) {
            x0 = warp_bitonic_step(x0, j, lane, true);
            x1 = warp_bitonic_step(x1, j, lane, false);
        }
        warp_bitonic_merge64(x0, x1, lane, (warp_id & 1u) == 0u);
        s_dst[w_base + lane] = x0;
        s_dst[w_base + 32u + lane] = x1;
    }
    __syncthreads();

#pragma unroll
    for (uint32_t k = 128u; k <= kQsaGroupBudget; k <<= 1u) {
        for (uint32_t j = k >> 1u; j >= 64u; j >>= 1u) {
            if (tid < 256u) {
                uint32_t i = ((tid & ~(j - 1u)) << 1u) | (tid & (j - 1u));
                uint32_t ixj = i | j;
                int32_t a_v = s_dst[i];
                int32_t b_v = s_dst[ixj];
                bool asc = ((i & k) == 0u);
                if ((a_v > b_v) == asc) {
                    s_dst[i] = b_v;
                    s_dst[ixj] = a_v;
                }
            }
            __syncthreads();
        }
        if (tid < 256u) {
            int32_t x0 = s_dst[w_base + lane];
            int32_t x1 = s_dst[w_base + 32u + lane];
            bool asc = ((w_base & k) == 0u);
            warp_bitonic_merge64(x0, x1, lane, asc);
            if (k < kQsaGroupBudget) {
                s_dst[w_base + lane] = x0;
                s_dst[w_base + 32u + lane] = x1;
            } else {
                dst[w_base + lane] = x0;
                dst[w_base + 32u + lane] = x1;
            }
        }
        if (k < kQsaGroupBudget) {
            __syncthreads();
        }
    }
}

// Shared 256-thread 11-11-10 radix top-512 + ascending bitonic sort epilogue over `sc_row[0..complete_groups-1]`
// given live Pass-1 histogram in `s_hist[0..2047]`.
__device__ __forceinline__ void radix_topk_256_epilogue(const float* sc_row, uint32_t complete_groups, uint32_t* s_hist,
                                                        uint32_t* s_cand_key, uint32_t* s_cand_idx, int32_t* s_dst,
                                                        uint32_t* s_warp_buf, uint32_t* s_found_b, uint32_t* s_found_c,
                                                        uint32_t* s_rem_k, uint32_t* s_write_cnt, uint32_t* s_cand_cnt,
                                                        int32_t* topk_groups, int32_t* topk_counts, uint32_t t,
                                                        uint32_t tid) {
    uint32_t warp_id = tid >> 5u;
    uint32_t lane = tid & 31u;

    radix_find_bucket_256(s_hist, 2048u, kQsaGroupBudget, s_warp_buf, s_found_b, s_found_c, s_rem_k);
    uint32_t b1 = *s_found_b;
    uint32_t c1 = *s_found_c;
    uint32_t rem1 = *s_rem_k;
    uint32_t pref1 = b1 << 21u;

    if (tid == 0u) {
        *s_write_cnt = 0u;
        *s_cand_cnt = 0u;
        topk_counts[t] = static_cast<int32_t>(kQsaGroupBudget);
    }
#pragma unroll
    for (uint32_t i = tid; i < 2048u; i += 256u) {
        s_hist[i] = 0u;
    }
    __syncthreads();

    bool aligned_sc = ((reinterpret_cast<uintptr_t>(sc_row) & 15u) == 0u);
    uint32_t loc_min = 0xFFFFFFFFu;
    uint32_t loc_max = 0u;
    auto pass1_item = [&](uint32_t g, float sc) {
        uint32_t key = float_to_sortable_u32(sc);
        uint32_t top11 = key >> 21u;
        if (top11 > b1 || (top11 == b1 && c1 == rem1)) {
            uint32_t pos = atomicAdd(s_write_cnt, 1u);
            if (pos < kQsaGroupBudget) {
                s_dst[pos] = static_cast<int32_t>(g);
            }
        } else if (top11 == b1) {
            if (key < loc_min) {
                loc_min = key;
            }
            if (key > loc_max) {
                loc_max = key;
            }
            uint32_t mid11 = (key >> 10u) & 0x7FFu;
            atomicAdd(&s_hist[mid11], 1u);
            if (c1 <= kQsaRadixCandCap) {
                uint32_t cp = atomicAdd(s_cand_cnt, 1u);
                if (cp < kQsaRadixCandCap) {
                    s_cand_key[cp] = key;
                    s_cand_idx[cp] = g;
                }
            }
        }
    };

    if (aligned_sc) {
        uint32_t vec_n = complete_groups >> 2u;
        const float4* sc4 = reinterpret_cast<const float4*>(sc_row);
        for (uint32_t vi = tid; vi < vec_n; vi += 256u) {
            float4 v = sc4[vi];
            uint32_t g0 = vi << 2u;
            pass1_item(g0 + 0u, v.x);
            pass1_item(g0 + 1u, v.y);
            pass1_item(g0 + 2u, v.z);
            pass1_item(g0 + 3u, v.w);
        }
        uint32_t tail_g = (vec_n << 2u) + tid;
        if (tail_g < complete_groups) {
            pass1_item(tail_g, sc_row[tail_g]);
        }
    } else {
        for (uint32_t g = tid; g < complete_groups; g += 256u) {
            pass1_item(g, sc_row[g]);
        }
    }
    __syncthreads();

    bool done = (c1 == rem1);
    uint32_t thresh = 0u;

    if (!done) {
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            uint32_t omin = __shfl_down_sync(0xFFFFFFFFu, loc_min, off);
            uint32_t omax = __shfl_down_sync(0xFFFFFFFFu, loc_max, off);
            if (omin < loc_min) {
                loc_min = omin;
            }
            if (omax > loc_max) {
                loc_max = omax;
            }
        }
        if (lane == 0u) {
            s_warp_buf[warp_id] = loc_min;
        }
        __syncthreads();
        if (tid == 0u) {
            uint32_t bmin = 0xFFFFFFFFu;
#pragma unroll
            for (uint32_t w = 0u; w < 8u; ++w) {
                if (s_warp_buf[w] < bmin) {
                    bmin = s_warp_buf[w];
                }
            }
            *s_found_b = bmin;
        }
        __syncthreads();
        if (lane == 0u) {
            s_warp_buf[warp_id] = loc_max;
        }
        __syncthreads();
        if (tid == 0u) {
            uint32_t bmax = 0u;
#pragma unroll
            for (uint32_t w = 0u; w < 8u; ++w) {
                if (s_warp_buf[w] > bmax) {
                    bmax = s_warp_buf[w];
                }
            }
            *s_found_c = bmax;
        }
        __syncthreads();
        uint32_t bmin_k = *s_found_b;
        uint32_t bmax_k = *s_found_c;
        if (bmin_k == bmax_k && bmin_k != 0xFFFFFFFFu) {
            thresh = bmin_k;
        } else {
            radix_find_bucket_256(s_hist, 2048u, rem1, s_warp_buf, s_found_b, s_found_c, s_rem_k);
            uint32_t b2 = *s_found_b;
            uint32_t c2 = *s_found_c;
            uint32_t rem2 = *s_rem_k;
            uint32_t pref2 = pref1 | (b2 << 10u);

#pragma unroll
            for (uint32_t i = tid; i < 1024u; i += 256u) {
                s_hist[i] = 0u;
            }
            __syncthreads();

            if (c1 <= kQsaRadixCandCap) {
                uint32_t n_cand = *s_cand_cnt;
                for (uint32_t i = tid; i < n_cand; i += 256u) {
                    uint32_t key = s_cand_key[i];
                    uint32_t mid11 = (key >> 10u) & 0x7FFu;
                    if (mid11 > b2 || (mid11 == b2 && c2 == rem2)) {
                        uint32_t pos = atomicAdd(s_write_cnt, 1u);
                        if (pos < kQsaGroupBudget) {
                            s_dst[pos] = static_cast<int32_t>(s_cand_idx[i]);
                        }
                    } else if (mid11 == b2) {
                        atomicAdd(&s_hist[key & 0x3FFu], 1u);
                    }
                }
                __syncthreads();

                if (c2 == rem2) {
                    done = true;
                } else {
                    radix_find_bucket_256(s_hist, 1024u, rem2, s_warp_buf, s_found_b, s_found_c, s_rem_k);
                    uint32_t b3 = *s_found_b;
                    uint32_t c3 = *s_found_c;
                    uint32_t rem3 = *s_rem_k;
                    thresh = pref2 | b3;

                    for (uint32_t i = tid; i < n_cand; i += 256u) {
                        uint32_t key = s_cand_key[i];
                        if ((key >> 10u) == (pref2 >> 10u)) {
                            if (key > thresh || (key == thresh && c3 == rem3)) {
                                uint32_t pos = atomicAdd(s_write_cnt, 1u);
                                if (pos < kQsaGroupBudget) {
                                    s_dst[pos] = static_cast<int32_t>(s_cand_idx[i]);
                                }
                            }
                        }
                    }
                    __syncthreads();
                    done = (c3 == rem3);
                }
            } else {
                auto pass2_item = [&](uint32_t g, float sc) {
                    uint32_t key = float_to_sortable_u32(sc);
                    if ((key >> 21u) == b1) {
                        uint32_t mid11 = (key >> 10u) & 0x7FFu;
                        if (mid11 > b2 || (mid11 == b2 && c2 == rem2)) {
                            uint32_t pos = atomicAdd(s_write_cnt, 1u);
                            if (pos < kQsaGroupBudget) {
                                s_dst[pos] = static_cast<int32_t>(g);
                            }
                        } else if (mid11 == b2) {
                            atomicAdd(&s_hist[key & 0x3FFu], 1u);
                        }
                    }
                };
                if (aligned_sc) {
                    uint32_t vec_n = complete_groups >> 2u;
                    const float4* sc4 = reinterpret_cast<const float4*>(sc_row);
                    for (uint32_t vi = tid; vi < vec_n; vi += 256u) {
                        float4 v = sc4[vi];
                        uint32_t g0 = vi << 2u;
                        pass2_item(g0 + 0u, v.x);
                        pass2_item(g0 + 1u, v.y);
                        pass2_item(g0 + 2u, v.z);
                        pass2_item(g0 + 3u, v.w);
                    }
                    uint32_t tail_g = (vec_n << 2u) + tid;
                    if (tail_g < complete_groups) {
                        pass2_item(tail_g, sc_row[tail_g]);
                    }
                } else {
                    for (uint32_t g = tid; g < complete_groups; g += 256u) {
                        pass2_item(g, sc_row[g]);
                    }
                }
                __syncthreads();

                if (c2 == rem2) {
                    done = true;
                } else {
                    radix_find_bucket_256(s_hist, 1024u, rem2, s_warp_buf, s_found_b, s_found_c, s_rem_k);
                    uint32_t b3 = *s_found_b;
                    uint32_t c3 = *s_found_c;
                    uint32_t rem3 = *s_rem_k;
                    thresh = pref2 | b3;

                    auto pass3_item = [&](uint32_t g, float sc) {
                        uint32_t key = float_to_sortable_u32(sc);
                        if ((key >> 10u) == (pref2 >> 10u)) {
                            if (key > thresh || (key == thresh && c3 == rem3)) {
                                uint32_t pos = atomicAdd(s_write_cnt, 1u);
                                if (pos < kQsaGroupBudget) {
                                    s_dst[pos] = static_cast<int32_t>(g);
                                }
                            }
                        }
                    };
                    if (aligned_sc) {
                        uint32_t vec_n = complete_groups >> 2u;
                        const float4* sc4 = reinterpret_cast<const float4*>(sc_row);
                        for (uint32_t vi = tid; vi < vec_n; vi += 256u) {
                            float4 v = sc4[vi];
                            uint32_t g0 = vi << 2u;
                            pass3_item(g0 + 0u, v.x);
                            pass3_item(g0 + 1u, v.y);
                            pass3_item(g0 + 2u, v.z);
                            pass3_item(g0 + 3u, v.w);
                        }
                        uint32_t tail_g = (vec_n << 2u) + tid;
                        if (tail_g < complete_groups) {
                            pass3_item(tail_g, sc_row[tail_g]);
                        }
                    } else {
                        for (uint32_t g = tid; g < complete_groups; g += 256u) {
                            pass3_item(g, sc_row[g]);
                        }
                    }
                    __syncthreads();
                    done = (c3 == rem3);
                }
            }
        }
    }

    if (!done) {
        uint32_t wpos = *s_write_cnt;
        for (uint32_t g_base = 0u; g_base < complete_groups && wpos < kQsaGroupBudget; g_base += 256u) {
            uint32_t g = g_base + tid;
            bool match = (g < complete_groups) && (float_to_sortable_u32(sc_row[g]) == thresh);
            uint32_t mask = __ballot_sync(0xFFFFFFFFu, match);
            uint32_t lane_off = __popc(mask & ((1u << lane) - 1u));
            uint32_t warp_cnt = __popc(mask);
            if (lane == 0u) {
                s_warp_buf[warp_id] = warp_cnt;
            }
            __syncthreads();

            uint32_t warp_off = 0u;
            uint32_t blk_cnt = 0u;
#pragma unroll
            for (uint32_t w = 0u; w < 8u; ++w) {
                if (w < warp_id) {
                    warp_off += s_warp_buf[w];
                }
                blk_cnt += s_warp_buf[w];
            }
            if (match) {
                uint32_t out_i = wpos + warp_off + lane_off;
                if (out_i < kQsaGroupBudget) {
                    s_dst[out_i] = static_cast<int32_t>(g);
                }
            }
            wpos += blk_cnt;
            __syncthreads();
        }
    }

    int32_t* dst = topk_groups + static_cast<uint64_t>(t) * kQsaGroupBudget;
    bitonic_sort_512_256(s_dst, dst, tid);
}

// Score compressed key groups and select deterministic top-512 groups via fused 11-11-10 radix select.
// Grid: (tokens, 1, 1), Block: (256, 1, 1).
__global__ void __launch_bounds__(256, 2) qsa_indexer_score_topk(QsaIdxScoreArgs a) {
    alignas(16) __shared__ __nv_bfloat16 s_q_bf16[kQsaIdxHeads][kQsaIdxDim];
    __shared__ uint32_t s_hist[2048];
    __shared__ uint32_t s_cand_key[kQsaRadixCandCap];
    __shared__ uint32_t s_cand_idx[kQsaRadixCandCap];
    __shared__ int32_t s_dst[kQsaGroupBudget];
    __shared__ uint32_t s_warp_buf[8];
    __shared__ uint32_t s_found_b;
    __shared__ uint32_t s_found_c;
    __shared__ uint32_t s_rem_k;
    __shared__ uint32_t s_write_cnt;
    __shared__ uint32_t s_cand_cnt;

    uint32_t t = blockIdx.x;
    uint32_t tid = threadIdx.x;
    if (t >= a.tokens) {
        return;
    }

    int32_t p = a.position[t];
    uint32_t num_seqs = (a.seqs > 0u) ? a.seqs : 1u;
    uint32_t seq_idx =
        (num_seqs > 1u) ? ((a.token_to_seq != nullptr) ? static_cast<uint32_t>(a.token_to_seq[t]) : t) : 0u;
    if (seq_idx >= num_seqs) {
        seq_idx = num_seqs - 1u;
    }
    int32_t sl = a.slot[seq_idx];
    uint32_t complete_groups = (p >= 0) ? (static_cast<uint32_t>(p + 1) >> 2u) : 0u;
    if (complete_groups > a.max_comp_groups) {
        complete_groups = a.max_comp_groups;
    }

    if (sl <= 0 || complete_groups <= kQsaGroupBudget) {
        if (tid == 0u) {
            a.topk_counts[t] = 0;
        }
        return;
    }
    uint32_t seq_len_s =
        (a.seq_len != nullptr) ? static_cast<uint32_t>(a.seq_len[seq_idx]) : static_cast<uint32_t>(p + 1);
    bool pt_pop = qsa_page_table_is_populated(a.page_table, a.pt_stride, num_seqs, seq_idx, seq_len_s);

    uint32_t warp_id = tid >> 5u;
    uint32_t lane = tid & 31u;

#pragma unroll
    for (uint32_t i = tid; i < 2048u; i += 256u) {
        s_hist[i] = 0u;
    }

    if (warp_id < kQsaIdxHeads) {
        uint32_t h = warp_id;
        uint32_t idx_s = (a.idx_stride != 0u) ? a.idx_stride : 640u;
        const __nv_bfloat16* qp = a.idx_qk + static_cast<uint64_t>(t) * idx_s + h * kQsaIdxDim;
        float q0 = __bfloat162float(qp[0u + lane]);
        float q1 = __bfloat162float(qp[32u + lane]);
        float q2 = __bfloat162float(qp[64u + lane]);
        float q3 = __bfloat162float(qp[96u + lane]);

        float w0 = 1.0f + __bfloat162float(a.q_norm_w[0u + lane]);
        float w1 = 1.0f + __bfloat162float(a.q_norm_w[32u + lane]);
        float w2 = 1.0f + __bfloat162float(a.q_norm_w[64u + lane]);
        float w3 = 1.0f + __bfloat162float(a.q_norm_w[96u + lane]);

        float sq0 = warp_reduce_sum(q0 * q0);
        float sq1 = warp_reduce_sum(q1 * q1);
        float sq2 = warp_reduce_sum(q2 * q2);
        float sq3 = warp_reduce_sum(q3 * q3);
        float sum_sq = __shfl_sync(0xFFFFFFFFu, ((sq0 + sq1) + sq2) + sq3, 0);
        float inv_rms = rsqrtf(sum_sq * (1.0f / static_cast<float>(kQsaIdxDim)) + 1e-6f);

        float qn0 = __bfloat162float(__float2bfloat16(q0 * inv_rms * w0));
        float qn1 = __bfloat162float(__float2bfloat16(q1 * inv_rms * w1));
        float qn2 = __bfloat162float(__float2bfloat16(q2 * inv_rms * w2));
        float qn3 = __bfloat162float(__float2bfloat16(q3 * inv_rms * w3));

        float c, s;
        rope_cos_sin_qsa_f64(static_cast<uint32_t>(p), lane, c, s);
        float out0 = qn0 * c - qn1 * s;
        float out1 = qn1 * c + qn0 * s;

        s_q_bf16[h][0u + lane] = __float2bfloat16(out0);
        s_q_bf16[h][32u + lane] = __float2bfloat16(out1);
        s_q_bf16[h][64u + lane] = __float2bfloat16(qn2);
        s_q_bf16[h][96u + lane] = __float2bfloat16(qn3);
    }
    __syncthreads();

    uint32_t qw_id = tid >> 3u;
    uint32_t ql = tid & 7u;
    uint32_t d_off = ql * 16u;

    float q0[16];
    float q1[16];
    float q2[16];
    float q3[16];
    {
        auto load_q_head = [&](uint32_t h, float dst_q[16]) {
            uint4 r0 = *reinterpret_cast<const uint4*>(&s_q_bf16[h][d_off]);
            uint4 r1 = *reinterpret_cast<const uint4*>(&s_q_bf16[h][d_off + 8u]);
            float2 f0 = bf16x2_u32_to_float2(r0.x);
            float2 f1 = bf16x2_u32_to_float2(r0.y);
            float2 f2 = bf16x2_u32_to_float2(r0.z);
            float2 f3 = bf16x2_u32_to_float2(r0.w);
            float2 f4 = bf16x2_u32_to_float2(r1.x);
            float2 f5 = bf16x2_u32_to_float2(r1.y);
            float2 f6 = bf16x2_u32_to_float2(r1.z);
            float2 f7 = bf16x2_u32_to_float2(r1.w);
            dst_q[0] = f0.x;
            dst_q[1] = f0.y;
            dst_q[2] = f1.x;
            dst_q[3] = f1.y;
            dst_q[4] = f2.x;
            dst_q[5] = f2.y;
            dst_q[6] = f3.x;
            dst_q[7] = f3.y;
            dst_q[8] = f4.x;
            dst_q[9] = f4.y;
            dst_q[10] = f5.x;
            dst_q[11] = f5.y;
            dst_q[12] = f6.x;
            dst_q[13] = f6.y;
            dst_q[14] = f7.x;
            dst_q[15] = f7.y;
        };
        load_q_head(0u, q0);
        load_q_head(1u, q1);
        load_q_head(2u, q2);
        load_q_head(3u, q3);
    }

    constexpr uint64_t kIdxGroupsPerPage = kQsaPageTokens / kQsaCompressRatio; // 4
    uint64_t idx_page_stride = static_cast<uint64_t>(a.num_qsa_layers) * kIdxGroupsPerPage * kQsaIdxDim;
    uint64_t idx_page_bytes = idx_page_stride * sizeof(__nv_bfloat16);
    uint64_t live_idx_pages = (a.idx_cap != nullptr) ? (a.idx_cap[0] / idx_page_bytes) : 0xFFFFFFFFFFFFFFFFULL;
    const __nv_bfloat16* idx_vram_layer = reinterpret_cast<const __nv_bfloat16*>(a.idx_cache) +
                                          static_cast<uint64_t>(a.qsa_layer_idx) * kIdxGroupsPerPage * kQsaIdxDim;
    const __nv_bfloat16* idx_host_layer = reinterpret_cast<const __nv_bfloat16*>(a.idx_host) +
                                          static_cast<uint64_t>(a.qsa_layer_idx) * kIdxGroupsPerPage * kQsaIdxDim;

    auto idx_group_src = [&](uint32_t g) -> const __nv_bfloat16* {
        uint64_t page = qsa_resolve_phys_page(pt_pop, a.page_table, a.pt_stride, num_seqs, seq_idx, sl,
                                              static_cast<uint64_t>(g) >> 2u);
        uint64_t sub_g = static_cast<uint64_t>(g) & 3u;
        const __nv_bfloat16* base = (page < live_idx_pages)
                                        ? (idx_vram_layer + page * idx_page_stride)
                                        : (idx_host_layer + (page - live_idx_pages) * idx_page_stride);
        return base + sub_g * kQsaIdxDim;
    };

    float* sc_row = a.scores_ws + static_cast<uint64_t>(t) * a.max_comp_groups;

    uint32_t n_full32 = complete_groups & ~31u;
    if (n_full32 > 0u) {
        const __nv_bfloat16* kp = idx_group_src(qw_id) + d_off;
        uint4 cur_lo = *reinterpret_cast<const uint4*>(kp);
        uint4 cur_hi = *reinterpret_cast<const uint4*>(kp + 8u);

        for (uint32_t base = 0u; base < n_full32; base += 32u) {
            uint4 nxt_lo = make_uint4(0u, 0u, 0u, 0u);
            uint4 nxt_hi = make_uint4(0u, 0u, 0u, 0u);
            if (base + 32u < n_full32) {
                const __nv_bfloat16* kp_nxt = idx_group_src(base + 32u + qw_id) + d_off;
                nxt_lo = *reinterpret_cast<const uint4*>(kp_nxt);
                nxt_hi = *reinterpret_cast<const uint4*>(kp_nxt + 8u);
            }

            float sc = score_one_idx_group_q8(cur_lo, cur_hi, q0, q1, q2, q3);
            uint32_t g = base + qw_id;
            bool is_leader = (ql == 0u);
            if (is_leader) {
                sc_row[g] = sc;
            }
            warp_agg_hist_add(s_hist, float_to_sortable_u32(sc) >> 21u, is_leader, lane);

            cur_lo = nxt_lo;
            cur_hi = nxt_hi;
        }
    }
    if (n_full32 < complete_groups) {
        uint32_t g = n_full32 + qw_id;
        bool valid_g = (g < complete_groups);
        uint4 klo = make_uint4(0u, 0u, 0u, 0u);
        uint4 khi = make_uint4(0u, 0u, 0u, 0u);
        if (valid_g) {
            const __nv_bfloat16* kp = idx_group_src(g) + d_off;
            klo = *reinterpret_cast<const uint4*>(kp);
            khi = *reinterpret_cast<const uint4*>(kp + 8u);
        }
        float sc = score_one_idx_group_q8(klo, khi, q0, q1, q2, q3);
        bool is_leader = (ql == 0u && valid_g);
        if (is_leader) {
            sc_row[g] = sc;
        }
        warp_agg_hist_add(s_hist, float_to_sortable_u32(sc) >> 21u, is_leader, lane);
    }
    __syncthreads();

    radix_topk_256_epilogue(sc_row, complete_groups, s_hist, s_cand_key, s_cand_idx, s_dst, s_warp_buf, &s_found_b,
                            &s_found_c, &s_rem_k, &s_write_cnt, &s_cand_cnt, a.topk_groups, a.topk_counts, t, tid);
}

// Long-context prefill fallback when `tokens * row_stride > 8 * max_comp_groups` (e.g. prefill beyond 16K..1M):
// reuses the fixed `[8, max_comp_groups]` `scores_ws` buffer across `num_slots = min(gridDim.x, cap / row_stride) >= 8`
// concurrent CTAs, using identical BF16 MMA scoring + 11-11-10 radix top-512 for 100% bit-exact chunk invariance!
// Grid: `(64, 1, 1)` (`when tokens >= 9`), Block: `(256, 1, 1)`.
__global__ void __launch_bounds__(256, 1) qsa_indexer_score_topk_chunked(QsaIdxScoreArgs a) {
    alignas(16) __shared__ __nv_bfloat16 s_q[8][136]; // 2,176 B (rows 0..3 = 4 Q heads, rows 4..7 = 0)
    __shared__ uint32_t s_hist[2048];                 // 8,192 B
    __shared__ alignas(16) union {
        __nv_bfloat16 k_tile[8][16][136]; // 34,816 B (8 warps x 16 groups x 136 BF16)
        struct {
            uint32_t cand_key[kQsaRadixCandCap]; // 8,192 B
            uint32_t cand_idx[kQsaRadixCandCap]; // 8,192 B
            int32_t dst[kQsaGroupBudget];        // 2,048 B
        } radix;
    } s_u;
    __shared__ uint32_t s_warp_buf[8];
    __shared__ uint32_t s_found_b;
    __shared__ uint32_t s_found_c;
    __shared__ uint32_t s_rem_k;
    __shared__ uint32_t s_write_cnt;
    __shared__ uint32_t s_cand_cnt;

    uint32_t row_stride = 0u;
    bool fits_ws = true;
    compute_idx_scores_layout(a, row_stride, fits_ws);
    if (fits_ws || row_stride == 0u) {
        return;
    }

    uint64_t ws_rows = (a.scores_ws_rows != 0u) ? static_cast<uint64_t>(a.scores_ws_rows) : 8ULL;
    uint64_t cap_floats = ws_rows * static_cast<uint64_t>(a.max_comp_groups);
    uint32_t num_slots = static_cast<uint32_t>(cap_floats / static_cast<uint64_t>(row_stride));
    if (num_slots == 0u) {
        num_slots = 1u;
    }
    if (num_slots > gridDim.x) {
        num_slots = gridDim.x;
    }
    if (blockIdx.x >= num_slots) {
        return;
    }

    uint32_t tid = threadIdx.x;
    uint32_t warp_id = tid >> 5u; // 0..7
    uint32_t lane = tid & 31u;    // 0..31
    int32_t sl = a.slot[0];
    uint32_t seq_len_0 = (a.seq_len != nullptr) ? static_cast<uint32_t>(a.seq_len[0])
                                                : static_cast<uint32_t>(a.position[a.tokens - 1u] + 1);
    bool pt_pop = qsa_page_table_is_populated(a.page_table, a.pt_stride, 1u, 0u, seq_len_0);
    uint32_t max_p = a.max_comp_groups * kQsaCompressRatio - 1u;
    float* sc_row = a.scores_ws + static_cast<uint64_t>(blockIdx.x) * row_stride;

    constexpr uint64_t kIdxGroupsPerPage = kQsaPageTokens / kQsaCompressRatio; // 4
    uint64_t idx_page_stride = static_cast<uint64_t>(a.num_qsa_layers) * kIdxGroupsPerPage * kQsaIdxDim;
    uint64_t idx_page_bytes = idx_page_stride * sizeof(__nv_bfloat16);
    uint64_t live_idx_pages = (a.idx_cap != nullptr) ? (a.idx_cap[0] / idx_page_bytes) : 0xFFFFFFFFFFFFFFFFULL;
    const __nv_bfloat16* idx_vram_layer = reinterpret_cast<const __nv_bfloat16*>(a.idx_cache) +
                                          static_cast<uint64_t>(a.qsa_layer_idx) * kIdxGroupsPerPage * kQsaIdxDim;
    const __nv_bfloat16* idx_host_layer = reinterpret_cast<const __nv_bfloat16*>(a.idx_host) +
                                          static_cast<uint64_t>(a.qsa_layer_idx) * kIdxGroupsPerPage * kQsaIdxDim;

    uint32_t cp_r0 = lane >> 4u;
    uint32_t cp_col = (lane & 15u) * 8u;
    uint32_t ldsm_a_row = lane & 15u;
    uint32_t ldsm_a_col = (lane >> 4u) * 8u;
    uint32_t ldsm_b_row = lane & 7u;
    uint32_t ldsm_b_col = ((lane >> 3u) & 1u) * 8u;
    uint32_t group_id = lane >> 2u;  // 0..7
    uint32_t tid_in_grp = lane & 3u; // 0..3
    constexpr float kInvSqrt128 = 0.08838834764831845f;

    float w0 = 1.0f + __bfloat162float(a.q_norm_w[0u + lane]);
    float w1 = 1.0f + __bfloat162float(a.q_norm_w[32u + lane]);
    float w2 = 1.0f + __bfloat162float(a.q_norm_w[64u + lane]);
    float w3 = 1.0f + __bfloat162float(a.q_norm_w[96u + lane]);

    for (uint32_t t = blockIdx.x; t < a.tokens; t += num_slots) {
        int32_t p = a.position[t];
        uint32_t complete_groups = (p >= 0) ? (static_cast<uint32_t>(p + 1) >> 2u) : 0u;
        if (complete_groups > a.max_comp_groups) {
            complete_groups = a.max_comp_groups;
        }
        if (sl <= 0 || complete_groups <= kQsaGroupBudget) {
            if (tid == 0u) {
                a.topk_counts[t] = 0;
            }
            __syncthreads();
            continue;
        }

#pragma unroll
        for (uint32_t i = tid; i < 2048u; i += 256u) {
            s_hist[i] = 0u;
        }

        if (warp_id < kQsaIdxHeads) {
            uint32_t h = warp_id;
            uint32_t idx_s = (a.idx_stride != 0u) ? a.idx_stride : 640u;
            const __nv_bfloat16* qp = a.idx_qk + static_cast<uint64_t>(t) * idx_s + h * kQsaIdxDim;
            float q0 = __bfloat162float(qp[0u + lane]);
            float q1 = __bfloat162float(qp[32u + lane]);
            float q2 = __bfloat162float(qp[64u + lane]);
            float q3 = __bfloat162float(qp[96u + lane]);

            float sq0 = warp_reduce_sum(q0 * q0);
            float sq1 = warp_reduce_sum(q1 * q1);
            float sq2 = warp_reduce_sum(q2 * q2);
            float sq3 = warp_reduce_sum(q3 * q3);
            float sum_sq = __shfl_sync(0xFFFFFFFFu, ((sq0 + sq1) + sq2) + sq3, 0);
            float inv_rms = rsqrtf(sum_sq * (1.0f / static_cast<float>(kQsaIdxDim)) + 1e-6f);

            float qn0 = __bfloat162float(__float2bfloat16(q0 * inv_rms * w0));
            float qn1 = __bfloat162float(__float2bfloat16(q1 * inv_rms * w1));
            float qn2 = __bfloat162float(__float2bfloat16(q2 * inv_rms * w2));
            float qn3 = __bfloat162float(__float2bfloat16(q3 * inv_rms * w3));

            uint32_t rp = static_cast<uint32_t>(p);
            if (rp > max_p) {
                rp = max_p;
            }
            float c, s;
            rope_cos_sin_qsa_f64(rp, lane, c, s);
            float out0 = qn0 * c - qn1 * s;
            float out1 = qn1 * c + qn0 * s;

            s_q[h][0u + lane] = __float2bfloat16(out0);
            s_q[h][32u + lane] = __float2bfloat16(out1);
            s_q[h][64u + lane] = __float2bfloat16(qn2);
            s_q[h][96u + lane] = __float2bfloat16(qn3);
        } else {
            __nv_bfloat16 z = __float2bfloat16(0.0f);
            s_q[warp_id][0u + lane] = z;
            s_q[warp_id][32u + lane] = z;
            s_q[warp_id][64u + lane] = z;
            s_q[warp_id][96u + lane] = z;
        }
        __syncthreads();

        uint32_t n_tiles = (complete_groups + 15u) >> 4u;
        for (uint32_t ti = warp_id; ti < n_tiles; ti += 8u) {
            uint32_t g_tile = ti << 4u;
            uint4 z4 = {0u, 0u, 0u, 0u};
#pragma unroll
            for (uint32_t rb = 0u; rb < 16u; rb += 2u) {
                uint32_t r = rb + cp_r0;
                uint32_t g = g_tile + r;
                if (g < complete_groups) {
                    uint64_t page = qsa_resolve_phys_page(pt_pop, a.page_table, a.pt_stride, 1u, 0u, sl,
                                                          static_cast<uint64_t>(g) >> 2u);
                    uint64_t sub_g = static_cast<uint64_t>(g) & 3u;
                    if (page < live_idx_pages) {
                        const __nv_bfloat16* src =
                            idx_vram_layer + page * idx_page_stride + sub_g * kQsaIdxDim + cp_col;
                        cp_async_cg_16(&s_u.k_tile[warp_id][r][cp_col], src);
                    } else {
                        const __nv_bfloat16* src =
                            idx_host_layer + (page - live_idx_pages) * idx_page_stride + sub_g * kQsaIdxDim + cp_col;
                        *reinterpret_cast<uint4*>(&s_u.k_tile[warp_id][r][cp_col]) =
                            *reinterpret_cast<const uint4*>(src);
                    }
                } else {
                    *reinterpret_cast<uint4*>(&s_u.k_tile[warp_id][r][cp_col]) = z4;
                }
            }
            cp_async_commit();
            cp_async_wait_all();
            __syncwarp();

            float d0 = 0.0f;
            float d1 = 0.0f;
            float d2 = 0.0f;
            float d3 = 0.0f;
#pragma unroll
            for (uint32_t k = 0u; k < kQsaIdxDim; k += 16u) {
                uint32_t a0, a1, a2, a3;
                uint32_t b0, b1;
                ldmatrix_x4_b16(a0, a1, a2, a3, &s_u.k_tile[warp_id][ldsm_a_row][k + ldsm_a_col]);
                ldmatrix_x2_b16(b0, b1, &s_q[ldsm_b_row][k + ldsm_b_col]);
                mma_m16n8k16_bf16_acc(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);
            }

            float p0 = fmaxf(d0, 0.0f) + fmaxf(d1, 0.0f);
            float p1 = fmaxf(d2, 0.0f) + fmaxf(d3, 0.0f);
            float sc0 = (p0 + __shfl_xor_sync(0xFFFFFFFFu, p0, 1)) * kInvSqrt128;
            float sc1 = (p1 + __shfl_xor_sync(0xFFFFFFFFu, p1, 1)) * kInvSqrt128;

            uint32_t g0 = g_tile + group_id;
            uint32_t g1 = g0 + 8u;
            bool ok0 = (tid_in_grp == 0u && g0 < complete_groups);
            bool ok1 = (tid_in_grp == 0u && g1 < complete_groups);
            if (ok0) {
                sc_row[g0] = sc0;
            }
            if (ok1) {
                sc_row[g1] = sc1;
            }
            warp_agg_hist_add(s_hist, float_to_sortable_u32(sc0) >> 21u, ok0, lane);
            warp_agg_hist_add(s_hist, float_to_sortable_u32(sc1) >> 21u, ok1, lane);
            __syncwarp();
        }
        __syncthreads();

        radix_topk_256_epilogue(sc_row, complete_groups, s_hist, s_u.radix.cand_key, s_u.radix.cand_idx, s_u.radix.dst,
                                s_warp_buf, &s_found_b, &s_found_c, &s_rem_k, &s_write_cnt, &s_cand_cnt, a.topk_groups,
                                a.topk_counts, t, tid);
        __syncthreads();
    }
}

// Stage 1 of split-SM QSA indexer: stream `comp_k` ONCE across all 128 SMs and score up to 8 tokens/CTA
// simultaneously via BF16 Tensor Core `mma.sync.aligned.m16n8k16` (`K[16, 128] @ Q[8, 128]^T`).
// Grid: `(1, 128, 1)` for `tokens <= 8`, `(ceil_div(tokens, 8), 8, 1)` for `tokens >= 9`; Block: `(128, 1, 1)`.
// Bit-exact chunk invariance across all chunk sizes (every `(t, g)` uses identical BF16 MMA math).
__global__ void __launch_bounds__(128, 2) qsa_indexer_score_split(QsaIdxScoreArgs a) {
    // 4 N-tiles x 8 rows (2 tokens x 4 Q heads) x 136 BF16 stride (0 bank conflicts): 8,704 B.
    alignas(16) __shared__ __nv_bfloat16 s_q[4][8][136];
    // Per-warp double-buffered K tiles [4 warps][2 bufs][16 groups][136 BF16]: 34,816 B (0 syncs in loop!).
    alignas(16) __shared__ __nv_bfloat16 s_k[4][2][16][136];
    __shared__ uint32_t s_cg[8];
    __shared__ int32_t s_pos[8];

    uint32_t num_seqs = (a.seqs > 0u) ? a.seqs : 1u;
    uint32_t seq_idx = 0u;
    uint32_t t_base = 0u;
    uint32_t n_tok_blk = 0u;
    if (num_seqs > 1u) {
        seq_idx = blockIdx.x;
        if (seq_idx >= num_seqs) {
            return;
        }
        t_base = seq_idx;
        n_tok_blk = (t_base < a.tokens) ? 1u : 0u;
    } else {
        t_base = blockIdx.x * 8u;
        n_tok_blk = (t_base < a.tokens) ? (a.tokens - t_base) : 0u;
        if (n_tok_blk > 8u) {
            n_tok_blk = 8u;
        }
    }
    int32_t sl = a.slot[seq_idx];
    if (sl <= 0 || n_tok_blk == 0u) {
        return;
    }

    uint32_t row_stride = 0u;
    bool fits_ws = true;
    compute_idx_scores_layout(a, row_stride, fits_ws);
    if (!fits_ws || row_stride == 0u) {
        return;
    }

    uint32_t tid = threadIdx.x;
    uint32_t warp = tid >> 5u; // 0..3
    uint32_t lane = tid & 31u; // 0..31

    if (tid < 8u) {
        uint32_t cg = 0u;
        int32_t p = 0;
        if (tid < n_tok_blk) {
            p = a.position[t_base + tid];
            cg = (p >= 0) ? (static_cast<uint32_t>(p + 1) >> 2u) : 0u;
            if (cg > a.max_comp_groups) {
                cg = a.max_comp_groups;
            }
        }
        s_cg[tid] = cg;
        s_pos[tid] = p;
    }
    __syncthreads();

    uint32_t max_cg = 0u;
#pragma unroll
    for (uint32_t lt = 0u; lt < 8u; ++lt) {
        uint32_t cg = s_cg[lt];
        if (cg > kQsaGroupBudget && cg > max_cg) {
            max_cg = cg;
        }
    }
    if (max_cg == 0u) {
        return;
    }
    uint32_t seq_len_s =
        (a.seq_len != nullptr) ? static_cast<uint32_t>(a.seq_len[seq_idx]) : (max_cg * kQsaCompressRatio);
    bool pt_pop = qsa_page_table_is_populated(a.page_table, a.pt_stride, num_seqs, seq_idx, seq_len_s);

    // Normalize + partial-RoPE all active tokens' 4 Q heads into `s_q[nt][0..7][0..127]` across 4 warps.
    // Compute `(c, s)` ONCE per token (not 4x per head) and reuse across all 4 Q heads in registers!
    uint32_t n_nt = (n_tok_blk + 1u) >> 1u; // 1..4 N-tiles (each covers 2 tokens x 4 heads = 8 rows)
    uint32_t max_p = a.max_comp_groups * kQsaCompressRatio - 1u;
    uint32_t idx_s = (a.idx_stride != 0u) ? a.idx_stride : 640u;
    float w0 = 1.0f + __bfloat162float(a.q_norm_w[0u + lane]);
    float w1 = 1.0f + __bfloat162float(a.q_norm_w[32u + lane]);
    float w2 = 1.0f + __bfloat162float(a.q_norm_w[64u + lane]);
    float w3 = 1.0f + __bfloat162float(a.q_norm_w[96u + lane]);

    for (uint32_t lt = warp; lt < n_nt * 2u; lt += 4u) {
        uint32_t nt = lt >> 1u;
        uint32_t r_base = (lt & 1u) << 2u;
        if (lt < n_tok_blk && s_cg[lt] > kQsaGroupBudget) {
            uint32_t t = t_base + lt;
            uint32_t rp = static_cast<uint32_t>(s_pos[lt]);
            if (rp > max_p) {
                rp = max_p;
            }
            float c, s;
            rope_cos_sin_qsa_f64(rp, lane, c, s);
            const __nv_bfloat16* qp_tok = a.idx_qk + static_cast<uint64_t>(t) * idx_s;
#pragma unroll
            for (uint32_t h = 0u; h < kQsaIdxHeads; ++h) {
                const __nv_bfloat16* qp = qp_tok + h * kQsaIdxDim;
                float q0 = __bfloat162float(qp[0u + lane]);
                float q1 = __bfloat162float(qp[32u + lane]);
                float q2 = __bfloat162float(qp[64u + lane]);
                float q3 = __bfloat162float(qp[96u + lane]);

                float sq0 = warp_reduce_sum(q0 * q0);
                float sq1 = warp_reduce_sum(q1 * q1);
                float sq2 = warp_reduce_sum(q2 * q2);
                float sq3 = warp_reduce_sum(q3 * q3);
                float sum_sq = __shfl_sync(0xFFFFFFFFu, ((sq0 + sq1) + sq2) + sq3, 0);
                float inv_rms = rsqrtf(sum_sq * (1.0f / static_cast<float>(kQsaIdxDim)) + 1e-6f);

                float qn0 = __bfloat162float(__float2bfloat16(q0 * inv_rms * w0));
                float qn1 = __bfloat162float(__float2bfloat16(q1 * inv_rms * w1));
                float qn2 = __bfloat162float(__float2bfloat16(q2 * inv_rms * w2));
                float qn3 = __bfloat162float(__float2bfloat16(q3 * inv_rms * w3));

                float out0 = qn0 * c - qn1 * s;
                float out1 = qn1 * c + qn0 * s;

                uint32_t r = r_base + h;
                s_q[nt][r][0u + lane] = __float2bfloat16(out0);
                s_q[nt][r][32u + lane] = __float2bfloat16(out1);
                s_q[nt][r][64u + lane] = __float2bfloat16(qn2);
                s_q[nt][r][96u + lane] = __float2bfloat16(qn3);
            }
        } else {
            __nv_bfloat16 z = __float2bfloat16(0.0f);
#pragma unroll
            for (uint32_t h = 0u; h < kQsaIdxHeads; ++h) {
                uint32_t r = r_base + h;
                s_q[nt][r][0u + lane] = z;
                s_q[nt][r][32u + lane] = z;
                s_q[nt][r][64u + lane] = z;
                s_q[nt][r][96u + lane] = z;
            }
        }
    }
    __syncthreads();

    uint32_t n_tiles = (max_cg + 15u) >> 4u;
    uint32_t tiles_per_blk = (n_tiles + gridDim.y - 1u) / gridDim.y;
    uint32_t t_lo = blockIdx.y * tiles_per_blk;
    uint32_t t_hi = t_lo + tiles_per_blk;
    if (t_hi > n_tiles) {
        t_hi = n_tiles;
    }
    uint32_t first_ti = t_lo + warp;
    if (first_ti >= t_hi) {
        return;
    }

    constexpr uint64_t kIdxGroupsPerPage = kQsaPageTokens / kQsaCompressRatio; // 4
    uint64_t idx_page_stride = static_cast<uint64_t>(a.num_qsa_layers) * kIdxGroupsPerPage * kQsaIdxDim;
    uint64_t idx_page_bytes = idx_page_stride * sizeof(__nv_bfloat16);
    uint64_t live_idx_pages = (a.idx_cap != nullptr) ? (a.idx_cap[0] / idx_page_bytes) : 0xFFFFFFFFFFFFFFFFULL;
    const __nv_bfloat16* idx_vram_layer = reinterpret_cast<const __nv_bfloat16*>(a.idx_cache) +
                                          static_cast<uint64_t>(a.qsa_layer_idx) * kIdxGroupsPerPage * kQsaIdxDim;
    const __nv_bfloat16* idx_host_layer = reinterpret_cast<const __nv_bfloat16*>(a.idx_host) +
                                          static_cast<uint64_t>(a.qsa_layer_idx) * kIdxGroupsPerPage * kQsaIdxDim;

    uint32_t cp_r0 = lane >> 4u;         // 0..1 (2 rows per wave x 8 waves = 16 rows)
    uint32_t cp_col = (lane & 15u) * 8u; // 0, 8, ..., 120 (16B per lane -> 256B full row)
    uint32_t ldsm_a_row = lane & 15u;
    uint32_t ldsm_a_col = (lane >> 4u) * 8u;
    uint32_t ldsm_b_row = lane & 7u;
    uint32_t ldsm_b_col = ((lane >> 3u) & 1u) * 8u;
    uint32_t group_id = lane >> 2u;  // 0..7
    uint32_t tid_in_grp = lane & 3u; // 0..3 (0,1 -> token A; 2,3 -> token B)
    constexpr float kInvSqrt128 = 0.08838834764831845f;

    auto issue_k_tile = [&](uint32_t ti, uint32_t buf) {
        uint32_t g_base = ti << 4u;
        uint64_t lp0 = static_cast<uint64_t>(g_base) >> 2u;
        if (g_base + 16u <= max_cg) {
            uint64_t p0 = qsa_resolve_phys_page(pt_pop, a.page_table, a.pt_stride, num_seqs, seq_idx, sl, lp0 + 0ULL);
            uint64_t p1 = qsa_resolve_phys_page(pt_pop, a.page_table, a.pt_stride, num_seqs, seq_idx, sl, lp0 + 1ULL);
            uint64_t p2 = qsa_resolve_phys_page(pt_pop, a.page_table, a.pt_stride, num_seqs, seq_idx, sl, lp0 + 2ULL);
            uint64_t p3 = qsa_resolve_phys_page(pt_pop, a.page_table, a.pt_stride, num_seqs, seq_idx, sl, lp0 + 3ULL);
            if (p0 < live_idx_pages && p1 < live_idx_pages && p2 < live_idx_pages && p3 < live_idx_pages) {
#pragma unroll
                for (uint32_t rb = 0u; rb < 16u; rb += 2u) {
                    uint32_t r = rb + cp_r0;
                    uint64_t page = (rb < 4u) ? p0 : ((rb < 8u) ? p1 : ((rb < 12u) ? p2 : p3));
                    uint64_t sub_g = r & 3u;
                    const __nv_bfloat16* src = idx_vram_layer + page * idx_page_stride + sub_g * kQsaIdxDim + cp_col;
                    cp_async_cg_16(&s_k[warp][buf][r][cp_col], src);
                }
                cp_async_commit();
                return;
            }
        }
        uint4 z = {0u, 0u, 0u, 0u};
#pragma unroll
        for (uint32_t rb = 0u; rb < 16u; rb += 2u) {
            uint32_t r = rb + cp_r0;
            uint32_t g = g_base + r;
            if (g < max_cg) {
                uint64_t page = qsa_resolve_phys_page(pt_pop, a.page_table, a.pt_stride, num_seqs, seq_idx, sl,
                                                      static_cast<uint64_t>(g) >> 2u);
                uint64_t sub_g = static_cast<uint64_t>(g) & 3u;
                if (page < live_idx_pages) {
                    const __nv_bfloat16* src = idx_vram_layer + page * idx_page_stride + sub_g * kQsaIdxDim + cp_col;
                    cp_async_cg_16(&s_k[warp][buf][r][cp_col], src);
                } else {
                    const __nv_bfloat16* src =
                        idx_host_layer + (page - live_idx_pages) * idx_page_stride + sub_g * kQsaIdxDim + cp_col;
                    *reinterpret_cast<uint4*>(&s_k[warp][buf][r][cp_col]) = *reinterpret_cast<const uint4*>(src);
                }
            } else {
                *reinterpret_cast<uint4*>(&s_k[warp][buf][r][cp_col]) = z;
            }
        }
        cp_async_commit();
    };

    uint32_t cur_buf = 0u;
    issue_k_tile(first_ti, cur_buf);

    for (uint32_t ti = first_ti; ti < t_hi; ti += 4u) {
        uint32_t nxt_ti = ti + 4u;
        uint32_t nxt_buf = cur_buf ^ 1u;
        bool has_nxt = (nxt_ti < t_hi);
        if (has_nxt) {
            issue_k_tile(nxt_ti, nxt_buf);
            cp_async_wait_1();
        } else {
            cp_async_wait_all();
        }
        __syncwarp();

        uint32_t g_tile = ti << 4u;
        uint32_t g0 = g_tile + group_id;
        uint32_t g1 = g0 + 8u;

        for (uint32_t nt = 0u; nt < n_nt; ++nt) {
            uint32_t lt0 = nt << 1u;
            uint32_t lt1 = lt0 + 1u;
            uint32_t cg0 = s_cg[lt0];
            uint32_t cg1 = (lt1 < n_tok_blk) ? s_cg[lt1] : 0u;
            bool act0 = (cg0 > kQsaGroupBudget && g_tile < cg0);
            bool act1 = (cg1 > kQsaGroupBudget && g_tile < cg1);
            if (!act0 && !act1) {
                continue;
            }

            float d0 = 0.0f;
            float d1 = 0.0f;
            float d2 = 0.0f;
            float d3 = 0.0f;
#pragma unroll
            for (uint32_t k = 0u; k < kQsaIdxDim; k += 16u) {
                uint32_t a0, a1, a2, a3;
                uint32_t b0, b1;
                ldmatrix_x4_b16(a0, a1, a2, a3, &s_k[warp][cur_buf][ldsm_a_row][k + ldsm_a_col]);
                ldmatrix_x2_b16(b0, b1, &s_q[nt][ldsm_b_row][k + ldsm_b_col]);
                mma_m16n8k16_bf16_acc(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);
            }

            // ReLU + sum all 4 heads via a single XOR-1 shuffle (tid_in_grp 0^1 = token A, 2^3 = token B).
            float p0 = fmaxf(d0, 0.0f) + fmaxf(d1, 0.0f);
            float p1 = fmaxf(d2, 0.0f) + fmaxf(d3, 0.0f);
            float sc0 = (p0 + __shfl_xor_sync(0xFFFFFFFFu, p0, 1)) * kInvSqrt128;
            float sc1 = (p1 + __shfl_xor_sync(0xFFFFFFFFu, p1, 1)) * kInvSqrt128;

            if (tid_in_grp == 0u && act0) {
                float* sc_row = a.scores_ws + static_cast<uint64_t>(t_base + lt0) * row_stride;
                if (g0 < cg0) {
                    sc_row[g0] = sc0;
                }
                if (g1 < cg0) {
                    sc_row[g1] = sc1;
                }
            } else if (tid_in_grp == 2u && act1) {
                float* sc_row = a.scores_ws + static_cast<uint64_t>(t_base + lt1) * row_stride;
                if (g0 < cg1) {
                    sc_row[g0] = sc0;
                }
                if (g1 < cg1) {
                    sc_row[g1] = sc1;
                }
            }
        }
        cur_buf = nxt_buf;
    }
}

// Stage 1 of split-SM QSA indexer (FP8 E4M3FN compressed keys + FP16 Q Tensor Core MMA).
// Scans `330 MiB` at 1M context 100% in VRAM via double-buffered `cp.async.cg.16` + exact `cvt.rn.f16x2.e4m3x2`.
// Grid: `(1, 128, 1)` for `tokens <= 8`, `(ceil_div(tokens, 8), 8, 1)` for `tokens >= 9`; Block: `(128, 1, 1)`.
__device__ __forceinline__ void qsa_indexer_score_split_fp8_impl(QsaIdxScoreArgs a) {
    // 4 N-tiles x 8 rows (2 tokens x 4 Q heads) x 136 FP16 stride (0 bank conflicts): 8,704 B.
    alignas(16) __shared__ uint16_t s_q[4][8][136];
    // Per-warp double-buffered FP8 K tiles [4 warps][2 bufs][16 groups][144 B] (16B aligned, 0 conflicts): 18,432 B.
    alignas(16) __shared__ uint8_t s_k[4][2][16][144];
    // Per-warp double-buffered per-group FP32 scales [4 warps][2 bufs][16]: 512 B.
    alignas(16) __shared__ float s_sc[4][2][16];
    __shared__ uint32_t s_cg[8];
    __shared__ int32_t s_pos[8];

    uint32_t num_seqs = (a.seqs > 0u) ? a.seqs : 1u;
    uint32_t seq_idx = 0u;
    uint32_t t_base = 0u;
    uint32_t n_tok_blk = 0u;
    if (num_seqs > 1u) {
        seq_idx = blockIdx.x;
        if (seq_idx >= num_seqs) {
            return;
        }
        t_base = seq_idx;
        n_tok_blk = (t_base < a.tokens) ? 1u : 0u;
    } else {
        t_base = blockIdx.x * 8u;
        n_tok_blk = (t_base < a.tokens) ? (a.tokens - t_base) : 0u;
        if (n_tok_blk > 8u) {
            n_tok_blk = 8u;
        }
    }
    int32_t sl = a.slot[seq_idx];
    if (sl <= 0 || n_tok_blk == 0u) {
        return;
    }

    uint32_t row_stride = 0u;
    bool fits_ws = true;
    compute_idx_scores_layout(a, row_stride, fits_ws);
    if (!fits_ws || row_stride == 0u) {
        return;
    }

    uint32_t tid = threadIdx.x;
    uint32_t warp = tid >> 5u; // 0..3
    uint32_t lane = tid & 31u; // 0..31

    if (tid < 8u) {
        uint32_t cg = 0u;
        int32_t p = 0;
        if (tid < n_tok_blk) {
            p = a.position[t_base + tid];
            cg = (p >= 0) ? (static_cast<uint32_t>(p + 1) >> 2u) : 0u;
            if (cg > a.max_comp_groups) {
                cg = a.max_comp_groups;
            }
        }
        s_cg[tid] = cg;
        s_pos[tid] = p;
    }
    __syncthreads();

    uint32_t max_cg = 0u;
#pragma unroll
    for (uint32_t lt = 0u; lt < 8u; ++lt) {
        uint32_t cg = s_cg[lt];
        if (cg > kQsaGroupBudget && cg > max_cg) {
            max_cg = cg;
        }
    }
    if (max_cg == 0u) {
        return;
    }
    uint32_t seq_len_s =
        (a.seq_len != nullptr) ? static_cast<uint32_t>(a.seq_len[seq_idx]) : (max_cg * kQsaCompressRatio);
    bool pt_pop = qsa_page_table_is_populated(a.page_table, a.pt_stride, num_seqs, seq_idx, seq_len_s);

    uint32_t n_nt = (n_tok_blk + 1u) >> 1u;
    uint32_t max_p = a.max_comp_groups * kQsaCompressRatio - 1u;
    uint32_t idx_s = (a.idx_stride != 0u) ? a.idx_stride : 640u;
    float w0 = 1.0f + __bfloat162float(a.q_norm_w[0u + lane]);
    float w1 = 1.0f + __bfloat162float(a.q_norm_w[32u + lane]);
    float w2 = 1.0f + __bfloat162float(a.q_norm_w[64u + lane]);
    float w3 = 1.0f + __bfloat162float(a.q_norm_w[96u + lane]);

    for (uint32_t lt = warp; lt < n_nt * 2u; lt += 4u) {
        uint32_t nt = lt >> 1u;
        uint32_t r_base = (lt & 1u) << 2u;
        if (lt < n_tok_blk && s_cg[lt] > kQsaGroupBudget) {
            uint32_t t = t_base + lt;
            uint32_t rp = static_cast<uint32_t>(s_pos[lt]);
            if (rp > max_p) {
                rp = max_p;
            }
            float c, s;
            rope_cos_sin_qsa_f64(rp, lane, c, s);
            const __nv_bfloat16* qp_tok = a.idx_qk + static_cast<uint64_t>(t) * idx_s;
#pragma unroll
            for (uint32_t h = 0u; h < kQsaIdxHeads; ++h) {
                const __nv_bfloat16* qp = qp_tok + h * kQsaIdxDim;
                float q0 = __bfloat162float(qp[0u + lane]);
                float q1 = __bfloat162float(qp[32u + lane]);
                float q2 = __bfloat162float(qp[64u + lane]);
                float q3 = __bfloat162float(qp[96u + lane]);

                float sq0 = warp_reduce_sum(q0 * q0);
                float sq1 = warp_reduce_sum(q1 * q1);
                float sq2 = warp_reduce_sum(q2 * q2);
                float sq3 = warp_reduce_sum(q3 * q3);
                float sum_sq = __shfl_sync(0xFFFFFFFFu, ((sq0 + sq1) + sq2) + sq3, 0);
                float inv_rms = rsqrtf(sum_sq * (1.0f / static_cast<float>(kQsaIdxDim)) + 1e-6f);

                float qn0 = __bfloat162float(__float2bfloat16(q0 * inv_rms * w0));
                float qn1 = __bfloat162float(__float2bfloat16(q1 * inv_rms * w1));
                float qn2 = __bfloat162float(__float2bfloat16(q2 * inv_rms * w2));
                float qn3 = __bfloat162float(__float2bfloat16(q3 * inv_rms * w3));

                float out0 = qn0 * c - qn1 * s;
                float out1 = qn1 * c + qn0 * s;

                uint32_t r = r_base + h;
                s_q[nt][r][0u + lane] = __half_as_ushort(__float2half_rn(out0));
                s_q[nt][r][32u + lane] = __half_as_ushort(__float2half_rn(out1));
                s_q[nt][r][64u + lane] = __half_as_ushort(__float2half_rn(qn2));
                s_q[nt][r][96u + lane] = __half_as_ushort(__float2half_rn(qn3));
            }
        } else {
#pragma unroll
            for (uint32_t h = 0u; h < kQsaIdxHeads; ++h) {
                uint32_t r = r_base + h;
                s_q[nt][r][0u + lane] = 0u;
                s_q[nt][r][32u + lane] = 0u;
                s_q[nt][r][64u + lane] = 0u;
                s_q[nt][r][96u + lane] = 0u;
            }
        }
    }
    __syncthreads();

    uint32_t n_tiles = (max_cg + 15u) >> 4u;
    uint32_t tiles_per_blk = (n_tiles + gridDim.y - 1u) / gridDim.y;
    uint32_t t_lo = blockIdx.y * tiles_per_blk;
    uint32_t t_hi = t_lo + tiles_per_blk;
    if (t_hi > n_tiles) {
        t_hi = n_tiles;
    }
    uint32_t first_ti = t_lo + warp;
    if (first_ti >= t_hi) {
        return;
    }

    uint64_t fp8_page_bytes = static_cast<uint64_t>(a.num_qsa_layers) * kIdxFp8LayerPageBytes;
    uint64_t live_idx_pages = (a.idx_cap != nullptr) ? (a.idx_cap[0] / fp8_page_bytes) : 0xFFFFFFFFFFFFFFFFULL;
    uint64_t fp8_layer_off = static_cast<uint64_t>(a.qsa_layer_idx) * kIdxFp8LayerPageBytes;
    const uint8_t* idx_vram_layer = reinterpret_cast<const uint8_t*>(a.idx_cache) + fp8_layer_off;
    const uint8_t* idx_host_layer = reinterpret_cast<const uint8_t*>(a.idx_host) + fp8_layer_off;

    uint32_t cp_r0 = lane >> 3u;         // 0..3 (4 rows per wave x 4 waves = 16 rows)
    uint32_t cp_col = (lane & 7u) * 16u; // 0, 16, ..., 112 (16B per lane -> 128B full row)
    uint32_t ldsm_b_row = lane & 7u;
    uint32_t ldsm_b_col = ((lane >> 3u) & 1u) * 8u;
    uint32_t group_id = lane >> 2u;  // 0..7
    uint32_t tid_in_grp = lane & 3u; // 0..3
    constexpr float kInvSqrt128 = 0.08838834764831845f;

    auto issue_k_tile = [&](uint32_t ti, uint32_t buf) {
        uint32_t g_base = ti << 4u;
        uint64_t lp0 = static_cast<uint64_t>(g_base) >> 2u;
        if (g_base + 16u <= max_cg) {
            uint64_t p0 = qsa_resolve_phys_page(pt_pop, a.page_table, a.pt_stride, num_seqs, seq_idx, sl, lp0 + 0ULL);
            uint64_t p1 = qsa_resolve_phys_page(pt_pop, a.page_table, a.pt_stride, num_seqs, seq_idx, sl, lp0 + 1ULL);
            uint64_t p2 = qsa_resolve_phys_page(pt_pop, a.page_table, a.pt_stride, num_seqs, seq_idx, sl, lp0 + 2ULL);
            uint64_t p3 = qsa_resolve_phys_page(pt_pop, a.page_table, a.pt_stride, num_seqs, seq_idx, sl, lp0 + 3ULL);
            if (p0 < live_idx_pages && p1 < live_idx_pages && p2 < live_idx_pages && p3 < live_idx_pages) {
#pragma unroll
                for (uint32_t rb = 0u; rb < 16u; rb += 4u) {
                    uint32_t r = rb + cp_r0;
                    uint64_t page = (rb == 0u) ? p0 : ((rb == 4u) ? p1 : ((rb == 8u) ? p2 : p3));
                    uint64_t sub_g = r & 3u;
                    const uint8_t* src = idx_vram_layer + page * fp8_page_bytes + sub_g * kQsaIdxDim + cp_col;
                    cp_async_cg_16(&s_k[warp][buf][r][cp_col], src);
                }
                if (lane < 4u) {
                    uint64_t sc_page = (lane == 0u) ? p0 : ((lane == 1u) ? p1 : ((lane == 2u) ? p2 : p3));
                    const uint8_t* sc_src = idx_vram_layer + sc_page * fp8_page_bytes + kIdxFp8DataPageBytes;
                    cp_async_cg_16(&s_sc[warp][buf][lane * 4u], sc_src);
                }
                cp_async_commit();
                return;
            }
        }
        uint4 z = {0u, 0u, 0u, 0u};
#pragma unroll
        for (uint32_t rb = 0u; rb < 16u; rb += 4u) {
            uint32_t r = rb + cp_r0;
            uint32_t g = g_base + r;
            if (g < max_cg) {
                uint64_t page = qsa_resolve_phys_page(pt_pop, a.page_table, a.pt_stride, num_seqs, seq_idx, sl,
                                                      static_cast<uint64_t>(g) >> 2u);
                uint64_t sub_g = static_cast<uint64_t>(g) & 3u;
                if (page < live_idx_pages) {
                    const uint8_t* src = idx_vram_layer + page * fp8_page_bytes + sub_g * kQsaIdxDim + cp_col;
                    cp_async_cg_16(&s_k[warp][buf][r][cp_col], src);
                } else {
                    const uint8_t* src =
                        idx_host_layer + (page - live_idx_pages) * fp8_page_bytes + sub_g * kQsaIdxDim + cp_col;
                    *reinterpret_cast<uint4*>(&s_k[warp][buf][r][cp_col]) = *reinterpret_cast<const uint4*>(src);
                }
            } else {
                *reinterpret_cast<uint4*>(&s_k[warp][buf][r][cp_col]) = z;
            }
        }
        if (lane < 16u) {
            uint32_t g = g_base + lane;
            if (g < max_cg) {
                uint64_t page = qsa_resolve_phys_page(pt_pop, a.page_table, a.pt_stride, num_seqs, seq_idx, sl,
                                                      static_cast<uint64_t>(g) >> 2u);
                uint64_t sub_g = static_cast<uint64_t>(g) & 3u;
                const uint8_t* pbase = (page < live_idx_pages)
                                           ? (idx_vram_layer + page * fp8_page_bytes)
                                           : (idx_host_layer + (page - live_idx_pages) * fp8_page_bytes);
                s_sc[warp][buf][lane] = reinterpret_cast<const float*>(pbase + kIdxFp8DataPageBytes)[sub_g];
            } else {
                s_sc[warp][buf][lane] = 0.0f;
            }
        }
        cp_async_commit();
    };

    uint32_t cur_buf = 0u;
    issue_k_tile(first_ti, cur_buf);

    for (uint32_t ti = first_ti; ti < t_hi; ti += 4u) {
        uint32_t nxt_ti = ti + 4u;
        uint32_t nxt_buf = cur_buf ^ 1u;
        bool has_nxt = (nxt_ti < t_hi);
        if (has_nxt) {
            issue_k_tile(nxt_ti, nxt_buf);
            cp_async_wait_1();
        } else {
            cp_async_wait_all();
        }
        __syncwarp();

        uint32_t g_tile = ti << 4u;
        uint32_t g0 = g_tile + group_id;
        uint32_t g1 = g0 + 8u;
        float sc_k0 = s_sc[warp][cur_buf][group_id] * kInvSqrt128;
        float sc_k1 = s_sc[warp][cur_buf][group_id + 8u] * kInvSqrt128;

        for (uint32_t nt = 0u; nt < n_nt; ++nt) {
            uint32_t lt0 = nt << 1u;
            uint32_t lt1 = lt0 + 1u;
            uint32_t cg0 = s_cg[lt0];
            uint32_t cg1 = (lt1 < n_tok_blk) ? s_cg[lt1] : 0u;
            bool act0 = (cg0 > kQsaGroupBudget && g_tile < cg0);
            bool act1 = (cg1 > kQsaGroupBudget && g_tile < cg1);
            if (!act0 && !act1) {
                continue;
            }

            float d0 = 0.0f;
            float d1 = 0.0f;
            float d2 = 0.0f;
            float d3 = 0.0f;
#pragma unroll
            for (uint32_t k = 0u; k < kQsaIdxDim; k += 16u) {
                uint32_t a0 = fp8x2_to_f16x2_u32(
                    *reinterpret_cast<const uint16_t*>(&s_k[warp][cur_buf][group_id][k + tid_in_grp * 2u]));
                uint32_t a1 = fp8x2_to_f16x2_u32(
                    *reinterpret_cast<const uint16_t*>(&s_k[warp][cur_buf][group_id + 8u][k + tid_in_grp * 2u]));
                uint32_t a2 = fp8x2_to_f16x2_u32(
                    *reinterpret_cast<const uint16_t*>(&s_k[warp][cur_buf][group_id][k + 8u + tid_in_grp * 2u]));
                uint32_t a3 = fp8x2_to_f16x2_u32(
                    *reinterpret_cast<const uint16_t*>(&s_k[warp][cur_buf][group_id + 8u][k + 8u + tid_in_grp * 2u]));
                uint32_t b0, b1;
                ldmatrix_x2_b16(b0, b1, &s_q[nt][ldsm_b_row][k + ldsm_b_col]);
                mma_m16n8k16_f16_acc(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);
            }

            float p0 = fmaxf(d0, 0.0f) + fmaxf(d1, 0.0f);
            float p1 = fmaxf(d2, 0.0f) + fmaxf(d3, 0.0f);
            float sc0 = (p0 + __shfl_xor_sync(0xFFFFFFFFu, p0, 1)) * sc_k0;
            float sc1 = (p1 + __shfl_xor_sync(0xFFFFFFFFu, p1, 1)) * sc_k1;

            if (tid_in_grp == 0u && act0) {
                float* sc_row = a.scores_ws + static_cast<uint64_t>(t_base + lt0) * row_stride;
                if (g0 < cg0) {
                    sc_row[g0] = sc0;
                }
                if (g1 < cg0) {
                    sc_row[g1] = sc1;
                }
            } else if (tid_in_grp == 2u && act1) {
                float* sc_row = a.scores_ws + static_cast<uint64_t>(t_base + lt1) * row_stride;
                if (g0 < cg1) {
                    sc_row[g0] = sc0;
                }
                if (g1 < cg1) {
                    sc_row[g1] = sc1;
                }
            }
        }
        __syncwarp();
        cur_buf = nxt_buf;
    }
}

__global__ void __launch_bounds__(128, 3) qsa_indexer_score_split_fp8(QsaIdxScoreArgs a) {
    qsa_indexer_score_split_fp8_impl(a);
}

__global__ void __launch_bounds__(128, 3) qsa_indexer_score_split_fp8_ak(QsaIdxScoreArgs a, const int32_t* active_k) {
    if (active_k != nullptr) {
        int32_t ak = active_k[0];
        if (ak >= 1 && static_cast<uint32_t>(ak) < a.tokens) {
            a.tokens = static_cast<uint32_t>(ak);
        }
    }
    qsa_indexer_score_split_fp8_impl(a);
}

// Long-context prefill fallback for FP8 E4M3FN compressed keys (when `tokens * row_stride > scores_ws`, i.e. > 64K
// prefill): 2 queries/CTA fill 100% of `m16n8k16` N=8 Tensor Core (2x fewer FP8 K reads) with 1-pass exact radix!
// Bit-exact with `qsa_indexer_score_split_fp8` + `qsa_indexer_radix_topk`.
// Grid: `(128, 1, 1)` (`when tokens >= 9`), Block: `(256, 1, 1)`.
__global__ void __launch_bounds__(256, 2) qsa_indexer_score_topk_chunked_fp8(QsaIdxScoreArgs a) {
    alignas(16) __shared__ uint16_t s_q[8][136]; // 2,176 B (rows 0..3 = query 0, rows 4..7 = query 1)
    __shared__ uint32_t s_hist[2][2048];         // 16,384 B
    __shared__ alignas(16) union {
        struct {
            uint8_t k_tile[8][16][144]; // 18,432 B
            float k_sc[8][16];          // 512 B
        } fp8;
        struct {
            uint32_t cand_key[kQsaRadixCandCap]; // 8,192 B
            uint32_t cand_idx[kQsaRadixCandCap]; // 8,192 B
            int32_t dst[kQsaGroupBudget];        // 2,048 B
        } radix;
    } s_u; // 37,504 B total SMEM (<= 48 KiB -> 2 CTAs/SM!)
    __shared__ uint32_t s_warp_buf[8];
    __shared__ uint32_t s_found_b;
    __shared__ uint32_t s_found_c;
    __shared__ uint32_t s_rem_k;
    __shared__ uint32_t s_write_cnt;
    __shared__ uint32_t s_cand_cnt;

    uint32_t row_stride = 0u;
    bool fits_ws = true;
    compute_idx_scores_layout(a, row_stride, fits_ws);
    if (fits_ws || row_stride == 0u) {
        return;
    }

    uint64_t ws_rows = (a.scores_ws_rows != 0u) ? static_cast<uint64_t>(a.scores_ws_rows) : 8ULL;
    uint64_t cap_floats = ws_rows * static_cast<uint64_t>(a.max_comp_groups);
    uint32_t total_row_slots = static_cast<uint32_t>(cap_floats / static_cast<uint64_t>(row_stride));
    if (total_row_slots == 0u) {
        total_row_slots = 1u;
    }
    bool pair_mode = (total_row_slots >= 2u);
    uint32_t num_ctas = pair_mode ? (total_row_slots >> 1u) : 1u;
    if (num_ctas > gridDim.x) {
        num_ctas = gridDim.x;
    }
    if (blockIdx.x >= num_ctas) {
        return;
    }

    uint32_t tid = threadIdx.x;
    uint32_t warp_id = tid >> 5u; // 0..7
    uint32_t lane = tid & 31u;    // 0..31
    int32_t sl = a.slot[0];
    uint32_t seq_len_0 = (a.seq_len != nullptr) ? static_cast<uint32_t>(a.seq_len[0])
                                                : static_cast<uint32_t>(a.position[a.tokens - 1u] + 1);
    bool pt_pop = qsa_page_table_is_populated(a.page_table, a.pt_stride, 1u, 0u, seq_len_0);
    uint32_t max_p = a.max_comp_groups * kQsaCompressRatio - 1u;
    float* sc_row0 = a.scores_ws + static_cast<uint64_t>(pair_mode ? (blockIdx.x * 2u) : 0u) * row_stride;
    float* sc_row1 = pair_mode ? (sc_row0 + row_stride) : sc_row0;

    uint64_t fp8_page_bytes = static_cast<uint64_t>(a.num_qsa_layers) * kIdxFp8LayerPageBytes;
    uint64_t live_idx_pages = (a.idx_cap != nullptr) ? (a.idx_cap[0] / fp8_page_bytes) : 0xFFFFFFFFFFFFFFFFULL;
    uint64_t fp8_layer_off = static_cast<uint64_t>(a.qsa_layer_idx) * kIdxFp8LayerPageBytes;
    const uint8_t* idx_vram_layer = reinterpret_cast<const uint8_t*>(a.idx_cache) + fp8_layer_off;
    const uint8_t* idx_host_layer = reinterpret_cast<const uint8_t*>(a.idx_host) + fp8_layer_off;

    uint32_t cp_r0 = lane >> 3u;
    uint32_t cp_col = (lane & 7u) * 16u;
    uint32_t ldsm_b_row = lane & 7u;
    uint32_t ldsm_b_col = ((lane >> 3u) & 1u) * 8u;
    uint32_t group_id = lane >> 2u;  // 0..7
    uint32_t tid_in_grp = lane & 3u; // 0..3
    constexpr float kInvSqrt128 = 0.08838834764831845f;

    float w0 = 1.0f + __bfloat162float(a.q_norm_w[0u + lane]);
    float w1 = 1.0f + __bfloat162float(a.q_norm_w[32u + lane]);
    float w2 = 1.0f + __bfloat162float(a.q_norm_w[64u + lane]);
    float w3 = 1.0f + __bfloat162float(a.q_norm_w[96u + lane]);

    uint32_t step_t = pair_mode ? (num_ctas * 2u) : num_ctas;
    uint32_t start_t = pair_mode ? (blockIdx.x * 2u) : blockIdx.x;
    uint32_t idx_s = (a.idx_stride != 0u) ? a.idx_stride : 640u;

    for (uint32_t t0 = start_t; t0 < a.tokens; t0 += step_t) {
        uint32_t t1 = t0 + 1u;
        bool has_t1 = pair_mode && (t1 < a.tokens);

        int32_t p0_i = a.position[t0];
        uint32_t cg0 = (p0_i >= 0) ? (static_cast<uint32_t>(p0_i + 1) >> 2u) : 0u;
        if (cg0 > a.max_comp_groups) {
            cg0 = a.max_comp_groups;
        }
        bool active0 = (sl > 0 && cg0 > kQsaGroupBudget);
        if (!active0 && tid == 0u) {
            a.topk_counts[t0] = 0;
        }

        int32_t p1_i = has_t1 ? a.position[t1] : -1;
        uint32_t cg1 = (has_t1 && p1_i >= 0) ? (static_cast<uint32_t>(p1_i + 1) >> 2u) : 0u;
        if (cg1 > a.max_comp_groups) {
            cg1 = a.max_comp_groups;
        }
        bool active1 = (has_t1 && sl > 0 && cg1 > kQsaGroupBudget);
        if (has_t1 && !active1 && tid == 0u) {
            a.topk_counts[t1] = 0;
        }
        if (!active0 && !active1) {
            __syncthreads();
            continue;
        }

#pragma unroll
        for (uint32_t i = tid; i < 2048u; i += 256u) {
            s_hist[0][i] = 0u;
            s_hist[1][i] = 0u;
        }

        // Warps 0..3 prepare query `t0` -> s_q[0..3]; warps 4..7 prepare query `t1` -> s_q[4..7].
        bool is_q1 = (warp_id >= 4u);
        bool q_act = is_q1 ? active1 : active0;
        if (q_act) {
            uint32_t tq = is_q1 ? t1 : t0;
            uint32_t h = warp_id & 3u;
            int32_t pq = is_q1 ? p1_i : p0_i;
            const __nv_bfloat16* qp = a.idx_qk + static_cast<uint64_t>(tq) * idx_s + h * kQsaIdxDim;
            float q0 = __bfloat162float(qp[0u + lane]);
            float q1 = __bfloat162float(qp[32u + lane]);
            float q2 = __bfloat162float(qp[64u + lane]);
            float q3 = __bfloat162float(qp[96u + lane]);

            float sq0 = warp_reduce_sum(q0 * q0);
            float sq1 = warp_reduce_sum(q1 * q1);
            float sq2 = warp_reduce_sum(q2 * q2);
            float sq3 = warp_reduce_sum(q3 * q3);
            float sum_sq = __shfl_sync(0xFFFFFFFFu, ((sq0 + sq1) + sq2) + sq3, 0);
            float inv_rms = rsqrtf(sum_sq * (1.0f / static_cast<float>(kQsaIdxDim)) + 1e-6f);

            float qn0 = __bfloat162float(__float2bfloat16(q0 * inv_rms * w0));
            float qn1 = __bfloat162float(__float2bfloat16(q1 * inv_rms * w1));
            float qn2 = __bfloat162float(__float2bfloat16(q2 * inv_rms * w2));
            float qn3 = __bfloat162float(__float2bfloat16(q3 * inv_rms * w3));

            uint32_t rp = static_cast<uint32_t>(pq);
            if (rp > max_p) {
                rp = max_p;
            }
            float c, s;
            rope_cos_sin_qsa_f64(rp, lane, c, s);
            float out0 = qn0 * c - qn1 * s;
            float out1 = qn1 * c + qn0 * s;

            s_q[warp_id][0u + lane] = __half_as_ushort(__float2half_rn(out0));
            s_q[warp_id][32u + lane] = __half_as_ushort(__float2half_rn(out1));
            s_q[warp_id][64u + lane] = __half_as_ushort(__float2half_rn(qn2));
            s_q[warp_id][96u + lane] = __half_as_ushort(__float2half_rn(qn3));
        } else {
            s_q[warp_id][0u + lane] = 0u;
            s_q[warp_id][32u + lane] = 0u;
            s_q[warp_id][64u + lane] = 0u;
            s_q[warp_id][96u + lane] = 0u;
        }
        __syncthreads();

        uint32_t max_cg = (active0 ? cg0 : 0u);
        if (active1 && cg1 > max_cg) {
            max_cg = cg1;
        }
        uint32_t n_tiles = (max_cg + 15u) >> 4u;
        for (uint32_t ti = warp_id; ti < n_tiles; ti += 8u) {
            uint32_t g_tile = ti << 4u;
            uint4 z4 = {0u, 0u, 0u, 0u};
#pragma unroll
            for (uint32_t rb = 0u; rb < 16u; rb += 4u) {
                uint32_t r = rb + cp_r0;
                uint32_t g = g_tile + r;
                if (g < max_cg) {
                    uint64_t page = qsa_resolve_phys_page(pt_pop, a.page_table, a.pt_stride, 1u, 0u, sl,
                                                          static_cast<uint64_t>(g) >> 2u);
                    uint64_t sub_g = static_cast<uint64_t>(g) & 3u;
                    if (page < live_idx_pages) {
                        const uint8_t* src = idx_vram_layer + page * fp8_page_bytes + sub_g * kQsaIdxDim + cp_col;
                        cp_async_cg_16(&s_u.fp8.k_tile[warp_id][r][cp_col], src);
                    } else {
                        const uint8_t* src =
                            idx_host_layer + (page - live_idx_pages) * fp8_page_bytes + sub_g * kQsaIdxDim + cp_col;
                        *reinterpret_cast<uint4*>(&s_u.fp8.k_tile[warp_id][r][cp_col]) =
                            *reinterpret_cast<const uint4*>(src);
                    }
                } else {
                    *reinterpret_cast<uint4*>(&s_u.fp8.k_tile[warp_id][r][cp_col]) = z4;
                }
            }
            if (lane < 16u) {
                uint32_t g = g_tile + lane;
                if (g < max_cg) {
                    uint64_t page = qsa_resolve_phys_page(pt_pop, a.page_table, a.pt_stride, 1u, 0u, sl,
                                                          static_cast<uint64_t>(g) >> 2u);
                    uint64_t sub_g = static_cast<uint64_t>(g) & 3u;
                    const uint8_t* pbase = (page < live_idx_pages)
                                               ? (idx_vram_layer + page * fp8_page_bytes)
                                               : (idx_host_layer + (page - live_idx_pages) * fp8_page_bytes);
                    s_u.fp8.k_sc[warp_id][lane] = reinterpret_cast<const float*>(pbase + kIdxFp8DataPageBytes)[sub_g];
                } else {
                    s_u.fp8.k_sc[warp_id][lane] = 0.0f;
                }
            }
            cp_async_commit();
            cp_async_wait_all();
            __syncwarp();

            float d0 = 0.0f;
            float d1 = 0.0f;
            float d2 = 0.0f;
            float d3 = 0.0f;
#pragma unroll
            for (uint32_t k = 0u; k < kQsaIdxDim; k += 16u) {
                uint32_t a0 = fp8x2_to_f16x2_u32(
                    *reinterpret_cast<const uint16_t*>(&s_u.fp8.k_tile[warp_id][group_id][k + tid_in_grp * 2u]));
                uint32_t a1 = fp8x2_to_f16x2_u32(
                    *reinterpret_cast<const uint16_t*>(&s_u.fp8.k_tile[warp_id][group_id + 8u][k + tid_in_grp * 2u]));
                uint32_t a2 = fp8x2_to_f16x2_u32(
                    *reinterpret_cast<const uint16_t*>(&s_u.fp8.k_tile[warp_id][group_id][k + 8u + tid_in_grp * 2u]));
                uint32_t a3 = fp8x2_to_f16x2_u32(*reinterpret_cast<const uint16_t*>(
                    &s_u.fp8.k_tile[warp_id][group_id + 8u][k + 8u + tid_in_grp * 2u]));
                uint32_t b0, b1;
                ldmatrix_x2_b16(b0, b1, &s_q[ldsm_b_row][k + ldsm_b_col]);
                mma_m16n8k16_f16_acc(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);
            }

            float sc_k0 = s_u.fp8.k_sc[warp_id][group_id] * kInvSqrt128;
            float sc_k1 = s_u.fp8.k_sc[warp_id][group_id + 8u] * kInvSqrt128;
            float p0 = fmaxf(d0, 0.0f) + fmaxf(d1, 0.0f);
            float p1 = fmaxf(d2, 0.0f) + fmaxf(d3, 0.0f);
            float sc0 = (p0 + __shfl_xor_sync(0xFFFFFFFFu, p0, 1)) * sc_k0;
            float sc1 = (p1 + __shfl_xor_sync(0xFFFFFFFFu, p1, 1)) * sc_k1;

            uint32_t g0 = g_tile + group_id;
            uint32_t g1 = g0 + 8u;
            bool ok0_a = (active0 && tid_in_grp == 0u && g0 < cg0);
            bool ok1_a = (active0 && tid_in_grp == 0u && g1 < cg0);
            if (ok0_a) {
                sc_row0[g0] = sc0;
            }
            if (ok1_a) {
                sc_row0[g1] = sc1;
            }
            warp_agg_hist_add(s_hist[0], float_to_sortable_u32(sc0) >> 21u, ok0_a, lane);
            warp_agg_hist_add(s_hist[0], float_to_sortable_u32(sc1) >> 21u, ok1_a, lane);

            if (active1) {
                bool ok0_b = (tid_in_grp == 2u && g0 < cg1);
                bool ok1_b = (tid_in_grp == 2u && g1 < cg1);
                if (ok0_b) {
                    sc_row1[g0] = sc0;
                }
                if (ok1_b) {
                    sc_row1[g1] = sc1;
                }
                warp_agg_hist_add(s_hist[1], float_to_sortable_u32(sc0) >> 21u, ok0_b, lane);
                warp_agg_hist_add(s_hist[1], float_to_sortable_u32(sc1) >> 21u, ok1_b, lane);
            }
            __syncwarp();
        }
        __syncthreads();

        if (active0) {
            radix_topk_256_epilogue(sc_row0, cg0, s_hist[0], s_u.radix.cand_key, s_u.radix.cand_idx, s_u.radix.dst,
                                    s_warp_buf, &s_found_b, &s_found_c, &s_rem_k, &s_write_cnt, &s_cand_cnt,
                                    a.topk_groups, a.topk_counts, t0, tid);
            __syncthreads();
        }
        if (active1) {
            radix_topk_256_epilogue(sc_row1, cg1, s_hist[1], s_u.radix.cand_key, s_u.radix.cand_idx, s_u.radix.dst,
                                    s_warp_buf, &s_found_b, &s_found_c, &s_rem_k, &s_write_cnt, &s_cand_cnt,
                                    a.topk_groups, a.topk_counts, t1, tid);
            __syncthreads();
        }
    }
}

// Stage 2 of split-SM QSA indexer: deterministic 11-11-10 radix top-512 select + register-accelerated
// ascending bitonic sort over L2-resident `scores_ws[t, 0..complete_groups-1]`.
// Grid: `(tokens, 1, 1)`, Block: `(512, 1, 1)` -> 16 warps/SM for 2x scan/histogram bandwidth.
__global__ void __launch_bounds__(512, 2) qsa_indexer_radix_topk(QsaIdxScoreArgs a) {
    __shared__ uint32_t s_hist[2048];
    __shared__ uint32_t s_cand_key[kQsaRadixCandCap];
    __shared__ uint32_t s_cand_idx[kQsaRadixCandCap];
    __shared__ int32_t s_dst[kQsaGroupBudget];
    __shared__ uint32_t s_warp_buf[16];
    __shared__ uint32_t s_found_b;
    __shared__ uint32_t s_found_c;
    __shared__ uint32_t s_rem_k;
    __shared__ uint32_t s_write_cnt;
    __shared__ uint32_t s_cand_cnt;

    uint32_t t = blockIdx.x;
    uint32_t tid = threadIdx.x;
    if (t >= a.tokens) {
        return;
    }

    uint32_t row_stride = 0u;
    bool fits_ws = true;
    compute_idx_scores_layout(a, row_stride, fits_ws);
    if (!fits_ws) {
        return;
    }

    int32_t p = a.position[t];
    uint32_t num_seqs = (a.seqs > 0u) ? a.seqs : 1u;
    uint32_t seq_idx =
        (num_seqs > 1u) ? ((a.token_to_seq != nullptr) ? static_cast<uint32_t>(a.token_to_seq[t]) : t) : 0u;
    if (seq_idx >= num_seqs) {
        seq_idx = num_seqs - 1u;
    }
    int32_t sl = a.slot[seq_idx];
    uint32_t complete_groups = (p >= 0) ? (static_cast<uint32_t>(p + 1) >> 2u) : 0u;
    if (complete_groups > a.max_comp_groups) {
        complete_groups = a.max_comp_groups;
    }

    // Fast path: <= 512 complete groups (context <= 2051) -> attend to all causal tokens.
    if (sl <= 0 || complete_groups <= kQsaGroupBudget) {
        if (tid == 0u) {
            a.topk_counts[t] = 0;
        }
        return;
    }

    uint32_t warp_id = tid >> 5u;
    uint32_t lane = tid & 31u;

#pragma unroll
    for (uint32_t i = tid; i < 2048u; i += 512u) {
        s_hist[i] = 0u;
    }
    __syncthreads();

    const float* sc_row = a.scores_ws + static_cast<uint64_t>(t) * row_stride;
    bool aligned_sc = ((reinterpret_cast<uintptr_t>(sc_row) & 15u) == 0u);

    // Step 1: Vectorized `float4` L2 scan with uniform-wave warp-aggregated Pass-1 histogram (512 threads = 2048/wave).
    if (aligned_sc) {
        uint32_t vec_n = complete_groups >> 2u;
        uint32_t vec_waves = (vec_n + 511u) & ~511u;
        const float4* sc4 = reinterpret_cast<const float4*>(sc_row);
        for (uint32_t base = 0u; base < vec_waves; base += 512u) {
            uint32_t vi = base + tid;
            bool ok = (vi < vec_n);
            float4 v = ok ? sc4[vi] : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            warp_agg_hist_add(s_hist, float_to_sortable_u32(v.x) >> 21u, ok, lane);
            warp_agg_hist_add(s_hist, float_to_sortable_u32(v.y) >> 21u, ok, lane);
            warp_agg_hist_add(s_hist, float_to_sortable_u32(v.z) >> 21u, ok, lane);
            warp_agg_hist_add(s_hist, float_to_sortable_u32(v.w) >> 21u, ok, lane);
        }
        uint32_t tail_g = (vec_n << 2u) + tid;
        bool ok_t = (tail_g < complete_groups);
        float sv = ok_t ? sc_row[tail_g] : 0.0f;
        warp_agg_hist_add(s_hist, float_to_sortable_u32(sv) >> 21u, ok_t, lane);
    } else {
        uint32_t g_waves = (complete_groups + 511u) & ~511u;
        for (uint32_t base = 0u; base < g_waves; base += 512u) {
            uint32_t g = base + tid;
            bool ok = (g < complete_groups);
            float sv = ok ? sc_row[g] : 0.0f;
            warp_agg_hist_add(s_hist, float_to_sortable_u32(sv) >> 21u, ok, lane);
        }
    }
    __syncthreads();

    // Step 2: Pass 1 (bits 31..21) bucket selection.
    radix_find_bucket_512(s_hist, 2048u, kQsaGroupBudget, s_warp_buf, &s_found_b, &s_found_c, &s_rem_k);
    uint32_t b1 = s_found_b;
    uint32_t c1 = s_found_c;
    uint32_t rem1 = s_rem_k;
    uint32_t pref1 = b1 << 21u;

    if (tid == 0u) {
        s_write_cnt = 0u;
        s_cand_cnt = 0u;
        a.topk_counts[t] = static_cast<int32_t>(kQsaGroupBudget);
    }
#pragma unroll
    for (uint32_t i = tid; i < 2048u; i += 512u) {
        s_hist[i] = 0u;
    }
    __syncthreads();

    auto pass1_item = [&](uint32_t g, float sc) {
        uint32_t key = float_to_sortable_u32(sc);
        uint32_t top11 = key >> 21u;
        if (top11 > b1 || (top11 == b1 && c1 == rem1)) {
            uint32_t pos = atomicAdd(&s_write_cnt, 1u);
            if (pos < kQsaGroupBudget) {
                s_dst[pos] = static_cast<int32_t>(g);
            }
        } else if (top11 == b1) {
            uint32_t mid11 = (key >> 10u) & 0x7FFu;
            atomicAdd(&s_hist[mid11], 1u);
            if (c1 <= kQsaRadixCandCap) {
                uint32_t cp = atomicAdd(&s_cand_cnt, 1u);
                if (cp < kQsaRadixCandCap) {
                    s_cand_key[cp] = key;
                    s_cand_idx[cp] = g;
                }
            }
        }
    };

    if (aligned_sc) {
        uint32_t vec_n = complete_groups >> 2u;
        const float4* sc4 = reinterpret_cast<const float4*>(sc_row);
        for (uint32_t vi = tid; vi < vec_n; vi += 512u) {
            float4 v = sc4[vi];
            uint32_t g0 = vi << 2u;
            pass1_item(g0 + 0u, v.x);
            pass1_item(g0 + 1u, v.y);
            pass1_item(g0 + 2u, v.z);
            pass1_item(g0 + 3u, v.w);
        }
        uint32_t tail_g = (vec_n << 2u) + tid;
        if (tail_g < complete_groups) {
            pass1_item(tail_g, sc_row[tail_g]);
        }
    } else {
        for (uint32_t g = tid; g < complete_groups; g += 512u) {
            pass1_item(g, sc_row[g]);
        }
    }
    __syncthreads();

    bool done = (c1 == rem1);
    uint32_t thresh = 0u;

    if (!done) {
        radix_find_bucket_512(s_hist, 2048u, rem1, s_warp_buf, &s_found_b, &s_found_c, &s_rem_k);
        uint32_t b2 = s_found_b;
        uint32_t c2 = s_found_c;
        uint32_t rem2 = s_rem_k;
        uint32_t pref2 = pref1 | (b2 << 10u);

#pragma unroll
        for (uint32_t i = tid; i < 1024u; i += 512u) {
            s_hist[i] = 0u;
        }
        __syncthreads();

        if (c1 <= kQsaRadixCandCap) {
            uint32_t n_cand = s_cand_cnt;
            for (uint32_t i = tid; i < n_cand; i += 512u) {
                uint32_t key = s_cand_key[i];
                uint32_t mid11 = (key >> 10u) & 0x7FFu;
                if (mid11 > b2 || (mid11 == b2 && c2 == rem2)) {
                    uint32_t pos = atomicAdd(&s_write_cnt, 1u);
                    if (pos < kQsaGroupBudget) {
                        s_dst[pos] = static_cast<int32_t>(s_cand_idx[i]);
                    }
                } else if (mid11 == b2) {
                    atomicAdd(&s_hist[key & 0x3FFu], 1u);
                }
            }
            __syncthreads();

            if (c2 == rem2) {
                done = true;
            } else {
                radix_find_bucket_512(s_hist, 1024u, rem2, s_warp_buf, &s_found_b, &s_found_c, &s_rem_k);
                uint32_t b3 = s_found_b;
                uint32_t c3 = s_found_c;
                uint32_t rem3 = s_rem_k;
                thresh = pref2 | b3;

                for (uint32_t i = tid; i < n_cand; i += 512u) {
                    uint32_t key = s_cand_key[i];
                    if ((key >> 10u) == (pref2 >> 10u)) {
                        if (key > thresh || (key == thresh && c3 == rem3)) {
                            uint32_t pos = atomicAdd(&s_write_cnt, 1u);
                            if (pos < kQsaGroupBudget) {
                                s_dst[pos] = static_cast<int32_t>(s_cand_idx[i]);
                            }
                        }
                    }
                }
                __syncthreads();
                done = (c3 == rem3);
            }
        } else {
            auto pass2_item = [&](uint32_t g, float sc) {
                uint32_t key = float_to_sortable_u32(sc);
                if ((key >> 21u) == b1) {
                    uint32_t mid11 = (key >> 10u) & 0x7FFu;
                    if (mid11 > b2 || (mid11 == b2 && c2 == rem2)) {
                        uint32_t pos = atomicAdd(&s_write_cnt, 1u);
                        if (pos < kQsaGroupBudget) {
                            s_dst[pos] = static_cast<int32_t>(g);
                        }
                    } else if (mid11 == b2) {
                        atomicAdd(&s_hist[key & 0x3FFu], 1u);
                    }
                }
            };
            if (aligned_sc) {
                uint32_t vec_n = complete_groups >> 2u;
                const float4* sc4 = reinterpret_cast<const float4*>(sc_row);
                for (uint32_t vi = tid; vi < vec_n; vi += 512u) {
                    float4 v = sc4[vi];
                    uint32_t g0 = vi << 2u;
                    pass2_item(g0 + 0u, v.x);
                    pass2_item(g0 + 1u, v.y);
                    pass2_item(g0 + 2u, v.z);
                    pass2_item(g0 + 3u, v.w);
                }
                uint32_t tail_g = (vec_n << 2u) + tid;
                if (tail_g < complete_groups) {
                    pass2_item(tail_g, sc_row[tail_g]);
                }
            } else {
                for (uint32_t g = tid; g < complete_groups; g += 512u) {
                    pass2_item(g, sc_row[g]);
                }
            }
            __syncthreads();

            if (c2 == rem2) {
                done = true;
            } else {
                radix_find_bucket_512(s_hist, 1024u, rem2, s_warp_buf, &s_found_b, &s_found_c, &s_rem_k);
                uint32_t b3 = s_found_b;
                uint32_t c3 = s_found_c;
                uint32_t rem3 = s_rem_k;
                thresh = pref2 | b3;

                auto pass3_item = [&](uint32_t g, float sc) {
                    uint32_t key = float_to_sortable_u32(sc);
                    if ((key >> 10u) == (pref2 >> 10u)) {
                        if (key > thresh || (key == thresh && c3 == rem3)) {
                            uint32_t pos = atomicAdd(&s_write_cnt, 1u);
                            if (pos < kQsaGroupBudget) {
                                s_dst[pos] = static_cast<int32_t>(g);
                            }
                        }
                    }
                };
                if (aligned_sc) {
                    uint32_t vec_n = complete_groups >> 2u;
                    const float4* sc4 = reinterpret_cast<const float4*>(sc_row);
                    for (uint32_t vi = tid; vi < vec_n; vi += 512u) {
                        float4 v = sc4[vi];
                        uint32_t g0 = vi << 2u;
                        pass3_item(g0 + 0u, v.x);
                        pass3_item(g0 + 1u, v.y);
                        pass3_item(g0 + 2u, v.z);
                        pass3_item(g0 + 3u, v.w);
                    }
                    uint32_t tail_g = (vec_n << 2u) + tid;
                    if (tail_g < complete_groups) {
                        pass3_item(tail_g, sc_row[tail_g]);
                    }
                } else {
                    for (uint32_t g = tid; g < complete_groups; g += 512u) {
                        pass3_item(g, sc_row[g]);
                    }
                }
                __syncthreads();
                done = (c3 == rem3);
            }
        }
    }

    if (!done) {
        uint32_t wpos = s_write_cnt;
        for (uint32_t g_base = 0u; g_base < complete_groups && wpos < kQsaGroupBudget; g_base += 512u) {
            uint32_t g = g_base + tid;
            bool match = (g < complete_groups) && (float_to_sortable_u32(sc_row[g]) == thresh);
            uint32_t mask = __ballot_sync(0xFFFFFFFFu, match);
            uint32_t lane_off = __popc(mask & ((1u << lane) - 1u));
            uint32_t warp_cnt = __popc(mask);
            if (lane == 0u) {
                s_warp_buf[warp_id] = warp_cnt;
            }
            __syncthreads();

            uint32_t warp_off = 0u;
            uint32_t blk_cnt = 0u;
#pragma unroll
            for (uint32_t w = 0u; w < 16u; ++w) {
                if (w < warp_id) {
                    warp_off += s_warp_buf[w];
                }
                blk_cnt += s_warp_buf[w];
            }
            if (match) {
                uint32_t out_i = wpos + warp_off + lane_off;
                if (out_i < kQsaGroupBudget) {
                    s_dst[out_i] = static_cast<int32_t>(g);
                }
            }
            wpos += blk_cnt;
            __syncthreads();
        }
    }

    int32_t* dst = a.topk_groups + static_cast<uint64_t>(t) * kQsaGroupBudget;
    bitonic_sort_512_256(s_dst, dst, tid);
}

// Adaptive multi-CTA Pass-1 parallel radix top-512 over `scores_ws[t, 0..complete_groups-1]` (for `tokens <= 8`).
// Scales active CTAs smoothly from 1 (<=8K ctx -> complete single-CTA fast path in p1!) up to 64 (512K..1M ctx).
// 100% deterministic & bit-exact with `qsa_indexer_radix_topk`, L2-coherent (`atomicExch` + `__ldcg`), self-resetting.
// Grid: `(tokens, 64, 1)`, Block: `(256, 1, 1)`.
__device__ __forceinline__ void qsa_indexer_radix_p1_impl(QsaIdxScoreArgs a, uint32_t* __restrict__ radix_ws) {
    __shared__ uint32_t s_hist[2048];
    __shared__ int32_t s_dst[kQsaGroupBudget];
    __shared__ uint32_t s_warp_buf[8];
    __shared__ uint32_t s_found_b;
    __shared__ uint32_t s_found_c;
    __shared__ uint32_t s_rem_k;
    __shared__ uint32_t s_write_cnt;
    __shared__ uint32_t s_cand_cnt;
    __shared__ uint32_t s_is_last;

    uint32_t t = blockIdx.x;
    uint32_t c = blockIdx.y;
    uint32_t tid = threadIdx.x;
    if (t >= a.tokens || t >= 8u) {
        return;
    }

    uint32_t row_stride = 0u;
    bool fits_ws = true;
    compute_idx_scores_layout(a, row_stride, fits_ws);
    if (!fits_ws) {
        return;
    }

    int32_t p = a.position[t];
    uint32_t num_seqs = (a.seqs > 0u) ? a.seqs : 1u;
    uint32_t seq_idx =
        (num_seqs > 1u) ? ((a.token_to_seq != nullptr) ? static_cast<uint32_t>(a.token_to_seq[t]) : t) : 0u;
    if (seq_idx >= num_seqs) {
        seq_idx = num_seqs - 1u;
    }
    int32_t sl = a.slot[seq_idx];
    uint32_t complete_groups = (p >= 0) ? (static_cast<uint32_t>(p + 1) >> 2u) : 0u;
    if (complete_groups > a.max_comp_groups) {
        complete_groups = a.max_comp_groups;
    }

    if (sl <= 0 || complete_groups <= kQsaGroupBudget) {
        if (c == 0u && tid == 0u) {
            a.topk_counts[t] = 0;
        }
        return;
    }

    uint32_t active_ctas = (complete_groups <= 8192u) ? 1u : ((complete_groups + 4095u) >> 12u);
    if (active_ctas > gridDim.y) {
        active_ctas = gridDim.y;
    }
    if (active_ctas == 0u) {
        active_ctas = 1u;
    }
    if (c >= active_ctas) {
        return;
    }

    uint32_t lane = tid & 31u;
#pragma unroll
    for (uint32_t i = tid; i < 2048u; i += 256u) {
        s_hist[i] = 0u;
    }
    __syncthreads();

    const float* sc_row = a.scores_ws + static_cast<uint64_t>(t) * row_stride;
    bool aligned_sc = ((reinterpret_cast<uintptr_t>(sc_row) & 15u) == 0u);
    uint32_t* ws = radix_ws + static_cast<uint64_t>(t) * kQsaRadixWsStrideU32;

    if (active_ctas == 1u) {
        // Short-context single-CTA fast path (<=8K ctx): completes entirely inside p1 with 0 global hist atomics.
        if (aligned_sc) {
            uint32_t vec_n = complete_groups >> 2u;
            uint32_t vec_waves = (vec_n + 255u) & ~255u;
            const float4* sc4 = reinterpret_cast<const float4*>(sc_row);
            for (uint32_t base = 0u; base < vec_waves; base += 256u) {
                uint32_t vi = base + tid;
                bool ok = (vi < vec_n);
                float4 v = ok ? sc4[vi] : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                warp_agg_hist_add(s_hist, float_to_sortable_u32(v.x) >> 21u, ok, lane);
                warp_agg_hist_add(s_hist, float_to_sortable_u32(v.y) >> 21u, ok, lane);
                warp_agg_hist_add(s_hist, float_to_sortable_u32(v.z) >> 21u, ok, lane);
                warp_agg_hist_add(s_hist, float_to_sortable_u32(v.w) >> 21u, ok, lane);
            }
            uint32_t tail_g = (vec_n << 2u) + tid;
            bool ok_t = (tail_g < complete_groups);
            float sv = ok_t ? sc_row[tail_g] : 0.0f;
            warp_agg_hist_add(s_hist, float_to_sortable_u32(sv) >> 21u, ok_t, lane);
        } else {
            uint32_t g_waves = (complete_groups + 255u) & ~255u;
            for (uint32_t base = 0u; base < g_waves; base += 256u) {
                uint32_t g = base + tid;
                bool ok = (g < complete_groups);
                float sv = ok ? sc_row[g] : 0.0f;
                warp_agg_hist_add(s_hist, float_to_sortable_u32(sv) >> 21u, ok, lane);
            }
        }
        __syncthreads();
        radix_topk_256_epilogue(sc_row, complete_groups, s_hist, ws + kQsaRadixWsCandKeyOff, ws + kQsaRadixWsCandIdxOff,
                                s_dst, s_warp_buf, &s_found_b, &s_found_c, &s_rem_k, &s_write_cnt, &s_cand_cnt,
                                a.topk_groups, a.topk_counts, t, tid);
        return;
    }

    uint32_t chunk = (((complete_groups + active_ctas - 1u) / active_ctas) + 3u) & ~3u;
    uint32_t g_start = c * chunk;
    uint32_t g_end = g_start + chunk;
    if (g_start > complete_groups) {
        g_start = complete_groups;
    }
    if (g_end > complete_groups) {
        g_end = complete_groups;
    }
    uint32_t n_local = g_end - g_start;

    if (n_local > 0u) {
        const float* sc_loc = sc_row + g_start;
        if (aligned_sc) {
            uint32_t vec_n = n_local >> 2u;
            uint32_t vec_waves = (vec_n + 255u) & ~255u;
            const float4* sc4 = reinterpret_cast<const float4*>(sc_loc);
            for (uint32_t base = 0u; base < vec_waves; base += 256u) {
                uint32_t vi = base + tid;
                bool ok = (vi < vec_n);
                float4 v = ok ? sc4[vi] : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                warp_agg_hist_add(s_hist, float_to_sortable_u32(v.x) >> 21u, ok, lane);
                warp_agg_hist_add(s_hist, float_to_sortable_u32(v.y) >> 21u, ok, lane);
                warp_agg_hist_add(s_hist, float_to_sortable_u32(v.z) >> 21u, ok, lane);
                warp_agg_hist_add(s_hist, float_to_sortable_u32(v.w) >> 21u, ok, lane);
            }
            uint32_t tail_off = (vec_n << 2u) + tid;
            bool ok_t = (tail_off < n_local);
            float sv = ok_t ? sc_loc[tail_off] : 0.0f;
            warp_agg_hist_add(s_hist, float_to_sortable_u32(sv) >> 21u, ok_t, lane);
        } else {
            uint32_t g_waves = (n_local + 255u) & ~255u;
            for (uint32_t base = 0u; base < g_waves; base += 256u) {
                uint32_t off = base + tid;
                bool ok = (off < n_local);
                float sv = ok ? sc_loc[off] : 0.0f;
                warp_agg_hist_add(s_hist, float_to_sortable_u32(sv) >> 21u, ok, lane);
            }
        }
    }
    __syncthreads();

#pragma unroll
    for (uint32_t i = tid; i < 2048u; i += 256u) {
        uint32_t v = s_hist[i];
        if (v != 0u) {
            atomicAdd(&ws[i], v);
        }
    }
    __threadfence();
    __syncthreads();

    uint32_t* ws_meta = ws + kQsaRadixWsMetaOff;
    if (tid == 0u) {
        s_is_last = (atomicAdd(&ws_meta[0], 1u) == (active_ctas - 1u)) ? 1u : 0u;
    }
    __syncthreads();

    if (s_is_last != 0u) {
#pragma unroll
        for (uint32_t i = tid; i < 2048u; i += 256u) {
            // L2-coherent read + atomic zero-reset of hist1 in one instruction!
            s_hist[i] = atomicExch(&ws[i], 0u);
        }
        __syncthreads();
        radix_find_bucket_256(s_hist, 2048u, kQsaGroupBudget, s_warp_buf, &s_found_b, &s_found_c, &s_rem_k);
        if (tid == 0u) {
            ws_meta[0] = 0u;
            ws_meta[1] = s_found_b;
            ws_meta[2] = s_found_c;
            ws_meta[3] = s_rem_k;
            ws_meta[4] = 0u;          // write_cnt
            ws_meta[5] = 0u;          // cand_cnt
            ws_meta[6] = 0u;          // p2_done_cnt
            ws_meta[7] = 0xFFFFFFFFu; // min_key in b1
            ws_meta[8] = 0u;          // max_key in b1
            a.topk_counts[t] = static_cast<int32_t>(kQsaGroupBudget);
        }
    }
}

__global__ void __launch_bounds__(256, 4) qsa_indexer_radix_p1(QsaIdxScoreArgs a, uint32_t* __restrict__ radix_ws) {
    qsa_indexer_radix_p1_impl(a, radix_ws);
}

__global__ void __launch_bounds__(256, 4)
    qsa_indexer_radix_p1_ak(QsaIdxScoreArgs a, uint32_t* __restrict__ radix_ws, const int32_t* active_k) {
    if (active_k != nullptr) {
        int32_t ak = active_k[0];
        if (ak >= 1 && static_cast<uint32_t>(ak) < a.tokens) {
            a.tokens = static_cast<uint32_t>(ak);
        }
    }
    qsa_indexer_radix_p1_impl(a, radix_ws);
}

// Adaptive multi-CTA Pass-2 filter + last-CTA finalize + register bitonic sort (for `tokens <= 8`, `> 8K` ctx).
// Grid: `(tokens, 64, 1)`, Block: `(256, 1, 1)`.
__device__ __forceinline__ void qsa_indexer_radix_p2_impl(QsaIdxScoreArgs a, uint32_t* __restrict__ radix_ws) {
    __shared__ uint32_t s_hist[2048];
    __shared__ int32_t s_dst[kQsaGroupBudget];
    __shared__ uint32_t s_warp_buf[8];
    __shared__ uint32_t s_found_b;
    __shared__ uint32_t s_found_c;
    __shared__ uint32_t s_rem_k;
    __shared__ uint32_t s_write_cnt;
    __shared__ uint32_t s_is_last;

    uint32_t t = blockIdx.x;
    uint32_t c = blockIdx.y;
    uint32_t tid = threadIdx.x;
    if (t >= a.tokens || t >= 8u) {
        return;
    }

    uint32_t row_stride = 0u;
    bool fits_ws = true;
    compute_idx_scores_layout(a, row_stride, fits_ws);
    if (!fits_ws) {
        return;
    }

    int32_t p = a.position[t];
    uint32_t num_seqs = (a.seqs > 0u) ? a.seqs : 1u;
    uint32_t seq_idx =
        (num_seqs > 1u) ? ((a.token_to_seq != nullptr) ? static_cast<uint32_t>(a.token_to_seq[t]) : t) : 0u;
    if (seq_idx >= num_seqs) {
        seq_idx = num_seqs - 1u;
    }
    int32_t sl = a.slot[seq_idx];
    uint32_t complete_groups = (p >= 0) ? (static_cast<uint32_t>(p + 1) >> 2u) : 0u;
    if (complete_groups > a.max_comp_groups) {
        complete_groups = a.max_comp_groups;
    }
    if (sl <= 0 || complete_groups <= kQsaGroupBudget) {
        return;
    }

    uint32_t active_ctas = (complete_groups <= 8192u) ? 1u : ((complete_groups + 4095u) >> 12u);
    if (active_ctas > gridDim.y) {
        active_ctas = gridDim.y;
    }
    if (active_ctas <= 1u || c >= active_ctas) {
        return;
    }

    uint32_t warp_id = tid >> 5u;
    uint32_t lane = tid & 31u;
    uint32_t* ws = radix_ws + static_cast<uint64_t>(t) * kQsaRadixWsStrideU32;
    uint32_t* ws_hist2 = ws + kQsaRadixWsHist2Off;
    uint32_t* ws_cand_key = ws + kQsaRadixWsCandKeyOff;
    uint32_t* ws_cand_idx = ws + kQsaRadixWsCandIdxOff;
    int32_t* ws_dst = reinterpret_cast<int32_t*>(ws + kQsaRadixWsDstOff);
    uint32_t* ws_meta = ws + kQsaRadixWsMetaOff;

    uint32_t b1 = __ldcg(&ws_meta[1]);
    uint32_t c1 = __ldcg(&ws_meta[2]);
    uint32_t rem1 = __ldcg(&ws_meta[3]);
    uint32_t pref1 = b1 << 21u;
    bool need_p2 = (c1 != rem1);

    if (need_p2) {
#pragma unroll
        for (uint32_t i = tid; i < 2048u; i += 256u) {
            s_hist[i] = 0u;
        }
        __syncthreads();
    }

    const float* sc_row = a.scores_ws + static_cast<uint64_t>(t) * row_stride;
    bool aligned_sc = ((reinterpret_cast<uintptr_t>(sc_row) & 15u) == 0u);
    uint32_t chunk = (((complete_groups + active_ctas - 1u) / active_ctas) + 3u) & ~3u;
    uint32_t g_start = c * chunk;
    uint32_t g_end = g_start + chunk;
    if (g_start > complete_groups) {
        g_start = complete_groups;
    }
    if (g_end > complete_groups) {
        g_end = complete_groups;
    }
    uint32_t n_local = g_end - g_start;

    uint32_t loc_min = 0xFFFFFFFFu;
    uint32_t loc_max = 0u;

    auto pass1_item = [&](uint32_t g, float sc) {
        uint32_t key = float_to_sortable_u32(sc);
        uint32_t top11 = key >> 21u;
        if (top11 > b1 || (top11 == b1 && !need_p2)) {
            uint32_t pos = atomicAdd(&ws_meta[4], 1u);
            if (pos < kQsaGroupBudget) {
                ws_dst[pos] = static_cast<int32_t>(g);
            }
        } else if (top11 == b1) {
            if (key < loc_min) {
                loc_min = key;
            }
            if (key > loc_max) {
                loc_max = key;
            }
            uint32_t mid11 = (key >> 10u) & 0x7FFu;
            atomicAdd(&s_hist[mid11], 1u);
            if (c1 <= kQsaRadixMultiCandCap) {
                uint32_t cp = atomicAdd(&ws_meta[5], 1u);
                if (cp < kQsaRadixMultiCandCap) {
                    ws_cand_key[cp] = key;
                    ws_cand_idx[cp] = g;
                }
            }
        }
    };

    if (n_local > 0u) {
        const float* sc_loc = sc_row + g_start;
        if (aligned_sc) {
            uint32_t vec_n = n_local >> 2u;
            const float4* sc4 = reinterpret_cast<const float4*>(sc_loc);
            for (uint32_t vi = tid; vi < vec_n; vi += 256u) {
                float4 v = sc4[vi];
                uint32_t g0 = g_start + (vi << 2u);
                pass1_item(g0 + 0u, v.x);
                pass1_item(g0 + 1u, v.y);
                pass1_item(g0 + 2u, v.z);
                pass1_item(g0 + 3u, v.w);
            }
            uint32_t tail_off = (vec_n << 2u) + tid;
            if (tail_off < n_local) {
                pass1_item(g_start + tail_off, sc_loc[tail_off]);
            }
        } else {
            for (uint32_t off = tid; off < n_local; off += 256u) {
                pass1_item(g_start + off, sc_loc[off]);
            }
        }
    }
    __syncthreads();

    if (need_p2) {
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            uint32_t o_min = __shfl_down_sync(0xFFFFFFFFu, loc_min, off);
            uint32_t o_max = __shfl_down_sync(0xFFFFFFFFu, loc_max, off);
            if (o_min < loc_min) {
                loc_min = o_min;
            }
            if (o_max > loc_max) {
                loc_max = o_max;
            }
        }
        if (lane == 0u) {
            if (loc_min != 0xFFFFFFFFu) {
                atomicMin(&ws_meta[7], loc_min);
            }
            if (loc_max != 0u) {
                atomicMax(&ws_meta[8], loc_max);
            }
        }
#pragma unroll
        for (uint32_t i = tid; i < 2048u; i += 256u) {
            uint32_t v = s_hist[i];
            if (v != 0u) {
                atomicAdd(&ws_hist2[i], v);
            }
        }
    }
    __threadfence();
    __syncthreads();

    if (tid == 0u) {
        s_is_last = (atomicAdd(&ws_meta[6], 1u) == (active_ctas - 1u)) ? 1u : 0u;
    }
    __syncthreads();
    if (s_is_last == 0u) {
        return;
    }

    if (tid == 0u) {
        ws_meta[6] = 0u;
        s_write_cnt = __ldcg(&ws_meta[4]);
    }
    s_dst[tid] = __ldcg(&ws_dst[tid]);
    s_dst[tid + 256u] = __ldcg(&ws_dst[tid + 256u]);
    __syncthreads();

    bool done = !need_p2;
    uint32_t thresh = 0u;

    if (!done) {
#pragma unroll
        for (uint32_t i = tid; i < 2048u; i += 256u) {
            // L2-coherent read + atomic zero-reset of hist2 in one instruction!
            s_hist[i] = atomicExch(&ws_hist2[i], 0u);
        }
        __syncthreads();

        uint32_t min_k1 = __ldcg(&ws_meta[7]);
        uint32_t max_k1 = __ldcg(&ws_meta[8]);
        if (min_k1 == max_k1 && min_k1 != 0xFFFFFFFFu) {
            // Every element in Pass-1 boundary bucket `b1` shares the exact same 32-bit key:
            // jump straight to deterministic ascending tie-break (skips redundant Pass 2 & Pass 3 scans!).
            thresh = min_k1;
        } else {
            radix_find_bucket_256(s_hist, 2048u, rem1, s_warp_buf, &s_found_b, &s_found_c, &s_rem_k);
            uint32_t b2 = s_found_b;
            uint32_t c2 = s_found_c;
            uint32_t rem2 = s_rem_k;
            uint32_t pref2 = pref1 | (b2 << 10u);

#pragma unroll
            for (uint32_t i = tid; i < 1024u; i += 256u) {
                s_hist[i] = 0u;
            }
            __syncthreads();

            if (c1 <= kQsaRadixMultiCandCap) {
                uint32_t n_cand = __ldcg(&ws_meta[5]);
                for (uint32_t i = tid; i < n_cand; i += 256u) {
                    uint32_t key = __ldcg(&ws_cand_key[i]);
                    uint32_t mid11 = (key >> 10u) & 0x7FFu;
                    if (mid11 > b2 || (mid11 == b2 && c2 == rem2)) {
                        uint32_t pos = atomicAdd(&s_write_cnt, 1u);
                        if (pos < kQsaGroupBudget) {
                            s_dst[pos] = static_cast<int32_t>(__ldcg(&ws_cand_idx[i]));
                        }
                    } else if (mid11 == b2) {
                        atomicAdd(&s_hist[key & 0x3FFu], 1u);
                    }
                }
                __syncthreads();

                if (c2 == rem2) {
                    done = true;
                } else {
                    radix_find_bucket_256(s_hist, 1024u, rem2, s_warp_buf, &s_found_b, &s_found_c, &s_rem_k);
                    uint32_t b3 = s_found_b;
                    uint32_t c3 = s_found_c;
                    uint32_t rem3 = s_rem_k;
                    thresh = pref2 | b3;

                    for (uint32_t i = tid; i < n_cand; i += 256u) {
                        uint32_t key = __ldcg(&ws_cand_key[i]);
                        if ((key >> 10u) == (pref2 >> 10u)) {
                            if (key > thresh || (key == thresh && c3 == rem3)) {
                                uint32_t pos = atomicAdd(&s_write_cnt, 1u);
                                if (pos < kQsaGroupBudget) {
                                    s_dst[pos] = static_cast<int32_t>(__ldcg(&ws_cand_idx[i]));
                                }
                            }
                        }
                    }
                    __syncthreads();
                    done = (c3 == rem3);
                }
            } else {
                auto pass2_item = [&](uint32_t g, float sc) {
                    uint32_t key = float_to_sortable_u32(sc);
                    if ((key >> 21u) == b1) {
                        uint32_t mid11 = (key >> 10u) & 0x7FFu;
                        if (mid11 > b2 || (mid11 == b2 && c2 == rem2)) {
                            uint32_t pos = atomicAdd(&s_write_cnt, 1u);
                            if (pos < kQsaGroupBudget) {
                                s_dst[pos] = static_cast<int32_t>(g);
                            }
                        } else if (mid11 == b2) {
                            atomicAdd(&s_hist[key & 0x3FFu], 1u);
                        }
                    }
                };
                if (aligned_sc) {
                    uint32_t vec_n = complete_groups >> 2u;
                    const float4* sc4 = reinterpret_cast<const float4*>(sc_row);
                    for (uint32_t vi = tid; vi < vec_n; vi += 256u) {
                        float4 v = sc4[vi];
                        uint32_t g0 = vi << 2u;
                        pass2_item(g0 + 0u, v.x);
                        pass2_item(g0 + 1u, v.y);
                        pass2_item(g0 + 2u, v.z);
                        pass2_item(g0 + 3u, v.w);
                    }
                    uint32_t tail_g = (vec_n << 2u) + tid;
                    if (tail_g < complete_groups) {
                        pass2_item(tail_g, sc_row[tail_g]);
                    }
                } else {
                    for (uint32_t g = tid; g < complete_groups; g += 256u) {
                        pass2_item(g, sc_row[g]);
                    }
                }
                __syncthreads();

                if (c2 == rem2) {
                    done = true;
                } else {
                    radix_find_bucket_256(s_hist, 1024u, rem2, s_warp_buf, &s_found_b, &s_found_c, &s_rem_k);
                    uint32_t b3 = s_found_b;
                    uint32_t c3 = s_found_c;
                    uint32_t rem3 = s_rem_k;
                    thresh = pref2 | b3;

                    auto pass3_item = [&](uint32_t g, float sc) {
                        uint32_t key = float_to_sortable_u32(sc);
                        if ((key >> 10u) == (pref2 >> 10u)) {
                            if (key > thresh || (key == thresh && c3 == rem3)) {
                                uint32_t pos = atomicAdd(&s_write_cnt, 1u);
                                if (pos < kQsaGroupBudget) {
                                    s_dst[pos] = static_cast<int32_t>(g);
                                }
                            }
                        }
                    };
                    if (aligned_sc) {
                        uint32_t vec_n = complete_groups >> 2u;
                        const float4* sc4 = reinterpret_cast<const float4*>(sc_row);
                        for (uint32_t vi = tid; vi < vec_n; vi += 256u) {
                            float4 v = sc4[vi];
                            uint32_t g0 = vi << 2u;
                            pass3_item(g0 + 0u, v.x);
                            pass3_item(g0 + 1u, v.y);
                            pass3_item(g0 + 2u, v.z);
                            pass3_item(g0 + 3u, v.w);
                        }
                        uint32_t tail_g = (vec_n << 2u) + tid;
                        if (tail_g < complete_groups) {
                            pass3_item(tail_g, sc_row[tail_g]);
                        }
                    } else {
                        for (uint32_t g = tid; g < complete_groups; g += 256u) {
                            pass3_item(g, sc_row[g]);
                        }
                    }
                    __syncthreads();
                    done = (c3 == rem3);
                }
            }
        }
    }

    if (!done) {
        uint32_t wpos = s_write_cnt;
        for (uint32_t g_base = 0u; g_base < complete_groups && wpos < kQsaGroupBudget; g_base += 256u) {
            uint32_t g = g_base + tid;
            bool match = (g < complete_groups) && (float_to_sortable_u32(sc_row[g]) == thresh);
            uint32_t mask = __ballot_sync(0xFFFFFFFFu, match);
            uint32_t lane_off = __popc(mask & ((1u << lane) - 1u));
            uint32_t warp_cnt = __popc(mask);
            if (lane == 0u) {
                s_warp_buf[warp_id] = warp_cnt;
            }
            __syncthreads();

            uint32_t warp_off = 0u;
            uint32_t blk_cnt = 0u;
#pragma unroll
            for (uint32_t w = 0u; w < 8u; ++w) {
                if (w < warp_id) {
                    warp_off += s_warp_buf[w];
                }
                blk_cnt += s_warp_buf[w];
            }
            if (match) {
                uint32_t out_i = wpos + warp_off + lane_off;
                if (out_i < kQsaGroupBudget) {
                    s_dst[out_i] = static_cast<int32_t>(g);
                }
            }
            wpos += blk_cnt;
            __syncthreads();
        }
    }

    int32_t* dst = a.topk_groups + static_cast<uint64_t>(t) * kQsaGroupBudget;
    bitonic_sort_512_256(s_dst, dst, tid);
}

__global__ void __launch_bounds__(256, 4) qsa_indexer_radix_p2(QsaIdxScoreArgs a, uint32_t* __restrict__ radix_ws) {
    qsa_indexer_radix_p2_impl(a, radix_ws);
}

__global__ void __launch_bounds__(256, 4)
    qsa_indexer_radix_p2_ak(QsaIdxScoreArgs a, uint32_t* __restrict__ radix_ws, const int32_t* active_k) {
    if (active_k != nullptr) {
        int32_t ak = active_k[0];
        if (ak >= 1 && static_cast<uint32_t>(ak) < a.tokens) {
            a.tokens = static_cast<uint32_t>(ak);
        }
    }
    qsa_indexer_radix_p2_impl(a, radix_ws);
}

// Online-softmax GQA sparse/dense causal attention + sigmoid output gating.
// Grid: (tokens, 16, 1), Block: (256, 1, 1) -> 8 warps, each lane owns 8 dims (256/32).
// Processes 4-token compressed groups sharing one KV page with software-pipelined K/V uint4 loads,
// single base pointer (V = K + 8192 immediate offset), and exact IEEE expf softmax.
__global__ void __launch_bounds__(256, 3) qsa_sparse_gqa_attn_and_gate(QsaAttnArgs a) {
    __shared__ float s_m[8];
    __shared__ float s_l[8];
    alignas(16) __shared__ float s_acc[8][256];
    __shared__ int32_t s_grp[kQsaGroupBudget];

    uint32_t t = blockIdx.x;
    uint32_t h = blockIdx.y;
    uint32_t tid = threadIdx.x;
    if (t >= a.tokens || h >= kQsaQHeads) {
        return;
    }

    uint32_t warp = tid >> 5u;
    uint32_t lane = tid & 31u;
    uint32_t kh = h >> 3u; // 16 Q heads / 2 KV heads = 8

    int32_t q_pos = a.position[t];
    if (q_pos < 0) {
        q_pos = 0;
    }
    if (static_cast<uint32_t>(q_pos) >= a.max_context) {
        q_pos = static_cast<int32_t>(a.max_context - 1u);
    }

    int32_t topk_cnt = a.topk_counts[t];
    uint32_t complete_tokens = (static_cast<uint32_t>(q_pos + 1) & ~3u);

    constexpr float kScale = 0.0625f; // 1 / sqrt(256)
    const __nv_bfloat16* q_ptr = a.q_in + (static_cast<uint64_t>(t) * kQsaQHeads + h) * kQsaHeadDim + lane * 8u;
    uint4 q_raw = *reinterpret_cast<const uint4*>(q_ptr);
    float2 qf0 = bf16x2_u32_to_float2(q_raw.x);
    float2 qf1 = bf16x2_u32_to_float2(q_raw.y);
    float2 qf2 = bf16x2_u32_to_float2(q_raw.z);
    float2 qf3 = bf16x2_u32_to_float2(q_raw.w);

    float q_reg[8];
    q_reg[0] = qf0.x * kScale;
    q_reg[1] = qf0.y * kScale;
    q_reg[2] = qf1.x * kScale;
    q_reg[3] = qf1.y * kScale;
    q_reg[4] = qf2.x * kScale;
    q_reg[5] = qf2.y * kScale;
    q_reg[6] = qf3.x * kScale;
    q_reg[7] = qf3.y * kScale;

    float acc[8];
#pragma unroll
    for (uint32_t i = 0u; i < 8u; ++i) {
        acc[i] = 0.0f;
    }

    float m_w = -1e30f;
    float l_w = 0.0f;

    uint32_t n_grp = 0u;
    if (topk_cnt > 0) {
        n_grp = (topk_cnt > static_cast<int32_t>(kQsaGroupBudget)) ? kQsaGroupBudget : static_cast<uint32_t>(topk_cnt);
        const int32_t* grp_ptr = a.topk_groups + static_cast<uint64_t>(t) * kQsaGroupBudget;
        for (uint32_t i = tid; i < n_grp; i += 256u) {
            s_grp[i] = grp_ptr[i];
        }
        __syncthreads();
    }

    uint32_t num_seqs = (a.seqs > 0u) ? a.seqs : 1u;
    uint32_t seq_idx =
        (num_seqs > 1u) ? ((a.token_to_seq != nullptr) ? static_cast<uint32_t>(a.token_to_seq[t]) : t) : 0u;
    if (seq_idx >= num_seqs) {
        seq_idx = num_seqs - 1u;
    }
    int32_t sl = a.slot[seq_idx];
    if (sl > 0) {
        uint32_t seq_len_s =
            (a.seq_len != nullptr) ? static_cast<uint32_t>(a.seq_len[seq_idx]) : static_cast<uint32_t>(q_pos + 1);
        bool pt_pop = qsa_page_table_is_populated(a.page_table, a.pt_stride, num_seqs, seq_idx, seq_len_s);
        constexpr uint64_t kTokStride = static_cast<uint64_t>(kQsaKvHeads) * kQsaHeadDim;     // 512 BF16s = 1 KiB
        constexpr uint64_t kVPageOffset = static_cast<uint64_t>(kQsaPageTokens) * kTokStride; // 8192 BF16s = 16 KiB
        uint32_t lane_off = lane * 8u;

        // Loop-invariant layer+head+lane base pointers and per-page stride (V is always kp + kVPageOffset).
        uint64_t layer_head_off = static_cast<uint64_t>(a.qsa_layer_idx) * (2ULL * kVPageOffset) +
                                  static_cast<uint64_t>(kh) * kQsaHeadDim + lane_off;
        const __nv_bfloat16* kv_vram_base = reinterpret_cast<const __nv_bfloat16*>(a.kv_cache) + layer_head_off;
        const __nv_bfloat16* kv_host_base = reinterpret_cast<const __nv_bfloat16*>(a.kv_host) + layer_head_off;
        uint64_t page_stride = static_cast<uint64_t>(a.num_qsa_layers) * (2ULL * kVPageOffset);
        uint64_t page_bytes = page_stride * sizeof(__nv_bfloat16);
        uint64_t live_vram_pages = (a.kv_cap != nullptr) ? (a.kv_cap[0] / page_bytes) : 0xFFFFFFFFFFFFFFFFULL;

        auto page_k_base = [&](uint64_t lp) -> const __nv_bfloat16* {
            uint64_t page = qsa_resolve_phys_page(pt_pop, a.page_table, a.pt_stride, num_seqs, seq_idx, sl, lp);
            return (page < live_vram_pages) ? (kv_vram_base + page * page_stride)
                                            : (kv_host_base + (page - live_vram_pages) * page_stride);
        };

        auto group_k_ptr = [&](uint32_t g) -> const __nv_bfloat16* {
            return page_k_base(static_cast<uint64_t>(g >> 2u)) + (static_cast<uint64_t>(g & 3u) << 11u);
        };

        uint32_t tail_start = 0u;
        uint32_t tail_cnt = 0u;

        if (topk_cnt > 0) {
            tail_start = complete_tokens;
            tail_cnt = static_cast<uint32_t>(q_pos + 1) & 3u;

            uint32_t gi = warp;
            const __nv_bfloat16* cur_kp = nullptr;
            bool cur_ok = false;
            while (gi < n_grp) {
                int32_t g = s_grp[gi];
                if (g >= 0 && (static_cast<uint32_t>(g) * kQsaCompressRatio + 3u) < a.max_context) {
                    cur_kp = group_k_ptr(static_cast<uint32_t>(g));
                    cur_ok = true;
                    break;
                }
                gi += 8u;
            }

            if (cur_ok) {
                uint4 k0 = *reinterpret_cast<const uint4*>(cur_kp);
                uint4 k1 = *reinterpret_cast<const uint4*>(cur_kp + kTokStride);
                uint4 k2 = *reinterpret_cast<const uint4*>(cur_kp + 2u * kTokStride);
                uint4 k3 = *reinterpret_cast<const uint4*>(cur_kp + 3u * kTokStride);

                while (cur_ok) {
                    const __nv_bfloat16* cur_vp = cur_kp + kVPageOffset;
                    uint4 v0 = *reinterpret_cast<const uint4*>(cur_vp);
                    uint4 v1 = *reinterpret_cast<const uint4*>(cur_vp + kTokStride);
                    uint4 v2 = *reinterpret_cast<const uint4*>(cur_vp + 2u * kTokStride);
                    uint4 v3 = *reinterpret_cast<const uint4*>(cur_vp + 3u * kTokStride);

                    float d0 = dot_bf16x8(k0, q_reg);
                    float d1 = dot_bf16x8(k1, q_reg);
                    float d2 = dot_bf16x8(k2, q_reg);
                    float d3 = dot_bf16x8(k3, q_reg);

                    gi += 8u;
                    const __nv_bfloat16* nxt_kp = nullptr;
                    bool nxt_ok = false;
                    while (gi < n_grp) {
                        int32_t g = s_grp[gi];
                        if (g >= 0 && (static_cast<uint32_t>(g) * kQsaCompressRatio + 3u) < a.max_context) {
                            nxt_kp = group_k_ptr(static_cast<uint32_t>(g));
                            nxt_ok = true;
                            break;
                        }
                        gi += 8u;
                    }
                    if (nxt_ok) {
                        k0 = *reinterpret_cast<const uint4*>(nxt_kp);
                        k1 = *reinterpret_cast<const uint4*>(nxt_kp + kTokStride);
                        k2 = *reinterpret_cast<const uint4*>(nxt_kp + 2u * kTokStride);
                        k3 = *reinterpret_cast<const uint4*>(nxt_kp + 3u * kTokStride);
                    }

                    group4_softmax_accum(d0, d1, d2, d3, v0, v1, v2, v3, m_w, l_w, acc);
                    cur_kp = nxt_kp;
                    cur_ok = nxt_ok;
                }
            }
        } else {
            uint32_t total_kv = static_cast<uint32_t>(q_pos + 1);
            uint32_t full_groups = total_kv >> 2u;
            tail_start = full_groups << 2u;
            tail_cnt = total_kv - tail_start;

            if (warp < full_groups) {
                const __nv_bfloat16* cur_kp = group_k_ptr(warp);
                uint4 k0 = *reinterpret_cast<const uint4*>(cur_kp);
                uint4 k1 = *reinterpret_cast<const uint4*>(cur_kp + kTokStride);
                uint4 k2 = *reinterpret_cast<const uint4*>(cur_kp + 2u * kTokStride);
                uint4 k3 = *reinterpret_cast<const uint4*>(cur_kp + 3u * kTokStride);

                for (uint32_t g = warp; g < full_groups; g += 8u) {
                    const __nv_bfloat16* cur_vp = cur_kp + kVPageOffset;
                    uint4 v0 = *reinterpret_cast<const uint4*>(cur_vp);
                    uint4 v1 = *reinterpret_cast<const uint4*>(cur_vp + kTokStride);
                    uint4 v2 = *reinterpret_cast<const uint4*>(cur_vp + 2u * kTokStride);
                    uint4 v3 = *reinterpret_cast<const uint4*>(cur_vp + 3u * kTokStride);

                    float d0 = dot_bf16x8(k0, q_reg);
                    float d1 = dot_bf16x8(k1, q_reg);
                    float d2 = dot_bf16x8(k2, q_reg);
                    float d3 = dot_bf16x8(k3, q_reg);

                    uint32_t g_nxt = g + 8u;
                    const __nv_bfloat16* nxt_kp = nullptr;
                    if (g_nxt < full_groups) {
                        nxt_kp = group_k_ptr(g_nxt);
                        k0 = *reinterpret_cast<const uint4*>(nxt_kp);
                        k1 = *reinterpret_cast<const uint4*>(nxt_kp + kTokStride);
                        k2 = *reinterpret_cast<const uint4*>(nxt_kp + 2u * kTokStride);
                        k3 = *reinterpret_cast<const uint4*>(nxt_kp + 3u * kTokStride);
                    }

                    group4_softmax_accum(d0, d1, d2, d3, v0, v1, v2, v3, m_w, l_w, acc);
                    cur_kp = nxt_kp;
                }
            }
        }

        // Process 0..3 trailing tokens in parallel across warps 0..tail_cnt-1.
        if (warp < tail_cnt) {
            uint32_t k_pos = tail_start + warp;
            if (k_pos < a.max_context) {
                uint64_t page = static_cast<uint64_t>(k_pos) >> 4u;
                uint64_t off = static_cast<uint64_t>(k_pos) & 15u;
                const __nv_bfloat16* k_p = page_k_base(page) + off * kTokStride;

                uint4 k_raw = *reinterpret_cast<const uint4*>(k_p);
                uint4 v_raw = *reinterpret_cast<const uint4*>(k_p + kVPageOffset);
                float dot = warp_reduce_sum(dot_bf16x8(k_raw, q_reg));
                float score = __shfl_sync(0xFFFFFFFFu, dot, 0);

                float new_m = fmaxf(m_w, score);
                float exp_old = (l_w > 0.0f) ? expf(m_w - new_m) : 0.0f;
                float exp_cur = expf(score - new_m);
                l_w = l_w * exp_old + exp_cur;
                m_w = new_m;

#pragma unroll
                for (uint32_t i = 0u; i < 8u; ++i) {
                    acc[i] *= exp_old;
                }
                acc_bf16x8(acc, v_raw, exp_cur);
            }
        }
    }

    if (lane == 0u) {
        s_m[warp] = m_w;
        s_l[warp] = l_w;
    }
    *reinterpret_cast<float4*>(&s_acc[warp][lane * 8u + 0u]) = make_float4(acc[0], acc[1], acc[2], acc[3]);
    *reinterpret_cast<float4*>(&s_acc[warp][lane * 8u + 4u]) = make_float4(acc[4], acc[5], acc[6], acc[7]);
    __syncthreads();

    // Merge all 8 warps' online-softmax accumulators (1 thread per output dim d = tid).
    float global_m = -1e30f;
#pragma unroll
    for (uint32_t w = 0u; w < 8u; ++w) {
        if (s_l[w] > 0.0f) {
            global_m = fmaxf(global_m, s_m[w]);
        }
    }
    float global_l = 0.0f;
    float final_v = 0.0f;
#pragma unroll
    for (uint32_t w = 0u; w < 8u; ++w) {
        if (s_l[w] > 0.0f) {
            float sc = expf(s_m[w] - global_m);
            global_l += s_l[w] * sc;
            final_v += s_acc[w][tid] * sc;
        }
    }
    float attn_v = (global_l > 0.0f) ? (final_v / global_l) : 0.0f;
    // Round attention output to BF16 then multiply by sigmoid(gate) (matching HF lines 1390-1485).
    float attn_bf = __bfloat162float(__float2bfloat16(attn_v));
    uint64_t out_off = (static_cast<uint64_t>(t) * kQsaQHeads + h) * kQsaHeadDim + tid;
    float g_val = __bfloat162float(a.gate_in[out_off]);
    a.attn_out[out_off] = __float2bfloat16(attn_bf * sigmoid_dev(g_val));
}

} // extern "C"

template <int KV_MODE> __device__ __forceinline__ void qsa_sparse_gqa_attn_mma_impl(QsaAttnMmaArgs a) {
    constexpr bool kIsQuantKv = (KV_MODE != kKvModeBf16);
    constexpr uint64_t kQuantLayerPageBytes =
        (KV_MODE == kKvModeK8V4) ? kK8V4LayerPageBytes : (2ULL * kFp8HalfPageBytes);
    // 4,352 B: all 8 Q heads for `kh`, split into lo [0..127] and hi [128..255], stride 136 (0 bank conflicts).
    alignas(16) __shared__ __nv_bfloat16 s_q[2][8][136];
    // 34,816 B union: double-buffered per-warp [16, 128] K/V half-tiles vs final 4-warp merge buffer.
    __shared__ alignas(16) union {
        __nv_bfloat16 tile[4][2][16][136];
        float merge_acc[4][8][256];
    } s_u;
    // 1,536 B: per-warp BF16 P^T [8 Q heads, 16 KV tokens], stride 24 (0 bank conflicts for ldmatrix.x2).
    alignas(16) __shared__ __nv_bfloat16 s_p[4][8][24];
    __shared__ int32_t s_grp[kQsaGroupBudget]; // 2,048 B
    __shared__ float s_m[4][8];                // 128 B
    __shared__ float s_l[4][8];                // 128 B

    uint32_t t = blockIdx.x;
    uint32_t kh = blockIdx.y;
    uint32_t split_id = blockIdx.z;
    uint32_t tid = threadIdx.x;
    if (t >= a.tokens || kh >= kQsaKvHeads) {
        return;
    }

    uint32_t warp = tid >> 5u;       // 0..3
    uint32_t lane = tid & 31u;       // 0..31
    uint32_t group_id = lane >> 2u;  // 0..7
    uint32_t tid_in_grp = lane & 3u; // 0..3
    uint32_t h_even = tid_in_grp << 1u;
    uint32_t h_odd = h_even + 1u;
    uint32_t h_base = kh * 8u;

    int32_t q_pos = a.position[t];
    if (q_pos < 0) {
        q_pos = 0;
    }
    if (static_cast<uint32_t>(q_pos) >= a.max_context) {
        q_pos = static_cast<int32_t>(a.max_context - 1u);
    }
    int32_t topk_cnt = (static_cast<uint32_t>(q_pos + 1) > kQsaGroupBudget * kQsaCompressRatio) ? a.topk_counts[t] : 0;
    uint32_t total_kv_chk = static_cast<uint32_t>(q_pos + 1);
    uint32_t tail_cnt_chk = total_kv_chk & 3u;
    uint32_t total_grp_chk =
        (topk_cnt > 0)
            ? ((topk_cnt > static_cast<int32_t>(kQsaGroupBudget)) ? kQsaGroupBudget : static_cast<uint32_t>(topk_cnt))
            : (total_kv_chk >> 2u);
    uint32_t n_tiles_chk = (total_grp_chk + 3u) >> 2u;
    uint32_t tps_chk = (n_tiles_chk + gridDim.z - 1u) / gridDim.z;
    if (gridDim.z > 1u && split_id * tps_chk >= n_tiles_chk && !(split_id == 0u && tail_cnt_chk > 0u)) {
        if (tid < 8u) {
            uint64_t slot_idx = static_cast<uint64_t>(t) * gridDim.z + split_id;
            uint64_t sh = slot_idx * kQsaQHeads + (h_base + tid);
            a.partial_ml[sh * 2u + 0u] = -1e30f;
            a.partial_ml[sh * 2u + 1u] = 0.0f;
        }
        return;
    }

    // Load all 8 Q heads [8, 256] BF16 into `s_q[0..1][0..7][0..127]` via 2 coalesced uint4/thread.
    {
        const __nv_bfloat16* q_tok_base = a.q_in + (static_cast<uint64_t>(t) * kQsaQHeads + h_base) * kQsaHeadDim;
        uint32_t qh = tid >> 4u;        // 0..7
        uint32_t qc = (tid & 15u) * 8u; // 0, 8, ..., 120
        *reinterpret_cast<uint4*>(&s_q[0][qh][qc]) =
            *reinterpret_cast<const uint4*>(q_tok_base + static_cast<uint64_t>(qh) * kQsaHeadDim + qc);
        *reinterpret_cast<uint4*>(&s_q[1][qh][qc]) =
            *reinterpret_cast<const uint4*>(q_tok_base + static_cast<uint64_t>(qh) * kQsaHeadDim + 128u + qc);
    }

    uint32_t n_grp = 0u;
    if (topk_cnt > 0) {
        n_grp = (topk_cnt > static_cast<int32_t>(kQsaGroupBudget)) ? kQsaGroupBudget : static_cast<uint32_t>(topk_cnt);
        const int32_t* grp_ptr = a.topk_groups + static_cast<uint64_t>(t) * kQsaGroupBudget;
        for (uint32_t i = tid; i < n_grp; i += 128u) {
            s_grp[i] = grp_ptr[i];
        }
    }
    __syncthreads();

    float o0[16];
    float o1[16];
    float o2[16];
    float o3[16];
#pragma unroll
    for (uint32_t mt = 0u; mt < 16u; ++mt) {
        o0[mt] = 0.0f;
        o1[mt] = 0.0f;
        o2[mt] = 0.0f;
        o3[mt] = 0.0f;
    }
    float m_e = -1e30f;
    float l_e = 0.0f;
    float m_o = -1e30f;
    float l_o = 0.0f;
    bool single_warp = true;

    uint32_t num_seqs = (a.seqs > 0u) ? a.seqs : 1u;
    uint32_t seq_idx =
        (num_seqs > 1u) ? ((a.token_to_seq != nullptr) ? static_cast<uint32_t>(a.token_to_seq[t]) : t) : 0u;
    if (seq_idx >= num_seqs) {
        seq_idx = num_seqs - 1u;
    }
    int32_t sl = a.slot[seq_idx];
    if (sl > 0) {
        uint32_t seq_len_s =
            (a.seq_len != nullptr) ? static_cast<uint32_t>(a.seq_len[seq_idx]) : static_cast<uint32_t>(q_pos + 1);
        bool pt_pop = qsa_page_table_is_populated(a.page_table, a.pt_stride, num_seqs, seq_idx, seq_len_s);
        constexpr uint64_t kTokStride = static_cast<uint64_t>(kQsaKvHeads) * kQsaHeadDim;     // 512 BF16 = 1 KiB
        constexpr uint64_t kVPageOffset = static_cast<uint64_t>(kQsaPageTokens) * kTokStride; // 8192 BF16 = 16 KiB
        constexpr float kScale = 0.0625f;                                                     // 1 / sqrt(256)

        uint64_t layer_head_off =
            static_cast<uint64_t>(a.qsa_layer_idx) * (2ULL * kVPageOffset) + static_cast<uint64_t>(kh) * kQsaHeadDim;
        const __nv_bfloat16* kv_vram_base = reinterpret_cast<const __nv_bfloat16*>(a.kv_cache) + layer_head_off;
        const __nv_bfloat16* kv_host_base = reinterpret_cast<const __nv_bfloat16*>(a.kv_host) + layer_head_off;
        uint64_t page_stride = static_cast<uint64_t>(a.num_qsa_layers) * (2ULL * kVPageOffset);
        uint64_t fp8_layer_off = static_cast<uint64_t>(a.qsa_layer_idx) * kQuantLayerPageBytes;
        const uint8_t* kv_vram_fp8 = reinterpret_cast<const uint8_t*>(a.kv_cache) + fp8_layer_off;
        const uint8_t* kv_host_fp8 = reinterpret_cast<const uint8_t*>(a.kv_host) + fp8_layer_off;
        uint64_t fp8_page_bytes = static_cast<uint64_t>(a.num_qsa_layers) * kQuantLayerPageBytes;
        uint64_t page_bytes = kIsQuantKv ? fp8_page_bytes : (page_stride * sizeof(__nv_bfloat16));
        uint64_t live_vram_pages = (a.kv_cap != nullptr) ? (a.kv_cap[0] / page_bytes) : 0xFFFFFFFFFFFFFFFFULL;

        auto group_k_ptr = [&](uint32_t g, bool& is_vram) -> const __nv_bfloat16* {
            uint64_t page = qsa_resolve_phys_page(pt_pop, a.page_table, a.pt_stride, num_seqs, seq_idx, sl,
                                                  static_cast<uint64_t>(g >> 2u));
            is_vram = (page < live_vram_pages);
            if constexpr (!kIsQuantKv) {
                const __nv_bfloat16* pbase = is_vram ? (kv_vram_base + page * page_stride)
                                                     : (kv_host_base + (page - live_vram_pages) * page_stride);
                return pbase + (static_cast<uint64_t>(g & 3u) << 11u);
            } else {
                const uint8_t* pbase = is_vram ? (kv_vram_fp8 + page * fp8_page_bytes)
                                               : (kv_host_fp8 + (page - live_vram_pages) * fp8_page_bytes);
                return reinterpret_cast<const __nv_bfloat16*>(pbase);
            }
        };

        uint32_t total_kv = static_cast<uint32_t>(q_pos + 1);
        uint32_t complete_tokens = total_kv & ~3u;
        uint32_t tail_start = complete_tokens;
        uint32_t tail_cnt = total_kv & 3u;
        uint32_t total_groups = (topk_cnt > 0) ? n_grp : (total_kv >> 2u);
        uint32_t n_tiles = (total_groups + 3u) >> 2u;

        uint32_t tiles_per_split = (n_tiles + gridDim.z - 1u) / gridDim.z;
        uint32_t s_lo = split_id * tiles_per_split;
        uint32_t s_hi = s_lo + tiles_per_split;
        if (s_hi > n_tiles) {
            s_hi = n_tiles;
        }
        single_warp = (s_hi <= s_lo + 1u);
        bool has_tail = (split_id == 0u && warp == 0u && tail_cnt > 0u);

        uint32_t norm_cnt = (s_lo + warp < s_hi) ? (((s_hi - 1u - (s_lo + warp)) >> 2u) + 1u) : 0u;
        uint32_t my_tiles = norm_cnt + (has_tail ? 1u : 0u);

        if (my_tiles > 0u) {
            uint32_t cp_r0 = lane >> 4u;
            uint32_t cp_col = (lane & 15u) * 8u;
            uint32_t ldsm_a_row = lane & 15u;
            uint32_t ldsm_a_col = (lane >> 4u) * 8u;
            uint32_t ldsm_b_row = lane & 7u;
            uint32_t ldsm_b_col = ((lane >> 3u) & 1u) * 8u;
            uint32_t ldsm_vt_row = ((lane >> 4u) << 3u) | (lane & 7u);
            uint32_t ldsm_vt_col = ((lane >> 3u) & 1u) * 8u;

            auto build_tile_desc = [&](uint32_t step, const __nv_bfloat16* gp[4], uint32_t& mask) {
                mask = kIsQuantKv ? 0u : 0x000F0000u;
                gp[0] = nullptr;
                gp[1] = nullptr;
                gp[2] = nullptr;
                gp[3] = nullptr;
                if (step < norm_cnt) {
                    uint32_t ti = s_lo + warp + step * 4u;
                    uint32_t g_base = ti << 2u;
#pragma unroll
                    for (uint32_t sub = 0u; sub < 4u; ++sub) {
                        uint32_t idx = g_base + sub;
                        if (idx < total_groups) {
                            int32_t g = (topk_cnt > 0) ? s_grp[idx] : static_cast<int32_t>(idx);
                            if (g >= 0 && (static_cast<uint32_t>(g) * kQsaCompressRatio + 3u) < a.max_context) {
                                bool is_vram = true;
                                gp[sub] = group_k_ptr(static_cast<uint32_t>(g), is_vram);
                                mask |= (0xFu << (sub * 4u));
                                if constexpr (!kIsQuantKv) {
                                    if (!is_vram) {
                                        mask &= ~(1u << (16u + sub));
                                    }
                                } else {
                                    uint32_t tok0 = (static_cast<uint32_t>(g) & 3u) << 2u;
                                    mask |= (tok0 << (16u + sub * 4u));
                                }
                            }
                        }
                    }
                } else {
                    uint64_t page = qsa_resolve_phys_page(pt_pop, a.page_table, a.pt_stride, num_seqs, seq_idx, sl,
                                                          static_cast<uint64_t>(tail_start) >> 4u);
                    uint64_t off = static_cast<uint64_t>(tail_start) & 15u;
                    bool is_vram = (page < live_vram_pages);
                    if constexpr (!kIsQuantKv) {
                        gp[0] = (is_vram ? (kv_vram_base + page * page_stride)
                                         : (kv_host_base + (page - live_vram_pages) * page_stride)) +
                                off * kTokStride;
                        if (!is_vram) {
                            mask &= ~(1u << 16u);
                        }
                    } else {
                        const uint8_t* pbase = is_vram ? (kv_vram_fp8 + page * fp8_page_bytes)
                                                       : (kv_host_fp8 + (page - live_vram_pages) * fp8_page_bytes);
                        gp[0] = reinterpret_cast<const __nv_bfloat16*>(pbase);
                        mask |= (static_cast<uint32_t>(off) << 16u);
                    }
#pragma unroll
                    for (uint32_t j = 0u; j < 3u; ++j) {
                        if (j < tail_cnt && (tail_start + j) < a.max_context) {
                            mask |= (1u << j);
                        }
                    }
                }
            };

            auto issue_half_tile = [&](const __nv_bfloat16* const gp[4], uint32_t mask, uint64_t elem_off,
                                       uint32_t buf) {
                uint4 z = {0u, 0u, 0u, 0u};
                if constexpr (!kIsQuantKv) {
                    if ((mask & 0x000F0000u) == 0x000F0000u) {
#pragma unroll
                        for (uint32_t rb = 0u; rb < 16u; rb += 2u) {
                            uint32_t r = rb + cp_r0;
                            if (((mask >> r) & 1u) != 0u) {
                                uint32_t sub = r >> 2u;
                                uint32_t j = r & 3u;
                                const __nv_bfloat16* src = gp[sub] + elem_off + j * kTokStride + cp_col;
                                cp_async_cg_16(&s_u.tile[warp][buf][r][cp_col], src);
                            } else {
                                *reinterpret_cast<uint4*>(&s_u.tile[warp][buf][r][cp_col]) = z;
                            }
                        }
                    } else {
#pragma unroll
                        for (uint32_t rb = 0u; rb < 16u; rb += 2u) {
                            uint32_t r = rb + cp_r0;
                            if (((mask >> r) & 1u) != 0u) {
                                uint32_t sub = r >> 2u;
                                uint32_t j = r & 3u;
                                const __nv_bfloat16* src = gp[sub] + elem_off + j * kTokStride + cp_col;
                                if (((mask >> (16u + sub)) & 1u) != 0u) {
                                    cp_async_cg_16(&s_u.tile[warp][buf][r][cp_col], src);
                                } else {
                                    *reinterpret_cast<uint4*>(&s_u.tile[warp][buf][r][cp_col]) =
                                        *reinterpret_cast<const uint4*>(src);
                                }
                            } else {
                                *reinterpret_cast<uint4*>(&s_u.tile[warp][buf][r][cp_col]) = z;
                            }
                        }
                    }
                    cp_async_commit();
                } else {
                    bool is_v = (elem_off >= kVPageOffset);
                    uint64_t half_byte_off = is_v ? kFp8HalfPageBytes : 0ULL;
                    uint32_t col_off = static_cast<uint32_t>(elem_off & 128ULL) + cp_col;
                    uint32_t grp_idx = col_off >> 5u;
                    if constexpr (KV_MODE == kKvModeK8V4) {
                        if (is_v) {
#pragma unroll
                            for (uint32_t rb_blk = 0u; rb_blk < 16u; rb_blk += 8u) {
                                uint32_t raw0 = 0u;
                                uint32_t raw1 = 0u;
                                uint32_t raw2 = 0u;
                                uint32_t raw3 = 0u;
                                __half sc0, sc1, sc2, sc3;
                                uint32_t r0 = rb_blk + 0u + cp_r0;
                                uint32_t r1 = rb_blk + 2u + cp_r0;
                                uint32_t r2 = rb_blk + 4u + cp_r0;
                                uint32_t r3 = rb_blk + 6u + cp_r0;
                                bool v0 = ((mask >> r0) & 1u) != 0u;
                                bool v1 = ((mask >> r1) & 1u) != 0u;
                                bool v2 = ((mask >> r2) & 1u) != 0u;
                                bool v3 = ((mask >> r3) & 1u) != 0u;
                                auto ld_v4 = [&](uint32_t r, bool valid, uint32_t& raw, __half& sc) {
                                    if (valid) {
                                        uint32_t sub = r >> 2u;
                                        uint32_t j = r & 3u;
                                        uint32_t tok0 = (mask >> (16u + sub * 4u)) & 0xFu;
                                        uint32_t row_idx = (tok0 + j) * kQsaKvHeads + kh;
                                        const uint8_t* hp =
                                            reinterpret_cast<const uint8_t*>(gp[sub]) + kFp8HalfPageBytes;
                                        raw = *reinterpret_cast<const uint32_t*>(
                                            hp + static_cast<uint64_t>(row_idx) * (kQsaHeadDim >> 1u) +
                                            (col_off >> 1u));
                                        sc = reinterpret_cast<const __half*>(
                                            hp + kQ4DataPageBytes)[row_idx * kQsaFp8NumGrps + grp_idx];
                                    }
                                };
                                ld_v4(r0, v0, raw0, sc0);
                                ld_v4(r1, v1, raw1, sc1);
                                ld_v4(r2, v2, raw2, sc2);
                                ld_v4(r3, v3, raw3, sc3);
                                *reinterpret_cast<uint4*>(&s_u.tile[warp][buf][r0][cp_col]) =
                                    v0 ? unpack_q4x8_to_bf16x8(raw0, __half2float(sc0)) : z;
                                *reinterpret_cast<uint4*>(&s_u.tile[warp][buf][r1][cp_col]) =
                                    v1 ? unpack_q4x8_to_bf16x8(raw1, __half2float(sc1)) : z;
                                *reinterpret_cast<uint4*>(&s_u.tile[warp][buf][r2][cp_col]) =
                                    v2 ? unpack_q4x8_to_bf16x8(raw2, __half2float(sc2)) : z;
                                *reinterpret_cast<uint4*>(&s_u.tile[warp][buf][r3][cp_col]) =
                                    v3 ? unpack_q4x8_to_bf16x8(raw3, __half2float(sc3)) : z;
                            }
                            return;
                        }
                    }
#pragma unroll
                    for (uint32_t rb_blk = 0u; rb_blk < 16u; rb_blk += 8u) {
                        uint2 raw0, raw1, raw2, raw3;
                        __half sc0, sc1, sc2, sc3;
                        uint32_t r0 = rb_blk + 0u + cp_r0;
                        uint32_t r1 = rb_blk + 2u + cp_r0;
                        uint32_t r2 = rb_blk + 4u + cp_r0;
                        uint32_t r3 = rb_blk + 6u + cp_r0;
                        bool v0 = ((mask >> r0) & 1u) != 0u;
                        bool v1 = ((mask >> r1) & 1u) != 0u;
                        bool v2 = ((mask >> r2) & 1u) != 0u;
                        bool v3 = ((mask >> r3) & 1u) != 0u;
                        auto ld_row = [&](uint32_t r, bool valid, uint2& raw, __half& sc) {
                            if (valid) {
                                uint32_t sub = r >> 2u;
                                uint32_t j = r & 3u;
                                uint32_t tok0 = (mask >> (16u + sub * 4u)) & 0xFu;
                                uint32_t row_idx = (tok0 + j) * kQsaKvHeads + kh;
                                const uint8_t* hp = reinterpret_cast<const uint8_t*>(gp[sub]) + half_byte_off;
                                raw = __ldg(reinterpret_cast<const uint2*>(
                                    hp + static_cast<uint64_t>(row_idx) * kQsaHeadDim + col_off));
                                sc = __ldg(reinterpret_cast<const __half*>(hp + kFp8DataPageBytes) +
                                           row_idx * kQsaFp8NumGrps + grp_idx);
                            }
                        };
                        ld_row(r0, v0, raw0, sc0);
                        ld_row(r1, v1, raw1, sc1);
                        ld_row(r2, v2, raw2, sc2);
                        ld_row(r3, v3, raw3, sc3);
                        auto unpack8 = [](uint2 raw, float sc) -> uint4 {
                            if constexpr (KV_MODE == kKvModeFp8) {
                                return unpack_fp8x8_to_bf16x8(raw, sc);
                            } else {
                                return unpack_q8x8_to_bf16x8(raw, sc);
                            }
                        };
                        *reinterpret_cast<uint4*>(&s_u.tile[warp][buf][r0][cp_col]) =
                            v0 ? unpack8(raw0, __half2float(sc0)) : z;
                        *reinterpret_cast<uint4*>(&s_u.tile[warp][buf][r1][cp_col]) =
                            v1 ? unpack8(raw1, __half2float(sc1)) : z;
                        *reinterpret_cast<uint4*>(&s_u.tile[warp][buf][r2][cp_col]) =
                            v2 ? unpack8(raw2, __half2float(sc2)) : z;
                        *reinterpret_cast<uint4*>(&s_u.tile[warp][buf][r3][cp_col]) =
                            v3 ? unpack8(raw3, __half2float(sc3)) : z;
                    }
                }
            };

            const __nv_bfloat16* cur_gp[4];
            uint32_t cur_mask = 0u;
            build_tile_desc(0u, cur_gp, cur_mask);

            // Prologue: prefetch tile 0's K_lo (buf 0) and K_hi (buf 1).
            issue_half_tile(cur_gp, cur_mask, 0ULL, 0u);
            issue_half_tile(cur_gp, cur_mask, 128ULL, 1u);

            for (uint32_t step = 0u; step < my_tiles; ++step) {
                // Stage 1: Wait K_lo (buf 0) -> compute Q_lo @ K_lo^T -> issue V_lo into buf 0.
                if constexpr (!kIsQuantKv) {
                    cp_async_wait_1();
                }
                __syncwarp();

                float s0 = 0.0f;
                float s1 = 0.0f;
                float s2 = 0.0f;
                float s3 = 0.0f;
#pragma unroll
                for (uint32_t k = 0u; k < 128u; k += 16u) {
                    uint32_t ka0, ka1, ka2, ka3;
                    uint32_t qb0, qb1;
                    ldmatrix_x4_b16(ka0, ka1, ka2, ka3, &s_u.tile[warp][0][ldsm_a_row][k + ldsm_a_col]);
                    ldmatrix_x2_b16(qb0, qb1, &s_q[0][ldsm_b_row][k + ldsm_b_col]);
                    mma_m16n8k16_bf16_acc(s0, s1, s2, s3, ka0, ka1, ka2, ka3, qb0, qb1);
                }
                __syncwarp();
                issue_half_tile(cur_gp, cur_mask, kVPageOffset, 0u);

                // Stage 2: Wait K_hi (buf 1) -> compute Q_hi @ K_hi^T -> issue V_hi into buf 1.
                if constexpr (!kIsQuantKv) {
                    cp_async_wait_1();
                }
                __syncwarp();

#pragma unroll
                for (uint32_t k = 0u; k < 128u; k += 16u) {
                    uint32_t ka0, ka1, ka2, ka3;
                    uint32_t qb0, qb1;
                    ldmatrix_x4_b16(ka0, ka1, ka2, ka3, &s_u.tile[warp][1][ldsm_a_row][k + ldsm_a_col]);
                    ldmatrix_x2_b16(qb0, qb1, &s_q[1][ldsm_b_row][k + ldsm_b_col]);
                    mma_m16n8k16_bf16_acc(s0, s1, s2, s3, ka0, ka1, ka2, ka3, qb0, qb1);
                }
                __syncwarp();
                issue_half_tile(cur_gp, cur_mask, kVPageOffset + 128ULL, 1u);

                // Stage 3: Exact IEEE online softmax in registers while V_lo & V_hi stream from VRAM!
                // Uses 2-BF16 residual split `P = P_hi + P_lo` (~16-bit mantissa accuracy, 0 extra SMEM / 0 extra V
                // loads).
                uint32_t pb0_hi = 0u;
                uint32_t pb1_hi = 0u;
                uint32_t pb0_lo = 0u;
                uint32_t pb1_lo = 0u;
                if ((cur_mask & 0xFFFFu) != 0u) {
                    bool v0 = ((cur_mask >> group_id) & 1u) != 0u;
                    bool v1 = ((cur_mask >> (group_id + 8u)) & 1u) != 0u;
                    s0 = v0 ? (s0 * kScale) : -1e30f;
                    s1 = v0 ? (s1 * kScale) : -1e30f;
                    s2 = v1 ? (s2 * kScale) : -1e30f;
                    s3 = v1 ? (s3 * kScale) : -1e30f;

                    float me_t = fmaxf(s0, s2);
                    float mo_t = fmaxf(s1, s3);
                    me_t = fmaxf(me_t, __shfl_xor_sync(0xFFFFFFFFu, me_t, 4));
                    mo_t = fmaxf(mo_t, __shfl_xor_sync(0xFFFFFFFFu, mo_t, 4));
                    me_t = fmaxf(me_t, __shfl_xor_sync(0xFFFFFFFFu, me_t, 8));
                    mo_t = fmaxf(mo_t, __shfl_xor_sync(0xFFFFFFFFu, mo_t, 8));
                    me_t = fmaxf(me_t, __shfl_xor_sync(0xFFFFFFFFu, me_t, 16));
                    mo_t = fmaxf(mo_t, __shfl_xor_sync(0xFFFFFFFFu, mo_t, 16));

                    float new_me = (l_e > 0.0f) ? fmaxf(m_e, me_t) : me_t;
                    float new_mo = (l_o > 0.0f) ? fmaxf(m_o, mo_t) : mo_t;
                    if (l_e > 0.0f && new_me > m_e) {
                        float scale_e = expf(m_e - new_me);
                        l_e *= scale_e;
#pragma unroll
                        for (uint32_t mt = 0u; mt < 16u; ++mt) {
                            o0[mt] *= scale_e;
                            o2[mt] *= scale_e;
                        }
                    }
                    if (l_o > 0.0f && new_mo > m_o) {
                        float scale_o = expf(m_o - new_mo);
                        l_o *= scale_o;
#pragma unroll
                        for (uint32_t mt = 0u; mt < 16u; ++mt) {
                            o1[mt] *= scale_o;
                            o3[mt] *= scale_o;
                        }
                    }
                    m_e = new_me;
                    m_o = new_mo;

                    float pe0 = v0 ? expf(s0 - m_e) : 0.0f;
                    float po0 = v0 ? expf(s1 - m_o) : 0.0f;
                    float pe1 = v1 ? expf(s2 - m_e) : 0.0f;
                    float po1 = v1 ? expf(s3 - m_o) : 0.0f;

                    float le_t = pe0 + pe1;
                    float lo_t = po0 + po1;
                    le_t += __shfl_xor_sync(0xFFFFFFFFu, le_t, 4);
                    lo_t += __shfl_xor_sync(0xFFFFFFFFu, lo_t, 4);
                    le_t += __shfl_xor_sync(0xFFFFFFFFu, le_t, 8);
                    lo_t += __shfl_xor_sync(0xFFFFFFFFu, lo_t, 8);
                    le_t += __shfl_xor_sync(0xFFFFFFFFu, le_t, 16);
                    lo_t += __shfl_xor_sync(0xFFFFFFFFu, lo_t, 16);
                    l_e += le_t;
                    l_o += lo_t;

                    __nv_bfloat16 pe0_h = __float2bfloat16(pe0);
                    __nv_bfloat16 po0_h = __float2bfloat16(po0);
                    __nv_bfloat16 pe1_h = __float2bfloat16(pe1);
                    __nv_bfloat16 po1_h = __float2bfloat16(po1);
                    s_p[warp][h_even][group_id] = pe0_h;
                    s_p[warp][h_odd][group_id] = po0_h;
                    s_p[warp][h_even][group_id + 8u] = pe1_h;
                    s_p[warp][h_odd][group_id + 8u] = po1_h;
                    __syncwarp();
                    ldmatrix_x2_b16(pb0_hi, pb1_hi, &s_p[warp][ldsm_b_row][ldsm_b_col]);
                    __syncwarp();
                    s_p[warp][h_even][group_id] = __float2bfloat16(pe0 - __bfloat162float(pe0_h));
                    s_p[warp][h_odd][group_id] = __float2bfloat16(po0 - __bfloat162float(po0_h));
                    s_p[warp][h_even][group_id + 8u] = __float2bfloat16(pe1 - __bfloat162float(pe1_h));
                    s_p[warp][h_odd][group_id + 8u] = __float2bfloat16(po1 - __bfloat162float(po1_h));
                    __syncwarp();
                    ldmatrix_x2_b16(pb0_lo, pb1_lo, &s_p[warp][ldsm_b_row][ldsm_b_col]);
                }

                // Stage 4a: Wait V_lo (buf 0) -> compute (P_hi + P_lo) @ V_lo -> prefetch next tile's K_lo into buf 0.
                if constexpr (!kIsQuantKv) {
                    cp_async_wait_1();
                }
                __syncwarp();
                if ((cur_mask & 0xFFFFu) != 0u) {
#pragma unroll
                    for (uint32_t mt = 0u; mt < 8u; ++mt) {
                        uint32_t va0, va1, va2, va3;
                        ldmatrix_x4_trans_b16(va0, va1, va2, va3,
                                              &s_u.tile[warp][0][ldsm_vt_row][mt * 16u + ldsm_vt_col]);
                        mma_m16n8k16_bf16_acc(o0[mt], o1[mt], o2[mt], o3[mt], va0, va1, va2, va3, pb0_hi, pb1_hi);
                        mma_m16n8k16_bf16_acc(o0[mt], o1[mt], o2[mt], o3[mt], va0, va1, va2, va3, pb0_lo, pb1_lo);
                    }
                }
                __syncwarp();

                const __nv_bfloat16* nxt_gp[4];
                uint32_t nxt_mask = 0u;
                bool has_nxt = (step + 1u < my_tiles);
                if (has_nxt) {
                    build_tile_desc(step + 1u, nxt_gp, nxt_mask);
                    issue_half_tile(nxt_gp, nxt_mask, 0ULL, 0u);
                    if constexpr (!kIsQuantKv) {
                        cp_async_wait_1();
                    }
                } else if constexpr (!kIsQuantKv) {
                    cp_async_wait_all();
                }
                __syncwarp();

                // Stage 4b: V_hi (buf 1) is ready -> compute (P_hi + P_lo) @ V_hi -> prefetch next tile's K_hi.
                if ((cur_mask & 0xFFFFu) != 0u) {
#pragma unroll
                    for (uint32_t mt = 0u; mt < 8u; ++mt) {
                        uint32_t va0, va1, va2, va3;
                        ldmatrix_x4_trans_b16(va0, va1, va2, va3,
                                              &s_u.tile[warp][1][ldsm_vt_row][mt * 16u + ldsm_vt_col]);
                        mma_m16n8k16_bf16_acc(o0[mt + 8u], o1[mt + 8u], o2[mt + 8u], o3[mt + 8u], va0, va1, va2, va3,
                                              pb0_hi, pb1_hi);
                        mma_m16n8k16_bf16_acc(o0[mt + 8u], o1[mt + 8u], o2[mt + 8u], o3[mt + 8u], va0, va1, va2, va3,
                                              pb0_lo, pb1_lo);
                    }
                }
                __syncwarp();

                if (has_nxt) {
                    issue_half_tile(nxt_gp, nxt_mask, 128ULL, 1u);
#pragma unroll
                    for (uint32_t i = 0u; i < 4u; ++i) {
                        cur_gp[i] = nxt_gp[i];
                    }
                    cur_mask = nxt_mask;
                }
            }
        }
    }

    // Fast path when at most 1 warp (warp 0) ran tiles in this split (`s_hi <= s_lo + 1u`, true for ALL ctx <= 512
    // at split_k=32!): bypass 32 KiB SMEM `merge_acc`, CTA barrier, and 4-warp expf merge completely (bit-exact!).
    if (gridDim.z > 1u && single_warp) {
        if (warp == 0u) {
            uint64_t slot_idx = static_cast<uint64_t>(t) * gridDim.z + split_id;
            uint64_t sh_e = slot_idx * kQsaQHeads + (h_base + h_even);
            uint64_t sh_o = slot_idx * kQsaQHeads + (h_base + h_odd);
            float* acc_e = a.partial_acc + sh_e * kQsaHeadDim;
            float* acc_o = a.partial_acc + sh_o * kQsaHeadDim;
#pragma unroll
            for (uint32_t mt = 0u; mt < 16u; ++mt) {
                uint32_t d0_w = mt * 16u + group_id;
                uint32_t d1_w = d0_w + 8u;
                acc_e[d0_w] = o0[mt];
                acc_o[d0_w] = o1[mt];
                acc_e[d1_w] = o2[mt];
                acc_o[d1_w] = o3[mt];
            }
            if (group_id == 0u) {
                a.partial_ml[sh_e * 2u + 0u] = m_e;
                a.partial_ml[sh_e * 2u + 1u] = l_e;
                a.partial_ml[sh_o * 2u + 0u] = m_o;
                a.partial_ml[sh_o * 2u + 1u] = l_o;
            }
        }
        return;
    }

    // Barrier before reusing `s_u` union as `merge_acc[4][8][256]`.
    __syncthreads();
    if (group_id == 0u) {
        s_m[warp][h_even] = m_e;
        s_l[warp][h_even] = l_e;
        s_m[warp][h_odd] = m_o;
        s_l[warp][h_odd] = l_o;
    }
#pragma unroll
    for (uint32_t mt = 0u; mt < 16u; ++mt) {
        uint32_t d0 = mt * 16u + group_id;
        uint32_t d1 = d0 + 8u;
        s_u.merge_acc[warp][h_even][d0] = o0[mt];
        s_u.merge_acc[warp][h_odd][d0] = o1[mt];
        s_u.merge_acc[warp][h_even][d1] = o2[mt];
        s_u.merge_acc[warp][h_odd][d1] = o3[mt];
    }
    __syncthreads();

    uint32_t d0 = tid;
    uint32_t d1 = tid + 128u;
    if (gridDim.z == 1u) {
        // Fused exact-FP32 4-warp merge + BF16 round + sigmoid(gate) output store.
#pragma unroll
        for (uint32_t h_loc = 0u; h_loc < 8u; ++h_loc) {
            float gm = -1e30f;
#pragma unroll
            for (uint32_t w = 0u; w < 4u; ++w) {
                if (s_l[w][h_loc] > 0.0f) {
                    gm = fmaxf(gm, s_m[w][h_loc]);
                }
            }
            float gl = 0.0f;
            float fv0 = 0.0f;
            float fv1 = 0.0f;
#pragma unroll
            for (uint32_t w = 0u; w < 4u; ++w) {
                if (s_l[w][h_loc] > 0.0f) {
                    float sc = expf(s_m[w][h_loc] - gm);
                    gl += s_l[w][h_loc] * sc;
                    fv0 += s_u.merge_acc[w][h_loc][d0] * sc;
                    fv1 += s_u.merge_acc[w][h_loc][d1] * sc;
                }
            }
            float av0 = (gl > 0.0f) ? (fv0 / gl) : 0.0f;
            float av1 = (gl > 0.0f) ? (fv1 / gl) : 0.0f;
            float bf0 = __bfloat162float(__float2bfloat16(av0));
            float bf1 = __bfloat162float(__float2bfloat16(av1));
            uint64_t out_base = (static_cast<uint64_t>(t) * kQsaQHeads + (h_base + h_loc)) * kQsaHeadDim;
            a.attn_out[out_base + d0] = __float2bfloat16(bf0 * sigmoid_dev(__bfloat162float(a.gate_in[out_base + d0])));
            a.attn_out[out_base + d1] = __float2bfloat16(bf1 * sigmoid_dev(__bfloat162float(a.gate_in[out_base + d1])));
        }
    } else {
        // Split-K partial emit: write merged per-split `(acc[256], m, l)` for `qsa_sparse_gqa_reduce_gate`.
        uint64_t slot_idx = static_cast<uint64_t>(t) * gridDim.z + split_id;
#pragma unroll
        for (uint32_t h_loc = 0u; h_loc < 8u; ++h_loc) {
            float gm = -1e30f;
#pragma unroll
            for (uint32_t w = 0u; w < 4u; ++w) {
                if (s_l[w][h_loc] > 0.0f) {
                    gm = fmaxf(gm, s_m[w][h_loc]);
                }
            }
            float gl = 0.0f;
            float fv0 = 0.0f;
            float fv1 = 0.0f;
#pragma unroll
            for (uint32_t w = 0u; w < 4u; ++w) {
                if (s_l[w][h_loc] > 0.0f) {
                    float sc = expf(s_m[w][h_loc] - gm);
                    gl += s_l[w][h_loc] * sc;
                    fv0 += s_u.merge_acc[w][h_loc][d0] * sc;
                    fv1 += s_u.merge_acc[w][h_loc][d1] * sc;
                }
            }
            uint64_t sh = slot_idx * kQsaQHeads + (h_base + h_loc);
            a.partial_acc[sh * kQsaHeadDim + d0] = fv0;
            a.partial_acc[sh * kQsaHeadDim + d1] = fv1;
            if (tid == 0u) {
                a.partial_ml[sh * 2u + 0u] = gm;
                a.partial_ml[sh * 2u + 1u] = gl;
            }
        }
    }
}

extern "C" {

// GQA 8:1 head-fused BF16 Tensor Core (`mma.sync.aligned.m16n8k16`) FlashAttention + Split-K FlashDecoding.
__global__ void __launch_bounds__(128, 2) qsa_sparse_gqa_attn_mma(QsaAttnMmaArgs a) {
    qsa_sparse_gqa_attn_mma_impl<kKvModeBf16>(a);
}

// GQA 8:1 head-fused FP8 E4M3FN KV -> BF16 Tensor Core FlashAttention + Split-K FlashDecoding.
__global__ void __launch_bounds__(128, 2) qsa_sparse_gqa_attn_mma_fp8(QsaAttnMmaArgs a) {
    qsa_sparse_gqa_attn_mma_impl<kKvModeFp8>(a);
}

// GQA 8:1 head-fused Q8_0 (k8v8) KV -> BF16 Tensor Core FlashAttention + Split-K FlashDecoding.
__global__ void __launch_bounds__(128, 2) qsa_sparse_gqa_attn_mma_q8(QsaAttnMmaArgs a) {
    qsa_sparse_gqa_attn_mma_impl<kKvModeQ8>(a);
}

// GQA 8:1 head-fused K8V4 KV -> BF16 Tensor Core FlashAttention + Split-K FlashDecoding.
__global__ void __launch_bounds__(128, 2) qsa_sparse_gqa_attn_mma_k8v4(QsaAttnMmaArgs a) {
    qsa_sparse_gqa_attn_mma_impl<kKvModeK8V4>(a);
}

__global__ void __launch_bounds__(128, 2) qsa_sparse_gqa_attn_mma_ak(QsaAttnMmaArgs a, const int32_t* active_k) {
    if (active_k != nullptr) {
        int32_t ak = active_k[0];
        if (ak >= 1 && static_cast<uint32_t>(ak) < a.tokens) {
            a.tokens = static_cast<uint32_t>(ak);
        }
    }
    qsa_sparse_gqa_attn_mma_impl<kKvModeBf16>(a);
}
__global__ void __launch_bounds__(128, 2) qsa_sparse_gqa_attn_mma_fp8_ak(QsaAttnMmaArgs a, const int32_t* active_k) {
    if (active_k != nullptr) {
        int32_t ak = active_k[0];
        if (ak >= 1 && static_cast<uint32_t>(ak) < a.tokens) {
            a.tokens = static_cast<uint32_t>(ak);
        }
    }
    qsa_sparse_gqa_attn_mma_impl<kKvModeFp8>(a);
}
__global__ void __launch_bounds__(128, 2) qsa_sparse_gqa_attn_mma_q8_ak(QsaAttnMmaArgs a, const int32_t* active_k) {
    if (active_k != nullptr) {
        int32_t ak = active_k[0];
        if (ak >= 1 && static_cast<uint32_t>(ak) < a.tokens) {
            a.tokens = static_cast<uint32_t>(ak);
        }
    }
    qsa_sparse_gqa_attn_mma_impl<kKvModeQ8>(a);
}
__global__ void __launch_bounds__(128, 2) qsa_sparse_gqa_attn_mma_k8v4_ak(QsaAttnMmaArgs a, const int32_t* active_k) {
    if (active_k != nullptr) {
        int32_t ak = active_k[0];
        if (ak >= 1 && static_cast<uint32_t>(ak) < a.tokens) {
            a.tokens = static_cast<uint32_t>(ak);
        }
    }
    qsa_sparse_gqa_attn_mma_impl<kKvModeK8V4>(a);
}

// Split-K online-softmax reduction + BF16 rounding + sigmoid output gating for `qsa_sparse_gqa_attn_mma`.
// Grid: `(tokens, 16, 1)`, Block: `(256, 1, 1)` -> 1 thread per output dim `d = 0..255`.
__device__ __forceinline__ void qsa_sparse_gqa_reduce_gate_impl(QsaReduceGateArgs a) {
    __shared__ float s_m[64];
    __shared__ float s_l[64];
    uint32_t t = blockIdx.x;
    uint32_t h = blockIdx.y;
    uint32_t d = threadIdx.x;
    if (t >= a.tokens || h >= kQsaQHeads || d >= kQsaHeadDim) {
        return;
    }

    uint32_t sk = a.split_k;
    if (d < sk && d < 64u) {
        uint64_t sh = (static_cast<uint64_t>(t) * sk + d) * kQsaQHeads + h;
        s_m[d] = a.partial_ml[sh * 2u + 0u];
        s_l[d] = a.partial_ml[sh * 2u + 1u];
    }
    __syncthreads();

    float gm = -1e30f;
    for (uint32_t k = 0u; k < sk; ++k) {
        if (s_l[k] > 0.0f) {
            gm = fmaxf(gm, s_m[k]);
        }
    }
    float gl = 0.0f;
    float fv = 0.0f;
    for (uint32_t k = 0u; k < sk; ++k) {
        if (s_l[k] > 0.0f) {
            float sc = expf(s_m[k] - gm);
            gl += s_l[k] * sc;
            uint64_t sh = (static_cast<uint64_t>(t) * sk + k) * kQsaQHeads + h;
            fv += a.partial_acc[sh * kQsaHeadDim + d] * sc;
        }
    }
    float attn_v = (gl > 0.0f) ? (fv / gl) : 0.0f;
    float attn_bf = __bfloat162float(__float2bfloat16(attn_v));
    uint64_t out_off = (static_cast<uint64_t>(t) * kQsaQHeads + h) * kQsaHeadDim + d;
    float g_val = __bfloat162float(a.gate_in[out_off]);
    a.attn_out[out_off] = __float2bfloat16(attn_bf * sigmoid_dev(g_val));
}

__global__ void qsa_sparse_gqa_reduce_gate(QsaReduceGateArgs a) {
    qsa_sparse_gqa_reduce_gate_impl(a);
}

__global__ void qsa_sparse_gqa_reduce_gate_ak(QsaReduceGateArgs a, const int32_t* active_k) {
    if (active_k != nullptr) {
        int32_t ak = active_k[0];
        if (ak >= 1 && static_cast<uint32_t>(ak) < a.tokens) {
            a.tokens = static_cast<uint32_t>(ak);
        }
    }
    qsa_sparse_gqa_reduce_gate_impl(a);
}

} // extern "C"

template <int KV_MODE> __device__ __forceinline__ void qsa_sparse_gqa_prefill_mma_impl(QsaAttnMmaArgs a) {
    constexpr bool kIsQuantKv = (KV_MODE != kKvModeBf16);
    constexpr uint64_t kQuantLayerPageBytes =
        (KV_MODE == kKvModeK8V4) ? kK8V4LayerPageBytes : (2ULL * kFp8HalfPageBytes);
    // 16,384 B: 4 tokens x 2 D-halves x 8 Q heads x 128 BF16 (XOR-swizzled, 0 bank conflicts).
    alignas(16) __shared__ __nv_bfloat16 s_q[4][2][8][128];
    // 8,192 B: double-buffered [16 KV tokens, 128 dims] XOR-swizzled -> 26.8 KiB total (3 CTAs/SM!).
    alignas(16) __shared__ union {
        __nv_bfloat16 kv[2][16][128];
    } s_kv_u;
    // 1,536 B: per-warp BF16 P^T [8 Q heads, 16 KV tokens], stride 24 (0 bank conflicts).
    alignas(16) __shared__ __nv_bfloat16 s_p[4][8][24];
    // 676 B: streaming 4-way sorted merge union (handles unlimited context up to 1B tokens, 0 overflow!).
    __shared__ int32_t s_gbuf[4][32];
    __shared__ uint32_t s_batch_pk[32];
    __shared__ uint32_t s_cur[4];
    __shared__ uint32_t s_len[4];
    __shared__ uint32_t s_batch_cnt;
    __shared__ uint32_t s_qpos[4];
    __shared__ int32_t s_tkc[4];
    __shared__ uint32_t s_ngrp[4];
    __shared__ uint32_t s_fullg[4];
    __shared__ uint32_t s_tail_s[4];
    __shared__ uint32_t s_tail_c[4];

    uint32_t t_base = blockIdx.x * 4u;
    uint32_t kh = blockIdx.y;
    uint32_t tid = threadIdx.x;
    if (t_base >= a.tokens || kh >= kQsaKvHeads) {
        return;
    }

    uint32_t warp = tid >> 5u;       // 0..3 (owns token `t_base + warp`)
    uint32_t lane = tid & 31u;       // 0..31
    uint32_t group_id = lane >> 2u;  // 0..7
    uint32_t tid_in_grp = lane & 3u; // 0..3
    uint32_t h_even = tid_in_grp << 1u;
    uint32_t h_odd = h_even + 1u;
    uint32_t h_base = kh * 8u;
    uint32_t my_t = t_base + warp;
    bool my_valid = (my_t < a.tokens);

    if (tid < 4u) {
        uint32_t t = t_base + tid;
        if (t < a.tokens) {
            int32_t qp = a.position[t];
            if (qp < 0) {
                qp = 0;
            }
            if (static_cast<uint32_t>(qp) >= a.max_context) {
                qp = static_cast<int32_t>(a.max_context - 1u);
            }
            int32_t tc = (static_cast<uint32_t>(qp + 1) > kQsaGroupBudget * kQsaCompressRatio) ? a.topk_counts[t] : 0;
            uint32_t ng = 0u;
            if (tc > 0) {
                ng = (tc > static_cast<int32_t>(kQsaGroupBudget)) ? kQsaGroupBudget : static_cast<uint32_t>(tc);
            }
            uint32_t tot_kv = static_cast<uint32_t>(qp + 1);
            s_qpos[tid] = static_cast<uint32_t>(qp);
            s_tkc[tid] = tc;
            s_ngrp[tid] = ng;
            s_fullg[tid] = tot_kv >> 2u;
            s_tail_s[tid] = tot_kv & ~3u;
            s_tail_c[tid] = tot_kv & 3u;
        } else {
            s_qpos[tid] = 0u;
            s_tkc[tid] = 0;
            s_ngrp[tid] = 0u;
            s_fullg[tid] = 0u;
            s_tail_s[tid] = 0u;
            s_tail_c[tid] = 0u;
        }
    }

    // Load all 4 tokens x 8 Q heads [256 BF16] into XOR-swizzled `s_q[w][0..1][0..7][0..127]`.
    if (my_valid) {
        const __nv_bfloat16* q_tok_base = a.q_in + (static_cast<uint64_t>(my_t) * kQsaQHeads + h_base) * kQsaHeadDim;
        uint32_t qc_u4 = lane & 15u;
        uint32_t qc = qc_u4 * 8u;
        uint32_t half_r = lane >> 4u; // 0..1
#pragma unroll
        for (uint32_t hb = 0u; hb < 8u; hb += 2u) {
            uint32_t qh = hb + half_r;
            uint32_t swz_col = (qc_u4 ^ qh) << 3u;
            *reinterpret_cast<uint4*>(&s_q[warp][0][qh][swz_col]) =
                *reinterpret_cast<const uint4*>(q_tok_base + static_cast<uint64_t>(qh) * kQsaHeadDim + qc);
            *reinterpret_cast<uint4*>(&s_q[warp][1][qh][swz_col]) =
                *reinterpret_cast<const uint4*>(q_tok_base + static_cast<uint64_t>(qh) * kQsaHeadDim + 128u + qc);
        }
    }
    __syncthreads();

    float o0[16];
    float o1[16];
    float o2[16];
    float o3[16];
#pragma unroll
    for (uint32_t mt = 0u; mt < 16u; ++mt) {
        o0[mt] = 0.0f;
        o1[mt] = 0.0f;
        o2[mt] = 0.0f;
        o3[mt] = 0.0f;
    }
    float m_e = -1e30f;
    float l_e = 0.0f;
    float m_o = -1e30f;
    float l_o = 0.0f;

    int32_t sl = a.slot[0];
    if (sl > 0) {
        uint32_t seq_len_0 = (a.seq_len != nullptr) ? static_cast<uint32_t>(a.seq_len[0])
                                                    : static_cast<uint32_t>(a.position[a.tokens - 1u] + 1);
        bool pt_pop = qsa_page_table_is_populated(a.page_table, a.pt_stride, 1u, 0u, seq_len_0);
        constexpr uint64_t kTokStride = static_cast<uint64_t>(kQsaKvHeads) * kQsaHeadDim;     // 512 BF16 = 1 KiB
        constexpr uint64_t kVPageOffset = static_cast<uint64_t>(kQsaPageTokens) * kTokStride; // 8192 BF16 = 16 KiB
        constexpr float kScale = 0.0625f;                                                     // 1 / sqrt(256)

        uint64_t layer_head_off =
            static_cast<uint64_t>(a.qsa_layer_idx) * (2ULL * kVPageOffset) + static_cast<uint64_t>(kh) * kQsaHeadDim;
        const __nv_bfloat16* kv_vram_base = reinterpret_cast<const __nv_bfloat16*>(a.kv_cache) + layer_head_off;
        const __nv_bfloat16* kv_host_base = reinterpret_cast<const __nv_bfloat16*>(a.kv_host) + layer_head_off;
        uint64_t page_stride = static_cast<uint64_t>(a.num_qsa_layers) * (2ULL * kVPageOffset);
        uint64_t fp8_layer_off = static_cast<uint64_t>(a.qsa_layer_idx) * kQuantLayerPageBytes;
        const uint8_t* kv_vram_fp8 = reinterpret_cast<const uint8_t*>(a.kv_cache) + fp8_layer_off;
        const uint8_t* kv_host_fp8 = reinterpret_cast<const uint8_t*>(a.kv_host) + fp8_layer_off;
        uint64_t fp8_page_bytes = static_cast<uint64_t>(a.num_qsa_layers) * kQuantLayerPageBytes;
        uint64_t page_bytes = kIsQuantKv ? fp8_page_bytes : (page_stride * sizeof(__nv_bfloat16));
        uint64_t live_vram_pages = (a.kv_cap != nullptr) ? (a.kv_cap[0] / page_bytes) : 0xFFFFFFFFFFFFFFFFULL;

        auto group_k_ptr = [&](uint32_t g, bool& is_vram) -> const __nv_bfloat16* {
            uint64_t page =
                qsa_resolve_phys_page(pt_pop, a.page_table, a.pt_stride, 1u, 0u, sl, static_cast<uint64_t>(g >> 2u));
            is_vram = (page < live_vram_pages);
            if constexpr (!kIsQuantKv) {
                const __nv_bfloat16* pbase = is_vram ? (kv_vram_base + page * page_stride)
                                                     : (kv_host_base + (page - live_vram_pages) * page_stride);
                return pbase + (static_cast<uint64_t>(g & 3u) << 11u);
            } else {
                const uint8_t* pbase = is_vram ? (kv_vram_fp8 + page * fp8_page_bytes)
                                               : (kv_host_fp8 + (page - live_vram_pages) * fp8_page_bytes);
                return reinterpret_cast<const __nv_bfloat16*>(pbase);
            }
        };

        // Cooperative 128-thread `cp.async.ca` load of `[16, 128]` into `s_kv[buf]` (ONLY 2 `cp.async`/thread!).
        // Warp `w` exclusively loads group `sub = w` (rows `4*w .. 4*w+3`), needing just 1 pointer `my_gp` (0 stack!).
        uint32_t cp_j0 = (lane >> 4u) << 1u; // 0 for lanes 0..15, 2 for lanes 16..31
        uint32_t cp_u4 = lane & 15u;
        uint32_t cp_col = cp_u4 * 8u;
        uint32_t ldsm_a_row = lane & 15u;
        uint32_t ldsm_a_col = (lane >> 4u) * 8u;
        uint32_t ldsm_b_row = lane & 7u;
        uint32_t ldsm_b_col = ((lane >> 3u) & 1u) * 8u;
        uint32_t ldsm_vt_row = ((lane >> 4u) << 3u) | (lane & 7u);
        uint32_t ldsm_vt_col = ((lane >> 3u) & 1u) * 8u;

        auto issue_shared_half = [&](const __nv_bfloat16* my_gp, uint32_t my_lmask4, uint64_t elem_off, uint32_t buf) {
            uint4 z = {0u, 0u, 0u, 0u};
            if constexpr (!kIsQuantKv) {
                if ((my_lmask4 & 0x10u) != 0u) {
#pragma unroll
                    for (uint32_t dr = 0u; dr < 2u; ++dr) {
                        uint32_t j = cp_j0 + dr;
                        uint32_t r = (warp << 2u) + j;
                        uint32_t sc = (cp_u4 ^ (r & 7u)) << 3u;
                        if (((my_lmask4 >> j) & 1u) != 0u) {
                            const __nv_bfloat16* src = my_gp + elem_off + j * kTokStride + cp_col;
                            cp_async_ca_16(&s_kv_u.kv[buf][r][sc], src);
                        } else {
                            *reinterpret_cast<uint4*>(&s_kv_u.kv[buf][r][sc]) = z;
                        }
                    }
                } else {
#pragma unroll
                    for (uint32_t dr = 0u; dr < 2u; ++dr) {
                        uint32_t j = cp_j0 + dr;
                        uint32_t r = (warp << 2u) + j;
                        uint32_t sc = (cp_u4 ^ (r & 7u)) << 3u;
                        if (((my_lmask4 >> j) & 1u) != 0u) {
                            const __nv_bfloat16* src = my_gp + elem_off + j * kTokStride + cp_col;
                            *reinterpret_cast<uint4*>(&s_kv_u.kv[buf][r][sc]) = *reinterpret_cast<const uint4*>(src);
                        } else {
                            *reinterpret_cast<uint4*>(&s_kv_u.kv[buf][r][sc]) = z;
                        }
                    }
                }
                cp_async_commit();
            } else {
                bool is_v = (elem_off >= kVPageOffset);
                uint64_t half_byte_off = is_v ? kFp8HalfPageBytes : 0ULL;
                uint32_t col_off = static_cast<uint32_t>(elem_off & 128ULL) + cp_col;
                uint32_t grp_idx = col_off >> 5u;
                uint32_t tok0 = (my_lmask4 >> 4u) & 0xFu;
                uint32_t j0 = cp_j0;
                uint32_t j1 = cp_j0 + 1u;
                uint32_t r0 = (warp << 2u) + j0;
                uint32_t r1 = (warp << 2u) + j1;
                uint32_t sc0_col = (cp_u4 ^ (r0 & 7u)) << 3u;
                uint32_t sc1_col = (cp_u4 ^ (r1 & 7u)) << 3u;
                bool v0 = ((my_lmask4 >> j0) & 1u) != 0u;
                bool v1 = ((my_lmask4 >> j1) & 1u) != 0u;
                const uint8_t* hp = reinterpret_cast<const uint8_t*>(my_gp) + half_byte_off;
                if constexpr (KV_MODE == kKvModeK8V4) {
                    if (is_v) {
                        uint32_t raw0 = 0u;
                        uint32_t raw1 = 0u;
                        __half sc0, sc1;
                        if (v0) {
                            uint32_t row0 = (tok0 + j0) * kQsaKvHeads + kh;
                            raw0 = *reinterpret_cast<const uint32_t*>(
                                hp + static_cast<uint64_t>(row0) * (kQsaHeadDim >> 1u) + (col_off >> 1u));
                            sc0 =
                                reinterpret_cast<const __half*>(hp + kQ4DataPageBytes)[row0 * kQsaFp8NumGrps + grp_idx];
                        }
                        if (v1) {
                            uint32_t row1 = (tok0 + j1) * kQsaKvHeads + kh;
                            raw1 = *reinterpret_cast<const uint32_t*>(
                                hp + static_cast<uint64_t>(row1) * (kQsaHeadDim >> 1u) + (col_off >> 1u));
                            sc1 =
                                reinterpret_cast<const __half*>(hp + kQ4DataPageBytes)[row1 * kQsaFp8NumGrps + grp_idx];
                        }
                        *reinterpret_cast<uint4*>(&s_kv_u.kv[buf][r0][sc0_col]) =
                            v0 ? unpack_q4x8_to_bf16x8(raw0, __half2float(sc0)) : z;
                        *reinterpret_cast<uint4*>(&s_kv_u.kv[buf][r1][sc1_col]) =
                            v1 ? unpack_q4x8_to_bf16x8(raw1, __half2float(sc1)) : z;
                        return;
                    }
                }
                uint2 raw0, raw1;
                __half sc0, sc1;
                if (v0) {
                    uint32_t row0 = (tok0 + j0) * kQsaKvHeads + kh;
                    raw0 =
                        __ldg(reinterpret_cast<const uint2*>(hp + static_cast<uint64_t>(row0) * kQsaHeadDim + col_off));
                    sc0 = __ldg(reinterpret_cast<const __half*>(hp + kFp8DataPageBytes) + row0 * kQsaFp8NumGrps +
                                grp_idx);
                }
                if (v1) {
                    uint32_t row1 = (tok0 + j1) * kQsaKvHeads + kh;
                    raw1 =
                        __ldg(reinterpret_cast<const uint2*>(hp + static_cast<uint64_t>(row1) * kQsaHeadDim + col_off));
                    sc1 = __ldg(reinterpret_cast<const __half*>(hp + kFp8DataPageBytes) + row1 * kQsaFp8NumGrps +
                                grp_idx);
                }
                auto unpack8 = [](uint2 raw, float sc) -> uint4 {
                    if constexpr (KV_MODE == kKvModeFp8) {
                        return unpack_fp8x8_to_bf16x8(raw, sc);
                    } else {
                        return unpack_q8x8_to_bf16x8(raw, sc);
                    }
                };
                *reinterpret_cast<uint4*>(&s_kv_u.kv[buf][r0][sc0_col]) = v0 ? unpack8(raw0, __half2float(sc0)) : z;
                *reinterpret_cast<uint4*>(&s_kv_u.kv[buf][r1][sc1_col]) = v1 ? unpack8(raw1, __half2float(sc1)) : z;
            }
        };

        auto run_softmax_and_pv = [&](float s0, float s1, float s2, float s3, uint32_t my_mask, uint32_t& pb0_hi,
                                      uint32_t& pb1_hi, uint32_t& pb0_lo, uint32_t& pb1_lo) {
            pb0_hi = 0u;
            pb1_hi = 0u;
            pb0_lo = 0u;
            pb1_lo = 0u;
            if (!my_valid || my_mask == 0u) {
                return;
            }
            bool v0 = ((my_mask >> group_id) & 1u) != 0u;
            bool v1 = ((my_mask >> (group_id + 8u)) & 1u) != 0u;
            s0 = v0 ? (s0 * kScale) : -1e30f;
            s1 = v0 ? (s1 * kScale) : -1e30f;
            s2 = v1 ? (s2 * kScale) : -1e30f;
            s3 = v1 ? (s3 * kScale) : -1e30f;

            float me_t = fmaxf(s0, s2);
            float mo_t = fmaxf(s1, s3);
            me_t = fmaxf(me_t, __shfl_xor_sync(0xFFFFFFFFu, me_t, 4));
            mo_t = fmaxf(mo_t, __shfl_xor_sync(0xFFFFFFFFu, mo_t, 4));
            me_t = fmaxf(me_t, __shfl_xor_sync(0xFFFFFFFFu, me_t, 8));
            mo_t = fmaxf(mo_t, __shfl_xor_sync(0xFFFFFFFFu, mo_t, 8));
            me_t = fmaxf(me_t, __shfl_xor_sync(0xFFFFFFFFu, me_t, 16));
            mo_t = fmaxf(mo_t, __shfl_xor_sync(0xFFFFFFFFu, mo_t, 16));

            float new_me = (l_e > 0.0f) ? fmaxf(m_e, me_t) : me_t;
            float new_mo = (l_o > 0.0f) ? fmaxf(m_o, mo_t) : mo_t;
            if (l_e > 0.0f && new_me > m_e) {
                float scale_e = expf(m_e - new_me);
                l_e *= scale_e;
#pragma unroll
                for (uint32_t mt = 0u; mt < 16u; ++mt) {
                    o0[mt] *= scale_e;
                    o2[mt] *= scale_e;
                }
            }
            if (l_o > 0.0f && new_mo > m_o) {
                float scale_o = expf(m_o - new_mo);
                l_o *= scale_o;
#pragma unroll
                for (uint32_t mt = 0u; mt < 16u; ++mt) {
                    o1[mt] *= scale_o;
                    o3[mt] *= scale_o;
                }
            }
            m_e = new_me;
            m_o = new_mo;

            float pe0 = v0 ? expf(s0 - m_e) : 0.0f;
            float po0 = v0 ? expf(s1 - m_o) : 0.0f;
            float pe1 = v1 ? expf(s2 - m_e) : 0.0f;
            float po1 = v1 ? expf(s3 - m_o) : 0.0f;

            float le_t = pe0 + pe1;
            float lo_t = po0 + po1;
            le_t += __shfl_xor_sync(0xFFFFFFFFu, le_t, 4);
            lo_t += __shfl_xor_sync(0xFFFFFFFFu, lo_t, 4);
            le_t += __shfl_xor_sync(0xFFFFFFFFu, le_t, 8);
            lo_t += __shfl_xor_sync(0xFFFFFFFFu, lo_t, 8);
            le_t += __shfl_xor_sync(0xFFFFFFFFu, le_t, 16);
            lo_t += __shfl_xor_sync(0xFFFFFFFFu, lo_t, 16);
            l_e += le_t;
            l_o += lo_t;

            __nv_bfloat16 pe0_h = __float2bfloat16(pe0);
            __nv_bfloat16 po0_h = __float2bfloat16(po0);
            __nv_bfloat16 pe1_h = __float2bfloat16(pe1);
            __nv_bfloat16 po1_h = __float2bfloat16(po1);
            s_p[warp][h_even][group_id] = pe0_h;
            s_p[warp][h_odd][group_id] = po0_h;
            s_p[warp][h_even][group_id + 8u] = pe1_h;
            s_p[warp][h_odd][group_id + 8u] = po1_h;
            __syncwarp();
            ldmatrix_x2_b16(pb0_hi, pb1_hi, &s_p[warp][ldsm_b_row][ldsm_b_col]);
            __syncwarp();
            s_p[warp][h_even][group_id] = __float2bfloat16(pe0 - __bfloat162float(pe0_h));
            s_p[warp][h_odd][group_id] = __float2bfloat16(po0 - __bfloat162float(po0_h));
            s_p[warp][h_even][group_id + 8u] = __float2bfloat16(pe1 - __bfloat162float(pe1_h));
            s_p[warp][h_odd][group_id + 8u] = __float2bfloat16(po1 - __bfloat162float(po1_h));
            __syncwarp();
            ldmatrix_x2_b16(pb0_lo, pb1_lo, &s_p[warp][ldsm_b_row][ldsm_b_col]);
        };

        // Streaming 4-way sorted merge union (`all_dense` = dense fast path; else unlimited-context sorted merge
        // union): keeps ALL 4 warps active on shared KV tiles up to 1M+ context with ZERO bitmap overflow and ZERO idle
        // warps!
        uint32_t max_fg = 0u;
        uint32_t my_fg = s_fullg[warp];
        uint32_t main_tiles = 0u;
        bool all_dense = (s_tkc[0] <= 0 && s_tkc[1] <= 0 && s_tkc[2] <= 0 && s_tkc[3] <= 0);
        if (all_dense) {
            max_fg = s_fullg[0];
            if (s_fullg[1] > max_fg) {
                max_fg = s_fullg[1];
            }
            if (s_fullg[2] > max_fg) {
                max_fg = s_fullg[2];
            }
            if (s_fullg[3] > max_fg) {
                max_fg = s_fullg[3];
            }
            main_tiles = (max_fg + 3u) >> 2u;
        } else {
            if (tid < 4u) {
                s_cur[tid] = 0u;
                s_len[tid] = (t_base + tid < a.tokens) ? ((s_tkc[tid] > 0) ? s_ngrp[tid] : s_fullg[tid]) : 0u;
            }
            __syncthreads();
        }

        uint32_t any_tail = s_tail_c[0] | s_tail_c[1] | s_tail_c[2] | s_tail_c[3];
        uint32_t dense_ti = 0u;
        uint32_t b_ti = 0u;
        uint32_t b_tiles = 0u;
        uint32_t b_cnt = 0u;
        bool tail_done = (any_tail == 0u);

        auto refill_union_batch = [&]() {
            uint32_t base_c = s_cur[warp];
            uint32_t lim_c = s_len[warp];
            uint32_t idx = base_c + lane;
            int32_t gval = -1;
            if (idx < lim_c) {
                if (s_tkc[warp] > 0) {
                    const int32_t* g_ptr = a.topk_groups + static_cast<uint64_t>(my_t) * kQsaGroupBudget;
                    int32_t raw_g = g_ptr[idx];
                    if (raw_g >= 0 && (static_cast<uint32_t>(raw_g) * kQsaCompressRatio + 3u) < a.max_context) {
                        gval = raw_g;
                    }
                } else {
                    if ((idx * kQsaCompressRatio + 3u) < a.max_context) {
                        gval = static_cast<int32_t>(idx);
                    }
                }
            }
            s_gbuf[warp][lane] = gval;
            __syncthreads();

            if (tid == 0u) {
                uint32_t o0 = 0u, o1 = 0u, o2 = 0u, o3 = 0u;
                uint32_t rem0 = (s_len[0] > s_cur[0]) ? (s_len[0] - s_cur[0]) : 0u;
                uint32_t rem1 = (s_len[1] > s_cur[1]) ? (s_len[1] - s_cur[1]) : 0u;
                uint32_t rem2 = (s_len[2] > s_cur[2]) ? (s_len[2] - s_cur[2]) : 0u;
                uint32_t rem3 = (s_len[3] > s_cur[3]) ? (s_len[3] - s_cur[3]) : 0u;
                if (rem0 > 32u) {
                    rem0 = 32u;
                }
                if (rem1 > 32u) {
                    rem1 = 32u;
                }
                if (rem2 > 32u) {
                    rem2 = 32u;
                }
                if (rem3 > 32u) {
                    rem3 = 32u;
                }
                auto next_valid = [&](uint32_t w, uint32_t& o, uint32_t rem) -> uint32_t {
                    while (o < rem) {
                        int32_t v = s_gbuf[w][o];
                        if (v >= 0) {
                            return static_cast<uint32_t>(v);
                        }
                        ++o;
                    }
                    return 0xFFFFFFFFu;
                };
                uint32_t v0 = next_valid(0u, o0, rem0);
                uint32_t v1 = next_valid(1u, o1, rem1);
                uint32_t v2 = next_valid(2u, o2, rem2);
                uint32_t v3 = next_valid(3u, o3, rem3);
                uint32_t cnt = 0u;
                while (cnt < 32u) {
                    uint32_t g = v0;
                    if (v1 < g) {
                        g = v1;
                    }
                    if (v2 < g) {
                        g = v2;
                    }
                    if (v3 < g) {
                        g = v3;
                    }
                    if (g == 0xFFFFFFFFu) {
                        break;
                    }
                    uint32_t m4 = 0u;
                    if (v0 == g) {
                        m4 |= 1u;
                        ++o0;
                        v0 = next_valid(0u, o0, rem0);
                    }
                    if (v1 == g) {
                        m4 |= 2u;
                        ++o1;
                        v1 = next_valid(1u, o1, rem1);
                    }
                    if (v2 == g) {
                        m4 |= 4u;
                        ++o2;
                        v2 = next_valid(2u, o2, rem2);
                    }
                    if (v3 == g) {
                        m4 |= 8u;
                        ++o3;
                        v3 = next_valid(3u, o3, rem3);
                    }
                    s_batch_pk[cnt++] = (m4 << 28u) | (g & 0x0FFFFFFFu);
                    if ((o0 == 32u && (s_cur[0] + 32u) < s_len[0]) || (o1 == 32u && (s_cur[1] + 32u) < s_len[1]) ||
                        (o2 == 32u && (s_cur[2] + 32u) < s_len[2]) || (o3 == 32u && (s_cur[3] + 32u) < s_len[3])) {
                        break;
                    }
                }
                s_cur[0] += o0;
                s_cur[1] += o1;
                s_cur[2] += o2;
                s_cur[3] += o3;
                s_batch_cnt = cnt;
            }
            __syncthreads();
        };

        auto emit_tail_desc = [&](const __nv_bfloat16*& my_gp, uint32_t& my_lmask4, uint32_t& mmask) {
            uint32_t tc = s_tail_c[warp];
            if (tc > 0u) {
                uint32_t ts = s_tail_s[warp];
                uint64_t page = qsa_resolve_phys_page(pt_pop, a.page_table, a.pt_stride, 1u, 0u, sl,
                                                      static_cast<uint64_t>(ts) >> 4u);
                uint64_t off = static_cast<uint64_t>(ts) & 15u;
                bool is_vram = (page < live_vram_pages);
                if constexpr (!kIsQuantKv) {
                    my_gp = (is_vram ? (kv_vram_base + page * page_stride)
                                     : (kv_host_base + (page - live_vram_pages) * page_stride)) +
                            off * kTokStride;
                } else {
                    const uint8_t* pbase = is_vram ? (kv_vram_fp8 + page * fp8_page_bytes)
                                                   : (kv_host_fp8 + (page - live_vram_pages) * fp8_page_bytes);
                    my_gp = reinterpret_cast<const __nv_bfloat16*>(pbase);
                }
#pragma unroll
                for (uint32_t j = 0u; j < 3u; ++j) {
                    if (j < tc && (ts + j) < a.max_context) {
                        my_lmask4 |= (1u << j);
                    }
                }
                mmask = my_lmask4 << (warp << 2u);
                if constexpr (!kIsQuantKv) {
                    if (is_vram) {
                        my_lmask4 |= 0x10u;
                    }
                } else {
                    my_lmask4 |= (static_cast<uint32_t>(off) << 4u);
                }
            }
        };

        // Advance CTA-uniform tile stream and resolve this warp's group pointer + 16-bit `mmask`.
        auto next_tile_desc = [&](const __nv_bfloat16*& my_gp, uint32_t& my_lmask4, uint32_t& mmask) -> bool {
            my_gp = nullptr;
            my_lmask4 = 0u;
            mmask = 0u;
            if (all_dense) {
                if (dense_ti < main_tiles) {
                    uint32_t g_base = (dense_ti++) << 2u;
                    uint32_t my_g = g_base + warp;
                    if (my_g < max_fg && (my_g * kQsaCompressRatio + 3u) < a.max_context) {
                        bool is_vram = true;
                        my_gp = group_k_ptr(my_g, is_vram);
                        my_lmask4 = kIsQuantKv ? (0x0Fu | ((my_g & 3u) << 6u)) : (is_vram ? 0x1Fu : 0x0Fu);
                    }
#pragma unroll
                    for (uint32_t sub = 0u; sub < 4u; ++sub) {
                        uint32_t g = g_base + sub;
                        if (g < my_fg && (g * kQsaCompressRatio + 3u) < a.max_context) {
                            mmask |= (0xFu << (sub * 4u));
                        }
                    }
                    return true;
                }
                if (!tail_done) {
                    tail_done = true;
                    emit_tail_desc(my_gp, my_lmask4, mmask);
                    return true;
                }
                return false;
            }

            if (b_ti == b_tiles) {
                refill_union_batch();
                b_cnt = s_batch_cnt;
                b_tiles = (b_cnt + 3u) >> 2u;
                b_ti = 0u;
                if (b_cnt == 0u) {
                    if (!tail_done) {
                        tail_done = true;
                        emit_tail_desc(my_gp, my_lmask4, mmask);
                        return true;
                    }
                    return false;
                }
            }
            uint32_t idx_base = (b_ti++) << 2u;
            uint32_t my_idx = idx_base + warp;
            if (my_idx < b_cnt) {
                uint32_t my_g = s_batch_pk[my_idx] & 0x0FFFFFFFu;
                bool is_vram = true;
                my_gp = group_k_ptr(my_g, is_vram);
                my_lmask4 = kIsQuantKv ? (0x0Fu | ((my_g & 3u) << 6u)) : (is_vram ? 0x1Fu : 0x0Fu);
            }
#pragma unroll
            for (uint32_t sub = 0u; sub < 4u; ++sub) {
                uint32_t idx = idx_base + sub;
                if (idx < b_cnt && ((((s_batch_pk[idx] >> 28u) >> warp) & 1u) != 0u)) {
                    mmask |= (0xFu << (sub * 4u));
                }
            }
            return true;
        };

        const __nv_bfloat16* cur_gp = nullptr;
        uint32_t cur_lmask4 = 0u;
        uint32_t cur_my_mask = 0u;
        bool has_cur = next_tile_desc(cur_gp, cur_lmask4, cur_my_mask);
        if (has_cur) {
            if constexpr (kIsQuantKv) {
                issue_shared_half(cur_gp, cur_lmask4, 0ULL, 0u);
                issue_shared_half(cur_gp, cur_lmask4, 128ULL, 1u);

#pragma unroll 1
                while (has_cur) {
                    __syncthreads(); // 1: K0 + K1 ready

                    float s0 = 0.0f;
                    float s1 = 0.0f;
                    float s2 = 0.0f;
                    float s3 = 0.0f;
                    if (my_valid && cur_my_mask != 0u) {
#pragma unroll
                        for (uint32_t k = 0u; k < 128u; k += 16u) {
                            uint32_t ka0, ka1, ka2, ka3;
                            uint32_t qb0, qb1;
                            ldmatrix_x4_b16(
                                ka0, ka1, ka2, ka3,
                                &s_kv_u.kv[0][ldsm_a_row][(((k + ldsm_a_col) >> 3u) ^ (ldsm_a_row & 7u)) << 3u]);
                            ldmatrix_x2_b16(qb0, qb1,
                                            &s_q[warp][0][ldsm_b_row][(((k + ldsm_b_col) >> 3u) ^ ldsm_b_row) << 3u]);
                            mma_m16n8k16_bf16_acc(s0, s1, s2, s3, ka0, ka1, ka2, ka3, qb0, qb1);
                        }
#pragma unroll
                        for (uint32_t k = 0u; k < 128u; k += 16u) {
                            uint32_t ka0, ka1, ka2, ka3;
                            uint32_t qb0, qb1;
                            ldmatrix_x4_b16(
                                ka0, ka1, ka2, ka3,
                                &s_kv_u.kv[1][ldsm_a_row][(((k + ldsm_a_col) >> 3u) ^ (ldsm_a_row & 7u)) << 3u]);
                            ldmatrix_x2_b16(qb0, qb1,
                                            &s_q[warp][1][ldsm_b_row][(((k + ldsm_b_col) >> 3u) ^ ldsm_b_row) << 3u]);
                            mma_m16n8k16_bf16_acc(s0, s1, s2, s3, ka0, ka1, ka2, ka3, qb0, qb1);
                        }
                    }

                    uint32_t pb0_hi, pb1_hi, pb0_lo, pb1_lo;
                    run_softmax_and_pv(s0, s1, s2, s3, cur_my_mask, pb0_hi, pb1_hi, pb0_lo, pb1_lo);

                    __syncthreads(); // 2: K0 + K1 consumed
                    issue_shared_half(cur_gp, cur_lmask4, kVPageOffset, 0u);
                    issue_shared_half(cur_gp, cur_lmask4, kVPageOffset + 128ULL, 1u);
                    __syncthreads(); // 3: V0 + V1 ready

                    if (my_valid && cur_my_mask != 0u) {
#pragma unroll
                        for (uint32_t mt = 0u; mt < 8u; ++mt) {
                            uint32_t va0, va1, va2, va3;
                            ldmatrix_x4_trans_b16(
                                va0, va1, va2, va3,
                                &s_kv_u.kv[0][ldsm_vt_row]
                                          [(((mt * 16u + ldsm_vt_col) >> 3u) ^ (ldsm_vt_row & 7u)) << 3u]);
                            mma_m16n8k16_bf16_acc(o0[mt], o1[mt], o2[mt], o3[mt], va0, va1, va2, va3, pb0_hi, pb1_hi);
                            mma_m16n8k16_bf16_acc(o0[mt], o1[mt], o2[mt], o3[mt], va0, va1, va2, va3, pb0_lo, pb1_lo);
                        }
#pragma unroll
                        for (uint32_t mt = 0u; mt < 8u; ++mt) {
                            uint32_t va0, va1, va2, va3;
                            ldmatrix_x4_trans_b16(
                                va0, va1, va2, va3,
                                &s_kv_u.kv[1][ldsm_vt_row]
                                          [(((mt * 16u + ldsm_vt_col) >> 3u) ^ (ldsm_vt_row & 7u)) << 3u]);
                            mma_m16n8k16_bf16_acc(o0[mt + 8u], o1[mt + 8u], o2[mt + 8u], o3[mt + 8u], va0, va1, va2,
                                                  va3, pb0_hi, pb1_hi);
                            mma_m16n8k16_bf16_acc(o0[mt + 8u], o1[mt + 8u], o2[mt + 8u], o3[mt + 8u], va0, va1, va2,
                                                  va3, pb0_lo, pb1_lo);
                        }
                    }

                    __syncthreads(); // 4: V0 + V1 consumed
                    has_cur = next_tile_desc(cur_gp, cur_lmask4, cur_my_mask);
                    if (has_cur) {
                        issue_shared_half(cur_gp, cur_lmask4, 0ULL, 0u);
                        issue_shared_half(cur_gp, cur_lmask4, 128ULL, 1u);
                    }
                }
            } else {
                issue_shared_half(cur_gp, cur_lmask4, 0ULL, 0u);
                issue_shared_half(cur_gp, cur_lmask4, 128ULL, 1u);

#pragma unroll 1
                while (has_cur) {
                    cp_async_wait_1();
                    __syncthreads();

                    float s0 = 0.0f;
                    float s1 = 0.0f;
                    float s2 = 0.0f;
                    float s3 = 0.0f;
                    if (my_valid && cur_my_mask != 0u) {
#pragma unroll
                        for (uint32_t k = 0u; k < 128u; k += 16u) {
                            uint32_t ka0, ka1, ka2, ka3;
                            uint32_t qb0, qb1;
                            ldmatrix_x4_b16(
                                ka0, ka1, ka2, ka3,
                                &s_kv_u.kv[0][ldsm_a_row][(((k + ldsm_a_col) >> 3u) ^ (ldsm_a_row & 7u)) << 3u]);
                            ldmatrix_x2_b16(qb0, qb1,
                                            &s_q[warp][0][ldsm_b_row][(((k + ldsm_b_col) >> 3u) ^ ldsm_b_row) << 3u]);
                            mma_m16n8k16_bf16_acc(s0, s1, s2, s3, ka0, ka1, ka2, ka3, qb0, qb1);
                        }
                    }
                    __syncthreads();
                    issue_shared_half(cur_gp, cur_lmask4, kVPageOffset, 0u);

                    cp_async_wait_1();
                    __syncthreads();

                    if (my_valid && cur_my_mask != 0u) {
#pragma unroll
                        for (uint32_t k = 0u; k < 128u; k += 16u) {
                            uint32_t ka0, ka1, ka2, ka3;
                            uint32_t qb0, qb1;
                            ldmatrix_x4_b16(
                                ka0, ka1, ka2, ka3,
                                &s_kv_u.kv[1][ldsm_a_row][(((k + ldsm_a_col) >> 3u) ^ (ldsm_a_row & 7u)) << 3u]);
                            ldmatrix_x2_b16(qb0, qb1,
                                            &s_q[warp][1][ldsm_b_row][(((k + ldsm_b_col) >> 3u) ^ ldsm_b_row) << 3u]);
                            mma_m16n8k16_bf16_acc(s0, s1, s2, s3, ka0, ka1, ka2, ka3, qb0, qb1);
                        }
                    }
                    __syncthreads();
                    issue_shared_half(cur_gp, cur_lmask4, kVPageOffset + 128ULL, 1u);

                    uint32_t pb0_hi, pb1_hi, pb0_lo, pb1_lo;
                    run_softmax_and_pv(s0, s1, s2, s3, cur_my_mask, pb0_hi, pb1_hi, pb0_lo, pb1_lo);

                    cp_async_wait_1();
                    __syncthreads();
                    if (my_valid && cur_my_mask != 0u) {
#pragma unroll
                        for (uint32_t mt = 0u; mt < 8u; ++mt) {
                            uint32_t va0, va1, va2, va3;
                            ldmatrix_x4_trans_b16(
                                va0, va1, va2, va3,
                                &s_kv_u.kv[0][ldsm_vt_row]
                                          [(((mt * 16u + ldsm_vt_col) >> 3u) ^ (ldsm_vt_row & 7u)) << 3u]);
                            mma_m16n8k16_bf16_acc(o0[mt], o1[mt], o2[mt], o3[mt], va0, va1, va2, va3, pb0_hi, pb1_hi);
                            mma_m16n8k16_bf16_acc(o0[mt], o1[mt], o2[mt], o3[mt], va0, va1, va2, va3, pb0_lo, pb1_lo);
                        }
                    }
                    __syncthreads();

                    const __nv_bfloat16* nxt_gp = nullptr;
                    uint32_t nxt_lmask4 = 0u;
                    uint32_t nxt_my_mask = 0u;
                    bool has_nxt = next_tile_desc(nxt_gp, nxt_lmask4, nxt_my_mask);
                    if (has_nxt) {
                        issue_shared_half(nxt_gp, nxt_lmask4, 0ULL, 0u);
                        cp_async_wait_1();
                    } else {
                        cp_async_wait_all();
                    }
                    __syncthreads();

                    if (my_valid && cur_my_mask != 0u) {
#pragma unroll
                        for (uint32_t mt = 0u; mt < 8u; ++mt) {
                            uint32_t va0, va1, va2, va3;
                            ldmatrix_x4_trans_b16(
                                va0, va1, va2, va3,
                                &s_kv_u.kv[1][ldsm_vt_row]
                                          [(((mt * 16u + ldsm_vt_col) >> 3u) ^ (ldsm_vt_row & 7u)) << 3u]);
                            mma_m16n8k16_bf16_acc(o0[mt + 8u], o1[mt + 8u], o2[mt + 8u], o3[mt + 8u], va0, va1, va2,
                                                  va3, pb0_hi, pb1_hi);
                            mma_m16n8k16_bf16_acc(o0[mt + 8u], o1[mt + 8u], o2[mt + 8u], o3[mt + 8u], va0, va1, va2,
                                                  va3, pb0_lo, pb1_lo);
                        }
                    }
                    __syncthreads();

                    if (has_nxt) {
                        issue_shared_half(nxt_gp, nxt_lmask4, 128ULL, 1u);
                        cur_gp = nxt_gp;
                        cur_lmask4 = nxt_lmask4;
                        cur_my_mask = nxt_my_mask;
                    }
                    has_cur = has_nxt;
                }
            }
        }
    }

    // Direct register epilogue: exact FP32 division + BF16 round + sigmoid(gate) store (ZERO merge SMEM!).
    if (my_valid) {
        uint64_t out_tok_base = (static_cast<uint64_t>(my_t) * kQsaQHeads + h_base) * kQsaHeadDim;
        uint64_t off_e = out_tok_base + static_cast<uint64_t>(h_even) * kQsaHeadDim;
        uint64_t off_o = out_tok_base + static_cast<uint64_t>(h_odd) * kQsaHeadDim;
#pragma unroll
        for (uint32_t mt = 0u; mt < 16u; ++mt) {
            uint32_t d0 = mt * 16u + group_id;
            uint32_t d1 = d0 + 8u;
            float ave0 = (l_e > 0.0f) ? (o0[mt] / l_e) : 0.0f;
            float avo0 = (l_o > 0.0f) ? (o1[mt] / l_o) : 0.0f;
            float ave1 = (l_e > 0.0f) ? (o2[mt] / l_e) : 0.0f;
            float avo1 = (l_o > 0.0f) ? (o3[mt] / l_o) : 0.0f;

            float bfe0 = __bfloat162float(__float2bfloat16(ave0));
            float bfo0 = __bfloat162float(__float2bfloat16(avo0));
            float bfe1 = __bfloat162float(__float2bfloat16(ave1));
            float bfo1 = __bfloat162float(__float2bfloat16(avo1));

            a.attn_out[off_e + d0] = __float2bfloat16(bfe0 * sigmoid_dev(__bfloat162float(a.gate_in[off_e + d0])));
            a.attn_out[off_o + d0] = __float2bfloat16(bfo0 * sigmoid_dev(__bfloat162float(a.gate_in[off_o + d0])));
            a.attn_out[off_e + d1] = __float2bfloat16(bfe1 * sigmoid_dev(__bfloat162float(a.gate_in[off_e + d1])));
            a.attn_out[off_o + d1] = __float2bfloat16(bfo1 * sigmoid_dev(__bfloat162float(a.gate_in[off_o + d1])));
        }
    }
}

extern "C" {

// 4-token-per-CTA shared-KV GQA 8:1 BF16 Tensor Core prefill FlashAttention + fused sigmoid gate.
__global__ void __launch_bounds__(128, 2) qsa_sparse_gqa_prefill_mma(QsaAttnMmaArgs a) {
    qsa_sparse_gqa_prefill_mma_impl<kKvModeBf16>(a);
}

// 4-token-per-CTA shared-KV GQA 8:1 FP8 E4M3FN KV -> BF16 Tensor Core prefill FlashAttention + fused sigmoid gate.
__global__ void __launch_bounds__(128, 3) qsa_sparse_gqa_prefill_mma_fp8(QsaAttnMmaArgs a) {
    qsa_sparse_gqa_prefill_mma_impl<kKvModeFp8>(a);
}

// 4-token-per-CTA shared-KV GQA 8:1 Q8_0 (k8v8) KV -> BF16 Tensor Core prefill FlashAttention + fused sigmoid gate.
__global__ void __launch_bounds__(128, 3) qsa_sparse_gqa_prefill_mma_q8(QsaAttnMmaArgs a) {
    qsa_sparse_gqa_prefill_mma_impl<kKvModeQ8>(a);
}

// 4-token-per-CTA shared-KV GQA 8:1 K8V4 KV -> BF16 Tensor Core prefill FlashAttention + fused sigmoid gate.
__global__ void __launch_bounds__(128, 3) qsa_sparse_gqa_prefill_mma_k8v4(QsaAttnMmaArgs a) {
    qsa_sparse_gqa_prefill_mma_impl<kKvModeK8V4>(a);
}

} // extern "C"
