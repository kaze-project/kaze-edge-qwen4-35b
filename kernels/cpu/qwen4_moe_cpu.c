#include "qwen4_moe_common.h"

#include <kern_edge_cpu_abi.h>
#include <math.h>
#include <stddef.h>
#include <stdint.h>

#if defined(__AVX512F__) || defined(__AVX2__)
#include <immintrin.h>
#endif

// Padded row stride for packed FP32 activations in cpu_slot_out scratch during Pass 0 & Pass 1:
// 2064 floats = 8,256 bytes (64B-aligned, 129 cache lines -> eliminates 4K/8K L1d set aliasing
// across up to 8 concurrent tokens while remaining 7.9x smaller than cpu_slot_out's 8*2048/tok).
#define QWEN4_X_PACKED_STRIDE 2064u

typedef union FloatBits {
    uint32_t u;
    float f;
} FloatBits;

// Exact 16-entry NVFP4 E2M1 lookup table (nibbles 0..15).
static const float kNvfp4Lut[16] = {
    0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f, -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f,
};

#if !defined(__AVX512F__)
// Exact compile-time 256-entry OCP FP8 E4M3FN -> FP32 lookup table (0x7F and 0xFF map to 0.0f).
static const float kFp8E4M3Lut[256] = {
    0.0f,       0x1.0p-9f,  0x1.0p-8f,  0x1.8p-8f,  0x1.0p-7f,  0x1.4p-7f,  0x1.8p-7f,  0x1.cp-7f,  0.015625f,
    0x1.2p-6f,  0x1.4p-6f,  0x1.6p-6f,  0x1.8p-6f,  0x1.ap-6f,  0x1.cp-6f,  0x1.ep-6f,  0x1.0p-5f,  0x1.2p-5f,
    0x1.4p-5f,  0x1.6p-5f,  0x1.8p-5f,  0x1.ap-5f,  0x1.cp-5f,  0x1.ep-5f,  0x1.0p-4f,  0x1.2p-4f,  0x1.4p-4f,
    0x1.6p-4f,  0x1.8p-4f,  0x1.ap-4f,  0x1.cp-4f,  0x1.ep-4f,  0x1.0p-3f,  0x1.2p-3f,  0x1.4p-3f,  0x1.6p-3f,
    0x1.8p-3f,  0x1.ap-3f,  0x1.cp-3f,  0x1.ep-3f,  0x1.0p-2f,  0x1.2p-2f,  0x1.4p-2f,  0x1.6p-2f,  0x1.8p-2f,
    0x1.ap-2f,  0x1.cp-2f,  0x1.ep-2f,  0x1.0p-1f,  0x1.2p-1f,  0x1.4p-1f,  0x1.6p-1f,  0x1.8p-1f,  0x1.ap-1f,
    0x1.cp-1f,  0x1.ep-1f,  0x1.0p+0f,  0x1.2p+0f,  0x1.4p+0f,  0x1.6p+0f,  0x1.8p+0f,  0x1.ap+0f,  0x1.cp+0f,
    0x1.ep+0f,  0x1.0p+1f,  0x1.2p+1f,  0x1.4p+1f,  0x1.6p+1f,  0x1.8p+1f,  0x1.ap+1f,  0x1.cp+1f,  0x1.ep+1f,
    0x1.0p+2f,  0x1.2p+2f,  0x1.4p+2f,  0x1.6p+2f,  0x1.8p+2f,  0x1.ap+2f,  0x1.cp+2f,  0x1.ep+2f,  0x1.0p+3f,
    0x1.2p+3f,  0x1.4p+3f,  0x1.6p+3f,  0x1.8p+3f,  0x1.ap+3f,  0x1.cp+3f,  0x1.ep+3f,  0x1.0p+4f,  0x1.2p+4f,
    0x1.4p+4f,  0x1.6p+4f,  0x1.8p+4f,  0x1.ap+4f,  0x1.cp+4f,  0x1.ep+4f,  0x1.0p+5f,  0x1.2p+5f,  0x1.4p+5f,
    0x1.6p+5f,  0x1.8p+5f,  0x1.ap+5f,  0x1.cp+5f,  0x1.ep+5f,  0x1.0p+6f,  0x1.2p+6f,  0x1.4p+6f,  0x1.6p+6f,
    0x1.8p+6f,  0x1.ap+6f,  0x1.cp+6f,  0x1.ep+6f,  0x1.0p+7f,  0x1.2p+7f,  0x1.4p+7f,  0x1.6p+7f,  0x1.8p+7f,
    0x1.ap+7f,  0x1.cp+7f,  0x1.ep+7f,  0x1.0p+8f,  0x1.2p+8f,  0x1.4p+8f,  0x1.6p+8f,  0x1.8p+8f,  0x1.ap+8f,
    0x1.cp+8f,  0.0f,       -0.0f,      -0x1.0p-9f, -0x1.0p-8f, -0x1.8p-8f, -0x1.0p-7f, -0x1.4p-7f, -0x1.8p-7f,
    -0x1.cp-7f, -0x1.0p-6f, -0x1.2p-6f, -0x1.4p-6f, -0x1.6p-6f, -0x1.8p-6f, -0x1.ap-6f, -0x1.cp-6f, -0x1.ep-6f,
    -0x1.0p-5f, -0x1.2p-5f, -0x1.4p-5f, -0x1.6p-5f, -0x1.8p-5f, -0x1.ap-5f, -0x1.cp-5f, -0x1.ep-5f, -0x1.0p-4f,
    -0x1.2p-4f, -0x1.4p-4f, -0x1.6p-4f, -0x1.8p-4f, -0x1.ap-4f, -0x1.cp-4f, -0x1.ep-4f, -0x1.0p-3f, -0x1.2p-3f,
    -0x1.4p-3f, -0x1.6p-3f, -0x1.8p-3f, -0x1.ap-3f, -0x1.cp-3f, -0x1.ep-3f, -0x1.0p-2f, -0x1.2p-2f, -0x1.4p-2f,
    -0x1.6p-2f, -0x1.8p-2f, -0x1.ap-2f, -0x1.cp-2f, -0x1.ep-2f, -0x1.0p-1f, -0x1.2p-1f, -0x1.4p-1f, -0x1.6p-1f,
    -0x1.8p-1f, -0x1.ap-1f, -0x1.cp-1f, -0x1.ep-1f, -0x1.0p+0f, -0x1.2p+0f, -0x1.4p+0f, -0x1.6p+0f, -0x1.8p+0f,
    -0x1.ap+0f, -0x1.cp+0f, -0x1.ep+0f, -0x1.0p+1f, -0x1.2p+1f, -0x1.4p+1f, -0x1.6p+1f, -0x1.8p+1f, -0x1.ap+1f,
    -0x1.cp+1f, -0x1.ep+1f, -0x1.0p+2f, -0x1.2p+2f, -0x1.4p+2f, -0x1.6p+2f, -0x1.8p+2f, -0x1.ap+2f, -0x1.cp+2f,
    -0x1.ep+2f, -0x1.0p+3f, -0x1.2p+3f, -0x1.4p+3f, -0x1.6p+3f, -0x1.8p+3f, -0x1.ap+3f, -0x1.cp+3f, -0x1.ep+3f,
    -0x1.0p+4f, -0x1.2p+4f, -0x1.4p+4f, -0x1.6p+4f, -0x1.8p+4f, -0x1.ap+4f, -0x1.cp+4f, -0x1.ep+4f, -0x1.0p+5f,
    -0x1.2p+5f, -0x1.4p+5f, -0x1.6p+5f, -0x1.8p+5f, -0x1.ap+5f, -0x1.cp+5f, -0x1.ep+5f, -0x1.0p+6f, -0x1.2p+6f,
    -0x1.4p+6f, -0x1.6p+6f, -0x1.8p+6f, -0x1.ap+6f, -0x1.cp+6f, -0x1.ep+6f, -0x1.0p+7f, -0x1.2p+7f, -0x1.4p+7f,
    -0x1.6p+7f, -0x1.8p+7f, -0x1.ap+7f, -0x1.cp+7f, -0x1.ep+7f, -0x1.0p+8f, -0x1.2p+8f, -0x1.4p+8f, -0x1.6p+8f,
    -0x1.8p+8f, -0x1.ap+8f, -0x1.cp+8f, 0.0f,
};

static inline float bf16_to_f32(uint16_t h) {
    FloatBits fb;
    fb.u = ((uint32_t)h) << 16u;
    return fb.f;
}

static inline float round_to_bf16_f32(float x) {
    FloatBits fb;
    fb.f = x;
    if ((fb.u & 0x7F800000u) == 0x7F800000u) {
        return x;
    }
    uint32_t lsb = (fb.u >> 16u) & 1u;
    fb.u += 0x7FFFu + lsb;
    fb.u &= 0xFFFF0000u;
    return fb.f;
}

static inline float silu_f32(float x) {
    return x / (1.0f + expf(-x));
}
#endif

#if defined(__AVX512F__)
// Cold exact fallback for FP8 E4M3FN blocks containing zero, subnormals, negative values, or NaN.
static __attribute__((noinline)) __m512 decode_fp8_e4m3_16_slow_avx512(const uint8_t* sp) {
    __m512i u = _mm512_cvtepu8_epi32(_mm_loadu_si128((const __m128i*)sp));
    __m512i v7f = _mm512_set1_epi32(0x7F);
    __m512i v80 = _mm512_set1_epi32(0x80);
    __m512i v08 = _mm512_set1_epi32(8);
    __m512i v_bias = _mm512_set1_epi32(120 << 23);
    __m512 v_inv512 = _mm512_set1_ps(1.0f / 512.0f);

    __m512i abs_b = _mm512_and_si512(u, v7f);
    __m512i sign = _mm512_slli_epi32(_mm512_and_si512(u, v80), 24);
    __mmask16 is_sub = _mm512_cmplt_epu32_mask(abs_b, v08);
    __mmask16 is_nan = _mm512_cmpeq_epu32_mask(abs_b, v7f);

    __m512i norm_u = _mm512_add_epi32(_mm512_slli_epi32(abs_b, 20), v_bias);
    __m512 sub_f = _mm512_mul_ps(_mm512_cvtepi32_ps(abs_b), v_inv512);
    __m512 abs_f = _mm512_mask_blend_ps(is_sub, _mm512_castsi512_ps(norm_u), sub_f);
    __m512 signed_f = _mm512_castsi512_ps(_mm512_or_si512(sign, _mm512_castps_si512(abs_f)));
    return _mm512_maskz_mov_ps((__mmask16)(~is_nan), signed_f);
}

// Fast-path bit-exact AVX-512 decoder for 16 consecutive OCP FP8 E4M3FN bytes -> 16 FP32 scales.
static inline __m512 decode_fp8_e4m3_16_avx512(const uint8_t* sp) {
    __m512i u = _mm512_cvtepu8_epi32(_mm_loadu_si128((const __m128i*)sp));
    __mmask16 bad = _mm512_cmpge_epu32_mask(_mm512_sub_epi32(u, _mm512_set1_epi32(8)), _mm512_set1_epi32(119));
    if (__builtin_expect(bad != 0u, 0)) {
        return decode_fp8_e4m3_16_slow_avx512(sp);
    }
    return _mm512_castsi512_ps(_mm512_add_epi32(_mm512_slli_epi32(u, 20), _mm512_set1_epi32(120 << 23)));
}

// Horizontally sum 4 ZMM registers into 1 XMM vector [sum(a0), sum(a1), sum(a2), sum(a3)].
static inline __m128 reduce4_zmm_to_xmm_avx512(__m512 a0, __m512 a1, __m512 a2, __m512 a3) {
    __m512 t0 = _mm512_add_ps(_mm512_unpacklo_ps(a0, a1), _mm512_unpackhi_ps(a0, a1));
    __m512 t1 = _mm512_add_ps(_mm512_unpacklo_ps(a2, a3), _mm512_unpackhi_ps(a2, a3));
    __m512 u = _mm512_add_ps(_mm512_shuffle_ps(t0, t1, 0x44), _mm512_shuffle_ps(t0, t1, 0xEE));
    __m256 v = _mm256_add_ps(_mm512_castps512_ps256(u), _mm512_extractf32x8_ps(u, 1));
    return _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
}

static inline void reduce2_zmm_avx512(__m512 a0, __m512 a1, float* o0, float* o1) {
    __m128 r = reduce4_zmm_to_xmm_avx512(a0, a1, _mm512_setzero_ps(), _mm512_setzero_ps());
    float tmp[4];
    _mm_storeu_ps(tmp, r);
    *o0 = tmp[0];
    *o1 = tmp[1];
}

// Vectorized 16-wide exact-to-BF16 SiLU(g) * u with round-to-nearest-even BF16 in FP32.
static inline __m512 silu_mul_bf16_16_avx512(__m512 g, __m512 u) {
    __m512 neg_g = _mm512_xor_ps(g, _mm512_set1_ps(-0.0f));
    __m512 z = _mm512_max_ps(_mm512_min_ps(neg_g, _mm512_set1_ps(88.72f)), _mm512_set1_ps(-88.0f));
    __m512 kf = _mm512_roundscale_ps(_mm512_mul_ps(z, _mm512_set1_ps(1.4426950408889634f)),
                                     _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    __m512 r = _mm512_fnmadd_ps(kf, _mm512_set1_ps(0.693145751953125f), z);
    r = _mm512_fnmadd_ps(kf, _mm512_set1_ps(1.4286068203094172e-6f), r);

    __m512 p = _mm512_set1_ps(1.38888889e-3f);
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(8.33333333e-3f));
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(4.16666667e-2f));
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(1.66666667e-1f));
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(0.5f));
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(1.0f));
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(1.0f));

    __m512 e = _mm512_scalef_ps(p, kf);
    __m512 silu_val = _mm512_div_ps(g, _mm512_add_ps(_mm512_set1_ps(1.0f), e));
    __mmask16 under = _mm512_cmp_ps_mask(g, _mm512_set1_ps(-88.72f), _CMP_LT_OQ);
    silu_val = _mm512_mask_blend_ps(under, silu_val, _mm512_setzero_ps());
    __m512 h = _mm512_mul_ps(silu_val, u);

    __m512i hi = _mm512_castps_si512(h);
    __m512i exp_mask = _mm512_set1_epi32(0x7F800000);
    __mmask16 is_nan_inf = _mm512_cmpeq_epi32_mask(_mm512_and_si512(hi, exp_mask), exp_mask);
    __m512i lsb = _mm512_and_si512(_mm512_srli_epi32(hi, 16), _mm512_set1_epi32(1));
    __m512i rounded = _mm512_and_si512(_mm512_add_epi32(_mm512_add_epi32(hi, _mm512_set1_epi32(0x7FFF)), lsb),
                                       _mm512_set1_epi32((int)0xFFFF0000u));
    return _mm512_mask_blend_ps(is_nan_inf, _mm512_castsi512_ps(rounded), h);
}

static inline __m512 load_bf16_pair_to_f32_avx512(const uint16_t* lo8, const uint16_t* hi8) {
    __m128i a = _mm_loadu_si128((const __m128i*)lo8);
    __m128i b = _mm_loadu_si128((const __m128i*)hi8);
    __m256i h16 = _mm256_inserti128_si256(_mm256_castsi128_si256(a), b, 1);
    return _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(h16), 16));
}

// Convert BF16 row[len] -> FP32 packed 8-slice 128-element layout:
// For each 128-element block b, dst[128*b + 16*s + d] = bf16_to_f32(src[128*b + 8*d + s]).
static void pack_bf16_row_8slice_avx512(const uint16_t* src, float* dst, uint32_t len) {
    for (uint32_t base = 0u; base < len; base += 128u) {
        const uint16_t* sb = src + base;
        float* db = dst + base;

        __m512 v0 = load_bf16_pair_to_f32_avx512(sb + 0u, sb + 32u);
        __m512 v1 = load_bf16_pair_to_f32_avx512(sb + 8u, sb + 40u);
        __m512 v2 = load_bf16_pair_to_f32_avx512(sb + 16u, sb + 48u);
        __m512 v3 = load_bf16_pair_to_f32_avx512(sb + 24u, sb + 56u);
        __m512 v4 = load_bf16_pair_to_f32_avx512(sb + 64u, sb + 96u);
        __m512 v5 = load_bf16_pair_to_f32_avx512(sb + 72u, sb + 104u);
        __m512 v6 = load_bf16_pair_to_f32_avx512(sb + 80u, sb + 112u);
        __m512 v7 = load_bf16_pair_to_f32_avx512(sb + 88u, sb + 120u);

        __m512 t0 = _mm512_unpacklo_ps(v0, v1);
        __m512 t1 = _mm512_unpackhi_ps(v0, v1);
        __m512 t2 = _mm512_unpacklo_ps(v2, v3);
        __m512 t3 = _mm512_unpackhi_ps(v2, v3);
        __m512 t4 = _mm512_unpacklo_ps(v4, v5);
        __m512 t5 = _mm512_unpackhi_ps(v4, v5);
        __m512 t6 = _mm512_unpacklo_ps(v6, v7);
        __m512 t7 = _mm512_unpackhi_ps(v6, v7);

        __m512 u0 = _mm512_shuffle_ps(t0, t2, 0x44);
        __m512 u1 = _mm512_shuffle_ps(t0, t2, 0xEE);
        __m512 u2 = _mm512_shuffle_ps(t1, t3, 0x44);
        __m512 u3 = _mm512_shuffle_ps(t1, t3, 0xEE);
        __m512 u4 = _mm512_shuffle_ps(t4, t6, 0x44);
        __m512 u5 = _mm512_shuffle_ps(t4, t6, 0xEE);
        __m512 u6 = _mm512_shuffle_ps(t5, t7, 0x44);
        __m512 u7 = _mm512_shuffle_ps(t5, t7, 0xEE);

        _mm512_storeu_ps(db + 0u, _mm512_shuffle_f32x4(u0, u4, 0x88));
        _mm512_storeu_ps(db + 16u, _mm512_shuffle_f32x4(u1, u5, 0x88));
        _mm512_storeu_ps(db + 32u, _mm512_shuffle_f32x4(u2, u6, 0x88));
        _mm512_storeu_ps(db + 48u, _mm512_shuffle_f32x4(u3, u7, 0x88));
        _mm512_storeu_ps(db + 64u, _mm512_shuffle_f32x4(u0, u4, 0xDD));
        _mm512_storeu_ps(db + 80u, _mm512_shuffle_f32x4(u1, u5, 0xDD));
        _mm512_storeu_ps(db + 96u, _mm512_shuffle_f32x4(u2, u6, 0xDD));
        _mm512_storeu_ps(db + 112u, _mm512_shuffle_f32x4(u3, u7, 0xDD));
    }
}

// 2 rows x 1 token interleaved kernel for `gate[r] + up[r]` (unified prescale order: bit-exact with B=1..8).
static __attribute__((noinline)) void nvfp4_dot_2rows_1tok_avx512(const uint8_t* w0, const uint8_t* s0,
                                                                  const uint8_t* w1, const uint8_t* s1,
                                                                  const float* x_packed, uint32_t num_blocks256,
                                                                  float* out0, float* out1) {
    const __m512 lut = _mm512_loadu_ps(kNvfp4Lut);
    const __m512i dup2_lo = _mm512_setr_epi32(0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7);
    const __m512i dup2_hi = _mm512_setr_epi32(8, 8, 9, 9, 10, 10, 11, 11, 12, 12, 13, 13, 14, 14, 15, 15);

    __m512 acc0 = _mm512_setzero_ps();
    __m512 acc1 = _mm512_setzero_ps();

    for (uint32_t blk = 0u; blk < num_blocks256; ++blk) {
        size_t w_off = (size_t)blk * 128u;
        size_t s_off = (size_t)blk * 16u;
        const float* xp = x_packed + (size_t)blk * 256u;

        if (blk + 2u < num_blocks256) {
            size_t pf = w_off + 256u;
            _mm_prefetch((const char*)(w0 + pf), _MM_HINT_T0);
            _mm_prefetch((const char*)(w0 + pf + 64u), _MM_HINT_T0);
            _mm_prefetch((const char*)(w1 + pf), _MM_HINT_T0);
            _mm_prefetch((const char*)(w1 + pf + 64u), _MM_HINT_T0);
        }

        __m512 sc_a = decode_fp8_e4m3_16_avx512(s0 + s_off);
        __m512 sc_b = decode_fp8_e4m3_16_avx512(s1 + s_off);

        for (uint32_t half = 0u; half < 2u; ++half) {
            size_t wh = w_off + (size_t)half * 64u;
            const float* xh = xp + (size_t)half * 128u;
            __m512i r0 = _mm512_loadu_si512((const void*)(w0 + wh));
            __m512i r1 = _mm512_loadu_si512((const void*)(w1 + wh));
            __m512i dup = (half == 0u) ? dup2_lo : dup2_hi;
            __m512 sc0 = _mm512_permutexvar_ps(dup, sc_a);
            __m512 sc1 = _mm512_permutexvar_ps(dup, sc_b);

            for (uint32_t sl = 0u; sl < 8u; ++sl) {
                __m512i idx0 = (sl == 0u) ? r0 : _mm512_srli_epi32(r0, (unsigned int)(sl * 4u));
                __m512i idx1 = (sl == 0u) ? r1 : _mm512_srli_epi32(r1, (unsigned int)(sl * 4u));
                __m512 ws0 = _mm512_mul_ps(_mm512_permutexvar_ps(idx0, lut), sc0);
                __m512 ws1 = _mm512_mul_ps(_mm512_permutexvar_ps(idx1, lut), sc1);
                __m512 xv = _mm512_loadu_ps(xh + (size_t)sl * 16u);
                acc0 = _mm512_fmadd_ps(ws0, xv, acc0);
                acc1 = _mm512_fmadd_ps(ws1, xv, acc1);
            }
        }
    }

    reduce2_zmm_avx512(acc0, acc1, out0, out1);
}

// 4 contiguous rows x 1 token interleaved slice-by-slice kernel (unified prescale order: bit-exact with B=1..8).
static __attribute__((noinline)) void nvfp4_dot_4rows_1tok_avx512(const uint8_t* w_base, const uint8_t* s_base,
                                                                  size_t w_stride, size_t s_stride,
                                                                  const float* x_packed, uint32_t num_blocks256,
                                                                  float out4[4]) {
    const __m512 lut = _mm512_loadu_ps(kNvfp4Lut);
    const __m512i dup2_lo = _mm512_setr_epi32(0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7);
    const __m512i dup2_hi = _mm512_setr_epi32(8, 8, 9, 9, 10, 10, 11, 11, 12, 12, 13, 13, 14, 14, 15, 15);

    const uint8_t* w0 = w_base;
    const uint8_t* w1 = w_base + w_stride;
    const uint8_t* w2 = w_base + w_stride * 2u;
    const uint8_t* w3 = w_base + w_stride * 3u;
    const uint8_t* s0 = s_base;
    const uint8_t* s1 = s_base + s_stride;
    const uint8_t* s2 = s_base + s_stride * 2u;
    const uint8_t* s3 = s_base + s_stride * 3u;

    __m512 acc0 = _mm512_setzero_ps();
    __m512 acc1 = _mm512_setzero_ps();
    __m512 acc2 = _mm512_setzero_ps();
    __m512 acc3 = _mm512_setzero_ps();

    for (uint32_t blk = 0u; blk < num_blocks256; ++blk) {
        size_t w_off = (size_t)blk * 128u;
        size_t s_off = (size_t)blk * 16u;
        const float* xp = x_packed + (size_t)blk * 256u;

        if (blk + 2u < num_blocks256) {
            size_t pf = w_off + 256u;
            _mm_prefetch((const char*)(w0 + pf), _MM_HINT_T0);
            _mm_prefetch((const char*)(w0 + pf + 64u), _MM_HINT_T0);
            _mm_prefetch((const char*)(w1 + pf), _MM_HINT_T0);
            _mm_prefetch((const char*)(w1 + pf + 64u), _MM_HINT_T0);
            _mm_prefetch((const char*)(w2 + pf), _MM_HINT_T0);
            _mm_prefetch((const char*)(w2 + pf + 64u), _MM_HINT_T0);
            _mm_prefetch((const char*)(w3 + pf), _MM_HINT_T0);
            _mm_prefetch((const char*)(w3 + pf + 64u), _MM_HINT_T0);
        }

        __m512 sc_a = decode_fp8_e4m3_16_avx512(s0 + s_off);
        __m512 sc_b = decode_fp8_e4m3_16_avx512(s1 + s_off);
        __m512 sc_c = decode_fp8_e4m3_16_avx512(s2 + s_off);
        __m512 sc_d = decode_fp8_e4m3_16_avx512(s3 + s_off);

        for (uint32_t half = 0u; half < 2u; ++half) {
            size_t wh = w_off + (size_t)half * 64u;
            const float* xh = xp + (size_t)half * 128u;
            __m512i r0 = _mm512_loadu_si512((const void*)(w0 + wh));
            __m512i r1 = _mm512_loadu_si512((const void*)(w1 + wh));
            __m512i r2 = _mm512_loadu_si512((const void*)(w2 + wh));
            __m512i r3 = _mm512_loadu_si512((const void*)(w3 + wh));
            __m512i dup = (half == 0u) ? dup2_lo : dup2_hi;
            __m512 sc0 = _mm512_permutexvar_ps(dup, sc_a);
            __m512 sc1 = _mm512_permutexvar_ps(dup, sc_b);
            __m512 sc2 = _mm512_permutexvar_ps(dup, sc_c);
            __m512 sc3 = _mm512_permutexvar_ps(dup, sc_d);

            for (uint32_t sl = 0u; sl < 8u; ++sl) {
                __m512i idx0 = (sl == 0u) ? r0 : _mm512_srli_epi32(r0, (unsigned int)(sl * 4u));
                __m512i idx1 = (sl == 0u) ? r1 : _mm512_srli_epi32(r1, (unsigned int)(sl * 4u));
                __m512i idx2 = (sl == 0u) ? r2 : _mm512_srli_epi32(r2, (unsigned int)(sl * 4u));
                __m512i idx3 = (sl == 0u) ? r3 : _mm512_srli_epi32(r3, (unsigned int)(sl * 4u));
                __m512 ws0 = _mm512_mul_ps(_mm512_permutexvar_ps(idx0, lut), sc0);
                __m512 ws1 = _mm512_mul_ps(_mm512_permutexvar_ps(idx1, lut), sc1);
                __m512 ws2 = _mm512_mul_ps(_mm512_permutexvar_ps(idx2, lut), sc2);
                __m512 ws3 = _mm512_mul_ps(_mm512_permutexvar_ps(idx3, lut), sc3);
                __m512 xv = _mm512_loadu_ps(xh + (size_t)sl * 16u);
                acc0 = _mm512_fmadd_ps(ws0, xv, acc0);
                acc1 = _mm512_fmadd_ps(ws1, xv, acc1);
                acc2 = _mm512_fmadd_ps(ws2, xv, acc2);
                acc3 = _mm512_fmadd_ps(ws3, xv, acc3);
            }
        }
    }

    _mm_storeu_ps(out4, reduce4_zmm_to_xmm_avx512(acc0, acc1, acc2, acc3));
}

// Zero-copy 4 contiguous rows x 2 tokens kernel (unified prescale order: bit-exact with B=1..8).
static __attribute__((noinline)) void nvfp4_dot_4rows_2tok_avx512(const uint8_t* w_base, const uint8_t* s_base,
                                                                  size_t w_stride, size_t s_stride, const float* x0_ptr,
                                                                  const float* x1_ptr, uint32_t num_blocks256,
                                                                  float out0[4], float out1[4]) {
    const __m512 lut = _mm512_loadu_ps(kNvfp4Lut);
    const __m512i dup2_lo = _mm512_setr_epi32(0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7);
    const __m512i dup2_hi = _mm512_setr_epi32(8, 8, 9, 9, 10, 10, 11, 11, 12, 12, 13, 13, 14, 14, 15, 15);

    const uint8_t* w0 = w_base;
    const uint8_t* w1 = w_base + w_stride;
    const uint8_t* w2 = w_base + w_stride * 2u;
    const uint8_t* w3 = w_base + w_stride * 3u;
    const uint8_t* s0 = s_base;
    const uint8_t* s1 = s_base + s_stride;
    const uint8_t* s2 = s_base + s_stride * 2u;
    const uint8_t* s3 = s_base + s_stride * 3u;

    __m512 a00 = _mm512_setzero_ps();
    __m512 a01 = _mm512_setzero_ps();
    __m512 a10 = _mm512_setzero_ps();
    __m512 a11 = _mm512_setzero_ps();
    __m512 a20 = _mm512_setzero_ps();
    __m512 a21 = _mm512_setzero_ps();
    __m512 a30 = _mm512_setzero_ps();
    __m512 a31 = _mm512_setzero_ps();

    for (uint32_t blk = 0u; blk < num_blocks256; ++blk) {
        size_t w_off = (size_t)blk * 128u;
        size_t s_off = (size_t)blk * 16u;
        size_t x_base = (size_t)blk * 256u;

        if (blk + 2u < num_blocks256) {
            size_t pf = w_off + 256u;
            _mm_prefetch((const char*)(w0 + pf), _MM_HINT_T0);
            _mm_prefetch((const char*)(w0 + pf + 64u), _MM_HINT_T0);
            _mm_prefetch((const char*)(w1 + pf), _MM_HINT_T0);
            _mm_prefetch((const char*)(w1 + pf + 64u), _MM_HINT_T0);
            _mm_prefetch((const char*)(w2 + pf), _MM_HINT_T0);
            _mm_prefetch((const char*)(w2 + pf + 64u), _MM_HINT_T0);
            _mm_prefetch((const char*)(w3 + pf), _MM_HINT_T0);
            _mm_prefetch((const char*)(w3 + pf + 64u), _MM_HINT_T0);
        }

        __m512 sc_a = decode_fp8_e4m3_16_avx512(s0 + s_off);
        __m512 sc_b = decode_fp8_e4m3_16_avx512(s1 + s_off);
        __m512 sc_c = decode_fp8_e4m3_16_avx512(s2 + s_off);
        __m512 sc_d = decode_fp8_e4m3_16_avx512(s3 + s_off);

        for (uint32_t half = 0u; half < 2u; ++half) {
            size_t wh = w_off + (size_t)half * 64u;
            size_t xh = x_base + (size_t)half * 128u;
            __m512i r0 = _mm512_loadu_si512((const void*)(w0 + wh));
            __m512i r1 = _mm512_loadu_si512((const void*)(w1 + wh));
            __m512i r2 = _mm512_loadu_si512((const void*)(w2 + wh));
            __m512i r3 = _mm512_loadu_si512((const void*)(w3 + wh));
            __m512i dup = (half == 0u) ? dup2_lo : dup2_hi;
            __m512 sc0 = _mm512_permutexvar_ps(dup, sc_a);
            __m512 sc1 = _mm512_permutexvar_ps(dup, sc_b);
            __m512 sc2 = _mm512_permutexvar_ps(dup, sc_c);
            __m512 sc3 = _mm512_permutexvar_ps(dup, sc_d);

            for (uint32_t sl = 0u; sl < 8u; ++sl) {
                __m512i idx0 = (sl == 0u) ? r0 : _mm512_srli_epi32(r0, (unsigned int)(sl * 4u));
                __m512i idx1 = (sl == 0u) ? r1 : _mm512_srli_epi32(r1, (unsigned int)(sl * 4u));
                __m512i idx2 = (sl == 0u) ? r2 : _mm512_srli_epi32(r2, (unsigned int)(sl * 4u));
                __m512i idx3 = (sl == 0u) ? r3 : _mm512_srli_epi32(r3, (unsigned int)(sl * 4u));
                __m512 ws0 = _mm512_mul_ps(_mm512_permutexvar_ps(idx0, lut), sc0);
                __m512 ws1 = _mm512_mul_ps(_mm512_permutexvar_ps(idx1, lut), sc1);
                __m512 ws2 = _mm512_mul_ps(_mm512_permutexvar_ps(idx2, lut), sc2);
                __m512 ws3 = _mm512_mul_ps(_mm512_permutexvar_ps(idx3, lut), sc3);
                size_t xo = xh + (size_t)sl * 16u;
                __m512 x0 = _mm512_loadu_ps(x0_ptr + xo);
                __m512 x1 = _mm512_loadu_ps(x1_ptr + xo);
                a00 = _mm512_fmadd_ps(ws0, x0, a00);
                a01 = _mm512_fmadd_ps(ws0, x1, a01);
                a10 = _mm512_fmadd_ps(ws1, x0, a10);
                a11 = _mm512_fmadd_ps(ws1, x1, a11);
                a20 = _mm512_fmadd_ps(ws2, x0, a20);
                a21 = _mm512_fmadd_ps(ws2, x1, a21);
                a30 = _mm512_fmadd_ps(ws3, x0, a30);
                a31 = _mm512_fmadd_ps(ws3, x1, a31);
            }
        }
    }

    _mm_storeu_ps(out0, reduce4_zmm_to_xmm_avx512(a00, a10, a20, a30));
    _mm_storeu_ps(out1, reduce4_zmm_to_xmm_avx512(a01, a11, a21, a31));
}

// Zero-copy DSB-resident unified prescale 2-row x B-token kernels (B = 2..8, bit-exact across all B = 1..8).
#define DEFINE_NVFP4_DOT_2ROWS_PRESCALE(B)                                                                             \
    static __attribute__((noinline)) void nvfp4_dot_2rows_##B##tok_avx512(                                             \
        const uint8_t* w0, const uint8_t* s0, const uint8_t* w1, const uint8_t* s1, const float* const* x_ptrs,        \
        size_t x_off_base, uint32_t num_blocks256, float out0[B], float out1[B]) {                                     \
        const __m512 lut = _mm512_loadu_ps(kNvfp4Lut);                                                                 \
        const __m512i dup2_lo = _mm512_setr_epi32(0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7);                     \
        const __m512i dup2_hi = _mm512_setr_epi32(8, 8, 9, 9, 10, 10, 11, 11, 12, 12, 13, 13, 14, 14, 15, 15);         \
        __m512 a0[B];                                                                                                  \
        __m512 a1[B];                                                                                                  \
        for (uint32_t b = 0u; b < (uint32_t)(B); ++b) {                                                                \
            a0[b] = _mm512_setzero_ps();                                                                               \
            a1[b] = _mm512_setzero_ps();                                                                               \
        }                                                                                                              \
        for (uint32_t blk = 0u; blk < num_blocks256; ++blk) {                                                          \
            size_t w_off = (size_t)blk * 128u;                                                                         \
            size_t s_off = (size_t)blk * 16u;                                                                          \
            size_t x_base = x_off_base + (size_t)blk * 256u;                                                           \
            if (blk + 2u < num_blocks256) {                                                                            \
                size_t pf = w_off + 256u;                                                                              \
                _mm_prefetch((const char*)(w0 + pf), _MM_HINT_T0);                                                     \
                _mm_prefetch((const char*)(w0 + pf + 64u), _MM_HINT_T0);                                               \
                _mm_prefetch((const char*)(w1 + pf), _MM_HINT_T0);                                                     \
                _mm_prefetch((const char*)(w1 + pf + 64u), _MM_HINT_T0);                                               \
            }                                                                                                          \
            __m512 sc_a = decode_fp8_e4m3_16_avx512(s0 + s_off);                                                       \
            __m512 sc_b = decode_fp8_e4m3_16_avx512(s1 + s_off);                                                       \
            for (uint32_t half = 0u; half < 2u; ++half) {                                                              \
                __m512i raw0 = _mm512_loadu_si512((const void*)(w0 + w_off + (size_t)half * 64u));                     \
                __m512i raw1 = _mm512_loadu_si512((const void*)(w1 + w_off + (size_t)half * 64u));                     \
                __m512i dup = (half == 0u) ? dup2_lo : dup2_hi;                                                        \
                __m512 sc0 = _mm512_permutexvar_ps(dup, sc_a);                                                         \
                __m512 sc1 = _mm512_permutexvar_ps(dup, sc_b);                                                         \
                size_t x_half = x_base + (size_t)half * 128u;                                                          \
                for (uint32_t sl = 0u; sl < 8u; ++sl) {                                                                \
                    __m512i idx0 = (sl == 0u) ? raw0 : _mm512_srli_epi32(raw0, (unsigned int)(sl * 4u));               \
                    __m512i idx1 = (sl == 0u) ? raw1 : _mm512_srli_epi32(raw1, (unsigned int)(sl * 4u));               \
                    __m512 ws0 = _mm512_mul_ps(_mm512_permutexvar_ps(idx0, lut), sc0);                                 \
                    __m512 ws1 = _mm512_mul_ps(_mm512_permutexvar_ps(idx1, lut), sc1);                                 \
                    size_t xo = x_half + (size_t)sl * 16u;                                                             \
                    for (uint32_t b = 0u; b < (uint32_t)(B); ++b) {                                                    \
                        __m512 xv = _mm512_loadu_ps(x_ptrs[b] + xo);                                                   \
                        a0[b] = _mm512_fmadd_ps(ws0, xv, a0[b]);                                                       \
                        a1[b] = _mm512_fmadd_ps(ws1, xv, a1[b]);                                                       \
                    }                                                                                                  \
                }                                                                                                      \
            }                                                                                                          \
        }                                                                                                              \
        if ((B) >= 4u) {                                                                                               \
            _mm_storeu_ps(out0, reduce4_zmm_to_xmm_avx512(a0[0], a0[1], a0[2 % (B)], a0[3 % (B)]));                    \
            _mm_storeu_ps(out1, reduce4_zmm_to_xmm_avx512(a1[0], a1[1], a1[2 % (B)], a1[3 % (B)]));                    \
            if ((B) == 8u) {                                                                                           \
                _mm_storeu_ps(out0 + 4u,                                                                               \
                              reduce4_zmm_to_xmm_avx512(a0[4 % (B)], a0[5 % (B)], a0[6 % (B)], a0[7 % (B)]));          \
                _mm_storeu_ps(out1 + 4u,                                                                               \
                              reduce4_zmm_to_xmm_avx512(a1[4 % (B)], a1[5 % (B)], a1[6 % (B)], a1[7 % (B)]));          \
            } else {                                                                                                   \
                for (uint32_t b = 4u; b < (uint32_t)(B); ++b) {                                                        \
                    reduce2_zmm_avx512(a0[b], a1[b], &out0[b], &out1[b]);                                              \
                }                                                                                                      \
            }                                                                                                          \
        } else {                                                                                                       \
            for (uint32_t b = 0u; b < (uint32_t)(B); ++b) {                                                            \
                reduce2_zmm_avx512(a0[b], a1[b], &out0[b], &out1[b]);                                                  \
            }                                                                                                          \
        }                                                                                                              \
    }

// Zero-copy single-base-pointer strided-512 kernel for `moe_down_task` (B = 5..8):
// Explicitly unrolls the 8 nibble slices inside a compact loop so GCC emits immediate `vpsrld $imm`
// shifts, zero GPR spills, zero ZMM spills, and stays DSB-resident.
#define STEP_DOWN_STRIDED_SLICE(B, SL, SH)                                                                             \
    do {                                                                                                               \
        __m512i idx0 = ((SH) == 0u) ? raw0 : _mm512_srli_epi32(raw0, (SH));                                            \
        __m512i idx1 = ((SH) == 0u) ? raw1 : _mm512_srli_epi32(raw1, (SH));                                            \
        __m512 ws0 = _mm512_mul_ps(_mm512_permutexvar_ps(idx0, lut), sc0);                                             \
        __m512 ws1 = _mm512_mul_ps(_mm512_permutexvar_ps(idx1, lut), sc1);                                             \
        const float* hs = hh + (size_t)(SL) * 16u;                                                                     \
        for (uint32_t b = 0u; b < (uint32_t)(B); ++b) {                                                                \
            __m512 xv = _mm512_loadu_ps(hs + (size_t)b * (size_t)QWEN4_MOE_INTER);                                     \
            a0[b] = _mm512_fmadd_ps(ws0, xv, a0[b]);                                                                   \
            a1[b] = _mm512_fmadd_ps(ws1, xv, a1[b]);                                                                   \
        }                                                                                                              \
    } while (0)

#define DEFINE_NVFP4_DOWN_2ROWS_STRIDED(B)                                                                             \
    static __attribute__((noinline)) void nvfp4_down_2rows_##B##tok_avx512(                                            \
        const uint8_t* w0, const uint8_t* s0, const float* h_base, float out0[B], float out1[B]) {                     \
        const __m512 lut = _mm512_loadu_ps(kNvfp4Lut);                                                                 \
        const __m512i dup2_lo = _mm512_setr_epi32(0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7);                     \
        const __m512i dup2_hi = _mm512_setr_epi32(8, 8, 9, 9, 10, 10, 11, 11, 12, 12, 13, 13, 14, 14, 15, 15);         \
        const uint8_t* w1 = w0 + 256u;                                                                                 \
        const uint8_t* s1 = s0 + 32u;                                                                                  \
        __m512 a0[B];                                                                                                  \
        __m512 a1[B];                                                                                                  \
        for (uint32_t b = 0u; b < (uint32_t)(B); ++b) {                                                                \
            a0[b] = _mm512_setzero_ps();                                                                               \
            a1[b] = _mm512_setzero_ps();                                                                               \
        }                                                                                                              \
        for (uint32_t blk = 0u; blk < 2u; ++blk) {                                                                     \
            size_t w_off = (size_t)blk * 128u;                                                                         \
            size_t s_off = (size_t)blk * 16u;                                                                          \
            const float* hp = h_base + (size_t)blk * 256u;                                                             \
            __m512 sc_a = decode_fp8_e4m3_16_avx512(s0 + s_off);                                                       \
            __m512 sc_b = decode_fp8_e4m3_16_avx512(s1 + s_off);                                                       \
            for (uint32_t half = 0u; half < 2u; ++half) {                                                              \
                __m512i raw0 = _mm512_loadu_si512((const void*)(w0 + w_off + (size_t)half * 64u));                     \
                __m512i raw1 = _mm512_loadu_si512((const void*)(w1 + w_off + (size_t)half * 64u));                     \
                __m512i dup = (half == 0u) ? dup2_lo : dup2_hi;                                                        \
                __m512 sc0 = _mm512_permutexvar_ps(dup, sc_a);                                                         \
                __m512 sc1 = _mm512_permutexvar_ps(dup, sc_b);                                                         \
                const float* hh = hp + (size_t)half * 128u;                                                            \
                STEP_DOWN_STRIDED_SLICE(B, 0u, 0u);                                                                    \
                STEP_DOWN_STRIDED_SLICE(B, 1u, 4u);                                                                    \
                STEP_DOWN_STRIDED_SLICE(B, 2u, 8u);                                                                    \
                STEP_DOWN_STRIDED_SLICE(B, 3u, 12u);                                                                   \
                STEP_DOWN_STRIDED_SLICE(B, 4u, 16u);                                                                   \
                STEP_DOWN_STRIDED_SLICE(B, 5u, 20u);                                                                   \
                STEP_DOWN_STRIDED_SLICE(B, 6u, 24u);                                                                   \
                STEP_DOWN_STRIDED_SLICE(B, 7u, 28u);                                                                   \
            }                                                                                                          \
        }                                                                                                              \
        _mm_storeu_ps(out0, reduce4_zmm_to_xmm_avx512(a0[0], a0[1], a0[2], a0[3]));                                    \
        _mm_storeu_ps(out1, reduce4_zmm_to_xmm_avx512(a1[0], a1[1], a1[2], a1[3]));                                    \
        if ((B) == 8u) {                                                                                               \
            _mm_storeu_ps(out0 + 4u, reduce4_zmm_to_xmm_avx512(a0[4], a0[5 % (B)], a0[6 % (B)], a0[7 % (B)]));         \
            _mm_storeu_ps(out1 + 4u, reduce4_zmm_to_xmm_avx512(a1[4], a1[5 % (B)], a1[6 % (B)], a1[7 % (B)]));         \
        } else {                                                                                                       \
            for (uint32_t b = 4u; b < (uint32_t)(B); ++b) {                                                            \
                reduce2_zmm_avx512(a0[b], a1[b], &out0[b], &out1[b]);                                                  \
            }                                                                                                          \
        }                                                                                                              \
    }

DEFINE_NVFP4_DOT_2ROWS_PRESCALE(2)
DEFINE_NVFP4_DOT_2ROWS_PRESCALE(3)
DEFINE_NVFP4_DOT_2ROWS_PRESCALE(4)
DEFINE_NVFP4_DOT_2ROWS_PRESCALE(5)
DEFINE_NVFP4_DOT_2ROWS_PRESCALE(6)
DEFINE_NVFP4_DOT_2ROWS_PRESCALE(7)
DEFINE_NVFP4_DOT_2ROWS_PRESCALE(8)

DEFINE_NVFP4_DOWN_2ROWS_STRIDED(5)
DEFINE_NVFP4_DOWN_2ROWS_STRIDED(6)
DEFINE_NVFP4_DOWN_2ROWS_STRIDED(7)
DEFINE_NVFP4_DOWN_2ROWS_STRIDED(8)

static inline void nvfp4_dot_2rows_dispatch_avx512(const uint8_t* w0, const uint8_t* s0, const uint8_t* w1,
                                                   const uint8_t* s1, const float* const* x_ptrs, size_t x_off_base,
                                                   uint32_t batch, uint32_t num_blocks256, float out0[8],
                                                   float out1[8]) {
    switch (batch) {
    case 2u:
        nvfp4_dot_2rows_2tok_avx512(w0, s0, w1, s1, x_ptrs, x_off_base, num_blocks256, out0, out1);
        break;
    case 3u:
        nvfp4_dot_2rows_3tok_avx512(w0, s0, w1, s1, x_ptrs, x_off_base, num_blocks256, out0, out1);
        break;
    case 4u:
        nvfp4_dot_2rows_4tok_avx512(w0, s0, w1, s1, x_ptrs, x_off_base, num_blocks256, out0, out1);
        break;
    case 5u:
        nvfp4_dot_2rows_5tok_avx512(w0, s0, w1, s1, x_ptrs, x_off_base, num_blocks256, out0, out1);
        break;
    case 6u:
        nvfp4_dot_2rows_6tok_avx512(w0, s0, w1, s1, x_ptrs, x_off_base, num_blocks256, out0, out1);
        break;
    case 7u:
        nvfp4_dot_2rows_7tok_avx512(w0, s0, w1, s1, x_ptrs, x_off_base, num_blocks256, out0, out1);
        break;
    default:
        nvfp4_dot_2rows_8tok_avx512(w0, s0, w1, s1, x_ptrs, x_off_base, num_blocks256, out0, out1);
        break;
    }
}

static inline void nvfp4_down_2rows_strided_dispatch_avx512(const uint8_t* w0, const uint8_t* s0, const float* h_base,
                                                            uint32_t batch, float out0[8], float out1[8]) {
    switch (batch) {
    case 5u:
        nvfp4_down_2rows_5tok_avx512(w0, s0, h_base, out0, out1);
        break;
    case 6u:
        nvfp4_down_2rows_6tok_avx512(w0, s0, h_base, out0, out1);
        break;
    case 7u:
        nvfp4_down_2rows_7tok_avx512(w0, s0, h_base, out0, out1);
        break;
    default:
        nvfp4_down_2rows_8tok_avx512(w0, s0, h_base, out0, out1);
        break;
    }
}

static inline uint32_t pack_inter_index_avx512(uint32_t r) {
    return (r & ~127u) | ((r & 7u) << 4u) | ((r >> 3u) & 15u);
}

#else

// Fallback BF16 -> contiguous FP32 converter (AVX2 or portable scalar).
static void convert_bf16_row_to_f32(const uint16_t* src, float* dst, uint32_t len) {
#if defined(__AVX2__)
    uint32_t i = 0u;
    for (; i + 8u <= len; i += 8u) {
        __m128i h8 = _mm_loadu_si128((const __m128i*)(src + i));
        __m256i u32 = _mm256_slli_epi32(_mm256_cvtepu16_epi32(h8), 16);
        _mm256_storeu_ps(dst + i, _mm256_castsi256_ps(u32));
    }
    for (; i < len; ++i) {
        dst[i] = bf16_to_f32(src[i]);
    }
#else
    for (uint32_t i = 0u; i < len; ++i) {
        dst[i] = bf16_to_f32(src[i]);
    }
#endif
}

// Multi-token fallback NVFP4 row dot (reads each weight byte once across `batch` tokens).
static void nvfp4_row_dot_batch_fallback(const uint8_t* w_row, const uint8_t* s_row, const float* const* x_ptrs,
                                         uint32_t batch, uint32_t k_dim, float* out) {
    uint32_t num_groups = k_dim / 16u;
#if defined(__AVX2__)
    __m256 acc[8];
    for (uint32_t b = 0u; b < batch; ++b) {
        acc[b] = _mm256_setzero_ps();
    }
    for (uint32_t g = 0u; g < num_groups; ++g) {
        float sc = kFp8E4M3Lut[s_row[g]];
        float w_buf[16];
        const uint8_t* wp = w_row + (size_t)g * 8u;
        for (uint32_t i = 0u; i < 8u; ++i) {
            uint8_t byte_val = wp[i];
            w_buf[2u * i] = kNvfp4Lut[byte_val & 0x0Fu] * sc;
            w_buf[2u * i + 1u] = kNvfp4Lut[(byte_val >> 4u) & 0x0Fu] * sc;
        }
        __m256 w0 = _mm256_loadu_ps(w_buf);
        __m256 w1 = _mm256_loadu_ps(w_buf + 8);
        size_t xo = (size_t)g * 16u;
        for (uint32_t b = 0u; b < batch; ++b) {
            __m256 x0 = _mm256_loadu_ps(x_ptrs[b] + xo);
            __m256 x1 = _mm256_loadu_ps(x_ptrs[b] + xo + 8u);
            acc[b] = _mm256_fmadd_ps(w0, x0, acc[b]);
            acc[b] = _mm256_fmadd_ps(w1, x1, acc[b]);
        }
    }
    for (uint32_t b = 0u; b < batch; ++b) {
        __m128 hi = _mm256_extractf128_ps(acc[b], 1);
        __m128 lo = _mm256_castps256_ps128(acc[b]);
        __m128 sum4 = _mm_add_ps(lo, hi);
        __m128 shuf = _mm_movehdup_ps(sum4);
        __m128 sum2 = _mm_add_ps(sum4, shuf);
        shuf = _mm_movehl_ps(shuf, sum2);
        out[b] = _mm_cvtss_f32(_mm_add_ss(sum2, shuf));
    }
#else
    float acc[8];
    for (uint32_t b = 0u; b < batch; ++b) {
        acc[b] = 0.0f;
    }
    for (uint32_t g = 0u; g < num_groups; ++g) {
        float sc = kFp8E4M3Lut[s_row[g]];
        const uint8_t* wp = w_row + (size_t)g * 8u;
        float w_buf[16];
        for (size_t i = 0u; i < 8u; ++i) {
            uint8_t byte_val = wp[i];
            w_buf[2u * i] = kNvfp4Lut[byte_val & 0x0Fu];
            w_buf[2u * i + 1u] = kNvfp4Lut[(byte_val >> 4u) & 0x0Fu];
        }
        size_t xo = (size_t)g * 16u;
        for (uint32_t b = 0u; b < batch; ++b) {
            const float* xp = x_ptrs[b] + xo;
            float blk = 0.0f;
            for (size_t i = 0u; i < 16u; ++i) {
                blk += w_buf[i] * xp[i];
            }
            acc[b] += blk * sc;
        }
    }
    for (uint32_t b = 0u; b < batch; ++b) {
        out[b] = acc[b];
    }
#endif
}
#endif

typedef struct MoeDispatchCtx {
    const uint8_t* layer_weights;
    const uint8_t* layer_scales;
    const float* layer_scale2;
    const Qwen4CpuMoePlan* plan;
    const uint16_t* io_x;
    float* x_packed; // Aliases cpu_slot_out[0 .. tokens * QWEN4_X_PACKED_STRIDE) during Pass 0 & Pass 1
    float* cpu_inter;
    float* cpu_slot_out;
    float* io_y;
    uint32_t gate_tile_rows;
    uint32_t gate_tiles_per_expert;
    uint32_t down_tile_rows;
    uint32_t down_tiles_per_expert;
} MoeDispatchCtx;

// Pass 0: Convert BF16 io_x[tok, 2048] once into FP32 x_packed[tok, 2064] (in cpu_slot_out scratch).
static void moe_pack_x_task(uint32_t worker_idx, uint32_t chunk_id, void* user_ctx) {
    (void)worker_idx;
    const MoeDispatchCtx* d = (const MoeDispatchCtx*)user_ctx;
    if (chunk_id >= d->plan->tokens) {
        return;
    }
    const uint16_t* src = d->io_x + (size_t)chunk_id * (size_t)QWEN4_HIDDEN_SIZE;
    float* dst = d->x_packed + (size_t)chunk_id * (size_t)QWEN4_X_PACKED_STRIDE;
#if defined(__AVX512F__)
    pack_bf16_row_8slice_avx512(src, dst, QWEN4_HIDDEN_SIZE);
#else
    convert_bf16_row_to_f32(src, dst, QWEN4_HIDDEN_SIZE);
#endif
}

// Pass 1: Gate + Up + SiLU*Up into `cpu_inter[assign, 512]` (rounded to BF16 in FP32).
// Loop order is r-outer, a-inner (blocked up to 8 tokens) so each NVFP4 weight byte is loaded ONCE
// from single-copy host_pinned DRAM and reused across all tokens assigned to the expert.
static void moe_gate_up_task(uint32_t worker_idx, uint32_t chunk_id, void* user_ctx) {
    (void)worker_idx;
    const MoeDispatchCtx* d = (const MoeDispatchCtx*)user_ctx;
    uint32_t task_idx = chunk_id / d->gate_tiles_per_expert;
    uint32_t tile_idx = chunk_id % d->gate_tiles_per_expert;
    if (task_idx >= d->plan->num_cpu_experts) {
        return;
    }

    const Qwen4CpuExpertTask* t = &d->plan->tasks[task_idx];
    if (t->assign_cnt == 0u) {
        return;
    }
    uint32_t r_start = tile_idx * d->gate_tile_rows;
    uint32_t r_end = r_start + d->gate_tile_rows;
    if (r_end > QWEN4_MOE_INTER) {
        r_end = QWEN4_MOE_INTER;
    }

    const uint8_t* exp_w = d->layer_weights + (size_t)t->expert_id * (size_t)QWEN4_EXPERT_W_BYTES;
    const uint8_t* exp_s = d->layer_scales + (size_t)t->expert_id * (size_t)QWEN4_EXPERT_S_BYTES;
    const uint8_t* gate_w = exp_w + QWEN4_OFF_GATE_W;
    const uint8_t* gate_s = exp_s + QWEN4_SOFF_GATE_S;
    const uint8_t* up_w = exp_w + QWEN4_OFF_UP_W;
    const uint8_t* up_s = exp_s + QWEN4_SOFF_UP_S;
    float gate_s2 = d->layer_scale2[(size_t)t->expert_id * 3u + 0u];
    float up_s2 = d->layer_scale2[(size_t)t->expert_id * 3u + 1u];

    // Micro-tile of 16 rows = 36 KiB of gate+up weights+scales, staying L1d-resident when assign_cnt > 8.
    for (uint32_t r_blk = r_start; r_blk < r_end; r_blk += 16u) {
        uint32_t r_blk_end = r_blk + 16u;
        if (r_blk_end > r_end) {
            r_blk_end = r_end;
        }
        for (uint32_t a_base = 0u; a_base < t->assign_cnt; a_base += 8u) {
            uint32_t batch = t->assign_cnt - a_base;
            if (batch > 8u) {
                batch = 8u;
            }
            const float* x_ptrs[8];
            float* inter_ptrs[8];
            for (uint32_t b = 0u; b < batch; ++b) {
                uint32_t assign_idx = t->assign_off + a_base + b;
                uint32_t tok = d->plan->token_idx[assign_idx];
                x_ptrs[b] = d->x_packed + (size_t)tok * (size_t)QWEN4_X_PACKED_STRIDE;
                inter_ptrs[b] = d->cpu_inter + (size_t)assign_idx * (size_t)QWEN4_MOE_INTER;
            }

#if defined(__AVX512F__)
            __m512 v_gs2 = _mm512_set1_ps(gate_s2);
            __m512 v_us2 = _mm512_set1_ps(up_s2);
            if (batch == 1u) {
                const float* xp = x_ptrs[0];
                float* idst = inter_ptrs[0];
                float g_buf[16];
                float u_buf[16];
                for (uint32_t r = r_blk; r < r_blk_end; ++r) {
                    if (r + 2u < r_end) {
                        size_t pfw = ((size_t)r + 2u) * 1024u;
                        size_t pfs = ((size_t)r + 2u) * 128u;
                        _mm_prefetch((const char*)(gate_w + pfw), _MM_HINT_T0);
                        _mm_prefetch((const char*)(gate_w + pfw + 128u), _MM_HINT_T0);
                        _mm_prefetch((const char*)(up_w + pfw), _MM_HINT_T0);
                        _mm_prefetch((const char*)(up_w + pfw + 128u), _MM_HINT_T0);
                        _mm_prefetch((const char*)(gate_s + pfs), _MM_HINT_T0);
                        _mm_prefetch((const char*)(up_s + pfs), _MM_HINT_T0);
                    }
                    size_t rw = (size_t)r * 1024u;
                    size_t rs = (size_t)r * 128u;
                    uint32_t loc = r - r_blk;
                    nvfp4_dot_2rows_1tok_avx512(gate_w + rw, gate_s + rs, up_w + rw, up_s + rs, xp,
                                                QWEN4_HIDDEN_SIZE / 256u, &g_buf[loc], &u_buf[loc]);
                }
                __m512 gv = _mm512_mul_ps(_mm512_loadu_ps(g_buf), v_gs2);
                __m512 uv = _mm512_mul_ps(_mm512_loadu_ps(u_buf), v_us2);
                float h_buf[16];
                _mm512_storeu_ps(h_buf, silu_mul_bf16_16_avx512(gv, uv));
                for (uint32_t i = 0u; i < 16u; ++i) {
                    idst[pack_inter_index_avx512(r_blk + i)] = h_buf[i];
                }
            } else {
                // batch in {2..8}: full K=2048 single pass over read-only padded x_packed (zero 4K aliasing!).
                float g_acc[8][16];
                float u_acc[8][16];
                for (uint32_t r = r_blk; r < r_blk_end; ++r) {
                    size_t rw = (size_t)r * 1024u;
                    size_t rs = (size_t)r * 128u;
                    float g_out[8] = {0.0f};
                    float u_out[8] = {0.0f};
                    nvfp4_dot_2rows_dispatch_avx512(gate_w + rw, gate_s + rs, up_w + rw, up_s + rs, x_ptrs, 0u, batch,
                                                    QWEN4_HIDDEN_SIZE / 256u, g_out, u_out);
                    uint32_t loc = r - r_blk;
                    for (uint32_t b = 0u; b < batch; ++b) {
                        g_acc[b][loc] = g_out[b];
                        u_acc[b][loc] = u_out[b];
                    }
                }
                for (uint32_t b = 0u; b < batch; ++b) {
                    __m512 gv = _mm512_mul_ps(_mm512_loadu_ps(g_acc[b]), v_gs2);
                    __m512 uv = _mm512_mul_ps(_mm512_loadu_ps(u_acc[b]), v_us2);
                    float h_buf[16];
                    _mm512_storeu_ps(h_buf, silu_mul_bf16_16_avx512(gv, uv));
                    float* idst = inter_ptrs[b];
                    for (uint32_t i = 0u; i < 16u; ++i) {
                        idst[pack_inter_index_avx512(r_blk + i)] = h_buf[i];
                    }
                }
            }
#else
            for (uint32_t r = r_blk; r < r_blk_end; ++r) {
                size_t rw = (size_t)r * 1024u;
                size_t rs = (size_t)r * 128u;
                float g_out[8];
                float u_out[8];
                nvfp4_row_dot_batch_fallback(gate_w + rw, gate_s + rs, x_ptrs, batch, QWEN4_HIDDEN_SIZE, g_out);
                nvfp4_row_dot_batch_fallback(up_w + rw, up_s + rs, x_ptrs, batch, QWEN4_HIDDEN_SIZE, u_out);
                for (uint32_t b = 0u; b < batch; ++b) {
                    float h_val = silu_f32(g_out[b] * gate_s2) * (u_out[b] * up_s2);
                    inter_ptrs[b][r] = round_to_bf16_f32(h_val);
                }
            }
#endif
        }
    }
}

// Pass 2: Down projection weighted by routing weight into `cpu_slot_out[tok * 8 + topk_slot, 2048]`.
static void moe_down_task(uint32_t worker_idx, uint32_t chunk_id, void* user_ctx) {
    (void)worker_idx;
    const MoeDispatchCtx* d = (const MoeDispatchCtx*)user_ctx;
    uint32_t task_idx = chunk_id / d->down_tiles_per_expert;
    uint32_t tile_idx = chunk_id % d->down_tiles_per_expert;
    if (task_idx >= d->plan->num_cpu_experts) {
        return;
    }

    const Qwen4CpuExpertTask* t = &d->plan->tasks[task_idx];
    if (t->assign_cnt == 0u) {
        return;
    }
    uint32_t r_start = tile_idx * d->down_tile_rows;
    uint32_t r_end = r_start + d->down_tile_rows;
    if (r_end > QWEN4_HIDDEN_SIZE) {
        r_end = QWEN4_HIDDEN_SIZE;
    }

    const uint8_t* down_w = d->layer_weights + (size_t)t->expert_id * (size_t)QWEN4_EXPERT_W_BYTES + QWEN4_OFF_DOWN_W;
    const uint8_t* down_s = d->layer_scales + (size_t)t->expert_id * (size_t)QWEN4_EXPERT_S_BYTES + QWEN4_SOFF_DOWN_S;
    float down_s2 = d->layer_scale2[(size_t)t->expert_id * 3u + 2u];

    // Micro-tile of 64 rows = 18 KiB of down weights+scales, staying L1d-resident when assign_cnt > 8.
    for (uint32_t r_blk = r_start; r_blk < r_end; r_blk += 64u) {
        uint32_t r_blk_end = r_blk + 64u;
        if (r_blk_end > r_end) {
            r_blk_end = r_end;
        }
        for (uint32_t a_base = 0u; a_base < t->assign_cnt; a_base += 8u) {
            uint32_t batch = t->assign_cnt - a_base;
            if (batch > 8u) {
                batch = 8u;
            }
            const float* h_ptrs[8];
            float* out_ptrs[8];
            float rw[8];
            for (uint32_t b = 0u; b < batch; ++b) {
                uint32_t assign_idx = t->assign_off + a_base + b;
                uint32_t tok = d->plan->token_idx[assign_idx];
                uint32_t k_slot = d->plan->topk_slot[assign_idx];
                rw[b] = d->plan->token_weight[assign_idx] * down_s2;
                h_ptrs[b] = d->cpu_inter + (size_t)assign_idx * (size_t)QWEN4_MOE_INTER;
                out_ptrs[b] =
                    d->cpu_slot_out + ((size_t)tok * (size_t)QWEN4_TOP_K + (size_t)k_slot) * (size_t)QWEN4_HIDDEN_SIZE;
            }

#if defined(__AVX512F__)
            if (batch == 1u) {
                const float* hp = h_ptrs[0];
                float* odst = out_ptrs[0];
                __m128 v_scale = _mm_set1_ps(rw[0]);
                for (uint32_t r = r_blk; r < r_blk_end; r += 4u) {
                    if (r + 8u < r_end) {
                        size_t pf_w = ((size_t)r + 8u) * 256u;
                        size_t pf_s = ((size_t)r + 8u) * 32u;
                        _mm_prefetch((const char*)(down_w + pf_w), _MM_HINT_T0);
                        _mm_prefetch((const char*)(down_w + pf_w + 128u), _MM_HINT_T0);
                        _mm_prefetch((const char*)(down_w + pf_w + 256u), _MM_HINT_T0);
                        _mm_prefetch((const char*)(down_w + pf_w + 384u), _MM_HINT_T0);
                        _mm_prefetch((const char*)(down_w + pf_w + 512u), _MM_HINT_T0);
                        _mm_prefetch((const char*)(down_w + pf_w + 640u), _MM_HINT_T0);
                        _mm_prefetch((const char*)(down_w + pf_w + 768u), _MM_HINT_T0);
                        _mm_prefetch((const char*)(down_w + pf_w + 896u), _MM_HINT_T0);
                        _mm_prefetch((const char*)(down_s + pf_s), _MM_HINT_T0);
                        _mm_prefetch((const char*)(down_s + pf_s + 64u), _MM_HINT_T0);
                    }
                    float out4[4];
                    nvfp4_dot_4rows_1tok_avx512(down_w + (size_t)r * 256u, down_s + (size_t)r * 32u, 256u, 32u, hp,
                                                QWEN4_MOE_INTER / 256u, out4);
                    _mm_storeu_ps(odst + r, _mm_mul_ps(_mm_loadu_ps(out4), v_scale));
                }
            } else if (batch == 2u) {
                __m128 vs0 = _mm_set1_ps(rw[0]);
                __m128 vs1 = _mm_set1_ps(rw[1]);
                for (uint32_t r = r_blk; r < r_blk_end; r += 4u) {
                    if (r + 8u < r_end) {
                        size_t pf_w = ((size_t)r + 8u) * 256u;
                        size_t pf_s = ((size_t)r + 8u) * 32u;
                        _mm_prefetch((const char*)(down_w + pf_w), _MM_HINT_T0);
                        _mm_prefetch((const char*)(down_w + pf_w + 256u), _MM_HINT_T0);
                        _mm_prefetch((const char*)(down_w + pf_w + 512u), _MM_HINT_T0);
                        _mm_prefetch((const char*)(down_w + pf_w + 768u), _MM_HINT_T0);
                        _mm_prefetch((const char*)(down_s + pf_s), _MM_HINT_T0);
                    }
                    float y0[4];
                    float y1[4];
                    nvfp4_dot_4rows_2tok_avx512(down_w + (size_t)r * 256u, down_s + (size_t)r * 32u, 256u, 32u,
                                                h_ptrs[0], h_ptrs[1], QWEN4_MOE_INTER / 256u, y0, y1);
                    _mm_storeu_ps(out_ptrs[0] + r, _mm_mul_ps(_mm_loadu_ps(y0), vs0));
                    _mm_storeu_ps(out_ptrs[1] + r, _mm_mul_ps(_mm_loadu_ps(y1), vs1));
                }
            } else if (batch >= 5u) {
                const float* h_base = h_ptrs[0];
                for (uint32_t r = r_blk; r < r_blk_end; r += 2u) {
                    if (r + 4u < r_end) {
                        size_t pf_w = ((size_t)r + 4u) * 256u;
                        size_t pf_s = ((size_t)r + 4u) * 32u;
                        _mm_prefetch((const char*)(down_w + pf_w), _MM_HINT_T0);
                        _mm_prefetch((const char*)(down_w + pf_w + 128u), _MM_HINT_T0);
                        _mm_prefetch((const char*)(down_w + pf_w + 256u), _MM_HINT_T0);
                        _mm_prefetch((const char*)(down_w + pf_w + 384u), _MM_HINT_T0);
                        _mm_prefetch((const char*)(down_s + pf_s), _MM_HINT_T0);
                    }
                    float y0[8] = {0.0f};
                    float y1[8] = {0.0f};
                    nvfp4_down_2rows_strided_dispatch_avx512(down_w + (size_t)r * 256u, down_s + (size_t)r * 32u,
                                                             h_base, batch, y0, y1);
                    for (uint32_t b = 0u; b < batch; ++b) {
                        out_ptrs[b][r] = y0[b] * rw[b];
                        out_ptrs[b][r + 1u] = y1[b] * rw[b];
                    }
                }
            } else {
                for (uint32_t r = r_blk; r < r_blk_end; r += 2u) {
                    if (r + 4u < r_end) {
                        size_t pf_w = ((size_t)r + 4u) * 256u;
                        size_t pf_s = ((size_t)r + 4u) * 32u;
                        _mm_prefetch((const char*)(down_w + pf_w), _MM_HINT_T0);
                        _mm_prefetch((const char*)(down_w + pf_w + 256u), _MM_HINT_T0);
                        _mm_prefetch((const char*)(down_s + pf_s), _MM_HINT_T0);
                    }
                    size_t rw0 = (size_t)r * 256u;
                    size_t rs0 = (size_t)r * 32u;
                    float y0[8] = {0.0f};
                    float y1[8] = {0.0f};
                    nvfp4_dot_2rows_dispatch_avx512(down_w + rw0, down_s + rs0, down_w + rw0 + 256u, down_s + rs0 + 32u,
                                                    h_ptrs, 0u, batch, QWEN4_MOE_INTER / 256u, y0, y1);
                    for (uint32_t b = 0u; b < batch; ++b) {
                        out_ptrs[b][r] = y0[b] * rw[b];
                        out_ptrs[b][r + 1u] = y1[b] * rw[b];
                    }
                }
            }
#else
            for (uint32_t r = r_blk; r < r_blk_end; ++r) {
                size_t rw0 = (size_t)r * 256u;
                size_t rs0 = (size_t)r * 32u;
                float y_out[8];
                nvfp4_row_dot_batch_fallback(down_w + rw0, down_s + rs0, h_ptrs, batch, QWEN4_MOE_INTER, y_out);
                for (uint32_t b = 0u; b < batch; ++b) {
                    out_ptrs[b][r] = y_out[b] * rw[b];
                }
            }
#endif
        }
    }
}

// Pass 3: Deterministic fixed-order (k = 0..7) reduction into `io_y[tok, 2048]` FP32.
static void moe_reduce_task(uint32_t worker_idx, uint32_t chunk_id, void* user_ctx) {
    (void)worker_idx;
    const MoeDispatchCtx* d = (const MoeDispatchCtx*)user_ctx;
    uint32_t tok = chunk_id / 4u;
    uint32_t col_tile = chunk_id % 4u;
    if (tok >= d->plan->tokens) {
        return;
    }

    uint32_t c_start = col_tile * 512u;
    uint32_t c_end = c_start + 512u;
    float* dst = d->io_y + (size_t)tok * (size_t)QWEN4_HIDDEN_SIZE;
    const uint8_t* mask = d->plan->cpu_slot_mask + (size_t)tok * (size_t)QWEN4_TOP_K;

    const float* srcs[QWEN4_TOP_K];
    uint32_t n_active = 0u;
    for (uint32_t k = 0u; k < QWEN4_TOP_K; ++k) {
        if (mask[k] != 0u) {
            srcs[n_active] =
                d->cpu_slot_out + ((size_t)tok * (size_t)QWEN4_TOP_K + (size_t)k) * (size_t)QWEN4_HIDDEN_SIZE;
            ++n_active;
        }
    }

#if defined(__AVX512F__)
    for (uint32_t c = c_start; c < c_end; c += 64u) {
        __m512 a0 = _mm512_setzero_ps();
        __m512 a1 = _mm512_setzero_ps();
        __m512 a2 = _mm512_setzero_ps();
        __m512 a3 = _mm512_setzero_ps();
        for (uint32_t j = 0u; j < n_active; ++j) {
            const float* s = srcs[j] + c;
            a0 = _mm512_add_ps(a0, _mm512_loadu_ps(s + 0u));
            a1 = _mm512_add_ps(a1, _mm512_loadu_ps(s + 16u));
            a2 = _mm512_add_ps(a2, _mm512_loadu_ps(s + 32u));
            a3 = _mm512_add_ps(a3, _mm512_loadu_ps(s + 48u));
        }
        _mm512_storeu_ps(dst + c + 0u, a0);
        _mm512_storeu_ps(dst + c + 16u, a1);
        _mm512_storeu_ps(dst + c + 32u, a2);
        _mm512_storeu_ps(dst + c + 48u, a3);
    }
#else
    for (uint32_t c = c_start; c < c_end; ++c) {
        float acc = 0.0f;
        for (uint32_t j = 0u; j < n_active; ++j) {
            acc += srcs[j][c];
        }
        dst[c] = acc;
    }
#endif
}

uint32_t kern_edge_cpu_abi_version(void) {
    return KERN_EDGE_CPU_ABI_VERSION;
}

int32_t kern_cpu_qwen4_moe_nvfp4(const uint8_t* args_pack, uint32_t args_size, const KernCpuCtx* ctx) {
    if (args_pack == NULL || ctx == NULL) {
        return -1;
    }
    if (ctx->abi_version != KERN_EDGE_CPU_ABI_VERSION || ctx->struct_size < sizeof(KernCpuCtx)) {
        return -2;
    }
    if (args_size < sizeof(Qwen4CpuMoeArgs)) {
        return -3;
    }
    if (ctx->parallel_for == NULL || ctx->parallel_steal == NULL) {
        return -4;
    }

    const Qwen4CpuMoeArgs* a = (const Qwen4CpuMoeArgs*)args_pack;
    if (a->watch_value != ctx->watch_value) {
        return -5;
    }
    if (a->moe_weights == NULL || a->moe_scales == NULL || a->moe_scale2 == NULL || a->cpu_plan == NULL ||
        a->io_x == NULL || a->cpu_inter == NULL || a->cpu_slot_out == NULL || a->io_y == NULL) {
        return -6;
    }

    const Qwen4CpuMoePlan* plan = (const Qwen4CpuMoePlan*)a->cpu_plan;
    if (plan->tokens == 0u || plan->tokens > QWEN4_MAX_TOKENS || plan->num_cpu_experts > QWEN4_NUM_EXPERTS) {
        return -7;
    }

    if (plan->num_cpu_experts == 0u) {
        size_t total_out = (size_t)plan->tokens * (size_t)QWEN4_HIDDEN_SIZE;
        for (size_t i = 0u; i < total_out; ++i) {
            a->io_y[i] = 0.0f;
        }
        return 0;
    }

    MoeDispatchCtx d;
    d.layer_weights = a->moe_weights + (size_t)plan->layer * (size_t)QWEN4_NUM_EXPERTS * (size_t)QWEN4_EXPERT_W_BYTES;
    d.layer_scales = a->moe_scales + (size_t)plan->layer * (size_t)QWEN4_NUM_EXPERTS * (size_t)QWEN4_EXPERT_S_BYTES;
    d.layer_scale2 = a->moe_scale2 + (size_t)plan->layer * (size_t)QWEN4_NUM_EXPERTS * 3u;
    d.plan = plan;
    d.io_x = a->io_x;
    d.x_packed = a->cpu_slot_out;
    d.cpu_inter = a->cpu_inter;
    d.cpu_slot_out = a->cpu_slot_out;
    d.io_y = a->io_y;

    // Choose cache-line-aligned tile sizes that keep >= 4x workers chunks for load balance while
    // eliminating false sharing on cpu_inter (128-row tiles = full 512B 8-slice blocks).
    if (plan->num_cpu_experts >= 12u) {
        d.gate_tile_rows = 128u;
        d.down_tile_rows = 256u;
    } else {
        d.gate_tile_rows = 64u;
        d.down_tile_rows = 128u;
    }
    d.gate_tiles_per_expert = QWEN4_MOE_INTER / d.gate_tile_rows;
    d.down_tiles_per_expert = QWEN4_HIDDEN_SIZE / d.down_tile_rows;

    // Pass 0: pack BF16 io_x -> FP32 x_packed once (inline for small token counts to skip barrier).
    if (plan->tokens <= 4u) {
        for (uint32_t tok = 0u; tok < plan->tokens; ++tok) {
            moe_pack_x_task(0u, tok, &d);
        }
    } else {
        ctx->parallel_for(ctx->pool_handle, plan->tokens, moe_pack_x_task, &d);
    }

    ctx->parallel_steal(ctx->pool_handle, plan->num_cpu_experts * d.gate_tiles_per_expert, moe_gate_up_task, &d);
    ctx->parallel_steal(ctx->pool_handle, plan->num_cpu_experts * d.down_tiles_per_expert, moe_down_task, &d);
    ctx->parallel_for(ctx->pool_handle, plan->tokens * 4u, moe_reduce_task, &d);
    return 0;
}
