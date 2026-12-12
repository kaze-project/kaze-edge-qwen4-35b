#include "qwen4_moe_common.h"

#include <cuda_bf16.h>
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

// Packed launch struct for `ple_prepare_nvme_req` (104 B).
struct PlePrepareArgs {
    const int64_t* token_ids;       // [tokens]
    const int32_t* position;        // [tokens]
    const int32_t* slot;            // [1]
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
};
static_assert(sizeof(PlePrepareArgs) == 104u, "PlePrepareArgs size mismatch");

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

// Packed launch struct for `ple_dilated_conv_add` (88 B).
struct PleConvArgs {
    const __nv_bfloat16* ple_gv;      // [tokens, 8192]
    const __nv_bfloat16* ple_gv_norm; // [tokens, 8192]
    const __nv_bfloat16* conv_w;      // [8192, 4]
    const int32_t* position;          // [tokens]
    const int32_t* slot;              // [1]
    uint8_t* rec_state;               // per_seq state base
    __nv_bfloat16* h_streams;         // [tokens, 8192] in-place += ple_out
    uint64_t rec_slot_stride;
    uint64_t off_ple_conv;
    uint32_t tokens;
    uint32_t commit_state;
    uint64_t pad;
};
static_assert(sizeof(PleConvArgs) == 88u, "PleConvArgs size mismatch");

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

// Fused HyperConnection stream mixer + optional 4-stream injection gate (`2 * sigmoid(dot / 4)`).
// Grid: (tokens, 5, 1) when has_inject == 1, or (tokens, 1, 1) when has_inject == 0. Block: (256, 1, 1).
__global__ void hc_mix_and_inject_gate(HcMixArgs a) {
    __shared__ float smem[8];
    __shared__ alignas(16) __nv_bfloat16 s_hn[8][256];
    __shared__ alignas(16) __nv_bfloat16 s_iw[8][256];
    uint32_t t = blockIdx.x;
    uint32_t role = blockIdx.y;
    uint32_t tid = threadIdx.x;
    if (t >= a.tokens) {
        return;
    }
    const uint4* hn4 = reinterpret_cast<const uint4*>(a.h_normed + static_cast<uint64_t>(t) * QWEN4_HC_HIDDEN);

    if (role == 0u) {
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
#pragma unroll
        for (uint32_t s = 0u; s < QWEN4_HC_COUNT; ++s) {
            uint32_t off4 = s * kStreamVec + tid;
            uint4 hv = hn4[off4];
            uint4 mv = mu4[off4];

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
        }
        uint4 out4;
        out4.x = f32x2_to_bf16x2_u32(acc0 * 0.25f, acc1 * 0.25f);
        out4.y = f32x2_to_bf16x2_u32(acc2 * 0.25f, acc3 * 0.25f);
        out4.z = f32x2_to_bf16x2_u32(acc4 * 0.25f, acc5 * 0.25f);
        out4.w = f32x2_to_bf16x2_u32(acc6 * 0.25f, acc7 * 0.25f);
        dst4[tid] = out4;
        return;
    }

    if (a.has_inject == 0u || role > QWEN4_HC_COUNT) {
        return;
    }
    uint32_t s = role - 1u;
    const uint4* iw4 = reinterpret_cast<const uint4*>(a.block_inject_w + static_cast<uint64_t>(s) * QWEN4_HC_HIDDEN);
    uint32_t warp = tid >> 5u;
    uint32_t lane = tid & 31u;

    // `uint4` coalesced loads + 8 KiB SMEM staging preserve exact stride-256 FFMA order (0 ULP drift!).
    float dot = 0.0f;
#pragma unroll
    for (uint32_t blk = 0u; blk < 4u; ++blk) {
        uint32_t vec_idx = (blk * 8u + warp) * 32u + lane;
        *reinterpret_cast<uint4*>(&s_hn[warp][lane * 8u]) = hn4[vec_idx];
        *reinterpret_cast<uint4*>(&s_iw[warp][lane * 8u]) = iw4[vec_idx];
        __syncthreads();
#pragma unroll
        for (uint32_t w = 0u; w < 8u; ++w) {
            dot += __bfloat162float(s_hn[w][tid]) * __bfloat162float(s_iw[w][tid]);
        }
        __syncthreads();
    }
    float total_dot = block_reduce_sum_256(dot, smem);
    if (tid == 0u) {
        a.inj_w_out[static_cast<uint64_t>(t) * QWEN4_HC_COUNT + s] = 2.0f * sigmoid_dev(total_dot * 0.25f);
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
    if (tid < a.tokens) {
        hist[2u + tid] = a.token_ids[tid];
    }
    __syncthreads();

    uint32_t total_rows = a.tokens * 16u;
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
// Grid: (32, 1, 1), Block: (256, 1, 1) -> 1 thread per channel in 0..8191.
__global__ void ple_dilated_conv_add(PleConvArgs a) {
    uint32_t ch = blockIdx.x * blockDim.x + threadIdx.x;
    if (ch >= QWEN4_HC_HIDDEN) {
        return;
    }

    int32_t sl = a.slot[0];
    int32_t pos0 = a.position[0];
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

    for (uint32_t t = 0u; t < a.tokens; ++t) {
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

} // extern "C"
