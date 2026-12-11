#include "qwen4_moe_common.h"

#include <cuda_bf16.h>
#include <math.h>
#include <stdint.h>

namespace {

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
    double inv_freq = 1.0 / pow(static_cast<double>(theta), exponent);
    double angle = static_cast<double>(p) * inv_freq;
    cos_tab[idx] = static_cast<float>(cos(angle));
    sin_tab[idx] = static_cast<float>(sin(angle));
}

// Look up token embeddings [tokens, 2048] and repeat 4x across hyper-connection streams -> [tokens, 8192].
__global__ void embed_expand_4x(const int64_t* __restrict__ token_ids, const __nv_bfloat16* __restrict__ embed_w,
                                __nv_bfloat16* __restrict__ h_streams, uint32_t tokens) {
    uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t total = tokens * QWEN4_HIDDEN_SIZE;
    if (idx >= total) {
        return;
    }
    uint32_t t = idx / QWEN4_HIDDEN_SIZE;
    uint32_t d = idx % QWEN4_HIDDEN_SIZE;
    int64_t tok = token_ids[t];
    if (tok < 0 || tok >= static_cast<int64_t>(QWEN4_VOCAB_SIZE)) {
        tok = 0;
    }
    __nv_bfloat16 v = embed_w[static_cast<uint64_t>(tok) * QWEN4_HIDDEN_SIZE + d];
    uint64_t base = static_cast<uint64_t>(t) * QWEN4_HC_HIDDEN + d;
    h_streams[base + 0u * QWEN4_HIDDEN_SIZE] = v;
    h_streams[base + 1u * QWEN4_HIDDEN_SIZE] = v;
    h_streams[base + 2u * QWEN4_HIDDEN_SIZE] = v;
    h_streams[base + 3u * QWEN4_HIDDEN_SIZE] = v;
}

// 4-group Gemma-style `(1 + w)` RMSNorm on [tokens, 8192] (group_size = 2048, eps = 1e-6).
// Grid: (tokens * 4, 1, 1), Block: (256, 1, 1).
__global__ void hc_norm_4x(const __nv_bfloat16* __restrict__ x, const __nv_bfloat16* __restrict__ weight,
                           __nv_bfloat16* __restrict__ out, uint32_t tokens) {
    __shared__ float smem[8];
    uint32_t group_id = blockIdx.x;
    if (group_id >= tokens * QWEN4_HC_COUNT) {
        return;
    }
    uint32_t s = group_id & 3u;
    uint32_t tid = threadIdx.x;
    const __nv_bfloat16* x_row = x + static_cast<uint64_t>(group_id) * QWEN4_HIDDEN_SIZE;
    const __nv_bfloat16* w_row = weight + static_cast<uint64_t>(s) * QWEN4_HIDDEN_SIZE;
    __nv_bfloat16* o_row = out + static_cast<uint64_t>(group_id) * QWEN4_HIDDEN_SIZE;

    float vals[8];
    float sq = 0.0f;
#pragma unroll
    for (uint32_t i = 0u; i < 8u; ++i) {
        uint32_t d = tid + i * 256u;
        float v = __bfloat162float(x_row[d]);
        vals[i] = v;
        sq += v * v;
    }
    float total_sq = block_reduce_sum_256(sq, smem);
    float inv_rms = rsqrtf(total_sq * (1.0f / static_cast<float>(QWEN4_HIDDEN_SIZE)) + 1e-6f);

#pragma unroll
    for (uint32_t i = 0u; i < 8u; ++i) {
        uint32_t d = tid + i * 256u;
        float w = 1.0f + __bfloat162float(w_row[d]);
        o_row[d] = __float2bfloat16(vals[i] * inv_rms * w);
    }
}

// In-place `silu(x / 4.0)` on [tokens, 256] BF16.
__global__ void hc_silu_scale(__nv_bfloat16* __restrict__ buf, uint32_t tokens) {
    uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t total = tokens * QWEN4_HC_LOWRANK;
    if (idx >= total) {
        return;
    }
    float v = __bfloat162float(buf[idx]) * 0.25f;
    buf[idx] = __float2bfloat16(silu_dev(v));
}

// Fused HyperConnection stream mixer + optional 4-stream injection gate (`2 * sigmoid(dot / 4)`).
// Grid: (tokens, 5, 1) when has_inject == 1, or (tokens, 1, 1) when has_inject == 0. Block: (256, 1, 1).
__global__ void hc_mix_and_inject_gate(HcMixArgs a) {
    __shared__ float smem[8];
    uint32_t t = blockIdx.x;
    uint32_t role = blockIdx.y;
    uint32_t tid = threadIdx.x;
    if (t >= a.tokens) {
        return;
    }
    const __nv_bfloat16* hn = a.h_normed + static_cast<uint64_t>(t) * QWEN4_HC_HIDDEN;

    if (role == 0u) {
        const __nv_bfloat16* mu = a.mix_up + static_cast<uint64_t>(t) * QWEN4_HC_HIDDEN;
        __nv_bfloat16* dst = a.mixed_out + static_cast<uint64_t>(t) * QWEN4_HIDDEN_SIZE;
#pragma unroll
        for (uint32_t i = 0u; i < 8u; ++i) {
            uint32_t d = tid + i * 256u;
            float acc = 0.0f;
#pragma unroll
            for (uint32_t s = 0u; s < QWEN4_HC_COUNT; ++s) {
                uint32_t off = s * QWEN4_HIDDEN_SIZE + d;
                float g = sigmoid_dev(__bfloat162float(mu[off]));
                acc += g * __bfloat162float(hn[off]);
            }
            dst[d] = __float2bfloat16(acc * 0.25f);
        }
        return;
    }

    if (a.has_inject == 0u || role > QWEN4_HC_COUNT) {
        return;
    }
    uint32_t s = role - 1u;
    const __nv_bfloat16* iw = a.block_inject_w + static_cast<uint64_t>(s) * QWEN4_HC_HIDDEN;
    float dot = 0.0f;
    for (uint32_t i = tid; i < QWEN4_HC_HIDDEN; i += 256u) {
        dot += __bfloat162float(hn[i]) * __bfloat162float(iw[i]);
    }
    float total_dot = block_reduce_sum_256(dot, smem);
    if (tid == 0u) {
        a.inj_w_out[static_cast<uint64_t>(t) * QWEN4_HC_COUNT + s] = 2.0f * sigmoid_dev(total_dot * 0.25f);
    }
}

// Residual injection: `h_streams[t, s, d] += inj_w[t, s] * block_out[t, d]`.
__global__ void hc_combine(__nv_bfloat16* __restrict__ h_streams, const __nv_bfloat16* __restrict__ block_out,
                           const float* __restrict__ inj_w, uint32_t tokens) {
    uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t total = tokens * QWEN4_HC_HIDDEN;
    if (idx >= total) {
        return;
    }
    uint32_t t = idx / QWEN4_HC_HIDDEN;
    uint32_t rem = idx % QWEN4_HC_HIDDEN;
    uint32_t s = rem / QWEN4_HIDDEN_SIZE;
    uint32_t d = rem % QWEN4_HIDDEN_SIZE;
    float cur = __bfloat162float(h_streams[idx]);
    float blk = __bfloat162float(block_out[static_cast<uint64_t>(t) * QWEN4_HIDDEN_SIZE + d]);
    float w = inj_w[static_cast<uint64_t>(t) * QWEN4_HC_COUNT + s];
    h_streams[idx] = __float2bfloat16(cur + w * blk);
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
    uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t total = tokens * QWEN4_HIDDEN_SIZE;
    if (idx >= total) {
        return;
    }
    float sc = weight_scale[0];
    ple_emb[idx] = __float2bfloat16(fp8_e4m3_to_f32(mb_ple_dst[idx]) * sc);
}

// PLE per-stream RMSNorm(key), RMSNorm(query), signed-sqrt gate, gated value, and RMSNorm(conv).
// Grid: (tokens * 4, 1, 1), Block: (256, 1, 1).
__global__ void ple_gate_norm(PleGateNormArgs a) {
    __shared__ float smem[8];
    uint32_t group_id = blockIdx.x;
    if (group_id >= a.tokens * QWEN4_HC_COUNT) {
        return;
    }
    uint32_t t = group_id >> 2u;
    uint32_t s = group_id & 3u;
    uint32_t tid = threadIdx.x;

    const __nv_bfloat16* k_row = a.ple_key + static_cast<uint64_t>(group_id) * QWEN4_HIDDEN_SIZE;
    const __nv_bfloat16* q_row = a.h_streams + static_cast<uint64_t>(group_id) * QWEN4_HIDDEN_SIZE;
    const __nv_bfloat16* v_row = a.ple_val + static_cast<uint64_t>(t) * QWEN4_HIDDEN_SIZE;
    const __nv_bfloat16* nk_row = a.norm_key + static_cast<uint64_t>(s) * QWEN4_HIDDEN_SIZE;
    const __nv_bfloat16* nq_row = a.norm_query + static_cast<uint64_t>(s) * QWEN4_HIDDEN_SIZE;
    const __nv_bfloat16* nc_row = a.norm_conv + static_cast<uint64_t>(s) * QWEN4_HIDDEN_SIZE;
    __nv_bfloat16* gv_out = a.ple_gv + static_cast<uint64_t>(group_id) * QWEN4_HIDDEN_SIZE;
    __nv_bfloat16* gvn_out = a.ple_gv_norm + static_cast<uint64_t>(group_id) * QWEN4_HIDDEN_SIZE;

    float k_vals[8];
    float q_vals[8];
    float k_sq = 0.0f;
    float q_sq = 0.0f;
#pragma unroll
    for (uint32_t i = 0u; i < 8u; ++i) {
        uint32_t d = tid + i * 256u;
        float kv = __bfloat162float(k_row[d]);
        float qv = __bfloat162float(q_row[d]);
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
        uint32_t d = tid + i * 256u;
        float kn = k_vals[i] * inv_k * (1.0f + __bfloat162float(nk_row[d]));
        float qn = q_vals[i] * inv_q * (1.0f + __bfloat162float(nq_row[d]));
        dot += kn * qn;
    }
    float gate_raw = block_reduce_sum_256(dot, smem) * rsqrtf(static_cast<float>(QWEN4_HIDDEN_SIZE));
    float sign = (gate_raw > 0.0f) ? 1.0f : ((gate_raw < 0.0f) ? -1.0f : 0.0f);
    float gate_scaled = sqrtf(fmaxf(fabsf(gate_raw), 1e-6f)) * sign;
    float sig_g = sigmoid_dev(gate_scaled);

    float gv_vals[8];
    float gv_sq = 0.0f;
#pragma unroll
    for (uint32_t i = 0u; i < 8u; ++i) {
        uint32_t d = tid + i * 256u;
        float gvf = __bfloat162float(__float2bfloat16(sig_g * __bfloat162float(v_row[d])));
        gv_vals[i] = gvf;
        gv_out[d] = __float2bfloat16(gvf);
        gv_sq += gvf * gvf;
    }
    float inv_gv = rsqrtf(block_reduce_sum_256(gv_sq, smem) * (1.0f / static_cast<float>(QWEN4_HIDDEN_SIZE)) + 1e-6f);

#pragma unroll
    for (uint32_t i = 0u; i < 8u; ++i) {
        uint32_t d = tid + i * 256u;
        float w = 1.0f + __bfloat162float(nc_row[d]);
        gvn_out[d] = __float2bfloat16(gv_vals[i] * inv_gv * w);
    }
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

    const __nv_bfloat16* cw = a.conv_w + static_cast<uint64_t>(ch) * 4u;
    float w0 = __bfloat162float(cw[0]); // tap -9
    float w1 = __bfloat162float(cw[1]); // tap -6
    float w2 = __bfloat162float(cw[2]); // tap -3
    float w3 = __bfloat162float(cw[3]); // tap 0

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
    if (idx >= total) {
        return;
    }
    float g = __bfloat162float(gate[idx]);
    float u = __bfloat162float(up[idx]);
    out[idx] = __float2bfloat16(silu_dev(g) * u);
}

} // extern "C"
