#include "qwen4_moe_common.h"

#include <cuda_bf16.h>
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

__device__ __forceinline__ float sigmoid_dev(float x) {
    return 1.0f / (1.0f + expf(-x));
}

__device__ __forceinline__ float2 bf16x2_u32_to_float2(uint32_t raw) {
    __nv_bfloat162 b;
    memcpy(&b, &raw, sizeof(b));
    return __bfloat1622float2(b);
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

} // namespace

extern "C" {

// Packed launch struct for `qsa_qk_norm_rope_cache` (112 B).
struct QsaPrepArgs {
    const __nv_bfloat16* q_and_gate; // [tokens, 16, 512]
    const __nv_bfloat16* k_in;       // [tokens, 2, 256]
    const __nv_bfloat16* v_in;       // [tokens, 2, 256]
    const __nv_bfloat16* q_norm_w;   // [256]
    const __nv_bfloat16* k_norm_w;   // [256]
    const float* rope_cos;           // [max_context, 32]
    const float* rope_sin;           // [max_context, 32]
    const int32_t* position;         // [tokens]
    const int32_t* slot;             // [1]
    __nv_bfloat16* kv_cache;         // paged_tokens state base
    __nv_bfloat16* q_out;            // [tokens, 16, 256]
    __nv_bfloat16* gate_out;         // [tokens, 16, 256]
    uint32_t qsa_layer_idx;
    uint32_t num_qsa_layers;
    uint32_t tokens;
    uint32_t max_context;
};
static_assert(sizeof(QsaPrepArgs) == 112u, "QsaPrepArgs size mismatch");

// Packed launch struct for `qsa_indexer_update_k` (96 B).
struct QsaIdxUpdateArgs {
    const __nv_bfloat16* idx_qk;   // [tokens, 640] (512 Q + 128 K)
    const __nv_bfloat16* k_norm_w; // [128]
    const float* rope_cos;         // [max_context, 32]
    const float* rope_sin;         // [max_context, 32]
    const int32_t* position;       // [tokens]
    const int32_t* slot;           // [1]
    uint8_t* rec_state;            // per_seq state base
    uint64_t rec_slot_stride;
    uint64_t off_idx_comp_k;
    uint64_t off_idx_tail_k;
    uint32_t qsa_layer_idx;
    uint32_t max_comp_groups;
    uint32_t tokens;
    uint32_t commit_state;
};
static_assert(sizeof(QsaIdxUpdateArgs) == 96u, "QsaIdxUpdateArgs size mismatch");

// Packed launch struct for `qsa_indexer_score_topk` (112 B).
struct QsaIdxScoreArgs {
    const __nv_bfloat16* idx_qk;   // [tokens, 640]
    const __nv_bfloat16* q_norm_w; // [128]
    const float* rope_cos;         // [max_context, 32]
    const float* rope_sin;         // [max_context, 32]
    const int32_t* position;       // [tokens]
    const int32_t* slot;           // [1]
    const uint8_t* rec_state;      // per_seq state base
    float* scores_ws;              // [tokens, max_comp_groups] FP32
    int32_t* topk_groups;          // [tokens, 512]
    int32_t* topk_counts;          // [tokens] (0 => dense causal, 512 => sparse)
    uint64_t rec_slot_stride;
    uint64_t off_idx_comp_k;
    uint32_t qsa_layer_idx;
    uint32_t max_comp_groups;
    uint32_t tokens;
    uint32_t pad;
};
static_assert(sizeof(QsaIdxScoreArgs) == 112u, "QsaIdxScoreArgs size mismatch");

// Packed launch struct for `qsa_sparse_gqa_attn_and_gate` (80 B).
struct QsaAttnArgs {
    const __nv_bfloat16* q_in;     // [tokens, 16, 256]
    const __nv_bfloat16* gate_in;  // [tokens, 16, 256]
    const __nv_bfloat16* kv_cache; // paged_tokens state base
    const int32_t* position;       // [tokens]
    const int32_t* slot;           // [1]
    const int32_t* topk_groups;    // [tokens, 512]
    const int32_t* topk_counts;    // [tokens]
    __nv_bfloat16* attn_out;       // [tokens, 16, 256]
    uint32_t qsa_layer_idx;
    uint32_t num_qsa_layers;
    uint32_t tokens;
    uint32_t max_context;
};
static_assert(sizeof(QsaAttnArgs) == 80u, "QsaAttnArgs size mismatch");

// Fused Q/gate split, (1+w) QK RMSNorm, partial RoPE (64/256), and paged BF16 KV cache append.
// Grid: (tokens, 18, 1), Block: (256, 1, 1).
__global__ void qsa_qk_norm_rope_cache(QsaPrepArgs a) {
    __shared__ float smem[256];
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

    if (h_blk < kQsaQHeads) {
        uint32_t h = h_blk;
        uint64_t qg_base = (static_cast<uint64_t>(t) * kQsaQHeads + h) * (2u * kQsaHeadDim);
        float qv = __bfloat162float(a.q_and_gate[qg_base + d]);
        a.gate_out[(static_cast<uint64_t>(t) * kQsaQHeads + h) * kQsaHeadDim + d] =
            a.q_and_gate[qg_base + kQsaHeadDim + d];

        float sum_sq = block_reduce_sum_256(qv * qv, red);
        float inv_rms = rsqrtf(sum_sq * (1.0f / static_cast<float>(kQsaHeadDim)) + 1e-6f);
        float qn = __bfloat162float(__float2bfloat16(qv * inv_rms * (1.0f + __bfloat162float(a.q_norm_w[d]))));
        smem[d] = qn;
        __syncthreads();

        float out_v = qn;
        if (d < kQsaRopeHalf) {
            float c = a.rope_cos[static_cast<uint64_t>(p) * kQsaRopeHalf + d];
            float s = a.rope_sin[static_cast<uint64_t>(p) * kQsaRopeHalf + d];
            out_v = qn * c - smem[d + kQsaRopeHalf] * s;
        } else if (d < kQsaRopeDim) {
            uint32_t idx = d - kQsaRopeHalf;
            float c = a.rope_cos[static_cast<uint64_t>(p) * kQsaRopeHalf + idx];
            float s = a.rope_sin[static_cast<uint64_t>(p) * kQsaRopeHalf + idx];
            out_v = qn * c + smem[idx] * s;
        }
        a.q_out[(static_cast<uint64_t>(t) * kQsaQHeads + h) * kQsaHeadDim + d] = __float2bfloat16(out_v);
    } else {
        uint32_t kh = h_blk - kQsaQHeads;
        uint64_t kv_in_off = (static_cast<uint64_t>(t) * kQsaKvHeads + kh) * kQsaHeadDim + d;
        float kv = __bfloat162float(a.k_in[kv_in_off]);
        __nv_bfloat16 vv = a.v_in[kv_in_off];

        float sum_sq = block_reduce_sum_256(kv * kv, red);
        float inv_rms = rsqrtf(sum_sq * (1.0f / static_cast<float>(kQsaHeadDim)) + 1e-6f);
        float kn = __bfloat162float(__float2bfloat16(kv * inv_rms * (1.0f + __bfloat162float(a.k_norm_w[d]))));
        smem[d] = kn;
        __syncthreads();

        float out_k = kn;
        if (d < kQsaRopeHalf) {
            float c = a.rope_cos[static_cast<uint64_t>(p) * kQsaRopeHalf + d];
            float s = a.rope_sin[static_cast<uint64_t>(p) * kQsaRopeHalf + d];
            out_k = kn * c - smem[d + kQsaRopeHalf] * s;
        } else if (d < kQsaRopeDim) {
            uint32_t idx = d - kQsaRopeHalf;
            float c = a.rope_cos[static_cast<uint64_t>(p) * kQsaRopeHalf + idx];
            float s = a.rope_sin[static_cast<uint64_t>(p) * kQsaRopeHalf + idx];
            out_k = kn * c + smem[idx] * s;
        }

        if (a.slot[0] > 0) {
            uint64_t page = static_cast<uint64_t>(p) >> 4u;
            uint64_t off = static_cast<uint64_t>(p) & 15u;
            uint64_t page_base = (page * a.num_qsa_layers + a.qsa_layer_idx) * 2ULL;
            uint64_t k_dst = (((page_base + 0ULL) * kQsaPageTokens + off) * kQsaKvHeads + kh) * kQsaHeadDim + d;
            uint64_t v_dst = (((page_base + 1ULL) * kQsaPageTokens + off) * kQsaKvHeads + kh) * kQsaHeadDim + d;
            a.kv_cache[k_dst] = __float2bfloat16(out_k);
            a.kv_cache[v_dst] = vv;
        }
    }
}

// Update QSA compressed 4-token key groups (mean -> k_layernorm -> partial RoPE at group start) and tail.
// Grid: (1, 1, 1), Block: (128, 1, 1).
// Uses a 4-warp parallel group fast path (1 warp = 1 full 128-dim group, 0 barriers, bit-exact with
// `dflash_commit_qsa_idx_all`) whenever contiguous 4-aligned groups are present.
__global__ void qsa_indexer_update_k(QsaIdxUpdateArgs a) {
    __shared__ float smem[128];
    __shared__ float red[4];
    __shared__ uint32_t s_contig_ok;
    uint32_t d = threadIdx.x;
    int32_t sl = a.slot[0];
    if (sl <= 0) {
        return;
    }

    uint8_t* slot_base = a.rec_state + static_cast<uint64_t>(sl) * a.rec_slot_stride;
    __nv_bfloat16* comp_k = reinterpret_cast<__nv_bfloat16*>(slot_base + a.off_idx_comp_k) +
                            static_cast<uint64_t>(a.qsa_layer_idx) * a.max_comp_groups * kQsaIdxDim;
    __nv_bfloat16* tail_k = reinterpret_cast<__nv_bfloat16*>(slot_base + a.off_idx_tail_k) +
                            static_cast<uint64_t>(a.qsa_layer_idx) * kQsaCompressRatio * kQsaIdxDim;

    float k_norm_w = 1.0f + __bfloat162float(a.k_norm_w[d]);
    float tail[4];
    int32_t pos0 = a.position[0];
#pragma unroll
    for (uint32_t i = 0u; i < 4u; ++i) {
        tail[i] = (pos0 > 0) ? __bfloat162float(tail_k[i * kQsaIdxDim + d]) : 0.0f;
    }

    auto process_scalar_token = [&](uint32_t t) {
        int32_t p = a.position[t];
        if (p < 0) {
            return;
        }
        uint32_t slot_in_grp = static_cast<uint32_t>(p) & 3u;
        float raw_k = __bfloat162float(a.idx_qk[static_cast<uint64_t>(t) * 640u + 512u + d]);
        tail[slot_in_grp] = raw_k;

        if (slot_in_grp == 3u) {
            uint32_t g = static_cast<uint32_t>(p) >> 2u;
            if (g < a.max_comp_groups) {
                float mean_k = __bfloat162float(__float2bfloat16(0.25f * (tail[0] + tail[1] + tail[2] + tail[3])));
                float sum_sq = block_reduce_sum_128(mean_k * mean_k, red);
                float inv_rms = rsqrtf(sum_sq * (1.0f / static_cast<float>(kQsaIdxDim)) + 1e-6f);
                float kn = __bfloat162float(__float2bfloat16(mean_k * inv_rms * k_norm_w));
                smem[d] = kn;
                __syncthreads();

                uint32_t p_start = g * kQsaCompressRatio;
                float out_k = kn;
                if (d < kQsaRopeHalf) {
                    float c = a.rope_cos[static_cast<uint64_t>(p_start) * kQsaRopeHalf + d];
                    float s = a.rope_sin[static_cast<uint64_t>(p_start) * kQsaRopeHalf + d];
                    out_k = kn * c - smem[d + kQsaRopeHalf] * s;
                } else if (d < kQsaRopeDim) {
                    uint32_t idx = d - kQsaRopeHalf;
                    float c = a.rope_cos[static_cast<uint64_t>(p_start) * kQsaRopeHalf + idx];
                    float s = a.rope_sin[static_cast<uint64_t>(p_start) * kQsaRopeHalf + idx];
                    out_k = kn * c + smem[idx] * s;
                }
                comp_k[static_cast<uint64_t>(g) * kQsaIdxDim + d] = __float2bfloat16(out_k);
                __syncthreads();
            }
        }
    };

    // Process any leading tokens before a 4-aligned non-negative position.
    uint32_t t = 0u;
    while (t < a.tokens) {
        int32_t p = a.position[t];
        if (p >= 0 && (static_cast<uint32_t>(p) & 3u) == 0u) {
            break;
        }
        process_scalar_token(t);
        ++t;
    }

    // Fast path: 4 warps process 4 full 4-token groups in parallel (zero intra-group barriers).
    uint32_t rem_toks = a.tokens - t;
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
                    const __nv_bfloat16* r0 = a.idx_qk + static_cast<uint64_t>(tb + 0u) * 640u + 512u;
                    const __nv_bfloat16* r1 = a.idx_qk + static_cast<uint64_t>(tb + 1u) * 640u + 512u;
                    const __nv_bfloat16* r2 = a.idx_qk + static_cast<uint64_t>(tb + 2u) * 640u + 512u;
                    const __nv_bfloat16* r3 = a.idx_qk + static_cast<uint64_t>(tb + 3u) * 640u + 512u;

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
                    float c = a.rope_cos[static_cast<uint64_t>(p_start) * kQsaRopeHalf + lane];
                    float s = a.rope_sin[static_cast<uint64_t>(p_start) * kQsaRopeHalf + lane];
                    float out0 = kn0 * c - kn1 * s;
                    float out1 = kn1 * c + kn0 * s;

                    __nv_bfloat16* dst_g = comp_k + static_cast<uint64_t>(g) * kQsaIdxDim;
                    dst_g[0u + lane] = __float2bfloat16(out0);
                    dst_g[32u + lane] = __float2bfloat16(out1);
                    dst_g[64u + lane] = __float2bfloat16(kn2);
                    dst_g[96u + lane] = __float2bfloat16(kn3);
                }
            }

            // Refresh `tail[0..3]` to the last fast group's raw keys for exact `tail_k` state parity.
            uint32_t tb_last = t + fast_toks - 4u;
#pragma unroll
            for (uint32_t i = 0u; i < 4u; ++i) {
                tail[i] = __bfloat162float(a.idx_qk[static_cast<uint64_t>(tb_last + i) * 640u + 512u + d]);
            }
            t += fast_toks;
            __syncthreads();
        }
    }

    for (; t < a.tokens; ++t) {
        process_scalar_token(t);
    }

    if (a.commit_state != 0u) {
#pragma unroll
        for (uint32_t i = 0u; i < 4u; ++i) {
            tail_k[i * kQsaIdxDim + d] = __float2bfloat16(tail[i]);
        }
    }
}

// Score compressed key groups and select deterministic top-512 groups via fused 11-11-10 radix select.
// Grid: (tokens, 1, 1), Block: (256, 1, 1).
// Uses quarter-warp scoring (8 lanes x 2 uint4 = 128 dims -> 32 groups/wave, 3-step SHFL),
// 2-stage software-pipelined LDG.128 across iterations, and warp-aggregated `__match_any_sync` histogram.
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
    int32_t sl = a.slot[0];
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

    // Zero 2048-bin Pass-1 histogram while warps 0..3 normalize + partial-RoPE all 4 Q heads in parallel.
#pragma unroll
    for (uint32_t i = tid; i < 2048u; i += 256u) {
        s_hist[i] = 0u;
    }

    if (warp_id < kQsaIdxHeads) {
        uint32_t h = warp_id;
        const __nv_bfloat16* qp = a.idx_qk + static_cast<uint64_t>(t) * 640u + h * kQsaIdxDim;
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

        float c = a.rope_cos[static_cast<uint64_t>(p) * kQsaRopeHalf + lane];
        float s = a.rope_sin[static_cast<uint64_t>(p) * kQsaRopeHalf + lane];
        float out0 = qn0 * c - qn1 * s;
        float out1 = qn1 * c + qn0 * s;

        s_q_bf16[h][0u + lane] = __float2bfloat16(out0);
        s_q_bf16[h][32u + lane] = __float2bfloat16(out1);
        s_q_bf16[h][64u + lane] = __float2bfloat16(qn2);
        s_q_bf16[h][96u + lane] = __float2bfloat16(qn3);
    }
    __syncthreads();

    // Step 2: Quarter-warp scoring (8 lanes x 2 uint4 = 128 dims -> 32 groups/wave),
    // 2-stage software-pipelined across loop iterations with warp-aggregated Pass-1 histogram.
    uint32_t qw_id = tid >> 3u; // 0..31 quarter-warps per block
    uint32_t ql = tid & 7u;     // 0..7 lane within quarter-warp (16 dims/lane = 2 uint4)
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

    const __nv_bfloat16* comp_k = reinterpret_cast<const __nv_bfloat16*>(
                                      a.rec_state + static_cast<uint64_t>(sl) * a.rec_slot_stride + a.off_idx_comp_k) +
                                  static_cast<uint64_t>(a.qsa_layer_idx) * a.max_comp_groups * kQsaIdxDim;
    float* sc_row = a.scores_ws + static_cast<uint64_t>(t) * a.max_comp_groups;

    uint32_t n_full32 = complete_groups & ~31u;
    if (n_full32 > 0u) {
        const __nv_bfloat16* kp = comp_k + static_cast<uint64_t>(qw_id) * kQsaIdxDim + d_off;
        uint4 cur_lo = *reinterpret_cast<const uint4*>(kp);
        uint4 cur_hi = *reinterpret_cast<const uint4*>(kp + 8u);

        for (uint32_t base = 0u; base < n_full32; base += 32u) {
            uint4 nxt_lo = make_uint4(0u, 0u, 0u, 0u);
            uint4 nxt_hi = make_uint4(0u, 0u, 0u, 0u);
            if (base + 32u < n_full32) {
                const __nv_bfloat16* kp_nxt = kp + 32u * kQsaIdxDim;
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

            kp += 32u * kQsaIdxDim;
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
            const __nv_bfloat16* kp = comp_k + static_cast<uint64_t>(g) * kQsaIdxDim + d_off;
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

    // Step 3: Pass 1 (bits 31..21) parallel bucket selection over live 2048-bin histogram.
    radix_find_bucket_256(s_hist, 2048u, kQsaGroupBudget, s_warp_buf, &s_found_b, &s_found_c, &s_rem_k);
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
    for (uint32_t i = tid; i < 2048u; i += 256u) {
        s_hist[i] = 0u;
    }
    __syncthreads();

    // Single vectorized `float4` scan of `sc_row`: emit `top11 > b1` (or `== b1` if exact), collect `top11 == b1`
    // candidates into SMEM (when c1 <= 2048), and build Pass-2 histogram (bits 20..10).
    bool aligned_sc = ((reinterpret_cast<uintptr_t>(sc_row) & 15u) == 0u);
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
        // Pass 2 (bits 20..10) bucket selection.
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

        if (c1 <= kQsaRadixCandCap) {
            // Fast SMEM path: Pass 2 emit + Pass 3 histogram over <= 2048 candidates (0 global reads!).
            uint32_t n_cand = s_cand_cnt;
            for (uint32_t i = tid; i < n_cand; i += 256u) {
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
                radix_find_bucket_256(s_hist, 1024u, rem2, s_warp_buf, &s_found_b, &s_found_c, &s_rem_k);
                uint32_t b3 = s_found_b;
                uint32_t c3 = s_found_c;
                uint32_t rem3 = s_rem_k;
                thresh = pref2 | b3;

                for (uint32_t i = tid; i < n_cand; i += 256u) {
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
            // Global fallback when > 2048 groups share the same 11-bit prefix (e.g. massive ties).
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

    // Parallel 256-thread exact ascending tie-break for `key == thresh` when genuine boundary ties exist.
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

    // Deterministic ascending bitonic sort of s_dst[0..511].
    // Intra-warp sub-stages (j <= 16) touch only [warp*64 .. warp*64+63], cutting block barriers from 45 to 15.
#pragma unroll 1
    for (uint32_t k = 2u; k <= kQsaGroupBudget; k <<= 1u) {
#pragma unroll 1
        for (uint32_t j = k >> 1u; j > 0u; j >>= 1u) {
            uint32_t i = ((tid & ~(j - 1u)) << 1u) | (tid & (j - 1u));
            uint32_t ixj = i | j;
            int32_t a_v = s_dst[i];
            int32_t b_v = s_dst[ixj];
            bool asc = ((i & k) == 0u);
            if ((a_v > b_v) == asc) {
                s_dst[i] = b_v;
                s_dst[ixj] = a_v;
            }
            if (j >= 32u) {
                __syncthreads();
            } else {
                __syncwarp();
            }
        }
        if (k >= 32u && k < kQsaGroupBudget) {
            __syncthreads();
        }
    }

    // Coalesced write of sorted top-512 groups.
    int32_t* dst = a.topk_groups + static_cast<uint64_t>(t) * kQsaGroupBudget;
    dst[tid] = s_dst[tid];
    dst[tid + 256u] = s_dst[tid + 256u];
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

    if (a.slot[0] > 0) {
        constexpr uint64_t kTokStride = static_cast<uint64_t>(kQsaKvHeads) * kQsaHeadDim;     // 512 BF16s = 1 KiB
        constexpr uint64_t kVPageOffset = static_cast<uint64_t>(kQsaPageTokens) * kTokStride; // 8192 BF16s = 16 KiB
        uint32_t lane_off = lane * 8u;

        // Loop-invariant layer+head+lane base pointer and per-page stride (V is always kp + kVPageOffset).
        const __nv_bfloat16* kv_layer_base = a.kv_cache +
                                             static_cast<uint64_t>(a.qsa_layer_idx) * (2ULL * kVPageOffset) +
                                             static_cast<uint64_t>(kh) * kQsaHeadDim + lane_off;
        uint64_t page_stride = static_cast<uint64_t>(a.num_qsa_layers) * (2ULL * kVPageOffset);

        auto group_k_ptr = [&](uint32_t g) -> const __nv_bfloat16* {
            return kv_layer_base + (static_cast<uint64_t>(g >> 2u)) * page_stride +
                   (static_cast<uint64_t>(g & 3u) << 11u);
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
                const __nv_bfloat16* k_p = kv_layer_base + page * page_stride + off * kTokStride;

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
