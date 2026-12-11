#include "qwen4_moe_common.h"

#include <cuda_bf16.h>
#include <math.h>
#include <stdint.h>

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
__global__ void qsa_indexer_update_k(QsaIdxUpdateArgs a) {
    __shared__ float smem[128];
    __shared__ float red[4];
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

    for (uint32_t t = 0u; t < a.tokens; ++t) {
        int32_t p = a.position[t];
        if (p < 0) {
            continue;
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
    }

    if (a.commit_state != 0u) {
#pragma unroll
        for (uint32_t i = 0u; i < 4u; ++i) {
            tail_k[i * kQsaIdxDim + d] = __float2bfloat16(tail[i]);
        }
    }
}

// Score compressed key groups and select deterministic top-512 groups via 4-pass 256-bin radix select.
// Grid: (tokens, 1, 1), Block: (256, 1, 1).
__global__ void qsa_indexer_score_topk(QsaIdxScoreArgs a) {
    __shared__ float s_q[kQsaIdxHeads][kQsaIdxDim];
    __shared__ float s_tmp[128];
    __shared__ float s_red[4];
    __shared__ uint32_t s_hist[256];
    __shared__ uint32_t s_prefix;
    __shared__ uint32_t s_rem_k;
    __shared__ uint32_t s_write_cnt;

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

    // Step 1: Normalize + partial RoPE Q_idx[t, 0..3, 128] into shared memory.
    for (uint32_t h = 0u; h < kQsaIdxHeads; ++h) {
        if (tid < kQsaIdxDim) {
            float qv = __bfloat162float(a.idx_qk[static_cast<uint64_t>(t) * 640u + h * kQsaIdxDim + tid]);
            float w = 1.0f + __bfloat162float(a.q_norm_w[tid]);
            float sq = warp_reduce_sum(qv * qv);
            if ((tid & 31u) == 0u) {
                s_red[tid >> 5u] = sq;
            }
            s_tmp[tid] = qv;
            s_q[h][tid] = w;
        }
        __syncthreads();
        if (tid < kQsaIdxDim) {
            float sum_sq = s_red[0] + s_red[1] + s_red[2] + s_red[3];
            float inv_rms = rsqrtf(sum_sq * (1.0f / static_cast<float>(kQsaIdxDim)) + 1e-6f);
            float qn = __bfloat162float(__float2bfloat16(s_tmp[tid] * inv_rms * s_q[h][tid]));
            s_tmp[tid] = qn;
        }
        __syncthreads();
        if (tid < kQsaIdxDim) {
            float qn = s_tmp[tid];
            float out_q = qn;
            if (tid < kQsaRopeHalf) {
                float c = a.rope_cos[static_cast<uint64_t>(p) * kQsaRopeHalf + tid];
                float s = a.rope_sin[static_cast<uint64_t>(p) * kQsaRopeHalf + tid];
                out_q = qn * c - s_tmp[tid + kQsaRopeHalf] * s;
            } else if (tid < kQsaRopeDim) {
                uint32_t idx = tid - kQsaRopeHalf;
                float c = a.rope_cos[static_cast<uint64_t>(p) * kQsaRopeHalf + idx];
                float s = a.rope_sin[static_cast<uint64_t>(p) * kQsaRopeHalf + idx];
                out_q = qn * c + s_tmp[idx] * s;
            }
            s_q[h][tid] = __bfloat162float(__float2bfloat16(out_q));
        }
        __syncthreads();
    }

    // Step 2: Score every complete group `g in 0..complete_groups-1` (1 warp per group, 4 dims/lane).
    const __nv_bfloat16* comp_k = reinterpret_cast<const __nv_bfloat16*>(
                                      a.rec_state + static_cast<uint64_t>(sl) * a.rec_slot_stride + a.off_idx_comp_k) +
                                  static_cast<uint64_t>(a.qsa_layer_idx) * a.max_comp_groups * kQsaIdxDim;
    float* sc_row = a.scores_ws + static_cast<uint64_t>(t) * a.max_comp_groups;

    uint32_t warp_id = tid >> 5u;
    uint32_t lane = tid & 31u;
    constexpr float kInvSqrt128 = 0.08838834764831845f;

    for (uint32_t g = warp_id; g < complete_groups; g += 8u) {
        const __nv_bfloat16* kp = comp_k + static_cast<uint64_t>(g) * kQsaIdxDim;
        float k0 = __bfloat162float(kp[lane * 4u + 0u]);
        float k1 = __bfloat162float(kp[lane * 4u + 1u]);
        float k2 = __bfloat162float(kp[lane * 4u + 2u]);
        float k3 = __bfloat162float(kp[lane * 4u + 3u]);

        float total = 0.0f;
#pragma unroll
        for (uint32_t h = 0u; h < kQsaIdxHeads; ++h) {
            float dot = s_q[h][lane * 4u + 0u] * k0 + s_q[h][lane * 4u + 1u] * k1 + s_q[h][lane * 4u + 2u] * k2 +
                        s_q[h][lane * 4u + 3u] * k3;
            dot = warp_reduce_sum(dot);
            if (lane == 0u && dot > 0.0f) {
                total += dot;
            }
        }
        if (lane == 0u) {
            sc_row[g] = total * kInvSqrt128;
        }
    }
    __syncthreads();

    // Step 3: 4-pass 8-bit radix selection to find exact 512th largest sortable u32 key.
    if (tid == 0u) {
        s_prefix = 0u;
        s_rem_k = kQsaGroupBudget;
    }
    __syncthreads();

    for (int shift = 24; shift >= 0; shift -= 8) {
        s_hist[tid] = 0u;
        __syncthreads();
        uint32_t mask = (shift == 24) ? 0u : (0xFFFFFFFFu << (shift + 8));
        uint32_t pref = s_prefix;
        for (uint32_t g = tid; g < complete_groups; g += 256u) {
            uint32_t key = float_to_sortable_u32(sc_row[g]);
            if ((key & mask) == pref) {
                uint32_t bucket = (key >> shift) & 0xFFu;
                atomicAdd(&s_hist[bucket], 1u);
            }
        }
        __syncthreads();
        if (tid == 0u) {
            uint32_t rem = s_rem_k;
            for (int b = 255; b >= 0; --b) {
                uint32_t c = s_hist[b];
                if (rem <= c) {
                    s_prefix = pref | (static_cast<uint32_t>(b) << shift);
                    s_rem_k = rem;
                    break;
                }
                rem -= c;
            }
        }
        __syncthreads();
    }

    // Step 4: Emit all `key > thresh`, then tie-break `key == thresh` in ascending group index order.
    uint32_t thresh = s_prefix;
    int32_t* dst = a.topk_groups + static_cast<uint64_t>(t) * kQsaGroupBudget;
    if (tid == 0u) {
        s_write_cnt = 0u;
        a.topk_counts[t] = static_cast<int32_t>(kQsaGroupBudget);
    }
    __syncthreads();

    for (uint32_t g = tid; g < complete_groups; g += 256u) {
        uint32_t key = float_to_sortable_u32(sc_row[g]);
        if (key > thresh) {
            uint32_t pos = atomicAdd(&s_write_cnt, 1u);
            if (pos < kQsaGroupBudget) {
                dst[pos] = static_cast<int32_t>(g);
            }
        }
    }
    __syncthreads();

    if (tid == 0u) {
        uint32_t wpos = s_write_cnt;
        for (uint32_t g = 0u; g < complete_groups && wpos < kQsaGroupBudget; ++g) {
            if (float_to_sortable_u32(sc_row[g]) == thresh) {
                dst[wpos++] = static_cast<int32_t>(g);
            }
        }
    }
}

// Online-softmax GQA sparse/dense causal attention + sigmoid output gating.
// Grid: (tokens, 16, 1), Block: (256, 1, 1) -> 8 warps, each lane owns 8 dims (256/32).
__global__ void qsa_sparse_gqa_attn_and_gate(QsaAttnArgs a) {
    __shared__ float s_m[8];
    __shared__ float s_l[8];
    __shared__ float s_acc[8][256];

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
    uint32_t total_kv = 0u;
    uint32_t complete_tokens = (static_cast<uint32_t>(q_pos + 1) & ~3u);
    if (topk_cnt == 0) {
        total_kv = static_cast<uint32_t>(q_pos + 1);
    } else {
        total_kv = static_cast<uint32_t>(topk_cnt) * kQsaCompressRatio + (static_cast<uint32_t>(q_pos + 1) & 3u);
    }

    constexpr float kScale = 0.0625f; // 1 / sqrt(256)
    const __nv_bfloat16* q_ptr = a.q_in + (static_cast<uint64_t>(t) * kQsaQHeads + h) * kQsaHeadDim + lane * 8u;
    uint4 q_raw = *reinterpret_cast<const uint4*>(q_ptr);
    const __nv_bfloat16* q_bf = reinterpret_cast<const __nv_bfloat16*>(&q_raw);
    float q_reg[8];
    float acc[8];
#pragma unroll
    for (uint32_t i = 0u; i < 8u; ++i) {
        q_reg[i] = __bfloat162float(q_bf[i]) * kScale;
        acc[i] = 0.0f;
    }

    float m_w = -1e30f;
    float l_w = 0.0f;
    const int32_t* grp_ptr = a.topk_groups + static_cast<uint64_t>(t) * kQsaGroupBudget;

    if (a.slot[0] > 0) {
        for (uint32_t idx = warp; idx < total_kv; idx += 8u) {
            uint32_t k_pos = idx;
            if (topk_cnt > 0) {
                uint32_t sparse_lim = static_cast<uint32_t>(topk_cnt) * kQsaCompressRatio;
                if (idx < sparse_lim) {
                    int32_t g = grp_ptr[idx >> 2u];
                    if (g < 0) {
                        continue;
                    }
                    k_pos = static_cast<uint32_t>(g) * kQsaCompressRatio + (idx & 3u);
                } else {
                    k_pos = complete_tokens + (idx - sparse_lim);
                }
            }
            if (k_pos >= a.max_context) {
                continue;
            }

            uint64_t page = static_cast<uint64_t>(k_pos) >> 4u;
            uint64_t off = static_cast<uint64_t>(k_pos) & 15u;
            uint64_t page_base = (page * a.num_qsa_layers + a.qsa_layer_idx) * 2ULL;
            uint64_t k_off = (((page_base + 0ULL) * kQsaPageTokens + off) * kQsaKvHeads + kh) * kQsaHeadDim + lane * 8u;
            uint64_t v_off = (((page_base + 1ULL) * kQsaPageTokens + off) * kQsaKvHeads + kh) * kQsaHeadDim + lane * 8u;

            uint4 k_raw = *reinterpret_cast<const uint4*>(a.kv_cache + k_off);
            const __nv_bfloat16* k_bf = reinterpret_cast<const __nv_bfloat16*>(&k_raw);
            float dot = 0.0f;
#pragma unroll
            for (uint32_t i = 0u; i < 8u; ++i) {
                dot += q_reg[i] * __bfloat162float(k_bf[i]);
            }
            dot = warp_reduce_sum(dot);
            float score = __shfl_sync(0xFFFFFFFFu, dot, 0);

            float new_m = fmaxf(m_w, score);
            float exp_old = (l_w > 0.0f) ? expf(m_w - new_m) : 0.0f;
            float exp_cur = expf(score - new_m);
            l_w = l_w * exp_old + exp_cur;
            m_w = new_m;

            uint4 v_raw = *reinterpret_cast<const uint4*>(a.kv_cache + v_off);
            const __nv_bfloat16* v_bf = reinterpret_cast<const __nv_bfloat16*>(&v_raw);
#pragma unroll
            for (uint32_t i = 0u; i < 8u; ++i) {
                acc[i] = acc[i] * exp_old + exp_cur * __bfloat162float(v_bf[i]);
            }
        }
    }

    if (lane == 0u) {
        s_m[warp] = m_w;
        s_l[warp] = l_w;
    }
#pragma unroll
    for (uint32_t i = 0u; i < 8u; ++i) {
        s_acc[warp][lane * 8u + i] = acc[i];
    }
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
