#include "qwen4_moe_common.h"

#include <cuda_bf16.h>
#include <math.h>
#include <stdint.h>

namespace {

constexpr uint32_t kDflashBlock = 8u;
constexpr uint32_t kDflashPredRows = 7u;
constexpr uint32_t kDflashQHeads = 16u;
constexpr uint32_t kDflashKvHeads = 2u;
constexpr uint32_t kDflashHeadDim = 128u;
constexpr uint32_t kDflashRopeHalf = 64u;
constexpr uint32_t kDflashRingSlots = 2064u; // 2048 sliding window + 16 slack
constexpr uint32_t kDflashWindow = 2048u;
constexpr uint32_t kDflashConvGroups = 128u; // 2048 / 16
constexpr uint32_t kDflashConvGroupSize = 16u;
constexpr uint32_t kDflashTopK = 16u;
constexpr uint32_t kDflashSelRank = 256u;
constexpr uint32_t kDflashVocab = 248320u;
constexpr uint32_t kDflashNumTaps = 5u;
constexpr uint32_t kDflashTapWidth = kDflashNumTaps * QWEN4_HIDDEN_SIZE; // 10240

// Target constants for rollback/commit replay kernels.
constexpr uint32_t kGdnConvDim = 8192u;
constexpr uint32_t kGdnVHeads = 32u;
constexpr uint32_t kGdnHeadDim = 128u;
constexpr uint32_t kGdnStateFloatsPerLayer = kGdnVHeads * kGdnHeadDim * kGdnHeadDim; // 524,288 floats
constexpr uint32_t kGdnConvElemsPerLayer = 3u * kGdnConvDim;                         // 24,576 bf16
constexpr uint32_t kQsaIdxDim = 128u;
constexpr uint32_t kQsaRopeDim = 64u;
constexpr uint32_t kQsaRopeHalf = 32u;
constexpr uint32_t kQsaCompressRatio = 4u;

__device__ __forceinline__ float sigmoid_dev(float x) {
    return 1.0f / (1.0f + expf(-x));
}

__device__ __forceinline__ float softplus_dev(float x) {
    return (x > 20.0f) ? x : log1pf(expf(x));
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

// Offset into `draft_kv_ring` inside `rec_state` slot: [5 layers, 2 (K/V), 2064 ring_slots, 2 kv_heads, 128 head_dim].
__device__ __forceinline__ uint64_t draft_kv_offset(uint32_t layer, uint32_t is_v, uint32_t ring_slot, uint32_t kh,
                                                    uint32_t d) {
    return ((((static_cast<uint64_t>(layer) * 2ULL + is_v) * kDflashRingSlots + ring_slot) * kDflashKvHeads + kh) *
            kDflashHeadDim) +
           d;
}

} // namespace

extern "C" {

// Packed launch struct for `dflash_block_qk_norm_rope` (80 B).
struct DflashQkNormArgs {
    const __nv_bfloat16* q_in;     // [8, 16, 128]
    const __nv_bfloat16* k_in;     // [8, 2, 128]
    const __nv_bfloat16* q_norm_w; // [128] (standard `w` RMSNorm, use_gemma_norm=false)
    const __nv_bfloat16* k_norm_w; // [128]
    const float* rope_cos;         // [max_context, 64]
    const float* rope_sin;         // [max_context, 64]
    const int32_t* position;       // [8]
    __nv_bfloat16* q_out;          // [8, 16, 128]
    __nv_bfloat16* k_out;          // [8, 2, 128]
    uint32_t tokens;               // 8
    uint32_t max_context;
};
static_assert(sizeof(DflashQkNormArgs) == 80u, "DflashQkNormArgs size mismatch");

// Packed launch struct for `dflash_sliding_gqa_attn` (88 B).
struct DflashAttnArgs {
    const __nv_bfloat16* q_in;    // [8, 16, 128]
    const __nv_bfloat16* block_k; // [8, 2, 128]
    const __nv_bfloat16* block_v; // [8, 2, 128]
    const int32_t* position;      // [8]
    const int32_t* slot;          // [1]
    const uint8_t* rec_state;     // per_seq state base
    __nv_bfloat16* attn_out;      // [8, 16, 128]
    uint64_t rec_slot_stride;
    uint64_t off_dflash_kv;
    uint32_t draft_layer;
    uint32_t tokens;
    uint64_t pad;
};
static_assert(sizeof(DflashAttnArgs) == 88u, "DflashAttnArgs size mismatch");

// Packed launch struct for `dflash_ctx_kv_store` (104 B).
struct DflashCtxKvArgs {
    const __nv_bfloat16* k_in;     // [max_rows, 2, 128]
    const __nv_bfloat16* v_in;     // [max_rows, 2, 128]
    const __nv_bfloat16* k_norm_w; // [128]
    const float* rope_cos;         // [max_context, 64]
    const float* rope_sin;         // [max_context, 64]
    const int32_t* position;       // [max_rows]
    const int32_t* slot;           // [1]
    const int32_t* limit_ptr;      // optional [1] device count (`accepted_count`); nullptr => use `static_tokens`
    uint8_t* rec_state;            // per_seq state base
    uint64_t rec_slot_stride;
    uint64_t off_dflash_kv;
    uint32_t draft_layer;
    uint32_t static_tokens;
    uint32_t max_context;
    uint32_t pad;
};
static_assert(sizeof(DflashCtxKvArgs) == 104u, "DflashCtxKvArgs size mismatch");

// Packed launch struct for `dflash_selector_walk` (64 B).
struct DflashSelectArgs {
    const int64_t* cand_ids;       // [7, 16]
    const float* cand_unary;       // [7, 16]
    const __nv_bfloat16* hidden_r; // [7, 256]
    const __nv_bfloat16* pred_cb;  // [248320, 256]
    const __nv_bfloat16* succ_cb;  // [248320, 256]
    const int64_t* input_tokens;   // [8] (anchor at index 0)
    int64_t* spec_tokens;          // [8] output: [anchor, d1..d7]
    uint64_t pad;
};
static_assert(sizeof(DflashSelectArgs) == 64u, "DflashSelectArgs size mismatch");

// Packed launch struct for `dflash_commit_ple` (72 B).
struct DflashCommitPleArgs {
    const int64_t* spec_tokens;       // [8]
    const __nv_bfloat16* ple_gv_norm; // [8, 8192]
    const int32_t* position;          // [8]
    const int32_t* slot;              // [1]
    const int32_t* accepted_count;    // [1] in 1..8
    uint8_t* rec_state;               // per_seq state base
    uint64_t rec_slot_stride;
    uint64_t off_ple_conv;
    uint64_t off_ple_ngram;
};
static_assert(sizeof(DflashCommitPleArgs) == 72u, "DflashCommitPleArgs size mismatch");

// Packed launch struct for `dflash_commit_gdn_conv_all` (64 B).
struct DflashCommitGdnConvArgs {
    const __nv_bfloat16* qkv_all;  // [num_gdn_layers, 8, 8192]
    const int32_t* position;       // [8]
    const int32_t* slot;           // [1]
    const int32_t* accepted_count; // [1]
    uint8_t* rec_state;            // per_seq state base
    uint64_t rec_slot_stride;
    uint64_t off_gdn_conv;
    uint32_t num_gdn_layers;
    uint32_t pad;
};
static_assert(sizeof(DflashCommitGdnConvArgs) == 64u, "DflashCommitGdnConvArgs size mismatch");

// Packed launch struct for `dflash_commit_gdn_ssm_all` (96 B).
struct DflashCommitGdnSsmArgs {
    const __nv_bfloat16* qkv_conv_all; // [num_gdn_layers, 8, 8192]
    const __nv_bfloat16* a_all;        // [num_gdn_layers, 8, 32]
    const __nv_bfloat16* b_all;        // [num_gdn_layers, 8, 32]
    const __nv_bfloat16* a_log_all;    // [num_gdn_layers, 32]
    const __nv_bfloat16* dt_bias_all;  // [num_gdn_layers, 32]
    const int32_t* position;           // [8]
    const int32_t* slot;               // [1]
    const int32_t* accepted_count;     // [1]
    uint8_t* rec_state;                // per_seq state base
    uint64_t rec_slot_stride;
    uint64_t off_gdn_ssm;
    uint32_t num_gdn_layers;
    uint32_t pad;
};
static_assert(sizeof(DflashCommitGdnSsmArgs) == 96u, "DflashCommitGdnSsmArgs size mismatch");

// Packed launch struct for `dflash_commit_qsa_idx_all` (96 B).
struct DflashCommitQsaArgs {
    const __nv_bfloat16* idx_qk_all; // [num_qsa_layers, 8, 640]
    const __nv_bfloat16* k_norm_all; // [num_qsa_layers, 128]
    const float* rope_cos;           // [max_context, 32]
    const float* rope_sin;           // [max_context, 32]
    const int32_t* position;         // [8]
    const int32_t* slot;             // [1]
    const int32_t* accepted_count;   // [1]
    uint8_t* rec_state;              // per_seq state base
    uint64_t rec_slot_stride;
    uint64_t off_qsa_idx;
    uint64_t off_qsa_tail;
    uint32_t num_qsa_layers;
    uint32_t max_comp_groups;
};
static_assert(sizeof(DflashCommitQsaArgs) == 96u, "DflashCommitQsaArgs size mismatch");

// Embed 8-token draft block: row 0 = anchor `input_tokens[0]`, rows 1..7 = `mask_token_id` (248077).
// Grid: (64, 1, 1), Block: (256, 1, 1).
__global__ void dflash_embed_block(const int64_t* __restrict__ input_tokens, const __nv_bfloat16* __restrict__ embed_w,
                                   __nv_bfloat16* __restrict__ draft_h, uint32_t mask_token_id) {
    uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    constexpr uint32_t kTotal = kDflashBlock * QWEN4_HIDDEN_SIZE;
    if (idx >= kTotal) {
        return;
    }
    uint32_t row = idx / QWEN4_HIDDEN_SIZE;
    uint32_t d = idx % QWEN4_HIDDEN_SIZE;
    int64_t tok = (row == 0u) ? input_tokens[0] : static_cast<int64_t>(mask_token_id);
    if (tok < 0 || tok >= static_cast<int64_t>(kDflashVocab)) {
        tok = 0;
    }
    draft_h[idx] = embed_w[static_cast<uint64_t>(tok) * QWEN4_HIDDEN_SIZE + d];
}

// Copy rows `0..tokens-1` of `x_mixed [T, 2048]` into `taps_out [T, 10240]` at tap slot `tap_idx` (0..4).
__global__ void dflash_capture_tap(const __nv_bfloat16* __restrict__ x_mixed, __nv_bfloat16* __restrict__ taps_out,
                                   uint32_t tap_idx, uint32_t tokens) {
    uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t total = tokens * QWEN4_HIDDEN_SIZE;
    if (idx >= total) {
        return;
    }
    uint32_t t = idx / QWEN4_HIDDEN_SIZE;
    uint32_t d = idx % QWEN4_HIDDEN_SIZE;
    taps_out[static_cast<uint64_t>(t) * kDflashTapWidth + static_cast<uint64_t>(tap_idx) * QWEN4_HIDDEN_SIZE + d] =
        x_mixed[idx];
}

// Standard `w` RMSNorm (`use_gemma_norm = false`, `eps = 1e-6`) on [tokens, 2048].
// Grid: (tokens, 1, 1), Block: (256, 1, 1).
__global__ void dflash_rmsnorm(const __nv_bfloat16* __restrict__ x, const __nv_bfloat16* __restrict__ weight,
                               __nv_bfloat16* __restrict__ out, uint32_t tokens) {
    __shared__ float smem[8];
    uint32_t t = blockIdx.x;
    if (t >= tokens) {
        return;
    }
    uint32_t tid = threadIdx.x;
    const __nv_bfloat16* xr = x + static_cast<uint64_t>(t) * QWEN4_HIDDEN_SIZE;
    __nv_bfloat16* orow = out + static_cast<uint64_t>(t) * QWEN4_HIDDEN_SIZE;

    float vals[8];
    float sq = 0.0f;
#pragma unroll
    for (uint32_t i = 0u; i < 8u; ++i) {
        uint32_t d = tid + i * 256u;
        float v = __bfloat162float(xr[d]);
        vals[i] = v;
        sq += v * v;
    }
    float inv_rms = rsqrtf(block_reduce_sum_256(sq, smem) * (1.0f / static_cast<float>(QWEN4_HIDDEN_SIZE)) + 1e-6f);
#pragma unroll
    for (uint32_t i = 0u; i < 8u; ++i) {
        uint32_t d = tid + i * 256u;
        orow[d] = __float2bfloat16(vals[i] * inv_rms * __bfloat162float(weight[d]));
    }
}

// Fused `residual += x; out = rmsnorm(residual, weight)` (standard `w`, BF16 residual add).
// Grid: (tokens, 1, 1), Block: (256, 1, 1).
__global__ void dflash_add_rmsnorm(const __nv_bfloat16* __restrict__ x, __nv_bfloat16* __restrict__ residual,
                                   const __nv_bfloat16* __restrict__ weight, __nv_bfloat16* __restrict__ out,
                                   uint32_t tokens) {
    __shared__ float smem[8];
    uint32_t t = blockIdx.x;
    if (t >= tokens) {
        return;
    }
    uint32_t tid = threadIdx.x;
    const __nv_bfloat16* xr = x + static_cast<uint64_t>(t) * QWEN4_HIDDEN_SIZE;
    __nv_bfloat16* rr = residual + static_cast<uint64_t>(t) * QWEN4_HIDDEN_SIZE;
    __nv_bfloat16* orow = out + static_cast<uint64_t>(t) * QWEN4_HIDDEN_SIZE;

    float vals[8];
    float sq = 0.0f;
#pragma unroll
    for (uint32_t i = 0u; i < 8u; ++i) {
        uint32_t d = tid + i * 256u;
        float r_new = __bfloat162float(__float2bfloat16(__bfloat162float(rr[d]) + __bfloat162float(xr[d])));
        rr[d] = __float2bfloat16(r_new);
        vals[i] = r_new;
        sq += r_new * r_new;
    }
    float inv_rms = rsqrtf(block_reduce_sum_256(sq, smem) * (1.0f / static_cast<float>(QWEN4_HIDDEN_SIZE)) + 1e-6f);
#pragma unroll
    for (uint32_t i = 0u; i < 8u; ++i) {
        uint32_t d = tid + i * 256u;
        orow[d] = __float2bfloat16(vals[i] * inv_rms * __bfloat162float(weight[d]));
    }
}

// DFlash2 two-tap grouped dynamic conv (exact BF16 rounding order matching `DFlashGroupedConv`).
// `delta`: [tokens, 2 sides, 2 taps, 128 groups] (stride 512), `base`: [2, 2, 2048].
// Grid: (8, 1, 1), Block: (256, 1, 1) -> 1 thread per channel in 0..2047.
__global__ void dflash_grouped_conv(__nv_bfloat16* __restrict__ x, const __nv_bfloat16* __restrict__ delta,
                                    const __nv_bfloat16* __restrict__ base_kernel, uint32_t tokens, uint32_t side) {
    uint32_t ch = blockIdx.x * blockDim.x + threadIdx.x;
    if (ch >= QWEN4_HIDDEN_SIZE) {
        return;
    }
    uint32_t g = ch / kDflashConvGroupSize;
    float b0 = __bfloat162float(base_kernel[(side * 2u + 0u) * QWEN4_HIDDEN_SIZE + ch]);
    float b1 = __bfloat162float(base_kernel[(side * 2u + 1u) * QWEN4_HIDDEN_SIZE + ch]);
    __nv_bfloat16 prev = __float2bfloat16(0.0f);
    for (uint32_t t = 0u; t < tokens; ++t) {
        __nv_bfloat16 xt = x[static_cast<uint64_t>(t) * QWEN4_HIDDEN_SIZE + ch];
        const __nv_bfloat16* dl = delta + static_cast<uint64_t>(t) * 512u + side * (2u * kDflashConvGroups);
        __nv_bfloat16 c0 = __float2bfloat16(b0 + __bfloat162float(dl[g]));
        __nv_bfloat16 c1 = __float2bfloat16(b1 + __bfloat162float(dl[kDflashConvGroups + g]));
        __nv_bfloat16 t0 = __float2bfloat16(__bfloat162float(c0) * __bfloat162float(xt));
        __nv_bfloat16 t1 = __float2bfloat16(__bfloat162float(c1) * __bfloat162float(prev));
        if ((t & 7u) == 0u) {
            t1 = __float2bfloat16(0.0f);
        }
        x[static_cast<uint64_t>(t) * QWEN4_HIDDEN_SIZE + ch] =
            __float2bfloat16(__bfloat162float(t0) + __bfloat162float(t1));
        prev = xt;
    }
}

// Block Q/K standard `w` RMSNorm + full 128-dim NeoX RoPE for the 8-token draft block.
// Grid: (8, 18, 1), Block: (128, 1, 1).
__global__ void dflash_block_qk_norm_rope(DflashQkNormArgs a) {
    __shared__ float smem[128];
    __shared__ float red[4];
    uint32_t t = blockIdx.x;
    uint32_t h_blk = blockIdx.y;
    uint32_t d = threadIdx.x;
    if (t >= a.tokens || h_blk >= (kDflashQHeads + kDflashKvHeads)) {
        return;
    }

    int32_t p = a.position[t];
    if (p < 0) {
        p = 0;
    }
    if (static_cast<uint32_t>(p) >= a.max_context) {
        p = static_cast<int32_t>(a.max_context - 1u);
    }

    const bool is_q = (h_blk < kDflashQHeads);
    uint32_t h = is_q ? h_blk : (h_blk - kDflashQHeads);
    uint64_t off = is_q ? ((static_cast<uint64_t>(t) * kDflashQHeads + h) * kDflashHeadDim + d)
                        : ((static_cast<uint64_t>(t) * kDflashKvHeads + h) * kDflashHeadDim + d);
    float val = __bfloat162float(is_q ? a.q_in[off] : a.k_in[off]);
    float sum_sq = block_reduce_sum_128(val * val, red);
    float inv_rms = rsqrtf(sum_sq * (1.0f / static_cast<float>(kDflashHeadDim)) + 1e-6f);
    float w = __bfloat162float(is_q ? a.q_norm_w[d] : a.k_norm_w[d]);
    float vn = __bfloat162float(__float2bfloat16(val * inv_rms * w));
    smem[d] = vn;
    __syncthreads();

    float out_v;
    if (d < kDflashRopeHalf) {
        float c = a.rope_cos[static_cast<uint64_t>(p) * kDflashRopeHalf + d];
        float s = a.rope_sin[static_cast<uint64_t>(p) * kDflashRopeHalf + d];
        out_v = vn * c - smem[d + kDflashRopeHalf] * s;
    } else {
        uint32_t idx = d - kDflashRopeHalf;
        float c = a.rope_cos[static_cast<uint64_t>(p) * kDflashRopeHalf + idx];
        float s = a.rope_sin[static_cast<uint64_t>(p) * kDflashRopeHalf + idx];
        out_v = vn * c + smem[idx] * s;
    }

    if (is_q) {
        a.q_out[off] = __float2bfloat16(out_v);
    } else {
        a.k_out[off] = __float2bfloat16(out_v);
    }
}

// Causal sliding-window 2048 GQA (`16 Q / 2 KV`, `head_dim=128`) over `[draft_kv_ring, block_kv]`.
// Grid: (8, 16, 1), Block: (256, 1, 1) -> 8 warps, each lane owns 4 dims (128/32).
__global__ void dflash_sliding_gqa_attn(DflashAttnArgs a) {
    __shared__ float s_m[8];
    __shared__ float s_l[8];
    __shared__ float s_acc[8][128];

    uint32_t t = blockIdx.x;
    uint32_t h = blockIdx.y;
    uint32_t tid = threadIdx.x;
    if (t >= a.tokens || h >= kDflashQHeads) {
        return;
    }

    uint32_t warp = tid >> 5u;
    uint32_t lane = tid & 31u;
    uint32_t kh = h >> 3u;

    int32_t base_pos = a.position[0];
    int32_t q_pos = a.position[t];
    if (base_pos < 0) {
        base_pos = 0;
    }
    if (q_pos < base_pos) {
        q_pos = base_pos;
    }
    int32_t win_start = q_pos - static_cast<int32_t>(kDflashWindow - 1u);
    if (win_start < 0) {
        win_start = 0;
    }
    uint32_t total_kv = static_cast<uint32_t>(q_pos - win_start + 1);

    constexpr float kScale = 0.08838834764831845f; // 1 / sqrt(128)
    const __nv_bfloat16* q_ptr = a.q_in + (static_cast<uint64_t>(t) * kDflashQHeads + h) * kDflashHeadDim + lane * 4u;
    float q_reg[4];
    float acc[4];
#pragma unroll
    for (uint32_t i = 0u; i < 4u; ++i) {
        q_reg[i] = __bfloat162float(q_ptr[i]) * kScale;
        acc[i] = 0.0f;
    }

    int32_t sl = a.slot[0];
    const __nv_bfloat16* kv_ring =
        (sl > 0) ? reinterpret_cast<const __nv_bfloat16*>(a.rec_state + static_cast<uint64_t>(sl) * a.rec_slot_stride +
                                                          a.off_dflash_kv)
                 : nullptr;

    float m_w = -1e30f;
    float l_w = 0.0f;

    for (uint32_t idx = warp; idx < total_kv; idx += 8u) {
        int32_t k_pos = win_start + static_cast<int32_t>(idx);
        const __nv_bfloat16* k_ptr;
        const __nv_bfloat16* v_ptr;
        if (k_pos < base_pos) {
            if (kv_ring == nullptr) {
                continue;
            }
            uint32_t rslot = static_cast<uint32_t>(k_pos) % kDflashRingSlots;
            k_ptr = kv_ring + draft_kv_offset(a.draft_layer, 0u, rslot, kh, lane * 4u);
            v_ptr = kv_ring + draft_kv_offset(a.draft_layer, 1u, rslot, kh, lane * 4u);
        } else {
            uint32_t b_row = static_cast<uint32_t>(k_pos - base_pos);
            if (b_row >= a.tokens) {
                continue;
            }
            uint64_t boff = (static_cast<uint64_t>(b_row) * kDflashKvHeads + kh) * kDflashHeadDim + lane * 4u;
            k_ptr = a.block_k + boff;
            v_ptr = a.block_v + boff;
        }

        float dot = 0.0f;
#pragma unroll
        for (uint32_t i = 0u; i < 4u; ++i) {
            dot += q_reg[i] * __bfloat162float(k_ptr[i]);
        }
        dot = warp_reduce_sum(dot);
        float score = __shfl_sync(0xFFFFFFFFu, dot, 0);

        float new_m = fmaxf(m_w, score);
        float exp_old = (l_w > 0.0f) ? expf(m_w - new_m) : 0.0f;
        float exp_cur = expf(score - new_m);
        l_w = l_w * exp_old + exp_cur;
        m_w = new_m;

#pragma unroll
        for (uint32_t i = 0u; i < 4u; ++i) {
            acc[i] = acc[i] * exp_old + exp_cur * __bfloat162float(v_ptr[i]);
        }
    }

    if (lane == 0u) {
        s_m[warp] = m_w;
        s_l[warp] = l_w;
    }
#pragma unroll
    for (uint32_t i = 0u; i < 4u; ++i) {
        s_acc[warp][lane * 4u + i] = acc[i];
    }
    __syncthreads();

    if (tid < kDflashHeadDim) {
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
        a.attn_out[(static_cast<uint64_t>(t) * kDflashQHeads + h) * kDflashHeadDim + tid] = __float2bfloat16(attn_v);
    }
}

// Materialize target context K/V rows (`0..limit-1`) into `draft_kv_ring` with standard `k_norm` + 128-dim RoPE.
// Grid: (max_rows, 2, 1), Block: (128, 1, 1). Null-slot (`slot <= 0`) immutable!
__global__ void dflash_ctx_kv_store(DflashCtxKvArgs a) {
    __shared__ float smem[128];
    __shared__ float red[4];
    uint32_t t = blockIdx.x;
    uint32_t kh = blockIdx.y;
    uint32_t d = threadIdx.x;

    int32_t sl = a.slot[0];
    if (sl <= 0 || kh >= kDflashKvHeads) {
        return;
    }
    uint32_t lim = a.static_tokens;
    if (a.limit_ptr != nullptr) {
        int32_t nacc = a.limit_ptr[0];
        if (nacc < 1) {
            nacc = 1;
        }
        if (static_cast<uint32_t>(nacc) > a.static_tokens) {
            nacc = static_cast<int32_t>(a.static_tokens);
        }
        lim = static_cast<uint32_t>(nacc);
    }
    if (t >= lim) {
        return;
    }

    int32_t p = a.position[t];
    if (p < 0 || static_cast<uint32_t>(p) >= a.max_context) {
        return;
    }

    uint64_t in_off = (static_cast<uint64_t>(t) * kDflashKvHeads + kh) * kDflashHeadDim + d;
    float kv = __bfloat162float(a.k_in[in_off]);
    __nv_bfloat16 vv = a.v_in[in_off];

    float sum_sq = block_reduce_sum_128(kv * kv, red);
    float inv_rms = rsqrtf(sum_sq * (1.0f / static_cast<float>(kDflashHeadDim)) + 1e-6f);
    float kn = __bfloat162float(__float2bfloat16(kv * inv_rms * __bfloat162float(a.k_norm_w[d])));
    smem[d] = kn;
    __syncthreads();

    float out_k;
    if (d < kDflashRopeHalf) {
        float c = a.rope_cos[static_cast<uint64_t>(p) * kDflashRopeHalf + d];
        float s = a.rope_sin[static_cast<uint64_t>(p) * kDflashRopeHalf + d];
        out_k = kn * c - smem[d + kDflashRopeHalf] * s;
    } else {
        uint32_t idx = d - kDflashRopeHalf;
        float c = a.rope_cos[static_cast<uint64_t>(p) * kDflashRopeHalf + idx];
        float s = a.rope_sin[static_cast<uint64_t>(p) * kDflashRopeHalf + idx];
        out_k = kn * c + smem[idx] * s;
    }

    __nv_bfloat16* kv_ring =
        reinterpret_cast<__nv_bfloat16*>(a.rec_state + static_cast<uint64_t>(sl) * a.rec_slot_stride + a.off_dflash_kv);
    uint32_t rslot = static_cast<uint32_t>(p) % kDflashRingSlots;
    kv_ring[draft_kv_offset(a.draft_layer, 0u, rslot, kh, d)] = __float2bfloat16(out_k);
    kv_ring[draft_kv_offset(a.draft_layer, 1u, rslot, kh, d)] = vv;
}

// Copy draft rows 1..7 ([8, 2048] -> [7, 2048]) for lm_head and candidate selector.
// Grid: (56, 1, 1), Block: (256, 1, 1).
__global__ void dflash_slice_pred_rows(const __nv_bfloat16* __restrict__ src, __nv_bfloat16* __restrict__ dst) {
    uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    constexpr uint32_t kTotal = kDflashPredRows * QWEN4_HIDDEN_SIZE;
    if (idx >= kTotal) {
        return;
    }
    dst[idx] = src[QWEN4_HIDDEN_SIZE + idx];
}

// Deterministic top-16 extraction over `draft_logits [7, 248320]` FP32.
// Grid: (7, 1, 1), Block: (128, 1, 1) -> 16 KiB SMEM, 0B stack / 0 spills!
__global__ void dflash_logits_topk16(const float* __restrict__ logits, int64_t* __restrict__ cand_ids,
                                     float* __restrict__ cand_vals) {
    __shared__ float s_lval[128][kDflashTopK];
    __shared__ int32_t s_lid[128][kDflashTopK];
    __shared__ float s_val[128];
    __shared__ int32_t s_id[128];

    uint32_t row = blockIdx.x;
    uint32_t tid = threadIdx.x;
    if (row >= kDflashPredRows) {
        return;
    }

    const float* lrow = logits + static_cast<uint64_t>(row) * kDflashVocab;

#pragma unroll
    for (uint32_t k = 0u; k < kDflashTopK; ++k) {
        s_lval[tid][k] = -1e38f;
        s_lid[tid][k] = -1;
    }
    float thresh = -1e38f;

    for (uint32_t v = tid; v < kDflashVocab; v += 128u) {
        float x = lrow[v];
        if (x > thresh) {
            uint32_t pos = kDflashTopK - 1u;
            while (pos > 0u && x > s_lval[tid][pos - 1u]) {
                s_lval[tid][pos] = s_lval[tid][pos - 1u];
                s_lid[tid][pos] = s_lid[tid][pos - 1u];
                pos -= 1u;
            }
            s_lval[tid][pos] = x;
            s_lid[tid][pos] = static_cast<int32_t>(v);
            thresh = s_lval[tid][kDflashTopK - 1u];
        }
    }

    uint32_t cursor = 0u;
    for (uint32_t out_k = 0u; out_k < kDflashTopK; ++out_k) {
        s_val[tid] = (cursor < kDflashTopK) ? s_lval[tid][cursor] : -1e38f;
        s_id[tid] = (cursor < kDflashTopK) ? s_lid[tid][cursor] : -1;
        __syncthreads();

        for (uint32_t stride = 64u; stride > 0u; stride >>= 1u) {
            if (tid < stride) {
                float va = s_val[tid];
                int32_t ia = s_id[tid];
                float vb = s_val[tid + stride];
                int32_t ib = s_id[tid + stride];
                if (vb > va || (vb == va && ib >= 0 && (ia < 0 || ib < ia))) {
                    s_val[tid] = vb;
                    s_id[tid] = ib;
                }
            }
            __syncthreads();
        }

        int32_t winner_id = s_id[0];
        float winner_val = s_val[0];
        if (tid == 0u) {
            cand_ids[static_cast<uint64_t>(row) * kDflashTopK + out_k] = static_cast<int64_t>(winner_id);
            cand_vals[static_cast<uint64_t>(row) * kDflashTopK + out_k] = winner_val;
        }
        if (cursor < kDflashTopK && s_lid[tid][cursor] == winner_id) {
            cursor += 1u;
        }
        __syncthreads();
    }
}

// Rank-256 bilinear CandidateSelector greedy 7-step walk (`DFlash2DraftModel.candidate_selector`).
// Grid: (1, 1, 1), Block: (256, 1, 1) -> 1 thread per rank dimension r in 0..255.
__global__ void dflash_selector_walk(DflashSelectArgs a) {
    __shared__ float s_red[8];
    __shared__ float s_score[kDflashTopK];
    __shared__ int64_t s_prev_tok;

    uint32_t r = threadIdx.x;
    if (r == 0u) {
        int64_t anchor = a.input_tokens[0];
        if (anchor < 0 || anchor >= static_cast<int64_t>(kDflashVocab)) {
            anchor = 0;
        }
        s_prev_tok = anchor;
        a.spec_tokens[0] = anchor;
    }
    __syncthreads();

    for (uint32_t l = 0u; l < kDflashPredRows; ++l) {
        int64_t prev_tok = s_prev_tok;
        float pr = __bfloat162float(a.pred_cb[static_cast<uint64_t>(prev_tok) * kDflashSelRank + r]);
        float hr = __bfloat162float(a.hidden_r[static_cast<uint64_t>(l) * kDflashSelRank + r]);
        float ph = __bfloat162float(__float2bfloat16(pr * hr));

        for (uint32_t c = 0u; c < kDflashTopK; ++c) {
            int64_t cid = a.cand_ids[static_cast<uint64_t>(l) * kDflashTopK + c];
            if (cid < 0 || cid >= static_cast<int64_t>(kDflashVocab)) {
                cid = 0;
            }
            float sc = __bfloat162float(a.succ_cb[static_cast<uint64_t>(cid) * kDflashSelRank + r]);
            float dot = block_reduce_sum_256(ph * sc, s_red);
            if (r == 0u) {
                s_score[c] =
                    a.cand_unary[static_cast<uint64_t>(l) * kDflashTopK + c] + __bfloat162float(__float2bfloat16(dot));
            }
        }
        __syncthreads();

        if (r == 0u) {
            uint32_t best = 0u;
            for (uint32_t c = 1u; c < kDflashTopK; ++c) {
                if (s_score[c] > s_score[best]) {
                    best = c;
                }
            }
            int64_t chosen = a.cand_ids[static_cast<uint64_t>(l) * kDflashTopK + best];
            if (chosen < 0 || chosen >= static_cast<int64_t>(kDflashVocab)) {
                chosen = 0;
            }
            a.spec_tokens[1u + l] = chosen;
            s_prev_tok = chosen;
        }
        __syncthreads();
    }
}

// Argmax over 8 target verify logits rows [8, 248320] -> `verify_pred [8]`.
// Grid: (8, 1, 1), Block: (256, 1, 1).
__global__ void dflash_verify_argmax(const float* __restrict__ verify_logits, int64_t* __restrict__ verify_pred) {
    __shared__ float s_val[256];
    __shared__ int32_t s_id[256];
    uint32_t row = blockIdx.x;
    uint32_t tid = threadIdx.x;
    if (row >= kDflashBlock) {
        return;
    }

    const float* lrow = verify_logits + static_cast<uint64_t>(row) * kDflashVocab;
    float best_v = -1e38f;
    int32_t best_i = 0;
    for (uint32_t v = tid; v < kDflashVocab; v += 256u) {
        float x = lrow[v];
        if (x > best_v) {
            best_v = x;
            best_i = static_cast<int32_t>(v);
        }
    }
    s_val[tid] = best_v;
    s_id[tid] = best_i;
    __syncthreads();

    for (uint32_t stride = 128u; stride > 0u; stride >>= 1u) {
        if (tid < stride) {
            float va = s_val[tid];
            int32_t ia = s_id[tid];
            float vb = s_val[tid + stride];
            int32_t ib = s_id[tid + stride];
            if (vb > va || (vb == va && ib < ia)) {
                s_val[tid] = vb;
                s_id[tid] = ib;
            }
        }
        __syncthreads();
    }
    if (tid == 0u) {
        verify_pred[row] = static_cast<int64_t>(s_id[0]);
    }
}

// Greedy prefix accept (`nacc` in 1..8) + copy row-0 target logits to `out_logits [1, 248320]`.
// Grid: (ceil_div(248320, 256), 1, 1), Block: (256, 1, 1).
__global__ void dflash_finalize_accept(const int64_t* __restrict__ spec_tokens, const int64_t* __restrict__ verify_pred,
                                       const float* __restrict__ verify_logits, int64_t* __restrict__ output_tokens,
                                       int32_t* __restrict__ accepted_count, float* __restrict__ out_logits) {
    uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < kDflashVocab) {
        out_logits[idx] = verify_logits[idx];
    }
    if (idx == 0u) {
        int32_t nacc = 1;
        output_tokens[0] = verify_pred[0];
        for (uint32_t i = 0u; i < kDflashPredRows; ++i) {
            if (verify_pred[i] == spec_tokens[i + 1u]) {
                output_tokens[i + 1u] = verify_pred[i + 1u];
                nacc = static_cast<int32_t>(i + 2u);
            } else {
                break;
            }
        }
        for (uint32_t i = static_cast<uint32_t>(nacc); i < kDflashBlock; ++i) {
            output_tokens[i] = 0;
        }
        accepted_count[0] = nacc;
    }
}

// Copy [8, width] BF16 per-layer staging slice during speculative target verify.
// Grid: (ceil_div(8 * width, 256), 1, 1), Block: (256, 1, 1).
__global__ void dflash_stage_layer_bf16(const __nv_bfloat16* __restrict__ src, __nv_bfloat16* __restrict__ dst_all,
                                        uint32_t layer_idx, uint32_t row_width) {
    uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t total = kDflashBlock * row_width;
    if (idx >= total) {
        return;
    }
    dst_all[static_cast<uint64_t>(layer_idx) * total + idx] = src[idx];
}

// Commit exact `nacc` tokens of PLE n-gram history (`prev[0..1]`) and dilated conv ring (`ring[0..8]`).
// Grid: (32, 1, 1), Block: (256, 1, 1). Null-slot (`slot <= 0`) immutable!
__global__ void dflash_commit_ple(DflashCommitPleArgs a) {
    uint32_t ch = blockIdx.x * blockDim.x + threadIdx.x;
    if (ch >= QWEN4_HC_HIDDEN) {
        return;
    }
    int32_t sl = a.slot[0];
    if (sl <= 0) {
        return;
    }
    int32_t nacc = a.accepted_count[0];
    if (nacc < 1) {
        nacc = 1;
    }
    if (nacc > static_cast<int32_t>(kDflashBlock)) {
        nacc = static_cast<int32_t>(kDflashBlock);
    }
    int32_t pos0 = a.position[0];

    // Commit PLE n-gram 2-token history (thread 0, zero stack array).
    if (ch == 0u) {
        int64_t* prev =
            reinterpret_cast<int64_t*>(a.rec_state + static_cast<uint64_t>(sl) * a.rec_slot_stride + a.off_ple_ngram);
        int64_t h0 = (pos0 == 0) ? QWEN4_EOS_TOKEN_ID : prev[0];
        int64_t h1 = (pos0 == 0) ? QWEN4_EOS_TOKEN_ID : prev[1];
        for (int32_t t = 0; t < nacc; ++t) {
            h0 = h1;
            h1 = a.spec_tokens[t];
        }
        prev[0] = h0;
        prev[1] = h1;
    }

    // Commit PLE dilated conv ring [9, 8192].
    __nv_bfloat16* st =
        reinterpret_cast<__nv_bfloat16*>(a.rec_state + static_cast<uint64_t>(sl) * a.rec_slot_stride + a.off_ple_conv);
    __nv_bfloat16 ring[9];
#pragma unroll
    for (uint32_t k = 0u; k < 9u; ++k) {
        ring[k] = (pos0 > 0) ? st[static_cast<uint64_t>(k) * QWEN4_HC_HIDDEN + ch] : __float2bfloat16(0.0f);
    }
    for (int32_t t = 0; t < nacc; ++t) {
#pragma unroll
        for (uint32_t k = 0u; k < 8u; ++k) {
            ring[k] = ring[k + 1u];
        }
        ring[8] = a.ple_gv_norm[static_cast<uint64_t>(t) * QWEN4_HC_HIDDEN + ch];
    }
#pragma unroll
    for (uint32_t k = 0u; k < 9u; ++k) {
        st[static_cast<uint64_t>(k) * QWEN4_HC_HIDDEN + ch] = ring[k];
    }
}

// Commit exact `nacc` tokens of GDN conv1d state across all 30 GDN layers in ONE launch!
// Grid: (num_gdn_layers, 32, 1), Block: (256, 1, 1). Null-slot immutable!
__global__ void dflash_commit_gdn_conv_all(DflashCommitGdnConvArgs a) {
    uint32_t gdn_l = blockIdx.x;
    uint32_t ch = blockIdx.y * blockDim.x + threadIdx.x;
    if (gdn_l >= a.num_gdn_layers || ch >= kGdnConvDim) {
        return;
    }
    int32_t sl = a.slot[0];
    if (sl <= 0) {
        return;
    }
    int32_t nacc = a.accepted_count[0];
    if (nacc < 1) {
        nacc = 1;
    }
    if (nacc > static_cast<int32_t>(kDflashBlock)) {
        nacc = static_cast<int32_t>(kDflashBlock);
    }
    int32_t pos0 = a.position[0];

    __nv_bfloat16* st =
        reinterpret_cast<__nv_bfloat16*>(a.rec_state + static_cast<uint64_t>(sl) * a.rec_slot_stride + a.off_gdn_conv) +
        static_cast<uint64_t>(gdn_l) * kGdnConvElemsPerLayer;
    __nv_bfloat16 h0 = (pos0 > 0) ? st[0u * kGdnConvDim + ch] : __float2bfloat16(0.0f);
    __nv_bfloat16 h1 = (pos0 > 0) ? st[1u * kGdnConvDim + ch] : __float2bfloat16(0.0f);
    __nv_bfloat16 h2 = (pos0 > 0) ? st[2u * kGdnConvDim + ch] : __float2bfloat16(0.0f);

    const __nv_bfloat16* qkv = a.qkv_all + static_cast<uint64_t>(gdn_l) * kDflashBlock * kGdnConvDim;
    for (int32_t t = 0; t < nacc; ++t) {
        h0 = h1;
        h1 = h2;
        h2 = qkv[static_cast<uint64_t>(t) * kGdnConvDim + ch];
    }
    st[0u * kGdnConvDim + ch] = h0;
    st[1u * kGdnConvDim + ch] = h1;
    st[2u * kGdnConvDim + ch] = h2;
}

// Commit exact `nacc` tokens of GDN FP32 SSM state across all 30 GDN layers in ONE launch!
// Grid: (num_gdn_layers, 32, 1), Block: (512, 1, 1). Exact bit-for-bit match with `gdn_recurrence_f32`!
__global__ void dflash_commit_gdn_ssm_all(DflashCommitGdnSsmArgs a) {
    uint32_t gdn_l = blockIdx.x;
    uint32_t hv = blockIdx.y;
    if (gdn_l >= a.num_gdn_layers || hv >= kGdnVHeads) {
        return;
    }
    int32_t sl = a.slot[0];
    if (sl <= 0) {
        return;
    }
    int32_t nacc = a.accepted_count[0];
    if (nacc < 1) {
        nacc = 1;
    }
    if (nacc > static_cast<int32_t>(kDflashBlock)) {
        nacc = static_cast<int32_t>(kDflashBlock);
    }

    uint32_t hk = hv >> 1u;
    uint32_t tid = threadIdx.x;
    uint32_t k_slice = tid >> 7u;
    uint32_t v_idx = tid & 127u;
    uint32_t k_base = k_slice * 32u;

    __shared__ float s_k[128];
    __shared__ float s_v[128];
    __shared__ float s_delta[128];
    __shared__ float s_part[4][128];
    __shared__ float s_decay;
    __shared__ float s_beta;

    float neg_exp_a_log = -expf(__bfloat162float(a.a_log_all[static_cast<uint64_t>(gdn_l) * kGdnVHeads + hv]));
    float dt_b = __bfloat162float(a.dt_bias_all[static_cast<uint64_t>(gdn_l) * kGdnVHeads + hv]);
    int32_t pos0 = a.position[0];

    float* state_head =
        reinterpret_cast<float*>(a.rec_state + static_cast<uint64_t>(sl) * a.rec_slot_stride + a.off_gdn_ssm) +
        static_cast<uint64_t>(gdn_l) * kGdnStateFloatsPerLayer +
        static_cast<uint64_t>(hv) * (kGdnHeadDim * kGdnHeadDim);

    float st[32];
    if (pos0 > 0) {
#pragma unroll
        for (uint32_t i = 0u; i < 32u; ++i) {
            st[i] = state_head[(k_base + i) * kGdnHeadDim + v_idx];
        }
    } else {
#pragma unroll
        for (uint32_t i = 0u; i < 32u; ++i) {
            st[i] = 0.0f;
        }
    }
    __syncthreads();

    const __nv_bfloat16* qkv_conv = a.qkv_conv_all + static_cast<uint64_t>(gdn_l) * kDflashBlock * kGdnConvDim;
    const __nv_bfloat16* a_in = a.a_all + static_cast<uint64_t>(gdn_l) * kDflashBlock * kGdnVHeads;
    const __nv_bfloat16* b_in = a.b_all + static_cast<uint64_t>(gdn_l) * kDflashBlock * kGdnVHeads;

    for (int32_t t = 0; t < nacc; ++t) {
        if (k_slice == 0u) {
            const __nv_bfloat16* row = qkv_conv + static_cast<uint64_t>(t) * kGdnConvDim;
            float kv = __bfloat162float(row[2048u + hk * kGdnHeadDim + v_idx]);
            float vv = __bfloat162float(row[4096u + hv * kGdnHeadDim + v_idx]);
            s_k[v_idx] = kv;
            s_v[v_idx] = vv;
            float k_sq = warp_reduce_sum(kv * kv);
            uint32_t warp = v_idx >> 5u;
            if ((v_idx & 31u) == 0u) {
                s_part[1][warp] = k_sq;
            }
        }
        if (tid == 0u) {
            float a_val = __bfloat162float(a_in[static_cast<uint64_t>(t) * kGdnVHeads + hv]);
            float b_val = __bfloat162float(b_in[static_cast<uint64_t>(t) * kGdnVHeads + hv]);
            float g = neg_exp_a_log * softplus_dev(a_val + dt_b);
            s_decay = expf(g);
            s_beta = sigmoid_dev(b_val);
        }
        __syncthreads();

        if (k_slice == 0u) {
            float k_norm_sq = s_part[1][0] + s_part[1][1] + s_part[1][2] + s_part[1][3];
            s_k[v_idx] = s_k[v_idx] * rsqrtf(k_norm_sq + 1e-6f);
        }
        __syncthreads();

        float dec = s_decay;
        float p_kv = 0.0f;
#pragma unroll
        for (uint32_t i = 0u; i < 32u; ++i) {
            st[i] *= dec;
            p_kv += st[i] * s_k[k_base + i];
        }
        s_part[k_slice][v_idx] = p_kv;
        __syncthreads();

        if (k_slice == 0u) {
            float kv_mem = s_part[0][v_idx] + s_part[1][v_idx] + s_part[2][v_idx] + s_part[3][v_idx];
            s_delta[v_idx] = (s_v[v_idx] - kv_mem) * s_beta;
        }
        __syncthreads();

        float dv = s_delta[v_idx];
#pragma unroll
        for (uint32_t i = 0u; i < 32u; ++i) {
            st[i] += s_k[k_base + i] * dv;
        }
        __syncthreads();
    }

#pragma unroll
    for (uint32_t i = 0u; i < 32u; ++i) {
        state_head[(k_base + i) * kGdnHeadDim + v_idx] = st[i];
    }
}

// Commit exact `nacc` tokens of QSA indexer tail & compressed 4-token key groups across all QSA layers!
// Grid: (num_qsa_layers, 1, 1), Block: (128, 1, 1). Null-slot immutable!
__global__ void dflash_commit_qsa_idx_all(DflashCommitQsaArgs a) {
    __shared__ float smem[128];
    __shared__ float red[4];
    uint32_t ql = blockIdx.x;
    uint32_t d = threadIdx.x;
    if (ql >= a.num_qsa_layers) {
        return;
    }
    int32_t sl = a.slot[0];
    if (sl <= 0) {
        return;
    }
    int32_t nacc = a.accepted_count[0];
    if (nacc < 1) {
        nacc = 1;
    }
    if (nacc > static_cast<int32_t>(kDflashBlock)) {
        nacc = static_cast<int32_t>(kDflashBlock);
    }

    uint8_t* slot_base = a.rec_state + static_cast<uint64_t>(sl) * a.rec_slot_stride;
    __nv_bfloat16* comp_k = reinterpret_cast<__nv_bfloat16*>(slot_base + a.off_qsa_idx) +
                            static_cast<uint64_t>(ql) * a.max_comp_groups * kQsaIdxDim;
    __nv_bfloat16* tail_k = reinterpret_cast<__nv_bfloat16*>(slot_base + a.off_qsa_tail) +
                            static_cast<uint64_t>(ql) * kQsaCompressRatio * kQsaIdxDim;

    int32_t pos0 = a.position[0];
    float tail[kQsaCompressRatio];
#pragma unroll
    for (uint32_t j = 0u; j < kQsaCompressRatio; ++j) {
        tail[j] = (pos0 > 0) ? __bfloat162float(tail_k[j * kQsaIdxDim + d]) : 0.0f;
    }

    float k_norm_w = 1.0f + __bfloat162float(a.k_norm_all[static_cast<uint64_t>(ql) * kQsaIdxDim + d]);
    const __nv_bfloat16* idx_qk = a.idx_qk_all + static_cast<uint64_t>(ql) * kDflashBlock * 640u;

    for (int32_t t = 0; t < nacc; ++t) {
        int32_t p = a.position[t];
        if (p < 0) {
            continue;
        }
        uint32_t slot_in_grp = static_cast<uint32_t>(p) & 3u;
        float kv = __bfloat162float(idx_qk[static_cast<uint64_t>(t) * 640u + 512u + d]);
        tail[slot_in_grp] = kv;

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

#pragma unroll
    for (uint32_t j = 0u; j < kQsaCompressRatio; ++j) {
        tail_k[j * kQsaIdxDim + d] = __float2bfloat16(tail[j]);
    }
}

} // extern "C"
