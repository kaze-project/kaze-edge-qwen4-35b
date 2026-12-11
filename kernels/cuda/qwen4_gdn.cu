#include "qwen4_moe_common.h"

#include <cuda_bf16.h>
#include <math.h>
#include <stdint.h>

namespace {

constexpr uint32_t kGdnConvDim = 8192u;
constexpr uint32_t kGdnKHeads = 16u;
constexpr uint32_t kGdnVHeads = 32u;
constexpr uint32_t kGdnHeadDim = 128u;
constexpr uint32_t kGdnStateFloatsPerLayer = kGdnVHeads * kGdnHeadDim * kGdnHeadDim; // 524,288 floats = 2 MiB
constexpr uint32_t kGdnConvElemsPerLayer = 3u * kGdnConvDim;                         // 24,576 bf16 = 48 KiB

__device__ __forceinline__ float silu_dev(float x) {
    return x / (1.0f + expf(-x));
}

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

} // namespace

extern "C" {

// Packed launch struct for `gdn_conv1d_silu` (80 B).
struct GdnConvArgs {
    const __nv_bfloat16* qkv_in; // [tokens, 8192]
    const __nv_bfloat16* conv_w; // [8192, 4]
    const int32_t* position;     // [tokens]
    const int32_t* slot;         // [1]
    uint8_t* rec_state;          // per_seq state base
    __nv_bfloat16* qkv_out;      // [tokens, 8192]
    uint64_t rec_slot_stride;
    uint64_t off_gdn_conv;
    uint32_t gdn_layer_idx;
    uint32_t tokens;
    uint32_t commit_state;
    uint32_t pad;
};
static_assert(sizeof(GdnConvArgs) == 80u, "GdnConvArgs size mismatch");

// Packed launch struct for `gdn_recurrence_f32` (128 B).
struct GdnRecurrenceArgs {
    const __nv_bfloat16* qkv_conv; // [tokens, 8192] (Q:2048, K:2048, V:4096)
    const __nv_bfloat16* z_in;     // [tokens, 4096]
    const __nv_bfloat16* a_in;     // [tokens, 32]
    const __nv_bfloat16* b_in;     // [tokens, 32]
    const __nv_bfloat16* a_log;    // [32]
    const __nv_bfloat16* dt_bias;  // [32]
    const __nv_bfloat16* norm_w;   // [128] (standard `w` RMSNormGated with sigmoid gate!)
    const int32_t* position;       // [tokens]
    const int32_t* slot;           // [1]
    uint8_t* rec_state;            // per_seq state base
    __nv_bfloat16* out_buf;        // [tokens, 4096]
    uint64_t rec_slot_stride;
    uint64_t off_gdn_ssm;
    uint32_t gdn_layer_idx;
    uint32_t tokens;
    uint32_t commit_state;
    uint32_t pad;
    uint64_t pad2;
};
static_assert(sizeof(GdnRecurrenceArgs) == 128u, "GdnRecurrenceArgs size mismatch");

// Causal depthwise conv1d (kernel_size=4, state_len=3) + SiLU on [tokens, 8192].
// Grid: (32, 1, 1), Block: (256, 1, 1) -> 1 thread per channel in 0..8191.
__global__ void gdn_conv1d_silu(GdnConvArgs a) {
    uint32_t ch = blockIdx.x * blockDim.x + threadIdx.x;
    if (ch >= kGdnConvDim) {
        return;
    }

    int32_t sl = a.slot[0];
    int32_t pos0 = a.position[0];
    __nv_bfloat16* st = (sl > 0) ? (reinterpret_cast<__nv_bfloat16*>(
                                        a.rec_state + static_cast<uint64_t>(sl) * a.rec_slot_stride + a.off_gdn_conv) +
                                    static_cast<uint64_t>(a.gdn_layer_idx) * kGdnConvElemsPerLayer)
                                 : nullptr;

    float h0 = (st != nullptr && pos0 > 0) ? __bfloat162float(st[0u * kGdnConvDim + ch]) : 0.0f;
    float h1 = (st != nullptr && pos0 > 0) ? __bfloat162float(st[1u * kGdnConvDim + ch]) : 0.0f;
    float h2 = (st != nullptr && pos0 > 0) ? __bfloat162float(st[2u * kGdnConvDim + ch]) : 0.0f;

    const __nv_bfloat16* cw = a.conv_w + static_cast<uint64_t>(ch) * 4u;
    float w0 = __bfloat162float(cw[0]); // tap -3
    float w1 = __bfloat162float(cw[1]); // tap -2
    float w2 = __bfloat162float(cw[2]); // tap -1
    float w3 = __bfloat162float(cw[3]); // tap 0

    for (uint32_t t = 0u; t < a.tokens; ++t) {
        uint64_t idx = static_cast<uint64_t>(t) * kGdnConvDim + ch;
        float x_cur = __bfloat162float(a.qkv_in[idx]);
        float conv = w0 * h0 + w1 * h1 + w2 * h2 + w3 * x_cur;
        a.qkv_out[idx] = __float2bfloat16(silu_dev(conv));
        h0 = h1;
        h1 = h2;
        h2 = x_cur;
    }

    if (st != nullptr && a.commit_state != 0u) {
        st[0u * kGdnConvDim + ch] = __float2bfloat16(h0);
        st[1u * kGdnConvDim + ch] = __float2bfloat16(h1);
        st[2u * kGdnConvDim + ch] = __float2bfloat16(h2);
    }
}

// Unified exact-FP32 Gated DeltaNet recurrence + fused RMSNormGated (`sigmoid` gate).
// Grid: (32, 1, 1) (1 block per V head), Block: (512, 1, 1) -> 4 K-slices x 128 V-dims.
// Each thread holds 32 FP32 state elements in registers (zero register spill, ~4 KiB static SMEM).
__global__ void gdn_recurrence_f32(GdnRecurrenceArgs a) {
    uint32_t hv = blockIdx.x;
    if (hv >= kGdnVHeads) {
        return;
    }
    uint32_t hk = hv >> 1u; // 16 K/Q heads -> 32 V heads (repeat_interleave 2)
    uint32_t tid = threadIdx.x;
    uint32_t k_slice = tid >> 7u; // 0..3
    uint32_t v_idx = tid & 127u;  // 0..127
    uint32_t k_base = k_slice * 32u;

    __shared__ float s_q[128];
    __shared__ float s_k[128];
    __shared__ float s_v[128];
    __shared__ float s_delta[128];
    __shared__ float s_part[4][128];
    __shared__ float s_norm_w[128];
    __shared__ float s_red[4];
    __shared__ float s_decay;
    __shared__ float s_beta;

    if (k_slice == 0u) {
        s_norm_w[v_idx] = __bfloat162float(a.norm_w[v_idx]);
    }
    float neg_exp_a_log = -expf(__bfloat162float(a.a_log[hv]));
    float dt_b = __bfloat162float(a.dt_bias[hv]);

    int32_t sl = a.slot[0];
    int32_t pos0 = a.position[0];
    float* state_head =
        (sl > 0)
            ? (reinterpret_cast<float*>(a.rec_state + static_cast<uint64_t>(sl) * a.rec_slot_stride + a.off_gdn_ssm) +
               static_cast<uint64_t>(a.gdn_layer_idx) * kGdnStateFloatsPerLayer +
               static_cast<uint64_t>(hv) * (kGdnHeadDim * kGdnHeadDim))
            : nullptr;

    // Load 32 state entries S[k_base .. k_base+31, v_idx] into registers (coalesced along v_idx!).
    float st[32];
    if (state_head != nullptr && pos0 > 0) {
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

    constexpr float kInvSqrtD = 0.08838834764831845f; // 1 / sqrt(128)

    for (uint32_t t = 0u; t < a.tokens; ++t) {
        // Step 1: Load q_t, k_t, v_t, compute L2 norm on q_t and k_t, compute decay & beta.
        if (k_slice == 0u) {
            const __nv_bfloat16* row = a.qkv_conv + static_cast<uint64_t>(t) * kGdnConvDim;
            float qv = __bfloat162float(row[hk * kGdnHeadDim + v_idx]);
            float kv = __bfloat162float(row[2048u + hk * kGdnHeadDim + v_idx]);
            float vv = __bfloat162float(row[4096u + hv * kGdnHeadDim + v_idx]);
            s_q[v_idx] = qv;
            s_k[v_idx] = kv;
            s_v[v_idx] = vv;

            float q_sq = warp_reduce_sum(qv * qv);
            float k_sq = warp_reduce_sum(kv * kv);
            uint32_t warp = v_idx >> 5u;
            if ((v_idx & 31u) == 0u) {
                s_part[0][warp] = q_sq;
                s_part[1][warp] = k_sq;
            }
        }
        if (tid == 0u) {
            float a_val = __bfloat162float(a.a_in[static_cast<uint64_t>(t) * kGdnVHeads + hv]);
            float b_val = __bfloat162float(a.b_in[static_cast<uint64_t>(t) * kGdnVHeads + hv]);
            float g = neg_exp_a_log * softplus_dev(a_val + dt_b);
            s_decay = expf(g);
            s_beta = sigmoid_dev(b_val);
        }
        __syncthreads();

        if (k_slice == 0u) {
            float q_norm_sq = s_part[0][0] + s_part[0][1] + s_part[0][2] + s_part[0][3];
            float k_norm_sq = s_part[1][0] + s_part[1][1] + s_part[1][2] + s_part[1][3];
            s_q[v_idx] = s_q[v_idx] * rsqrtf(q_norm_sq + 1e-6f) * kInvSqrtD;
            s_k[v_idx] = s_k[v_idx] * rsqrtf(k_norm_sq + 1e-6f);
        }
        __syncthreads();

        // Step 2: Decay state and compute partial kv_mem = sum_k S[k, v] * k_t[k].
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

        // Step 3: Rank-1 state update S[k, v] += k_t[k] * delta[v] and compute partial out[v] = sum_k S[k, v] * q_t[k].
        float dv = s_delta[v_idx];
        float p_out = 0.0f;
#pragma unroll
        for (uint32_t i = 0u; i < 32u; ++i) {
            float ns = st[i] + s_k[k_base + i] * dv;
            st[i] = ns;
            p_out += ns * s_q[k_base + i];
        }
        s_part[k_slice][v_idx] = p_out;
        __syncthreads();

        // Step 4: Fused Qwen4MoeTextRMSNormGated (standard `w` + `sigmoid(z)`).
        if (k_slice == 0u) {
            float out_v = s_part[0][v_idx] + s_part[1][v_idx] + s_part[2][v_idx] + s_part[3][v_idx];
            // Round core_attn_out to BF16 before RMSNormGated (matching HF line 447 -> 112).
            float out_bf16 = __bfloat162float(__float2bfloat16(out_v));
            float sq = warp_reduce_sum(out_bf16 * out_bf16);
            uint32_t warp = v_idx >> 5u;
            if ((v_idx & 31u) == 0u) {
                s_red[warp] = sq;
            }
            // Store out_bf16 temporarily in s_part[0][v_idx] across sync.
            s_part[0][v_idx] = out_bf16;
        }
        __syncthreads();

        if (k_slice == 0u) {
            float sum_sq = s_red[0] + s_red[1] + s_red[2] + s_red[3];
            float inv_rms = rsqrtf(sum_sq * (1.0f / static_cast<float>(kGdnHeadDim)) + 1e-6f);
            float normed = __bfloat162float(__float2bfloat16(s_part[0][v_idx] * inv_rms));
            float z_val = __bfloat162float(a.z_in[static_cast<uint64_t>(t) * 4096u + hv * kGdnHeadDim + v_idx]);
            float gated = (s_norm_w[v_idx] * normed) * sigmoid_dev(z_val);
            a.out_buf[static_cast<uint64_t>(t) * 4096u + hv * kGdnHeadDim + v_idx] = __float2bfloat16(gated);
        }
        __syncthreads();
    }

    if (state_head != nullptr && a.commit_state != 0u) {
#pragma unroll
        for (uint32_t i = 0u; i < 32u; ++i) {
            state_head[(k_base + i) * kGdnHeadDim + v_idx] = st[i];
        }
    }
}

} // extern "C"
