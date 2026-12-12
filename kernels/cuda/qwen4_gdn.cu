#include "qwen4_moe_common.h"

#include <cuda_bf16.h>
#include <math.h>
#include <stdint.h>
#include <string.h>

namespace {

constexpr uint32_t kGdnConvDim = 8192u;
constexpr uint32_t kGdnKHeads = 16u;
constexpr uint32_t kGdnVHeads = 32u;
constexpr uint32_t kGdnHeadDim = 128u;
constexpr uint32_t kGdnStateFloatsPerLayer = kGdnVHeads * kGdnHeadDim * kGdnHeadDim; // 524,288 floats = 2 MiB
constexpr uint32_t kGdnConvElemsPerLayer = 3u * kGdnConvDim;                         // 24,576 bf16 = 48 KiB
constexpr uint32_t kGdnRecBatch = 16u;

__device__ __forceinline__ float silu_dev(float x) {
    return x / (1.0f + expf(-x));
}

__device__ __forceinline__ float sigmoid_dev(float x) {
    return 1.0f / (1.0f + expf(-x));
}

__device__ __forceinline__ float softplus_dev(float x) {
    return (x > 20.0f) ? x : log1pf(expf(x));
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

    // Vectorized 8-byte load of all 4 conv tap weights [ch, 0..3].
    uint2 cw_raw = *reinterpret_cast<const uint2*>(a.conv_w + static_cast<uint64_t>(ch) * 4u);
    float2 w01 = bf16x2_u32_to_float2(cw_raw.x);
    float2 w23 = bf16x2_u32_to_float2(cw_raw.y);
    float w0 = w01.x; // tap -3
    float w1 = w01.y; // tap -2
    float w2 = w23.x; // tap -1
    float w3 = w23.y; // tap 0

    uint32_t t = 0u;
    for (; t + 7u < a.tokens; t += 8u) {
        uint64_t idx0 = static_cast<uint64_t>(t) * kGdnConvDim + ch;
        __nv_bfloat16 raw0 = a.qkv_in[idx0 + 0u * kGdnConvDim];
        __nv_bfloat16 raw1 = a.qkv_in[idx0 + 1u * kGdnConvDim];
        __nv_bfloat16 raw2 = a.qkv_in[idx0 + 2u * kGdnConvDim];
        __nv_bfloat16 raw3 = a.qkv_in[idx0 + 3u * kGdnConvDim];
        __nv_bfloat16 raw4 = a.qkv_in[idx0 + 4u * kGdnConvDim];
        __nv_bfloat16 raw5 = a.qkv_in[idx0 + 5u * kGdnConvDim];
        __nv_bfloat16 raw6 = a.qkv_in[idx0 + 6u * kGdnConvDim];
        __nv_bfloat16 raw7 = a.qkv_in[idx0 + 7u * kGdnConvDim];

        float x0 = __bfloat162float(raw0);
        float x1 = __bfloat162float(raw1);
        float x2 = __bfloat162float(raw2);
        float x3 = __bfloat162float(raw3);
        float x4 = __bfloat162float(raw4);
        float x5 = __bfloat162float(raw5);
        float x6 = __bfloat162float(raw6);
        float x7 = __bfloat162float(raw7);

        float c0 = w0 * h0 + w1 * h1 + w2 * h2 + w3 * x0;
        float c1 = w0 * h1 + w1 * h2 + w2 * x0 + w3 * x1;
        float c2 = w0 * h2 + w1 * x0 + w2 * x1 + w3 * x2;
        float c3 = w0 * x0 + w1 * x1 + w2 * x2 + w3 * x3;
        float c4 = w0 * x1 + w1 * x2 + w2 * x3 + w3 * x4;
        float c5 = w0 * x2 + w1 * x3 + w2 * x4 + w3 * x5;
        float c6 = w0 * x3 + w1 * x4 + w2 * x5 + w3 * x6;
        float c7 = w0 * x4 + w1 * x5 + w2 * x6 + w3 * x7;

        a.qkv_out[idx0 + 0u * kGdnConvDim] = __float2bfloat16(silu_dev(c0));
        a.qkv_out[idx0 + 1u * kGdnConvDim] = __float2bfloat16(silu_dev(c1));
        a.qkv_out[idx0 + 2u * kGdnConvDim] = __float2bfloat16(silu_dev(c2));
        a.qkv_out[idx0 + 3u * kGdnConvDim] = __float2bfloat16(silu_dev(c3));
        a.qkv_out[idx0 + 4u * kGdnConvDim] = __float2bfloat16(silu_dev(c4));
        a.qkv_out[idx0 + 5u * kGdnConvDim] = __float2bfloat16(silu_dev(c5));
        a.qkv_out[idx0 + 6u * kGdnConvDim] = __float2bfloat16(silu_dev(c6));
        a.qkv_out[idx0 + 7u * kGdnConvDim] = __float2bfloat16(silu_dev(c7));

        h0 = x5;
        h1 = x6;
        h2 = x7;
    }
    for (; t < a.tokens; ++t) {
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
// Grid: (32, 1, 1) (1 block per V head), Block: (512, 1, 1) -> 16 warps x 8 V-cols/warp x 4 K-slices/V-col.
// Preserves 100% bit-exact FP32 reduction order with `dflash_commit_gdn_ssm_all` while eliminating
// all intra-token `__syncthreads()` via 4-lane warp shuffles and caching k_vec[8] in registers across
// the kv_mem and state-update loops (1 block/SM -> up to 128 regs/thread without occupancy loss).
__global__ void __launch_bounds__(512, 1) gdn_recurrence_f32(GdnRecurrenceArgs a) {
    uint32_t hv = blockIdx.x;
    if (hv >= kGdnVHeads) {
        return;
    }
    uint32_t hk = hv >> 1u; // 16 K/Q heads -> 32 V heads (repeat_interleave 2)
    uint32_t tid = threadIdx.x;
    uint32_t warp = tid >> 5u;                 // 0..15
    uint32_t lane = tid & 31u;                 // 0..31
    uint32_t v_idx = warp * 8u + (lane >> 2u); // 0..127 (8 consecutive V-cols per warp = 1 32B sector)
    uint32_t k_slice = lane & 3u;              // 0..3
    uint32_t k_base = k_slice * 32u;           // 0, 32, 64, 96
    uint32_t quad_base = lane & ~3u;           // base lane of this V-col's 4-lane K-slice quad

    // Pad K-slice stride to 36 floats (144 B, 16B aligned) so LDS.128 across k_slice=0..3 is bank-conflict free.
    alignas(16) __shared__ float s_q[kGdnRecBatch][4][36];
    alignas(16) __shared__ float s_k[kGdnRecBatch][4][36];
    __shared__ float s_v[kGdnRecBatch][128];
    __shared__ float s_out[kGdnRecBatch][128];
    __shared__ float s_decay[kGdnRecBatch];
    __shared__ float s_beta[kGdnRecBatch];
    __shared__ float s_norm_w[128];

    if (tid < kGdnHeadDim) {
        s_norm_w[tid] = __bfloat162float(a.norm_w[tid]);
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

    // Load 32 state entries S[k_base .. k_base+31, v_idx] (4 exact 32-byte sectors per warp = 100% sector coalescing).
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

    constexpr float kInvSqrtD = 0.08838834764831845f; // 1 / sqrt(128)

    for (uint32_t t0 = 0u; t0 < a.tokens; t0 += kGdnRecBatch) {
        uint32_t bn = a.tokens - t0;
        if (bn > kGdnRecBatch) {
            bn = kGdnRecBatch;
        }

        // Phase 1: Parallel batch load + L2-norm of Q, K, V, decay, beta across all 16 warps (0 barriers!).
        if (bn <= 8u) {
            // Split Q+a/b (warps 0..7) and K+V (warps 8..15) so all 16 warps stay active for spec_decode (bn=8).
            if (warp < bn) {
                uint32_t tok = warp;
                uint32_t t = t0 + tok;
                const __nv_bfloat16* row_q = a.qkv_conv + static_cast<uint64_t>(t) * kGdnConvDim + hk * kGdnHeadDim;
                float q0 = __bfloat162float(row_q[0u + lane]);
                float q1 = __bfloat162float(row_q[32u + lane]);
                float q2 = __bfloat162float(row_q[64u + lane]);
                float q3 = __bfloat162float(row_q[96u + lane]);
                float sq0 = warp_reduce_sum(q0 * q0);
                float sq1 = warp_reduce_sum(q1 * q1);
                float sq2 = warp_reduce_sum(q2 * q2);
                float sq3 = warp_reduce_sum(q3 * q3);
                float q_norm_sq = __shfl_sync(0xFFFFFFFFu, ((sq0 + sq1) + sq2) + sq3, 0);
                float inv_q = rsqrtf(q_norm_sq + 1e-6f);
                s_q[tok][0][lane] = (q0 * inv_q) * kInvSqrtD;
                s_q[tok][1][lane] = (q1 * inv_q) * kInvSqrtD;
                s_q[tok][2][lane] = (q2 * inv_q) * kInvSqrtD;
                s_q[tok][3][lane] = (q3 * inv_q) * kInvSqrtD;
                if (lane == 0u) {
                    float a_val = __bfloat162float(a.a_in[static_cast<uint64_t>(t) * kGdnVHeads + hv]);
                    float b_val = __bfloat162float(a.b_in[static_cast<uint64_t>(t) * kGdnVHeads + hv]);
                    float g = neg_exp_a_log * softplus_dev(a_val + dt_b);
                    s_decay[tok] = expf(g);
                    s_beta[tok] = sigmoid_dev(b_val);
                }
            } else if (warp >= 8u && (warp - 8u) < bn) {
                uint32_t tok = warp - 8u;
                uint32_t t = t0 + tok;
                const __nv_bfloat16* row = a.qkv_conv + static_cast<uint64_t>(t) * kGdnConvDim;
                const __nv_bfloat16* row_k = row + 2048u + hk * kGdnHeadDim;
                const __nv_bfloat16* row_v = row + 4096u + hv * kGdnHeadDim;
                float k0 = __bfloat162float(row_k[0u + lane]);
                float k1 = __bfloat162float(row_k[32u + lane]);
                float k2 = __bfloat162float(row_k[64u + lane]);
                float k3 = __bfloat162float(row_k[96u + lane]);
                float v0 = __bfloat162float(row_v[0u + lane]);
                float v1 = __bfloat162float(row_v[32u + lane]);
                float v2 = __bfloat162float(row_v[64u + lane]);
                float v3 = __bfloat162float(row_v[96u + lane]);
                float sk0 = warp_reduce_sum(k0 * k0);
                float sk1 = warp_reduce_sum(k1 * k1);
                float sk2 = warp_reduce_sum(k2 * k2);
                float sk3 = warp_reduce_sum(k3 * k3);
                float k_norm_sq = __shfl_sync(0xFFFFFFFFu, ((sk0 + sk1) + sk2) + sk3, 0);
                float inv_k = rsqrtf(k_norm_sq + 1e-6f);
                s_k[tok][0][lane] = k0 * inv_k;
                s_k[tok][1][lane] = k1 * inv_k;
                s_k[tok][2][lane] = k2 * inv_k;
                s_k[tok][3][lane] = k3 * inv_k;
                s_v[tok][0u + lane] = v0;
                s_v[tok][32u + lane] = v1;
                s_v[tok][64u + lane] = v2;
                s_v[tok][96u + lane] = v3;
            }
        } else if (warp < bn) {
            uint32_t tok = warp;
            uint32_t t = t0 + tok;
            const __nv_bfloat16* row = a.qkv_conv + static_cast<uint64_t>(t) * kGdnConvDim;
            const __nv_bfloat16* row_q = row + hk * kGdnHeadDim;
            const __nv_bfloat16* row_k = row + 2048u + hk * kGdnHeadDim;
            const __nv_bfloat16* row_v = row + 4096u + hv * kGdnHeadDim;
            float q0 = __bfloat162float(row_q[0u + lane]);
            float q1 = __bfloat162float(row_q[32u + lane]);
            float q2 = __bfloat162float(row_q[64u + lane]);
            float q3 = __bfloat162float(row_q[96u + lane]);
            float k0 = __bfloat162float(row_k[0u + lane]);
            float k1 = __bfloat162float(row_k[32u + lane]);
            float k2 = __bfloat162float(row_k[64u + lane]);
            float k3 = __bfloat162float(row_k[96u + lane]);
            float v0 = __bfloat162float(row_v[0u + lane]);
            float v1 = __bfloat162float(row_v[32u + lane]);
            float v2 = __bfloat162float(row_v[64u + lane]);
            float v3 = __bfloat162float(row_v[96u + lane]);
            float sq0 = warp_reduce_sum(q0 * q0);
            float sq1 = warp_reduce_sum(q1 * q1);
            float sq2 = warp_reduce_sum(q2 * q2);
            float sq3 = warp_reduce_sum(q3 * q3);
            float sk0 = warp_reduce_sum(k0 * k0);
            float sk1 = warp_reduce_sum(k1 * k1);
            float sk2 = warp_reduce_sum(k2 * k2);
            float sk3 = warp_reduce_sum(k3 * k3);
            float q_norm_sq = __shfl_sync(0xFFFFFFFFu, ((sq0 + sq1) + sq2) + sq3, 0);
            float k_norm_sq = __shfl_sync(0xFFFFFFFFu, ((sk0 + sk1) + sk2) + sk3, 0);
            float inv_q = rsqrtf(q_norm_sq + 1e-6f);
            float inv_k = rsqrtf(k_norm_sq + 1e-6f);
            s_q[tok][0][lane] = (q0 * inv_q) * kInvSqrtD;
            s_q[tok][1][lane] = (q1 * inv_q) * kInvSqrtD;
            s_q[tok][2][lane] = (q2 * inv_q) * kInvSqrtD;
            s_q[tok][3][lane] = (q3 * inv_q) * kInvSqrtD;
            s_k[tok][0][lane] = k0 * inv_k;
            s_k[tok][1][lane] = k1 * inv_k;
            s_k[tok][2][lane] = k2 * inv_k;
            s_k[tok][3][lane] = k3 * inv_k;
            s_v[tok][0u + lane] = v0;
            s_v[tok][32u + lane] = v1;
            s_v[tok][64u + lane] = v2;
            s_v[tok][96u + lane] = v3;
            if (lane == 0u) {
                float a_val = __bfloat162float(a.a_in[static_cast<uint64_t>(t) * kGdnVHeads + hv]);
                float b_val = __bfloat162float(a.b_in[static_cast<uint64_t>(t) * kGdnVHeads + hv]);
                float g = neg_exp_a_log * softplus_dev(a_val + dt_b);
                s_decay[tok] = expf(g);
                s_beta[tok] = sigmoid_dev(b_val);
            }
        }
        __syncthreads();

        // Phase 2: Sequential recurrence across all `bn` tokens with ZERO `__syncthreads()`!
        // Cache `kv[0..7]` in registers across Loop 1 and Loop 2 to eliminate 8 duplicate LDS.128 per token.
        for (uint32_t tok = 0u; tok < bn; ++tok) {
            float dec = s_decay[tok];
            float beta = s_beta[tok];
            const float4* k_vec = reinterpret_cast<const float4*>(&s_k[tok][k_slice][0]);
            const float4* q_vec = reinterpret_cast<const float4*>(&s_q[tok][k_slice][0]);

            float4 kv[8];
#pragma unroll
            for (uint32_t i4 = 0u; i4 < 8u; ++i4) {
                kv[i4] = k_vec[i4];
            }

            float p_kv = 0.0f;
#pragma unroll
            for (uint32_t i4 = 0u; i4 < 8u; ++i4) {
                uint32_t i = i4 * 4u;
                st[i + 0u] *= dec;
                p_kv += st[i + 0u] * kv[i4].x;
                st[i + 1u] *= dec;
                p_kv += st[i + 1u] * kv[i4].y;
                st[i + 2u] *= dec;
                p_kv += st[i + 2u] * kv[i4].z;
                st[i + 3u] *= dec;
                p_kv += st[i + 3u] * kv[i4].w;
            }

            // Constant-offset SHFL.DOWN avoids dynamic SHFL.IDX slowpath; bit-exact ((s0 + s1) + s2) + s3.
            float s1 = __shfl_down_sync(0xFFFFFFFFu, p_kv, 1);
            float s2 = __shfl_down_sync(0xFFFFFFFFu, p_kv, 2);
            float s3 = __shfl_down_sync(0xFFFFFFFFu, p_kv, 3);
            float dv = 0.0f;
            if (k_slice == 0u) {
                float kv_mem = ((p_kv + s1) + s2) + s3;
                dv = (s_v[tok][v_idx] - kv_mem) * beta;
            }
            dv = __shfl_sync(0xFFFFFFFFu, dv, quad_base);

            float p_out = 0.0f;
#pragma unroll
            for (uint32_t i4 = 0u; i4 < 8u; ++i4) {
                float4 qv = q_vec[i4];
                uint32_t i = i4 * 4u;
                float ns0 = st[i + 0u] + kv[i4].x * dv;
                st[i + 0u] = ns0;
                p_out += ns0 * qv.x;
                float ns1 = st[i + 1u] + kv[i4].y * dv;
                st[i + 1u] = ns1;
                p_out += ns1 * qv.y;
                float ns2 = st[i + 2u] + kv[i4].z * dv;
                st[i + 2u] = ns2;
                p_out += ns2 * qv.z;
                float ns3 = st[i + 3u] + kv[i4].w * dv;
                st[i + 3u] = ns3;
                p_out += ns3 * qv.w;
            }

            float o1 = __shfl_down_sync(0xFFFFFFFFu, p_out, 1);
            float o2 = __shfl_down_sync(0xFFFFFFFFu, p_out, 2);
            float o3 = __shfl_down_sync(0xFFFFFFFFu, p_out, 3);
            if (k_slice == 0u) {
                float out_v = ((p_out + o1) + o2) + o3;
                // Round core_attn_out to BF16 before RMSNormGated (matching HF line 447 -> 112).
                s_out[tok][v_idx] = __bfloat162float(__float2bfloat16(out_v));
            }
        }
        __syncthreads();

        // Phase 3: Parallel RMSNormGated across all `bn` tokens (1 warp per token, 0 barriers!).
        if (warp < bn) {
            uint32_t tok = warp;
            uint32_t t = t0 + tok;
            float o0 = s_out[tok][0u + lane];
            float o1 = s_out[tok][32u + lane];
            float o2 = s_out[tok][64u + lane];
            float o3 = s_out[tok][96u + lane];
            float r0 = warp_reduce_sum(o0 * o0);
            float r1 = warp_reduce_sum(o1 * o1);
            float r2 = warp_reduce_sum(o2 * o2);
            float r3 = warp_reduce_sum(o3 * o3);
            float sum_sq = __shfl_sync(0xFFFFFFFFu, ((r0 + r1) + r2) + r3, 0);
            float inv_rms = rsqrtf(sum_sq * (1.0f / static_cast<float>(kGdnHeadDim)) + 1e-6f);

            uint64_t row_off = static_cast<uint64_t>(t) * 4096u + hv * kGdnHeadDim;
            __nv_bfloat16 zb0 = a.z_in[row_off + 0u + lane];
            __nv_bfloat16 zb1 = a.z_in[row_off + 32u + lane];
            __nv_bfloat16 zb2 = a.z_in[row_off + 64u + lane];
            __nv_bfloat16 zb3 = a.z_in[row_off + 96u + lane];

            float n0 = __bfloat162float(__float2bfloat16(o0 * inv_rms));
            float n1 = __bfloat162float(__float2bfloat16(o1 * inv_rms));
            float n2 = __bfloat162float(__float2bfloat16(o2 * inv_rms));
            float n3 = __bfloat162float(__float2bfloat16(o3 * inv_rms));

            a.out_buf[row_off + 0u + lane] =
                __float2bfloat16((s_norm_w[0u + lane] * n0) * sigmoid_dev(__bfloat162float(zb0)));
            a.out_buf[row_off + 32u + lane] =
                __float2bfloat16((s_norm_w[32u + lane] * n1) * sigmoid_dev(__bfloat162float(zb1)));
            a.out_buf[row_off + 64u + lane] =
                __float2bfloat16((s_norm_w[64u + lane] * n2) * sigmoid_dev(__bfloat162float(zb2)));
            a.out_buf[row_off + 96u + lane] =
                __float2bfloat16((s_norm_w[96u + lane] * n3) * sigmoid_dev(__bfloat162float(zb3)));
        }
    }

    if (state_head != nullptr && a.commit_state != 0u) {
#pragma unroll
        for (uint32_t i = 0u; i < 32u; ++i) {
            state_head[(k_base + i) * kGdnHeadDim + v_idx] = st[i];
        }
    }
}

} // extern "C"
