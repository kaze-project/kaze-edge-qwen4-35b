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

// Packed launch struct for `gdn_conv1d_silu` (112 B).
struct GdnConvArgs {
    const __nv_bfloat16* qkv_in;      // [tokens, in_stride] (qkv at +0, z at +8192, a at +12288, b at +12320)
    const __nv_bfloat16* conv_w;      // [8192, 4]
    const int32_t* position;          // [tokens]
    const int32_t* slot;              // [1]
    uint8_t* rec_state;               // per_seq state base
    __nv_bfloat16* qkv_out;           // [tokens, 8192]
    __nv_bfloat16* spec_gdn_qkv;      // optional [num_gdn, 8, 8192] (nullptr when not staging)
    __nv_bfloat16* spec_gdn_qkv_conv; // optional [num_gdn, 8, 8192]
    __nv_bfloat16* spec_gdn_a;        // optional [num_gdn, 8, 32]
    __nv_bfloat16* spec_gdn_b;        // optional [num_gdn, 8, 32]
    uint64_t rec_slot_stride;
    uint64_t off_gdn_conv;
    uint32_t gdn_layer_idx;
    uint32_t tokens;
    uint32_t commit_state;
    uint32_t in_stride; // 0 => 8192; 12352 => fused gdn_in_all
};
static_assert(sizeof(GdnConvArgs) == 112u, "GdnConvArgs size mismatch");

// Packed launch struct for `gdn_recurrence_f32` (128 B).
struct GdnRecurrenceArgs {
    const __nv_bfloat16* qkv_conv; // [tokens, 8192] (Q:2048, K:2048, V:4096)
    const __nv_bfloat16* z_in;     // [tokens, z_stride]
    const __nv_bfloat16* a_in;     // [tokens, ab_stride]
    const __nv_bfloat16* b_in;     // [tokens, ab_stride]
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
    uint32_t z_stride;  // 0 => 4096; 12352 => fused gdn_in_all
    uint32_t ab_stride; // 0 => 32; 12352 => fused gdn_in_all
    uint32_t pad2;
};
static_assert(sizeof(GdnRecurrenceArgs) == 128u, "GdnRecurrenceArgs size mismatch");

// Causal depthwise conv1d (kernel_size=4, state_len=3) + SiLU on [tokens, 8192] (+ optional spec staging).
// Grid: (32, 1, 1), Block: (256, 1, 1) -> 1 thread per channel in 0..8191.
__global__ void gdn_conv1d_silu(GdnConvArgs a) {
    uint32_t ch = blockIdx.x * blockDim.x + threadIdx.x;
    if (ch >= kGdnConvDim) {
        return;
    }
    uint32_t stride = (a.in_stride != 0u) ? a.in_stride : kGdnConvDim;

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
        uint64_t in0 = static_cast<uint64_t>(t) * stride + ch;
        uint64_t idx0 = static_cast<uint64_t>(t) * kGdnConvDim + ch;
        __nv_bfloat16 raw0 = a.qkv_in[in0 + 0u * static_cast<uint64_t>(stride)];
        __nv_bfloat16 raw1 = a.qkv_in[in0 + 1u * static_cast<uint64_t>(stride)];
        __nv_bfloat16 raw2 = a.qkv_in[in0 + 2u * static_cast<uint64_t>(stride)];
        __nv_bfloat16 raw3 = a.qkv_in[in0 + 3u * static_cast<uint64_t>(stride)];
        __nv_bfloat16 raw4 = a.qkv_in[in0 + 4u * static_cast<uint64_t>(stride)];
        __nv_bfloat16 raw5 = a.qkv_in[in0 + 5u * static_cast<uint64_t>(stride)];
        __nv_bfloat16 raw6 = a.qkv_in[in0 + 6u * static_cast<uint64_t>(stride)];
        __nv_bfloat16 raw7 = a.qkv_in[in0 + 7u * static_cast<uint64_t>(stride)];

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

        __nv_bfloat16 o0 = __float2bfloat16(silu_dev(c0));
        __nv_bfloat16 o1 = __float2bfloat16(silu_dev(c1));
        __nv_bfloat16 o2 = __float2bfloat16(silu_dev(c2));
        __nv_bfloat16 o3 = __float2bfloat16(silu_dev(c3));
        __nv_bfloat16 o4 = __float2bfloat16(silu_dev(c4));
        __nv_bfloat16 o5 = __float2bfloat16(silu_dev(c5));
        __nv_bfloat16 o6 = __float2bfloat16(silu_dev(c6));
        __nv_bfloat16 o7 = __float2bfloat16(silu_dev(c7));

        a.qkv_out[idx0 + 0u * kGdnConvDim] = o0;
        a.qkv_out[idx0 + 1u * kGdnConvDim] = o1;
        a.qkv_out[idx0 + 2u * kGdnConvDim] = o2;
        a.qkv_out[idx0 + 3u * kGdnConvDim] = o3;
        a.qkv_out[idx0 + 4u * kGdnConvDim] = o4;
        a.qkv_out[idx0 + 5u * kGdnConvDim] = o5;
        a.qkv_out[idx0 + 6u * kGdnConvDim] = o6;
        a.qkv_out[idx0 + 7u * kGdnConvDim] = o7;

        if (t == 0u && a.spec_gdn_qkv != nullptr) {
            uint64_t s_base = static_cast<uint64_t>(a.gdn_layer_idx) * 8u * kGdnConvDim + ch;
            a.spec_gdn_qkv[s_base + 0u * kGdnConvDim] = raw0;
            a.spec_gdn_qkv[s_base + 1u * kGdnConvDim] = raw1;
            a.spec_gdn_qkv[s_base + 2u * kGdnConvDim] = raw2;
            a.spec_gdn_qkv[s_base + 3u * kGdnConvDim] = raw3;
            a.spec_gdn_qkv[s_base + 4u * kGdnConvDim] = raw4;
            a.spec_gdn_qkv[s_base + 5u * kGdnConvDim] = raw5;
            a.spec_gdn_qkv[s_base + 6u * kGdnConvDim] = raw6;
            a.spec_gdn_qkv[s_base + 7u * kGdnConvDim] = raw7;

            a.spec_gdn_qkv_conv[s_base + 0u * kGdnConvDim] = o0;
            a.spec_gdn_qkv_conv[s_base + 1u * kGdnConvDim] = o1;
            a.spec_gdn_qkv_conv[s_base + 2u * kGdnConvDim] = o2;
            a.spec_gdn_qkv_conv[s_base + 3u * kGdnConvDim] = o3;
            a.spec_gdn_qkv_conv[s_base + 4u * kGdnConvDim] = o4;
            a.spec_gdn_qkv_conv[s_base + 5u * kGdnConvDim] = o5;
            a.spec_gdn_qkv_conv[s_base + 6u * kGdnConvDim] = o6;
            a.spec_gdn_qkv_conv[s_base + 7u * kGdnConvDim] = o7;

            if (ch < kGdnVHeads && a.spec_gdn_a != nullptr && a.spec_gdn_b != nullptr) {
                uint64_t ab_dst = static_cast<uint64_t>(a.gdn_layer_idx) * 8u * kGdnVHeads + ch;
#pragma unroll
                for (uint32_t k = 0u; k < 8u; ++k) {
                    uint64_t row_off = static_cast<uint64_t>(k) * stride;
                    a.spec_gdn_a[ab_dst + k * kGdnVHeads] = a.qkv_in[row_off + 12288u + ch];
                    a.spec_gdn_b[ab_dst + k * kGdnVHeads] = a.qkv_in[row_off + 12320u + ch];
                }
            }
        }

        h0 = x5;
        h1 = x6;
        h2 = x7;
    }
    for (; t < a.tokens; ++t) {
        uint64_t in_idx = static_cast<uint64_t>(t) * stride + ch;
        uint64_t idx = static_cast<uint64_t>(t) * kGdnConvDim + ch;
        __nv_bfloat16 raw = a.qkv_in[in_idx];
        float x_cur = __bfloat162float(raw);
        float conv = w0 * h0 + w1 * h1 + w2 * h2 + w3 * x_cur;
        __nv_bfloat16 o_cur = __float2bfloat16(silu_dev(conv));
        a.qkv_out[idx] = o_cur;
        if (a.spec_gdn_qkv != nullptr && t < 8u) {
            uint64_t s_off = (static_cast<uint64_t>(a.gdn_layer_idx) * 8u + t) * kGdnConvDim + ch;
            a.spec_gdn_qkv[s_off] = raw;
            a.spec_gdn_qkv_conv[s_off] = o_cur;
            if (ch < kGdnVHeads && a.spec_gdn_a != nullptr && a.spec_gdn_b != nullptr) {
                uint64_t ab_off = (static_cast<uint64_t>(a.gdn_layer_idx) * 8u + t) * kGdnVHeads + ch;
                a.spec_gdn_a[ab_off] = a.qkv_in[static_cast<uint64_t>(t) * stride + 12288u + ch];
                a.spec_gdn_b[ab_off] = a.qkv_in[static_cast<uint64_t>(t) * stride + 12320u + ch];
            }
        }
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
    uint32_t z_stride = (a.z_stride != 0u) ? a.z_stride : 4096u;
    uint32_t ab_stride = (a.ab_stride != 0u) ? a.ab_stride : kGdnVHeads;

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
                    float a_val = __bfloat162float(a.a_in[static_cast<uint64_t>(t) * ab_stride + hv]);
                    float b_val = __bfloat162float(a.b_in[static_cast<uint64_t>(t) * ab_stride + hv]);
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
                float a_val = __bfloat162float(a.a_in[static_cast<uint64_t>(t) * ab_stride + hv]);
                float b_val = __bfloat162float(a.b_in[static_cast<uint64_t>(t) * ab_stride + hv]);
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
            uint64_t z_off = static_cast<uint64_t>(t) * z_stride + hv * kGdnHeadDim;
            __nv_bfloat16 zb0 = a.z_in[z_off + 0u + lane];
            __nv_bfloat16 zb1 = a.z_in[z_off + 32u + lane];
            __nv_bfloat16 zb2 = a.z_in[z_off + 64u + lane];
            __nv_bfloat16 zb3 = a.z_in[z_off + 96u + lane];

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

// 4-way V-split exact-FP32 Gated DeltaNet recurrence across all 128 SMs!
// Grid: (32, 4, 1) (128 CTAs = 100% of RTX 4090 SMs), Block: (256, 1, 1) -> 8 warps/CTA (2 warps/scheduler),
// 4 V-cols/warp x 8 K-slices/V-col (`st[16]`/thread, 0-conflict LDS.128, 3-step butterfly SHFL, 128B coalesced
// SSM state load/store, bit-exact chunk invariance across all chunk sizes).
// Writes BF16 `core_attn_out[t, hv, v]` into `a.out_buf`; followed by `gdn_rmsnorm_gated` in-place.
__global__ void __launch_bounds__(256, 1) gdn_recurrence_vsplit_f32(GdnRecurrenceArgs a) {
    uint32_t hv = blockIdx.x;
    uint32_t v_blk = blockIdx.y;
    if (hv >= kGdnVHeads || v_blk >= 4u) {
        return;
    }
    uint32_t hk = hv >> 1u; // 16 K/Q heads -> 32 V heads (repeat_interleave 2)
    uint32_t v_base = v_blk * 32u;
    uint32_t tid = threadIdx.x;
    uint32_t warp = tid >> 5u;            // 0..7
    uint32_t lane = tid & 31u;            // 0..31
    uint32_t v_local = lane & 3u;         // 0..3 (4 consecutive lanes share k_slice -> 100% LDS.128 broadcast!)
    uint32_t k_slice = lane >> 2u;        // 0..7
    uint32_t k_base = k_slice * 16u;      // 0, 16, ..., 112
    uint32_t v_loc = warp * 4u + v_local; // 0..31

    // Union 128B-coalesced state staging (`16.9 KiB`) with 0-conflict Q/K batch storage (`20.5 KiB`).
    __shared__ alignas(16) union {
        struct {
            float q[kGdnRecBatch][8][20];
            float k[kGdnRecBatch][8][20];
        } qk;
        float st_stage[kGdnHeadDim][33];
    } s_u;
    __shared__ float s_v[kGdnRecBatch][32];
    __shared__ __nv_bfloat16 s_out[kGdnRecBatch][32];
    __shared__ float s_decay[kGdnRecBatch];
    __shared__ float s_beta[kGdnRecBatch];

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

    // 100% 128B full-cacheline coalesced state load S[0..127, v_base..v_base+31] into `st[16]`.
    float st[16];
    if (state_head != nullptr && pos0 > 0) {
        uint32_t k_row0 = warp * 16u;
        const float* src_row = state_head + static_cast<uint64_t>(k_row0) * kGdnHeadDim + v_base + lane;
#pragma unroll
        for (uint32_t i = 0u; i < 16u; ++i) {
            s_u.st_stage[k_row0 + i][lane] = src_row[i * kGdnHeadDim];
        }
        __syncthreads();
#pragma unroll
        for (uint32_t i = 0u; i < 16u; ++i) {
            st[i] = s_u.st_stage[k_base + i][v_loc];
        }
        __syncthreads();
    } else {
#pragma unroll
        for (uint32_t i = 0u; i < 16u; ++i) {
            st[i] = 0.0f;
        }
    }

    constexpr float kInvSqrtD = 0.08838834764831845f; // 1 / sqrt(128)
    uint32_t ab_stride = (a.ab_stride != 0u) ? a.ab_stride : kGdnVHeads;
    uint32_t ks_lo = lane >> 4u; // 0..1
    uint32_t k_off = lane & 15u; // 0..15

    for (uint32_t t0 = 0u; t0 < a.tokens; t0 += kGdnRecBatch) {
        uint32_t bn = a.tokens - t0;
        if (bn > kGdnRecBatch) {
            bn = kGdnRecBatch;
        }

        // Phase 1: Parallel load + L2-norm of Q, K, V, decay, beta across all 8 warps.
        if (bn <= 4u) {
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
                s_u.qk.q[tok][0u + ks_lo][k_off] = (q0 * inv_q) * kInvSqrtD;
                s_u.qk.q[tok][2u + ks_lo][k_off] = (q1 * inv_q) * kInvSqrtD;
                s_u.qk.q[tok][4u + ks_lo][k_off] = (q2 * inv_q) * kInvSqrtD;
                s_u.qk.q[tok][6u + ks_lo][k_off] = (q3 * inv_q) * kInvSqrtD;
                if (lane == 0u) {
                    float a_val = __bfloat162float(a.a_in[static_cast<uint64_t>(t) * ab_stride + hv]);
                    float b_val = __bfloat162float(a.b_in[static_cast<uint64_t>(t) * ab_stride + hv]);
                    float g = neg_exp_a_log * softplus_dev(a_val + dt_b);
                    s_decay[tok] = expf(g);
                    s_beta[tok] = sigmoid_dev(b_val);
                }
            } else if (warp >= 4u && (warp - 4u) < bn) {
                uint32_t tok = warp - 4u;
                uint32_t t = t0 + tok;
                const __nv_bfloat16* row = a.qkv_conv + static_cast<uint64_t>(t) * kGdnConvDim;
                const __nv_bfloat16* row_k = row + 2048u + hk * kGdnHeadDim;
                const __nv_bfloat16* row_v = row + 4096u + hv * kGdnHeadDim + v_base;
                float k0 = __bfloat162float(row_k[0u + lane]);
                float k1 = __bfloat162float(row_k[32u + lane]);
                float k2 = __bfloat162float(row_k[64u + lane]);
                float k3 = __bfloat162float(row_k[96u + lane]);
                float vv = __bfloat162float(row_v[lane]);
                float sk0 = warp_reduce_sum(k0 * k0);
                float sk1 = warp_reduce_sum(k1 * k1);
                float sk2 = warp_reduce_sum(k2 * k2);
                float sk3 = warp_reduce_sum(k3 * k3);
                float k_norm_sq = __shfl_sync(0xFFFFFFFFu, ((sk0 + sk1) + sk2) + sk3, 0);
                float inv_k = rsqrtf(k_norm_sq + 1e-6f);
                s_u.qk.k[tok][0u + ks_lo][k_off] = k0 * inv_k;
                s_u.qk.k[tok][2u + ks_lo][k_off] = k1 * inv_k;
                s_u.qk.k[tok][4u + ks_lo][k_off] = k2 * inv_k;
                s_u.qk.k[tok][6u + ks_lo][k_off] = k3 * inv_k;
                s_v[tok][lane] = vv;
            }
        } else {
            for (uint32_t tok = warp; tok < bn; tok += 8u) {
                uint32_t t = t0 + tok;
                const __nv_bfloat16* row = a.qkv_conv + static_cast<uint64_t>(t) * kGdnConvDim;
                const __nv_bfloat16* row_q = row + hk * kGdnHeadDim;
                const __nv_bfloat16* row_k = row + 2048u + hk * kGdnHeadDim;
                const __nv_bfloat16* row_v = row + 4096u + hv * kGdnHeadDim + v_base;
                float q0 = __bfloat162float(row_q[0u + lane]);
                float q1 = __bfloat162float(row_q[32u + lane]);
                float q2 = __bfloat162float(row_q[64u + lane]);
                float q3 = __bfloat162float(row_q[96u + lane]);
                float k0 = __bfloat162float(row_k[0u + lane]);
                float k1 = __bfloat162float(row_k[32u + lane]);
                float k2 = __bfloat162float(row_k[64u + lane]);
                float k3 = __bfloat162float(row_k[96u + lane]);
                float vv = __bfloat162float(row_v[lane]);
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
                s_u.qk.q[tok][0u + ks_lo][k_off] = (q0 * inv_q) * kInvSqrtD;
                s_u.qk.q[tok][2u + ks_lo][k_off] = (q1 * inv_q) * kInvSqrtD;
                s_u.qk.q[tok][4u + ks_lo][k_off] = (q2 * inv_q) * kInvSqrtD;
                s_u.qk.q[tok][6u + ks_lo][k_off] = (q3 * inv_q) * kInvSqrtD;
                s_u.qk.k[tok][0u + ks_lo][k_off] = k0 * inv_k;
                s_u.qk.k[tok][2u + ks_lo][k_off] = k1 * inv_k;
                s_u.qk.k[tok][4u + ks_lo][k_off] = k2 * inv_k;
                s_u.qk.k[tok][6u + ks_lo][k_off] = k3 * inv_k;
                s_v[tok][lane] = vv;
                if (lane == 0u) {
                    float a_val = __bfloat162float(a.a_in[static_cast<uint64_t>(t) * ab_stride + hv]);
                    float b_val = __bfloat162float(a.b_in[static_cast<uint64_t>(t) * ab_stride + hv]);
                    float g = neg_exp_a_log * softplus_dev(a_val + dt_b);
                    s_decay[tok] = expf(g);
                    s_beta[tok] = sigmoid_dev(b_val);
                }
            }
        }
        __syncthreads();

        // Phase 2: Sequential exact-FP32 recurrence across `bn` tokens (0 barriers, 4-acc FMA ILP, 3-step SHFL).
        for (uint32_t tok = 0u; tok < bn; ++tok) {
            float dec = s_decay[tok];
            float beta = s_beta[tok];
            const float4* k_vec = reinterpret_cast<const float4*>(&s_u.qk.k[tok][k_slice][0]);
            const float4* q_vec = reinterpret_cast<const float4*>(&s_u.qk.q[tok][k_slice][0]);

            float4 kv0 = k_vec[0];
            float4 kv1 = k_vec[1];
            float4 kv2 = k_vec[2];
            float4 kv3 = k_vec[3];

#pragma unroll
            for (uint32_t i = 0u; i < 16u; ++i) {
                st[i] *= dec;
            }

            float p0 = fmaf(st[0], kv0.x, st[1] * kv0.y) + fmaf(st[2], kv0.z, st[3] * kv0.w);
            float p1 = fmaf(st[4], kv1.x, st[5] * kv1.y) + fmaf(st[6], kv1.z, st[7] * kv1.w);
            float p2 = fmaf(st[8], kv2.x, st[9] * kv2.y) + fmaf(st[10], kv2.z, st[11] * kv2.w);
            float p3 = fmaf(st[12], kv3.x, st[13] * kv3.y) + fmaf(st[14], kv3.z, st[15] * kv3.w);
            float p_kv = (p0 + p1) + (p2 + p3);

            // 3-step butterfly XOR across k_slice=0..7 (stride 4 lanes per k_slice -> offsets 4, 8, 16).
            p_kv += __shfl_xor_sync(0xFFFFFFFFu, p_kv, 4);
            p_kv += __shfl_xor_sync(0xFFFFFFFFu, p_kv, 8);
            p_kv += __shfl_xor_sync(0xFFFFFFFFu, p_kv, 16);

            float dv = (s_v[tok][v_loc] - p_kv) * beta;

            float4 qv0 = q_vec[0];
            float4 qv1 = q_vec[1];
            float4 qv2 = q_vec[2];
            float4 qv3 = q_vec[3];

            st[0] = fmaf(kv0.x, dv, st[0]);
            st[1] = fmaf(kv0.y, dv, st[1]);
            st[2] = fmaf(kv0.z, dv, st[2]);
            st[3] = fmaf(kv0.w, dv, st[3]);
            st[4] = fmaf(kv1.x, dv, st[4]);
            st[5] = fmaf(kv1.y, dv, st[5]);
            st[6] = fmaf(kv1.z, dv, st[6]);
            st[7] = fmaf(kv1.w, dv, st[7]);
            st[8] = fmaf(kv2.x, dv, st[8]);
            st[9] = fmaf(kv2.y, dv, st[9]);
            st[10] = fmaf(kv2.z, dv, st[10]);
            st[11] = fmaf(kv2.w, dv, st[11]);
            st[12] = fmaf(kv3.x, dv, st[12]);
            st[13] = fmaf(kv3.y, dv, st[13]);
            st[14] = fmaf(kv3.z, dv, st[14]);
            st[15] = fmaf(kv3.w, dv, st[15]);

            float o0 = fmaf(st[0], qv0.x, st[1] * qv0.y) + fmaf(st[2], qv0.z, st[3] * qv0.w);
            float o1 = fmaf(st[4], qv1.x, st[5] * qv1.y) + fmaf(st[6], qv1.z, st[7] * qv1.w);
            float o2 = fmaf(st[8], qv2.x, st[9] * qv2.y) + fmaf(st[10], qv2.z, st[11] * qv2.w);
            float o3 = fmaf(st[12], qv3.x, st[13] * qv3.y) + fmaf(st[14], qv3.z, st[15] * qv3.w);
            float p_out = (o0 + o1) + (o2 + o3);

            p_out += __shfl_down_sync(0xFFFFFFFFu, p_out, 16);
            p_out += __shfl_down_sync(0xFFFFFFFFu, p_out, 8);
            p_out += __shfl_down_sync(0xFFFFFFFFu, p_out, 4);
            if (k_slice == 0u) {
                s_out[tok][v_loc] = __float2bfloat16(p_out);
            }
        }
        __syncthreads();

        // Phase 3: Coalesced 64B-per-warp store of BF16 core_attn_out[t, hv, v_base..v_base+31].
        for (uint32_t tok = warp; tok < bn; tok += 8u) {
            uint64_t row_off = static_cast<uint64_t>(t0 + tok) * 4096u + hv * kGdnHeadDim + v_base;
            a.out_buf[row_off + lane] = s_out[tok][lane];
        }
        if (t0 + kGdnRecBatch < a.tokens) {
            __syncthreads();
        }
    }

    if (state_head != nullptr && a.commit_state != 0u) {
        __syncthreads();
#pragma unroll
        for (uint32_t i = 0u; i < 16u; ++i) {
            s_u.st_stage[k_base + i][v_loc] = st[i];
        }
        __syncthreads();
        uint32_t k_row0 = warp * 16u;
        float* dst_row = state_head + static_cast<uint64_t>(k_row0) * kGdnHeadDim + v_base + lane;
#pragma unroll
        for (uint32_t i = 0u; i < 16u; ++i) {
            dst_row[i * kGdnHeadDim] = s_u.st_stage[k_row0 + i][lane];
        }
    }
}

// In-place standard-`w` RMSNorm + `sigmoid(z)` gate on `gdn_out [tokens, 32, 128]`.
// Grid: (tokens, 32, 1), Block: (32, 1, 1) -> 1 warp per (token, V-head), 0 SMEM, 0 barriers, bit-exact with Phase 3.
__global__ void gdn_rmsnorm_gated(__nv_bfloat16* __restrict__ out_buf, const __nv_bfloat16* __restrict__ z_in,
                                  const __nv_bfloat16* __restrict__ norm_w, uint32_t tokens, uint32_t z_stride) {
    uint32_t t = blockIdx.x;
    uint32_t hv = blockIdx.y;
    uint32_t lane = threadIdx.x;
    if (t >= tokens || hv >= kGdnVHeads) {
        return;
    }

    uint32_t zs = (z_stride != 0u) ? z_stride : 4096u;
    uint64_t row_off = static_cast<uint64_t>(t) * 4096u + hv * kGdnHeadDim;
    uint64_t z_off = static_cast<uint64_t>(t) * zs + hv * kGdnHeadDim;
    float o0 = __bfloat162float(out_buf[row_off + 0u + lane]);
    float o1 = __bfloat162float(out_buf[row_off + 32u + lane]);
    float o2 = __bfloat162float(out_buf[row_off + 64u + lane]);
    float o3 = __bfloat162float(out_buf[row_off + 96u + lane]);

    float r0 = warp_reduce_sum(o0 * o0);
    float r1 = warp_reduce_sum(o1 * o1);
    float r2 = warp_reduce_sum(o2 * o2);
    float r3 = warp_reduce_sum(o3 * o3);
    float sum_sq = __shfl_sync(0xFFFFFFFFu, ((r0 + r1) + r2) + r3, 0);
    float inv_rms = rsqrtf(sum_sq * (1.0f / static_cast<float>(kGdnHeadDim)) + 1e-6f);

    float w0 = __bfloat162float(norm_w[0u + lane]);
    float w1 = __bfloat162float(norm_w[32u + lane]);
    float w2 = __bfloat162float(norm_w[64u + lane]);
    float w3 = __bfloat162float(norm_w[96u + lane]);

    float z0 = __bfloat162float(z_in[z_off + 0u + lane]);
    float z1 = __bfloat162float(z_in[z_off + 32u + lane]);
    float z2 = __bfloat162float(z_in[z_off + 64u + lane]);
    float z3 = __bfloat162float(z_in[z_off + 96u + lane]);

    float n0 = __bfloat162float(__float2bfloat16(o0 * inv_rms));
    float n1 = __bfloat162float(__float2bfloat16(o1 * inv_rms));
    float n2 = __bfloat162float(__float2bfloat16(o2 * inv_rms));
    float n3 = __bfloat162float(__float2bfloat16(o3 * inv_rms));

    out_buf[row_off + 0u + lane] = __float2bfloat16((w0 * n0) * sigmoid_dev(z0));
    out_buf[row_off + 32u + lane] = __float2bfloat16((w1 * n1) * sigmoid_dev(z1));
    out_buf[row_off + 64u + lane] = __float2bfloat16((w2 * n2) * sigmoid_dev(z2));
    out_buf[row_off + 96u + lane] = __float2bfloat16((w3 * n3) * sigmoid_dev(z3));
}

} // extern "C"
