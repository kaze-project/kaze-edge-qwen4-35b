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

__device__ __forceinline__ uint32_t f32x2_to_bf16x2_u32(float a, float b) {
    __nv_bfloat162 v = __floats2bfloat162_rn(a, b);
    uint32_t u;
    memcpy(&u, &v, sizeof(u));
    return u;
}

__device__ __forceinline__ void mma_m16n8k16_bf16(float& d0, float& d1, float& d2, float& d3, uint32_t a0, uint32_t a1,
                                                  uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1, float c0,
                                                  float c1, float c2, float c3) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                 "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
                 : "=f"(d0), "=f"(d1), "=f"(d2), "=f"(d3)
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "f"(c0), "f"(c1), "f"(c2), "f"(c3));
}

constexpr uint32_t kGdnWyChunk = 64u;
constexpr uint32_t kGdnWyOffW = 0u;          // 64 * 64  = 4096 u32 (BF16x2, 16 KiB)
constexpr uint32_t kGdnWyOffU = 4096u;       // 64 * 64  = 4096 u32 (BF16x2, 16 KiB)
constexpr uint32_t kGdnWyOffP = 8192u;       // 64 * 32  = 2048 u32 (BF16x2, 8 KiB)
constexpr uint32_t kGdnWyOffQScale = 10240u; // 64 f32
constexpr uint32_t kGdnWyOffKEndSc = 10304u; // 64 f32
constexpr uint32_t kGdnWyOffGEnd = 10368u;   // 1 f32 (+63 pad)
constexpr uint32_t kGdnWyStride = 10432u;    // 10432 * 4B = 41,728 B (256B aligned; 20.375 MiB @ 1024 tok)

} // namespace

extern "C" {

// Packed launch struct for `gdn_conv1d_silu` (128 B).
struct GdnConvArgs {
    const __nv_bfloat16* qkv_in;      // [tokens, in_stride] (qkv at +0, z at +8192, a at +12288, b at +12320)
    const __nv_bfloat16* conv_w;      // [8192, 4]
    const int32_t* position;          // [tokens]
    const int32_t* slot;              // [seqs]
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
    uint32_t in_stride;        // 0 => 8192; 12352 => fused gdn_in_all
    const int32_t* cu_seqlens; // optional [seqs + 1]
    uint32_t seqs;             // <= 1 => single-seq mode
    uint32_t pad;
};
static_assert(sizeof(GdnConvArgs) == 128u, "GdnConvArgs size mismatch");

// Packed launch struct for `gdn_recurrence_f32` (144 B).
struct GdnRecurrenceArgs {
    const __nv_bfloat16* qkv_conv; // [tokens, 8192] (Q:2048, K:2048, V:4096)
    const __nv_bfloat16* z_in;     // [tokens, z_stride]
    const __nv_bfloat16* a_in;     // [tokens, ab_stride]
    const __nv_bfloat16* b_in;     // [tokens, ab_stride]
    const __nv_bfloat16* a_log;    // [32]
    const __nv_bfloat16* dt_bias;  // [32]
    const __nv_bfloat16* norm_w;   // [128] (standard `w` RMSNormGated with sigmoid gate!)
    const int32_t* position;       // [tokens]
    const int32_t* slot;           // [seqs]
    uint8_t* rec_state;            // per_seq state base
    __nv_bfloat16* out_buf;        // [tokens, 4096]
    uint64_t rec_slot_stride;
    uint64_t off_gdn_ssm;
    uint32_t gdn_layer_idx;
    uint32_t tokens;
    uint32_t commit_state;
    uint32_t z_stride;         // 0 => 4096; 12352 => fused gdn_in_all
    uint32_t ab_stride;        // 0 => 32; 12352 => fused gdn_in_all
    uint32_t seqs;             // <= 1 => single-seq mode
    const int32_t* cu_seqlens; // optional [seqs + 1]
    uint64_t pad3;
};
static_assert(sizeof(GdnRecurrenceArgs) == 144u, "GdnRecurrenceArgs size mismatch");

// Causal depthwise conv1d (kernel_size=4, state_len=3) + SiLU on [tokens, 8192] (+ optional spec staging).
// Grid: (32, seqs, 1), Block: (256, 1, 1) -> 1 thread per channel in 0..8191 per sequence.
__global__ void gdn_conv1d_silu(GdnConvArgs a) {
    uint32_t ch = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t num_seqs = (a.seqs > 0u) ? a.seqs : 1u;
    uint32_t s = blockIdx.y;
    if (ch >= kGdnConvDim || s >= num_seqs) {
        return;
    }
    uint32_t t_start = 0u;
    uint32_t t_end = a.tokens;
    if (num_seqs > 1u) {
        t_start = (a.cu_seqlens != nullptr) ? static_cast<uint32_t>(a.cu_seqlens[s]) : s;
        t_end = (a.cu_seqlens != nullptr) ? static_cast<uint32_t>(a.cu_seqlens[s + 1u]) : (s + 1u);
        if (t_end > a.tokens) {
            t_end = a.tokens;
        }
    }
    if (t_start >= t_end) {
        return;
    }
    uint32_t stride = (a.in_stride != 0u) ? a.in_stride : kGdnConvDim;

    int32_t sl = a.slot[s];
    int32_t pos0 = a.position[t_start];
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

    uint32_t t = t_start;
    for (; t + 7u < t_end; t += 8u) {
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
    for (; t < t_end; ++t) {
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

// 2D-parallel `uint4`-vectorized causal depthwise conv1d + SiLU for prefill (`tokens >= 65`, bit-exact with
// `gdn_conv1d_silu`). Grid: (16, ceil_div(tokens, 64), 1), Block: (64, 1, 1) -> 8 channels/thread (16B coalesced), 64
// tokens/CTA. Read-only on `rec_state` (100% race-free across time chunks); followed by `gdn_conv1d_commit_state` (< 1
// us).
__global__ void gdn_conv1d_silu_prefill(GdnConvArgs a) {
    uint32_t ch_vec = blockIdx.x * blockDim.x + threadIdx.x; // 0..1023 (8 channels each)
    uint32_t t_start = blockIdx.y * 64u;
    if (ch_vec >= (kGdnConvDim >> 3u) || t_start >= a.tokens) {
        return;
    }
    uint32_t ch0 = ch_vec * 8u;
    uint32_t t_end = a.tokens;
    if (t_end > t_start + 64u) {
        t_end = t_start + 64u;
    }
    uint32_t stride = (a.in_stride != 0u) ? a.in_stride : kGdnConvDim;

    int32_t sl = a.slot[0];
    int32_t pos0 = a.position[0];
    const __nv_bfloat16* st = (sl > 0)
                                  ? (reinterpret_cast<const __nv_bfloat16*>(
                                         a.rec_state + static_cast<uint64_t>(sl) * a.rec_slot_stride + a.off_gdn_conv) +
                                     static_cast<uint64_t>(a.gdn_layer_idx) * kGdnConvElemsPerLayer)
                                  : nullptr;

    float w0[8], w1[8], w2[8], w3[8];
#pragma unroll
    for (uint32_t j = 0u; j < 8u; ++j) {
        uint2 cw = *reinterpret_cast<const uint2*>(a.conv_w + static_cast<uint64_t>(ch0 + j) * 4u);
        float2 p0 = bf16x2_u32_to_float2(cw.x);
        float2 p1 = bf16x2_u32_to_float2(cw.y);
        w0[j] = p0.x;
        w1[j] = p0.y;
        w2[j] = p1.x;
        w3[j] = p1.y;
    }

    auto load_x8 = [&](int32_t tr, float dst[8]) {
        uint4 raw = make_uint4(0u, 0u, 0u, 0u);
        if (tr >= 0) {
            raw = *reinterpret_cast<const uint4*>(a.qkv_in + static_cast<uint64_t>(tr) * stride + ch0);
        } else if (st != nullptr && pos0 > 0) {
            raw = *reinterpret_cast<const uint4*>(st + static_cast<uint64_t>(3 + tr) * kGdnConvDim + ch0);
        }
        float2 f0 = bf16x2_u32_to_float2(raw.x);
        float2 f1 = bf16x2_u32_to_float2(raw.y);
        float2 f2 = bf16x2_u32_to_float2(raw.z);
        float2 f3 = bf16x2_u32_to_float2(raw.w);
        dst[0] = f0.x;
        dst[1] = f0.y;
        dst[2] = f1.x;
        dst[3] = f1.y;
        dst[4] = f2.x;
        dst[5] = f2.y;
        dst[6] = f3.x;
        dst[7] = f3.y;
    };

    float h0[8], h1[8], h2[8];
    load_x8(static_cast<int32_t>(t_start) - 3, h0);
    load_x8(static_cast<int32_t>(t_start) - 2, h1);
    load_x8(static_cast<int32_t>(t_start) - 1, h2);

    for (uint32_t t = t_start; t < t_end; ++t) {
        uint4 raw = *reinterpret_cast<const uint4*>(a.qkv_in + static_cast<uint64_t>(t) * stride + ch0);
        float2 f0 = bf16x2_u32_to_float2(raw.x);
        float2 f1 = bf16x2_u32_to_float2(raw.y);
        float2 f2 = bf16x2_u32_to_float2(raw.z);
        float2 f3 = bf16x2_u32_to_float2(raw.w);
        float x[8] = {f0.x, f0.y, f1.x, f1.y, f2.x, f2.y, f3.x, f3.y};
        float o[8];
#pragma unroll
        for (uint32_t j = 0u; j < 8u; ++j) {
            float cv = w0[j] * h0[j] + w1[j] * h1[j] + w2[j] * h2[j] + w3[j] * x[j];
            o[j] = silu_dev(cv);
            h0[j] = h1[j];
            h1[j] = h2[j];
            h2[j] = x[j];
        }
        uint4 ov = make_uint4(f32x2_to_bf16x2_u32(o[0], o[1]), f32x2_to_bf16x2_u32(o[2], o[3]),
                              f32x2_to_bf16x2_u32(o[4], o[5]), f32x2_to_bf16x2_u32(o[6], o[7]));
        *reinterpret_cast<uint4*>(a.qkv_out + static_cast<uint64_t>(t) * kGdnConvDim + ch0) = ov;
    }
}

// Race-free 48 KiB state tail commit after `gdn_conv1d_silu_prefill`. Grid: (16, 1, 1), Block: (64, 1, 1).
__global__ void gdn_conv1d_commit_state(GdnConvArgs a) {
    uint32_t ch_vec = blockIdx.x * blockDim.x + threadIdx.x;
    if (ch_vec >= (kGdnConvDim >> 3u) || a.commit_state == 0u || a.tokens == 0u) {
        return;
    }
    int32_t sl = a.slot[0];
    if (sl <= 0) {
        return;
    }
    uint32_t ch0 = ch_vec * 8u;
    uint32_t stride = (a.in_stride != 0u) ? a.in_stride : kGdnConvDim;
    int32_t pos0 = a.position[0];
    __nv_bfloat16* st =
        reinterpret_cast<__nv_bfloat16*>(a.rec_state + static_cast<uint64_t>(sl) * a.rec_slot_stride + a.off_gdn_conv) +
        static_cast<uint64_t>(a.gdn_layer_idx) * kGdnConvElemsPerLayer;
    uint4 old0 = (pos0 > 0) ? *reinterpret_cast<const uint4*>(st + 0u * kGdnConvDim + ch0) : make_uint4(0u, 0u, 0u, 0u);
    uint4 old1 = (pos0 > 0) ? *reinterpret_cast<const uint4*>(st + 1u * kGdnConvDim + ch0) : make_uint4(0u, 0u, 0u, 0u);
    uint4 old2 = (pos0 > 0) ? *reinterpret_cast<const uint4*>(st + 2u * kGdnConvDim + ch0) : make_uint4(0u, 0u, 0u, 0u);
    auto get_tap = [&](int32_t idx) -> uint4 {
        if (idx >= 0) {
            return *reinterpret_cast<const uint4*>(a.qkv_in + static_cast<uint64_t>(idx) * stride + ch0);
        }
        return (idx == -3) ? old0 : ((idx == -2) ? old1 : old2);
    };
    int32_t tn = static_cast<int32_t>(a.tokens);
    uint4 n0 = get_tap(tn - 3);
    uint4 n1 = get_tap(tn - 2);
    uint4 n2 = get_tap(tn - 1);
    *reinterpret_cast<uint4*>(st + 0u * kGdnConvDim + ch0) = n0;
    *reinterpret_cast<uint4*>(st + 1u * kGdnConvDim + ch0) = n1;
    *reinterpret_cast<uint4*>(st + 2u * kGdnConvDim + ch0) = n2;
}

// Unified exact-FP32 Gated DeltaNet recurrence + fused RMSNormGated (`sigmoid` gate).
// Grid: (32, 1, 1) (1 block per V head), Block: (512, 1, 1) -> 16 warps x 8 V-cols/warp x 4 K-slices/V-col.
// Preserves 100% bit-exact FP32 reduction order with `dflash_commit_gdn_ssm_all` while eliminating
// all intra-token `__syncthreads()` via 4-lane warp shuffles and caching k_vec[8] in registers across
// the kv_mem and state-update loops (1 block/SM -> up to 128 regs/thread without occupancy loss).
__global__ void __launch_bounds__(512, 1) gdn_recurrence_f32(GdnRecurrenceArgs a) {
    uint32_t hv = blockIdx.x;
    uint32_t num_seqs = (a.seqs > 0u) ? a.seqs : 1u;
    uint32_t s = blockIdx.y;
    if (hv >= kGdnVHeads || s >= num_seqs) {
        return;
    }
    uint32_t t_start = 0u;
    uint32_t t_end = a.tokens;
    if (num_seqs > 1u) {
        t_start = (a.cu_seqlens != nullptr) ? static_cast<uint32_t>(a.cu_seqlens[s]) : s;
        t_end = (a.cu_seqlens != nullptr) ? static_cast<uint32_t>(a.cu_seqlens[s + 1u]) : (s + 1u);
        if (t_end > a.tokens) {
            t_end = a.tokens;
        }
    }
    if (t_start >= t_end) {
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

    int32_t sl = a.slot[s];
    int32_t pos0 = a.position[t_start];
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

    for (uint32_t t0 = t_start; t0 < t_end; t0 += kGdnRecBatch) {
        uint32_t bn = t_end - t0;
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
__device__ __forceinline__ void gdn_recurrence_vsplit_f32_impl(GdnRecurrenceArgs a) {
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

__global__ void __launch_bounds__(256, 1) gdn_recurrence_vsplit_f32(GdnRecurrenceArgs a) {
    gdn_recurrence_vsplit_f32_impl(a);
}

// Device-adaptive-K wrapper for `gdn_recurrence_vsplit_f32` (`spec_decode` single-graph adaptive draft shaping).
__global__ void __launch_bounds__(256, 1) gdn_recurrence_vsplit_f32_ak(GdnRecurrenceArgs a, const int32_t* active_k) {
    if (active_k != nullptr) {
        int32_t ak = active_k[0];
        if (ak >= 1 && static_cast<uint32_t>(ak) < a.tokens) {
            a.tokens = static_cast<uint32_t>(ak);
        }
    }
    gdn_recurrence_vsplit_f32_impl(a);
}

// Fused device-adaptive-K V-split GDN Recurrence + Last-Block-Wins `gdn_rmsnorm_gated` (eliminates 30 launches!).
// Grid: (32, 4, 1), Block: (256, 1, 1). Uses `vsplit_sync[256..287]` self-resetting arrival counters (disjoint from
// `vsplit_sync[0..255]` float `partial_sq` written by `gdn_conv_recurrence_m1`).
__global__ void __launch_bounds__(256, 1)
    gdn_recurrence_vsplit_f32_gated_ak(GdnRecurrenceArgs a, const int32_t* active_k, uint32_t* vsplit_sync) {
    __shared__ uint32_t s_is_last;
    if (active_k != nullptr) {
        int32_t ak = active_k[0];
        if (ak >= 1 && static_cast<uint32_t>(ak) < a.tokens) {
            a.tokens = static_cast<uint32_t>(ak);
        }
    }
    gdn_recurrence_vsplit_f32_impl(a);

    uint32_t hv = blockIdx.x;
    uint32_t tid = threadIdx.x;
    if (hv >= kGdnVHeads || a.tokens == 0u || a.tokens > 8u) {
        return;
    }
    __syncthreads();
    __threadfence();
    if (tid == 0u) {
        uint32_t old = atomicAdd(&vsplit_sync[256u + hv], 1u);
        s_is_last = (old == 3u) ? 1u : 0u;
    }
    __syncthreads();
    if (s_is_last == 0u) {
        return;
    }
    if (tid == 0u) {
        vsplit_sync[256u + hv] = 0u;
    }
    uint32_t warp = tid >> 5u; // 0..7 -> 1 warp per token (all 8 tokens in parallel!)
    uint32_t lane = tid & 31u; // 0..31 -> 4 dims/lane = 128 dims/head
    if (warp < a.tokens) {
        uint32_t zs = (a.z_stride != 0u) ? a.z_stride : 4096u;
        uint64_t row_off = static_cast<uint64_t>(warp) * 4096u + hv * kGdnHeadDim;
        uint64_t z_off = static_cast<uint64_t>(warp) * zs + hv * kGdnHeadDim;
        auto ld_bf16_cg = [](const __nv_bfloat16* p) -> float {
            uint16_t raw = __ldcg(reinterpret_cast<const uint16_t*>(p));
            __nv_bfloat16 b;
            memcpy(&b, &raw, sizeof(b));
            return __bfloat162float(b);
        };
        float o0 = ld_bf16_cg(a.out_buf + row_off + 0u + lane);
        float o1 = ld_bf16_cg(a.out_buf + row_off + 32u + lane);
        float o2 = ld_bf16_cg(a.out_buf + row_off + 64u + lane);
        float o3 = ld_bf16_cg(a.out_buf + row_off + 96u + lane);
        float sq = fmaf(o0, o0, o1 * o1) + fmaf(o2, o2, o3 * o3);
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            sq += __shfl_xor_sync(0xFFFFFFFFu, sq, off);
        }
        float inv_rms = rsqrtf(sq * (1.0f / static_cast<float>(kGdnHeadDim)) + 1e-6f);
        float w0 = __bfloat162float(__ldg(a.norm_w + 0u + lane));
        float w1 = __bfloat162float(__ldg(a.norm_w + 32u + lane));
        float w2 = __bfloat162float(__ldg(a.norm_w + 64u + lane));
        float w3 = __bfloat162float(__ldg(a.norm_w + 96u + lane));
        float z0 = __bfloat162float(__ldg(a.z_in + z_off + 0u + lane));
        float z1 = __bfloat162float(__ldg(a.z_in + z_off + 32u + lane));
        float z2 = __bfloat162float(__ldg(a.z_in + z_off + 64u + lane));
        float z3 = __bfloat162float(__ldg(a.z_in + z_off + 96u + lane));
        float n0 = __bfloat162float(__float2bfloat16(o0 * inv_rms));
        float n1 = __bfloat162float(__float2bfloat16(o1 * inv_rms));
        float n2 = __bfloat162float(__float2bfloat16(o2 * inv_rms));
        float n3 = __bfloat162float(__float2bfloat16(o3 * inv_rms));
        a.out_buf[row_off + 0u + lane] = __float2bfloat16((w0 * n0) * sigmoid_dev(z0));
        a.out_buf[row_off + 32u + lane] = __float2bfloat16((w1 * n1) * sigmoid_dev(z1));
        a.out_buf[row_off + 64u + lane] = __float2bfloat16((w2 * n2) * sigmoid_dev(z2));
        a.out_buf[row_off + 96u + lane] = __float2bfloat16((w3 * n3) * sigmoid_dev(z3));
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

// Packed launch struct for chunkwise parallel WY-GDN prefill (`chunk_size = 64`, 112 B).
struct GdnWyArgs {
    const __nv_bfloat16* qkv_conv; // [tokens, 8192] (Q:2048, K:2048, V:4096)
    const __nv_bfloat16* a_in;     // [tokens, ab_stride]
    const __nv_bfloat16* b_in;     // [tokens, ab_stride]
    const __nv_bfloat16* a_log;    // [32]
    const __nv_bfloat16* dt_bias;  // [32]
    const int32_t* position;       // [tokens]
    const int32_t* slot;           // [1]
    uint8_t* rec_state;            // per_seq state base
    __nv_bfloat16* out_buf;        // [tokens, 4096]
    float* wy_ws;                  // [max_chunks * 32 * kGdnWyStride]
    uint64_t rec_slot_stride;
    uint64_t off_gdn_ssm;
    uint32_t gdn_layer_idx;
    uint32_t tokens;
    uint32_t commit_state;
    uint32_t ab_stride; // 0 => 32; 12352 => fused gdn_in_all
};
static_assert(sizeof(GdnWyArgs) == 112u, "GdnWyArgs size mismatch");

// Chunkwise WY-representation preparation (chunk_size = 64, BF16 Tensor Core MMA, Block-16 FP32 Schur inversion).
// Grid: (32, ceil_div(tokens, 64), 1), Block: (256, 1, 1) -> 8 warps/CTA (4 M-warps x 2 N-warps), ~36 KiB SMEM.
// Produces per-(chunk, head) contiguous workspace: W, U, P (all BF16x2 u32), q_scale, k_end_scale, g_end.
__global__ void __launch_bounds__(256, 1) gdn_chunk64_wy_prep(GdnWyArgs a) {
    uint32_t hv = blockIdx.x;
    uint32_t c = blockIdx.y;
    uint32_t t0 = c * kGdnWyChunk;
    if (hv >= kGdnVHeads || t0 >= a.tokens) {
        return;
    }
    uint32_t bn = a.tokens - t0;
    if (bn > kGdnWyChunk) {
        bn = kGdnWyChunk;
    }

    uint32_t hk = hv >> 1u;
    uint32_t ab_stride = (a.ab_stride != 0u) ? a.ab_stride : kGdnVHeads;
    uint32_t tid = threadIdx.x;
    uint32_t warp = tid >> 5u;   // 0..7
    uint32_t lane = tid & 31u;   // 0..31
    uint32_t wm = warp >> 1u;    // 0..3
    uint32_t wn = warp & 1u;     // 0..1
    uint32_t m0 = wm * 16u;      // 0, 16, 32, 48
    uint32_t n_base = wn * 32u;  // 0, 32 (4 N-tiles of 8 per warp!)
    uint32_t g_id = lane >> 2u;  // 0..7
    uint32_t t_in_g = lane & 3u; // 0..3

    __shared__ alignas(16) union {
        uint32_t u32[64][68];
        float f32[64][68];
    } s_a;
    __shared__ alignas(16) union {
        uint32_t u32[64][68];
        float f32[64][68];
    } s_b;
    __shared__ float s_G[64];
    __shared__ float s_beta[64];
    __shared__ float s_inv_k[64];
    __shared__ float s_inv_q[64];
    __shared__ float s_w_scale[64];

    float* ws_base = a.wy_ws + (static_cast<uint64_t>(c) * kGdnVHeads + hv) * kGdnWyStride;
    uint32_t* ws_w = reinterpret_cast<uint32_t*>(ws_base + kGdnWyOffW);
    uint32_t* ws_u = reinterpret_cast<uint32_t*>(ws_base + kGdnWyOffU);
    uint32_t* ws_p = reinterpret_cast<uint32_t*>(ws_base + kGdnWyOffP);
    float* ws_q_scale = ws_base + kGdnWyOffQScale;
    float* ws_k_end_scale = ws_base + kGdnWyOffKEndSc;
    float* ws_g_end = ws_base + kGdnWyOffGEnd;

    float neg_exp_a_log = -expf(__bfloat162float(a.a_log[hv]));
    float dt_b = __bfloat162float(a.dt_bias[hv]);

    // Step 0a: Load per-token log-decay g_t and beta_t.
    if (tid < kGdnWyChunk) {
        if (tid < bn) {
            uint64_t ab_off = static_cast<uint64_t>(t0 + tid) * ab_stride + hv;
            float a_val = __bfloat162float(a.a_in[ab_off]);
            float b_val = __bfloat162float(a.b_in[ab_off]);
            s_G[tid] = neg_exp_a_log * softplus_dev(a_val + dt_b);
            s_beta[tid] = sigmoid_dev(b_val);
        } else {
            s_G[tid] = 0.0f;
            s_beta[tid] = 0.0f;
            s_inv_q[tid] = 0.0f;
            s_inv_k[tid] = 0.0f;
        }
    }
    __syncthreads();

    // Step 0b: Inclusive prefix sum G_t = sum_{s<=t} g_s (deterministic FP32).
    if (tid == 0u) {
        float acc_g = 0.0f;
        for (uint32_t i = 0u; i < bn; ++i) {
            acc_g += s_G[i];
            s_G[i] = acc_g;
        }
        ws_g_end[0] = expf(acc_g);
    }

    // Step 0c: Exact L2 norms of Q and K in parallel across all 8 warps (8 tokens/warp!).
    constexpr float kInvSqrtD = 0.08838834764831845f; // 1 / sqrt(128)
    for (uint32_t tok = warp; tok < bn; tok += 8u) {
        const __nv_bfloat16* row = a.qkv_conv + static_cast<uint64_t>(t0 + tok) * kGdnConvDim;
        const __nv_bfloat16* row_q = row + hk * kGdnHeadDim;
        const __nv_bfloat16* row_k = row + 2048u + hk * kGdnHeadDim;
        float q0 = __bfloat162float(row_q[0u + lane]);
        float q1 = __bfloat162float(row_q[32u + lane]);
        float q2 = __bfloat162float(row_q[64u + lane]);
        float q3 = __bfloat162float(row_q[96u + lane]);
        float k0 = __bfloat162float(row_k[0u + lane]);
        float k1 = __bfloat162float(row_k[32u + lane]);
        float k2 = __bfloat162float(row_k[64u + lane]);
        float k3 = __bfloat162float(row_k[96u + lane]);
        float sq0 = warp_reduce_sum(q0 * q0);
        float sq1 = warp_reduce_sum(q1 * q1);
        float sq2 = warp_reduce_sum(q2 * q2);
        float sq3 = warp_reduce_sum(q3 * q3);
        float sk0 = warp_reduce_sum(k0 * k0);
        float sk1 = warp_reduce_sum(k1 * k1);
        float sk2 = warp_reduce_sum(k2 * k2);
        float sk3 = warp_reduce_sum(k3 * k3);
        if (lane == 0u) {
            float q_norm_sq = ((sq0 + sq1) + sq2) + sq3;
            float k_norm_sq = ((sk0 + sk1) + sk2) + sk3;
            s_inv_q[tok] = rsqrtf(q_norm_sq + 1e-6f) * kInvSqrtD;
            s_inv_k[tok] = rsqrtf(k_norm_sq + 1e-6f);
        }
    }
    __syncthreads();

    // Step 0d: Store q_scale and k_end_scale to workspace; cache w_scale in SMEM.
    if (tid < kGdnWyChunk) {
        if (tid < bn) {
            float gt = s_G[tid];
            float g_last = s_G[bn - 1u];
            float exp_g = expf(gt);
            ws_q_scale[tid] = exp_g * s_inv_q[tid];
            ws_k_end_scale[tid] = expf(g_last - gt) * s_inv_k[tid];
            s_w_scale[tid] = s_beta[tid] * exp_g * s_inv_k[tid];
        } else {
            ws_q_scale[tid] = 0.0f;
            ws_k_end_scale[tid] = 0.0f;
            s_w_scale[tid] = 0.0f;
        }
    }
    __syncthreads();

    // 256 threads loading [64, 128] BF16 (8 bf16/thread = uint4): 16 threads/row x 16 rows/pass x 4 passes.
    uint32_t f_r0 = tid >> 4u;           // 0..15
    uint32_t f_c_bf = (tid & 15u) * 8u;  // 0, 8, ..., 120
    uint32_t f_c_u32 = (tid & 15u) * 4u; // 0, 4, ..., 60

    // Step 1: Load ALL K_norm[64, 128] once -> compute A = strict_lower(beta_i * exp(G_i - G_j) * K_norm @ K_norm^T).
#pragma unroll
    for (uint32_t ri = 0u; ri < 4u; ++ri) {
        uint32_t r = f_r0 + ri * 16u;
        if (r < bn) {
            float sc = s_inv_k[r];
            const __nv_bfloat16* src =
                a.qkv_conv + static_cast<uint64_t>(t0 + r) * kGdnConvDim + 2048u + hk * kGdnHeadDim + f_c_bf;
            uint4 raw = *reinterpret_cast<const uint4*>(src);
            float2 p0 = bf16x2_u32_to_float2(raw.x);
            float2 p1 = bf16x2_u32_to_float2(raw.y);
            float2 p2 = bf16x2_u32_to_float2(raw.z);
            float2 p3 = bf16x2_u32_to_float2(raw.w);
            *reinterpret_cast<uint4*>(&s_a.u32[r][f_c_u32]) =
                make_uint4(f32x2_to_bf16x2_u32(p0.x * sc, p0.y * sc), f32x2_to_bf16x2_u32(p1.x * sc, p1.y * sc),
                           f32x2_to_bf16x2_u32(p2.x * sc, p2.y * sc), f32x2_to_bf16x2_u32(p3.x * sc, p3.y * sc));
        } else {
            *reinterpret_cast<uint4*>(&s_a.u32[r][f_c_u32]) = make_uint4(0u, 0u, 0u, 0u);
        }
    }
    __syncthreads();

    float acc[4][4];
#pragma unroll
    for (uint32_t nt = 0u; nt < 4u; ++nt) {
        acc[nt][0] = 0.0f;
        acc[nt][1] = 0.0f;
        acc[nt][2] = 0.0f;
        acc[nt][3] = 0.0f;
    }
    if (n_base < m0 + 16u) {
#pragma unroll
        for (uint32_t k2 = 0u; k2 < 64u; k2 += 8u) {
            uint32_t a0 = s_a.u32[m0 + g_id][k2 + t_in_g];
            uint32_t a1 = s_a.u32[m0 + g_id + 8u][k2 + t_in_g];
            uint32_t a2 = s_a.u32[m0 + g_id][k2 + t_in_g + 4u];
            uint32_t a3 = s_a.u32[m0 + g_id + 8u][k2 + t_in_g + 4u];
#pragma unroll
            for (uint32_t nt = 0u; nt < 4u; ++nt) {
                uint32_t n0 = n_base + nt * 8u;
                if (n0 < m0 + 16u) {
                    uint32_t b0 = s_a.u32[n0 + g_id][k2 + t_in_g];
                    uint32_t b1 = s_a.u32[n0 + g_id][k2 + t_in_g + 4u];
                    mma_m16n8k16_bf16(acc[nt][0], acc[nt][1], acc[nt][2], acc[nt][3], a0, a1, a2, a3, b0, b1,
                                      acc[nt][0], acc[nt][1], acc[nt][2], acc[nt][3]);
                }
            }
        }
    }
    __syncthreads();

    // Write strictly lower-triangular A into s_a.f32 and unit diagonal identity into s_b.f32.
    {
        uint32_t r0 = m0 + g_id;
        uint32_t r1 = r0 + 8u;
        float b_r0 = (r0 < bn) ? s_beta[r0] : 0.0f;
        float b_r1 = (r1 < bn) ? s_beta[r1] : 0.0f;
        float g_r0 = (r0 < bn) ? s_G[r0] : 0.0f;
        float g_r1 = (r1 < bn) ? s_G[r1] : 0.0f;
#pragma unroll
        for (uint32_t nt = 0u; nt < 4u; ++nt) {
            uint32_t c0 = n_base + nt * 8u + 2u * t_in_g;
            uint32_t c1 = c0 + 1u;
            float g_c0 = (c0 < bn) ? s_G[c0] : 0.0f;
            float g_c1 = (c1 < bn) ? s_G[c1] : 0.0f;

            s_a.f32[r0][c0] = (r0 < bn && c0 < r0) ? (b_r0 * expf(g_r0 - g_c0) * acc[nt][0]) : 0.0f;
            s_a.f32[r0][c1] = (r0 < bn && c1 < r0) ? (b_r0 * expf(g_r0 - g_c1) * acc[nt][1]) : 0.0f;
            s_a.f32[r1][c0] = (r1 < bn && c0 < r1) ? (b_r1 * expf(g_r1 - g_c0) * acc[nt][2]) : 0.0f;
            s_a.f32[r1][c1] = (r1 < bn && c1 < r1) ? (b_r1 * expf(g_r1 - g_c1) * acc[nt][3]) : 0.0f;

            s_b.f32[r0][c0] = (r0 < bn && r0 == c0) ? 1.0f : 0.0f;
            s_b.f32[r0][c1] = (r0 < bn && r0 == c1) ? 1.0f : 0.0f;
            s_b.f32[r1][c0] = (r1 < bn && r1 == c0) ? 1.0f : 0.0f;
            s_b.f32[r1][c1] = (r1 < bn && r1 == c1) ? 1.0f : 0.0f;
        }
    }
    __syncthreads();

    // Step 2: Parallel Block-16 -> 32 -> 64 Schur inversion T = (I + A)^{-1} in strictly FP32 (5 barriers vs 63!).
    // Stage A: Four 16x16 diagonal blocks inverted simultaneously by warps 0..3 using warp-synchronous __syncwarp().
    if (warp < 4u) {
        uint32_t b0 = warp * 16u;
        for (uint32_t i = 1u; i < 16u; ++i) {
            if (lane < i) {
                uint32_t row = b0 + i;
                uint32_t col = b0 + lane;
                float sum = -s_a.f32[row][col];
                for (uint32_t k = lane + 1u; k < i; ++k) {
                    sum = fmaf(-s_a.f32[row][b0 + k], s_b.f32[b0 + k][col], sum);
                }
                s_b.f32[row][col] = sum;
            }
            __syncwarp();
        }
    }
    __syncthreads();

    // Stage B: Merge (0,1)->32x32 and (2,3)->32x32 in parallel across all 256 threads (2 elems/thread).
    // Uses unused upper-triangular 16x16 blocks s_a.f32[0..15][16..31] and s_a.f32[32..47][48..63] as scratch.
    {
        uint32_t blk = tid >> 7u;       // 0 or 1
        uint32_t idx0 = tid & 127u;     // 0..127
        uint32_t c0_blk = blk * 32u;    // 0 or 32
        uint32_t r0_blk = c0_blk + 16u; // 16 or 48
#pragma unroll
        for (uint32_t it = 0u; it < 2u; ++it) {
            uint32_t e = idx0 + it * 128u;
            uint32_t r = e >> 4u;
            uint32_t col = e & 15u;
            float s = 0.0f;
            for (uint32_t k = col; k < 16u; ++k) {
                s = fmaf(s_a.f32[r0_blk + r][c0_blk + k], s_b.f32[c0_blk + k][c0_blk + col], s);
            }
            s_a.f32[c0_blk + r][r0_blk + col] = s;
        }
        __syncthreads();
#pragma unroll
        for (uint32_t it = 0u; it < 2u; ++it) {
            uint32_t e = idx0 + it * 128u;
            uint32_t r = e >> 4u;
            uint32_t col = e & 15u;
            float s = 0.0f;
            for (uint32_t k = 0u; k <= r; ++k) {
                s = fmaf(-s_b.f32[r0_blk + r][r0_blk + k], s_a.f32[c0_blk + k][r0_blk + col], s);
            }
            s_b.f32[r0_blk + r][c0_blk + col] = s;
        }
        __syncthreads();
    }

    // Stage C: Merge top 32x32 and bottom 32x32 -> full 64x64 T_bl = -T_br * (A_bl * T_tl) (4 elems/thread).
    // Uses unused upper-right 32x32 block s_a.f32[0..31][32..63] as scratch.
    {
#pragma unroll
        for (uint32_t it = 0u; it < 4u; ++it) {
            uint32_t e = tid + it * 256u;
            uint32_t r = e >> 5u;
            uint32_t col = e & 31u;
            float s = 0.0f;
            for (uint32_t k = col; k < 32u; ++k) {
                s = fmaf(s_a.f32[32u + r][k], s_b.f32[k][col], s);
            }
            s_a.f32[r][32u + col] = s;
        }
        __syncthreads();
#pragma unroll
        for (uint32_t it = 0u; it < 4u; ++it) {
            uint32_t e = tid + it * 256u;
            uint32_t r = e >> 5u;
            uint32_t col = e & 31u;
            float s = 0.0f;
            for (uint32_t k = 0u; k <= r; ++k) {
                s = fmaf(-s_b.f32[32u + r][32u + k], s_a.f32[k][32u + col], s);
            }
            s_b.f32[32u + r][col] = s;
        }
        __syncthreads();
    }

    // Race-free pack of FP32 T[64][64] (`s_b.f32`) -> BF16x2 T[64][32] (`s_b.u32`) via dead `s_a.u32`.
    for (uint32_t idx = tid; idx < 64u * 32u; idx += 256u) {
        uint32_t r = idx >> 5u;
        uint32_t k2 = idx & 31u;
        s_a.u32[r][k2] = f32x2_to_bf16x2_u32(s_b.f32[r][2u * k2], s_b.f32[r][2u * k2 + 1u]);
    }
    __syncthreads();
    for (uint32_t idx = tid; idx < 64u * 32u; idx += 256u) {
        uint32_t r = idx >> 5u;
        uint32_t k2 = idx & 31u;
        s_b.u32[r][k2] = s_a.u32[r][k2];
    }
    __syncthreads();

    uint32_t k2_lim_tri = (m0 + 16u) >> 1u;
    // 0-bank-conflict transpose write: warp selects d-group (`dc0 = warp * 8`), lane selects token-pair (`r2 = lane`)!
    uint32_t t_r2 = lane;       // 0..31 (32 distinct banks per warp!)
    uint32_t t_dc0 = warp * 8u; // 0, 8, ..., 56 (warp-uniform!)
    uint32_t t_ra = 2u * t_r2;
    uint32_t t_rb = t_ra + 1u;

    // Step 3: W = T @ (beta * exp(G) * K_norm) -> ws_w (BF16x2 u32, [64, 64]).
    for (uint32_t h = 0u; h < 2u; ++h) {
        uint32_t d0 = h * 64u;
        float va[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        float vb[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        if (t_ra < bn) {
            float sa = s_w_scale[t_ra];
            const __nv_bfloat16* src =
                a.qkv_conv + static_cast<uint64_t>(t0 + t_ra) * kGdnConvDim + 2048u + hk * kGdnHeadDim + d0 + t_dc0;
            uint4 raw = *reinterpret_cast<const uint4*>(src);
            float2 p0 = bf16x2_u32_to_float2(raw.x);
            float2 p1 = bf16x2_u32_to_float2(raw.y);
            float2 p2 = bf16x2_u32_to_float2(raw.z);
            float2 p3 = bf16x2_u32_to_float2(raw.w);
            va[0] = p0.x * sa;
            va[1] = p0.y * sa;
            va[2] = p1.x * sa;
            va[3] = p1.y * sa;
            va[4] = p2.x * sa;
            va[5] = p2.y * sa;
            va[6] = p3.x * sa;
            va[7] = p3.y * sa;
        }
        if (t_rb < bn) {
            float sb = s_w_scale[t_rb];
            const __nv_bfloat16* src =
                a.qkv_conv + static_cast<uint64_t>(t0 + t_rb) * kGdnConvDim + 2048u + hk * kGdnHeadDim + d0 + t_dc0;
            uint4 raw = *reinterpret_cast<const uint4*>(src);
            float2 p0 = bf16x2_u32_to_float2(raw.x);
            float2 p1 = bf16x2_u32_to_float2(raw.y);
            float2 p2 = bf16x2_u32_to_float2(raw.z);
            float2 p3 = bf16x2_u32_to_float2(raw.w);
            vb[0] = p0.x * sb;
            vb[1] = p0.y * sb;
            vb[2] = p1.x * sb;
            vb[3] = p1.y * sb;
            vb[4] = p2.x * sb;
            vb[5] = p2.y * sb;
            vb[6] = p3.x * sb;
            vb[7] = p3.y * sb;
        }
#pragma unroll
        for (uint32_t j = 0u; j < 8u; ++j) {
            s_a.u32[t_dc0 + j][t_r2] = f32x2_to_bf16x2_u32(va[j], vb[j]);
        }
        __syncthreads();

#pragma unroll
        for (uint32_t nt = 0u; nt < 4u; ++nt) {
            acc[nt][0] = 0.0f;
            acc[nt][1] = 0.0f;
            acc[nt][2] = 0.0f;
            acc[nt][3] = 0.0f;
        }
        for (uint32_t k2 = 0u; k2 < k2_lim_tri; k2 += 8u) {
            uint32_t a0 = s_b.u32[m0 + g_id][k2 + t_in_g];
            uint32_t a1 = s_b.u32[m0 + g_id + 8u][k2 + t_in_g];
            uint32_t a2 = s_b.u32[m0 + g_id][k2 + t_in_g + 4u];
            uint32_t a3 = s_b.u32[m0 + g_id + 8u][k2 + t_in_g + 4u];
#pragma unroll
            for (uint32_t nt = 0u; nt < 4u; ++nt) {
                uint32_t n0 = n_base + nt * 8u;
                uint32_t b0 = s_a.u32[n0 + g_id][k2 + t_in_g];
                uint32_t b1 = s_a.u32[n0 + g_id][k2 + t_in_g + 4u];
                mma_m16n8k16_bf16(acc[nt][0], acc[nt][1], acc[nt][2], acc[nt][3], a0, a1, a2, a3, b0, b1, acc[nt][0],
                                  acc[nt][1], acc[nt][2], acc[nt][3]);
            }
        }
        __syncthreads();
        // Stage BF16x2 output in s_a[64][32] for 100% coalesced 128B uint4 global stores!
        {
            uint32_t r0 = m0 + g_id;
            uint32_t r1 = r0 + 8u;
#pragma unroll
            for (uint32_t nt = 0u; nt < 4u; ++nt) {
                uint32_t c_u32 = (n_base >> 1u) + nt * 4u + t_in_g;
                s_a.u32[r0][c_u32] = f32x2_to_bf16x2_u32(acc[nt][0], acc[nt][1]);
                s_a.u32[r1][c_u32] = f32x2_to_bf16x2_u32(acc[nt][2], acc[nt][3]);
            }
        }
        __syncthreads();
        {
            uint32_t sr0 = tid >> 3u;       // 0..31
            uint32_t sc0 = (tid & 7u) * 4u; // 0, 4, ..., 28 (8 threads = 128B coalesced!)
            uint32_t h_off = h * 32u;
            *reinterpret_cast<uint4*>(ws_w + sr0 * 64u + h_off + sc0) =
                *reinterpret_cast<const uint4*>(&s_a.u32[sr0][sc0]);
            *reinterpret_cast<uint4*>(ws_w + (sr0 + 32u) * 64u + h_off + sc0) =
                *reinterpret_cast<const uint4*>(&s_a.u32[sr0 + 32u][sc0]);
        }
        __syncthreads();
    }

    // Step 4: U = T @ (beta * V) -> ws_u (BF16x2 u32, [64, 64]).
    for (uint32_t h = 0u; h < 2u; ++h) {
        uint32_t d0 = h * 64u;
        float va[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        float vb[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        if (t_ra < bn) {
            float sa = s_beta[t_ra];
            const __nv_bfloat16* src =
                a.qkv_conv + static_cast<uint64_t>(t0 + t_ra) * kGdnConvDim + 4096u + hv * kGdnHeadDim + d0 + t_dc0;
            uint4 raw = *reinterpret_cast<const uint4*>(src);
            float2 p0 = bf16x2_u32_to_float2(raw.x);
            float2 p1 = bf16x2_u32_to_float2(raw.y);
            float2 p2 = bf16x2_u32_to_float2(raw.z);
            float2 p3 = bf16x2_u32_to_float2(raw.w);
            va[0] = p0.x * sa;
            va[1] = p0.y * sa;
            va[2] = p1.x * sa;
            va[3] = p1.y * sa;
            va[4] = p2.x * sa;
            va[5] = p2.y * sa;
            va[6] = p3.x * sa;
            va[7] = p3.y * sa;
        }
        if (t_rb < bn) {
            float sb = s_beta[t_rb];
            const __nv_bfloat16* src =
                a.qkv_conv + static_cast<uint64_t>(t0 + t_rb) * kGdnConvDim + 4096u + hv * kGdnHeadDim + d0 + t_dc0;
            uint4 raw = *reinterpret_cast<const uint4*>(src);
            float2 p0 = bf16x2_u32_to_float2(raw.x);
            float2 p1 = bf16x2_u32_to_float2(raw.y);
            float2 p2 = bf16x2_u32_to_float2(raw.z);
            float2 p3 = bf16x2_u32_to_float2(raw.w);
            vb[0] = p0.x * sb;
            vb[1] = p0.y * sb;
            vb[2] = p1.x * sb;
            vb[3] = p1.y * sb;
            vb[4] = p2.x * sb;
            vb[5] = p2.y * sb;
            vb[6] = p3.x * sb;
            vb[7] = p3.y * sb;
        }
#pragma unroll
        for (uint32_t j = 0u; j < 8u; ++j) {
            s_a.u32[t_dc0 + j][t_r2] = f32x2_to_bf16x2_u32(va[j], vb[j]);
        }
        __syncthreads();

#pragma unroll
        for (uint32_t nt = 0u; nt < 4u; ++nt) {
            acc[nt][0] = 0.0f;
            acc[nt][1] = 0.0f;
            acc[nt][2] = 0.0f;
            acc[nt][3] = 0.0f;
        }
        for (uint32_t k2 = 0u; k2 < k2_lim_tri; k2 += 8u) {
            uint32_t a0 = s_b.u32[m0 + g_id][k2 + t_in_g];
            uint32_t a1 = s_b.u32[m0 + g_id + 8u][k2 + t_in_g];
            uint32_t a2 = s_b.u32[m0 + g_id][k2 + t_in_g + 4u];
            uint32_t a3 = s_b.u32[m0 + g_id + 8u][k2 + t_in_g + 4u];
#pragma unroll
            for (uint32_t nt = 0u; nt < 4u; ++nt) {
                uint32_t n0 = n_base + nt * 8u;
                uint32_t b0 = s_a.u32[n0 + g_id][k2 + t_in_g];
                uint32_t b1 = s_a.u32[n0 + g_id][k2 + t_in_g + 4u];
                mma_m16n8k16_bf16(acc[nt][0], acc[nt][1], acc[nt][2], acc[nt][3], a0, a1, a2, a3, b0, b1, acc[nt][0],
                                  acc[nt][1], acc[nt][2], acc[nt][3]);
            }
        }
        __syncthreads();
        {
            uint32_t r0 = m0 + g_id;
            uint32_t r1 = r0 + 8u;
#pragma unroll
            for (uint32_t nt = 0u; nt < 4u; ++nt) {
                uint32_t c_u32 = (n_base >> 1u) + nt * 4u + t_in_g;
                s_a.u32[r0][c_u32] = f32x2_to_bf16x2_u32(acc[nt][0], acc[nt][1]);
                s_a.u32[r1][c_u32] = f32x2_to_bf16x2_u32(acc[nt][2], acc[nt][3]);
            }
        }
        __syncthreads();
        {
            uint32_t sr0 = tid >> 3u;
            uint32_t sc0 = (tid & 7u) * 4u;
            uint32_t h_off = h * 32u;
            *reinterpret_cast<uint4*>(ws_u + sr0 * 64u + h_off + sc0) =
                *reinterpret_cast<const uint4*>(&s_a.u32[sr0][sc0]);
            *reinterpret_cast<uint4*>(ws_u + (sr0 + 32u) * 64u + h_off + sc0) =
                *reinterpret_cast<const uint4*>(&s_a.u32[sr0 + 32u][sc0]);
        }
        __syncthreads();
    }

    // Step 5: Load ALL Q_norm & K_norm [64, 128] once -> P = lower_incl_diag(exp(G_i - G_j) * Q @ K^T) -> ws_p.
#pragma unroll
    for (uint32_t ri = 0u; ri < 4u; ++ri) {
        uint32_t r = f_r0 + ri * 16u;
        if (r < bn) {
            float sc_q = s_inv_q[r];
            float sc_k = s_inv_k[r];
            const __nv_bfloat16* row = a.qkv_conv + static_cast<uint64_t>(t0 + r) * kGdnConvDim;
            uint4 raw_q = *reinterpret_cast<const uint4*>(row + hk * kGdnHeadDim + f_c_bf);
            uint4 raw_k = *reinterpret_cast<const uint4*>(row + 2048u + hk * kGdnHeadDim + f_c_bf);
            float2 q0 = bf16x2_u32_to_float2(raw_q.x);
            float2 q1 = bf16x2_u32_to_float2(raw_q.y);
            float2 q2 = bf16x2_u32_to_float2(raw_q.z);
            float2 q3 = bf16x2_u32_to_float2(raw_q.w);
            *reinterpret_cast<uint4*>(&s_a.u32[r][f_c_u32]) = make_uint4(
                f32x2_to_bf16x2_u32(q0.x * sc_q, q0.y * sc_q), f32x2_to_bf16x2_u32(q1.x * sc_q, q1.y * sc_q),
                f32x2_to_bf16x2_u32(q2.x * sc_q, q2.y * sc_q), f32x2_to_bf16x2_u32(q3.x * sc_q, q3.y * sc_q));
            float2 k0 = bf16x2_u32_to_float2(raw_k.x);
            float2 k1 = bf16x2_u32_to_float2(raw_k.y);
            float2 k2 = bf16x2_u32_to_float2(raw_k.z);
            float2 k3 = bf16x2_u32_to_float2(raw_k.w);
            *reinterpret_cast<uint4*>(&s_b.u32[r][f_c_u32]) = make_uint4(
                f32x2_to_bf16x2_u32(k0.x * sc_k, k0.y * sc_k), f32x2_to_bf16x2_u32(k1.x * sc_k, k1.y * sc_k),
                f32x2_to_bf16x2_u32(k2.x * sc_k, k2.y * sc_k), f32x2_to_bf16x2_u32(k3.x * sc_k, k3.y * sc_k));
        } else {
            *reinterpret_cast<uint4*>(&s_a.u32[r][f_c_u32]) = make_uint4(0u, 0u, 0u, 0u);
            *reinterpret_cast<uint4*>(&s_b.u32[r][f_c_u32]) = make_uint4(0u, 0u, 0u, 0u);
        }
    }
    __syncthreads();

#pragma unroll
    for (uint32_t nt = 0u; nt < 4u; ++nt) {
        acc[nt][0] = 0.0f;
        acc[nt][1] = 0.0f;
        acc[nt][2] = 0.0f;
        acc[nt][3] = 0.0f;
    }
    if (n_base < m0 + 16u) {
#pragma unroll
        for (uint32_t k2 = 0u; k2 < 64u; k2 += 8u) {
            uint32_t a0 = s_a.u32[m0 + g_id][k2 + t_in_g];
            uint32_t a1 = s_a.u32[m0 + g_id + 8u][k2 + t_in_g];
            uint32_t a2 = s_a.u32[m0 + g_id][k2 + t_in_g + 4u];
            uint32_t a3 = s_a.u32[m0 + g_id + 8u][k2 + t_in_g + 4u];
#pragma unroll
            for (uint32_t nt = 0u; nt < 4u; ++nt) {
                uint32_t n0 = n_base + nt * 8u;
                if (n0 < m0 + 16u) {
                    uint32_t b0 = s_b.u32[n0 + g_id][k2 + t_in_g];
                    uint32_t b1 = s_b.u32[n0 + g_id][k2 + t_in_g + 4u];
                    mma_m16n8k16_bf16(acc[nt][0], acc[nt][1], acc[nt][2], acc[nt][3], a0, a1, a2, a3, b0, b1,
                                      acc[nt][0], acc[nt][1], acc[nt][2], acc[nt][3]);
                }
            }
        }
    }
    __syncthreads();

    {
        uint32_t r0 = m0 + g_id;
        uint32_t r1 = r0 + 8u;
        float g_r0 = (r0 < bn) ? s_G[r0] : 0.0f;
        float g_r1 = (r1 < bn) ? s_G[r1] : 0.0f;
#pragma unroll
        for (uint32_t nt = 0u; nt < 4u; ++nt) {
            uint32_t c0 = n_base + nt * 8u + 2u * t_in_g;
            uint32_t c1 = c0 + 1u;
            float g_c0 = (c0 < bn) ? s_G[c0] : 0.0f;
            float g_c1 = (c1 < bn) ? s_G[c1] : 0.0f;

            float p00 = (r0 < bn && c0 <= r0) ? (expf(g_r0 - g_c0) * acc[nt][0]) : 0.0f;
            float p01 = (r0 < bn && c1 <= r0) ? (expf(g_r0 - g_c1) * acc[nt][1]) : 0.0f;
            float p10 = (r1 < bn && c0 <= r1) ? (expf(g_r1 - g_c0) * acc[nt][2]) : 0.0f;
            float p11 = (r1 < bn && c1 <= r1) ? (expf(g_r1 - g_c1) * acc[nt][3]) : 0.0f;
            uint32_t c_u32 = (n_base >> 1u) + nt * 4u + t_in_g;
            s_a.u32[r0][c_u32] = f32x2_to_bf16x2_u32(p00, p01);
            s_a.u32[r1][c_u32] = f32x2_to_bf16x2_u32(p10, p11);
        }
    }
    __syncthreads();
    {
        uint32_t sr0 = tid >> 3u;
        uint32_t sc0 = (tid & 7u) * 4u;
        *reinterpret_cast<uint4*>(ws_p + sr0 * 32u + sc0) = *reinterpret_cast<const uint4*>(&s_a.u32[sr0][sc0]);
        *reinterpret_cast<uint4*>(ws_p + (sr0 + 32u) * 32u + sc0) =
            *reinterpret_cast<const uint4*>(&s_a.u32[sr0 + 32u][sc0]);
    }
}

// Chunkwise WY-GDN state scan & output emission with strictly FP32 recurrent state S_t (BF16 Tensor Core MMA).
// Grid: (32, 4, 1) (128 CTAs = 100% of RTX 4090 SMs, 0-conflict SMEM, coalesced uint4 ws_u), Block: (256, 1, 1) (4x2
// warps). Writes BF16 `core_attn_out[t, hv, v]` into `a.out_buf`; followed by `gdn_rmsnorm_gated` in-place.
__global__ void __launch_bounds__(256, 1) gdn_chunk64_state_scan_f32(GdnWyArgs a) {
    uint32_t hv = blockIdx.x;
    uint32_t v_blk = blockIdx.y;
    if (hv >= kGdnVHeads || v_blk >= 4u) {
        return;
    }
    uint32_t hk = hv >> 1u;
    uint32_t v_base = v_blk * 32u;
    uint32_t tid = threadIdx.x;
    uint32_t warp = tid >> 5u;   // 0..7
    uint32_t lane = tid & 31u;   // 0..31
    uint32_t wm = warp >> 1u;    // 0..3
    uint32_t wn = warp & 1u;     // 0..1
    uint32_t m0 = wm * 16u;      // 0, 16, 32, 48
    uint32_t n_base = wn * 16u;  // 0, 16 (2 N-tiles of 8 per warp)
    uint32_t g_id = lane >> 2u;  // 0..7
    uint32_t t_in_g = lane & 3u; // 0..3

    // Total SMEM = 16,896 + 8,704 + 17,408 + 4,608 + 256 = 47,872 B (<= 48 KiB static limit).
    alignas(16) __shared__ float s_S[128][33];
    alignas(16) __shared__ uint32_t s_S_t[32][68];
    alignas(16) __shared__ union {
        uint32_t u32[64][68];
        __nv_bfloat16 u_tmp[64][32];
    } s_X;
    alignas(16) __shared__ uint32_t s_U_t[32][36];
    __shared__ float s_sc[64];

    int32_t sl = a.slot[0];
    int32_t pos0 = a.position[0];
    float* state_head =
        (sl > 0)
            ? (reinterpret_cast<float*>(a.rec_state + static_cast<uint64_t>(sl) * a.rec_slot_stride + a.off_gdn_ssm) +
               static_cast<uint64_t>(a.gdn_layer_idx) * kGdnStateFloatsPerLayer +
               static_cast<uint64_t>(hv) * (kGdnHeadDim * kGdnHeadDim))
            : nullptr;

    // 100% 128B coalesced load of strictly FP32 recurrent state S[0..127, v_base..v_base+31].
    {
        uint32_t k_row0 = warp * 16u;
        if (state_head != nullptr && pos0 > 0) {
            const float* src = state_head + static_cast<uint64_t>(k_row0) * kGdnHeadDim + v_base + lane;
#pragma unroll
            for (uint32_t i = 0u; i < 16u; ++i) {
                s_S[k_row0 + i][lane] = src[i * kGdnHeadDim];
            }
        } else {
#pragma unroll
            for (uint32_t i = 0u; i < 16u; ++i) {
                s_S[k_row0 + i][lane] = 0.0f;
            }
        }
    }
    __syncthreads();

    uint32_t num_chunks = (a.tokens + kGdnWyChunk - 1u) / kGdnWyChunk;
    // 256 threads loading [64, 64] u32 via uint4: 16 threads/row x 16 rows/pass x 4 passes.
    uint32_t u4_r0 = tid >> 4u;        // 0..15
    uint32_t u4_c0 = (tid & 15u) * 4u; // 0, 4, ..., 60
    // 256 threads loading [64, 32] u32 (P) via uint4: 8 threads/row x 32 rows/pass x 2 passes.
    uint32_t p4_r0 = tid >> 3u;       // 0..31
    uint32_t p4_c0 = (tid & 7u) * 4u; // 0, 4, ..., 28
    // 256 threads loading [64, 128] bf16 via uint4 (8 bf16/thread): 16 threads/row x 16 rows/pass x 4 passes.
    uint32_t q8_r0 = tid >> 4u;           // 0..15
    uint32_t q8_c_bf = (tid & 15u) * 8u;  // 0, 8, ..., 120
    uint32_t q8_c_u32 = (tid & 15u) * 4u; // 0, 4, ..., 60
    // 256 threads loading [64, 32] bf16 (ws_u) via uint4: 4 threads/row x 64 rows = 256 threads (1 load/thread!).
    uint32_t ur_u = tid >> 2u;        // 0..63
    uint32_t uc4_u = (tid & 3u) * 4u; // 0, 4, 8, 12 u32 (= 0, 8, 16, 24 bf16)
    // 0-bank-conflict K_end^T load: warp selects d-group (`k_dc0 = warp * 8`), lane selects token-pair (`k_r2 = lane`)!
    uint32_t k_r2 = lane;       // 0..31
    uint32_t k_dc0 = warp * 8u; // 0, 8, ..., 56

    for (uint32_t c = 0u; c < num_chunks; ++c) {
        uint32_t t0 = c * kGdnWyChunk;
        uint32_t bn = a.tokens - t0;
        if (bn > kGdnWyChunk) {
            bn = kGdnWyChunk;
        }

        const float* ws_base = a.wy_ws + (static_cast<uint64_t>(c) * kGdnVHeads + hv) * kGdnWyStride;
        const uint32_t* ws_w = reinterpret_cast<const uint32_t*>(ws_base + kGdnWyOffW);
        const uint32_t* ws_u = reinterpret_cast<const uint32_t*>(ws_base + kGdnWyOffU);
        const uint32_t* ws_p = reinterpret_cast<const uint32_t*>(ws_base + kGdnWyOffP);
        const float* ws_q_scale = ws_base + kGdnWyOffQScale;
        const float* ws_k_end_scale = ws_base + kGdnWyOffKEndSc;
        float c_dec = ws_base[kGdnWyOffGEnd];

        // Pack chunk-start FP32 S[128][32] -> BF16x2 s_S_t[32][64] (0-conflict write!) AND load ALL W[64, 128]!
        {
            uint32_t v0 = warp * 4u;
            uint32_t k2a = lane;
            uint32_t k2b = lane + 32u;
#pragma unroll
            for (uint32_t vi = 0u; vi < 4u; ++vi) {
                uint32_t v = v0 + vi;
                s_S_t[v][k2a] = f32x2_to_bf16x2_u32(s_S[2u * k2a][v], s_S[2u * k2a + 1u][v]);
                s_S_t[v][k2b] = f32x2_to_bf16x2_u32(s_S[2u * k2b][v], s_S[2u * k2b + 1u][v]);
            }
        }
#pragma unroll
        for (uint32_t ri = 0u; ri < 4u; ++ri) {
            uint32_t r = u4_r0 + ri * 16u;
            *reinterpret_cast<uint4*>(&s_X.u32[r][u4_c0]) = *reinterpret_cast<const uint4*>(ws_w + r * 64u + u4_c0);
        }
        __syncthreads();

        // Substep 2.1: U_new = U - W @ S -> s_U_t[32][36] (BF16x2).
        float acc[2][4] = {{0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f}};
#pragma unroll
        for (uint32_t k2 = 0u; k2 < 64u; k2 += 8u) {
            uint32_t a0 = s_X.u32[m0 + g_id][k2 + t_in_g];
            uint32_t a1 = s_X.u32[m0 + g_id + 8u][k2 + t_in_g];
            uint32_t a2 = s_X.u32[m0 + g_id][k2 + t_in_g + 4u];
            uint32_t a3 = s_X.u32[m0 + g_id + 8u][k2 + t_in_g + 4u];
#pragma unroll
            for (uint32_t nt = 0u; nt < 2u; ++nt) {
                uint32_t n0 = n_base + nt * 8u;
                uint32_t b0 = s_S_t[n0 + g_id][k2 + t_in_g];
                uint32_t b1 = s_S_t[n0 + g_id][k2 + t_in_g + 4u];
                mma_m16n8k16_bf16(acc[nt][0], acc[nt][1], acc[nt][2], acc[nt][3], a0, a1, a2, a3, b0, b1, acc[nt][0],
                                  acc[nt][1], acc[nt][2], acc[nt][3]);
            }
        }
        __syncthreads();

        // 100% coalesced load of ws_u[0..63, v_base..v_base+31] (1 uint4/thread!) into s_X.u_tmp!
        *reinterpret_cast<uint4*>(&s_X.u_tmp[ur_u][uc4_u * 2u]) =
            *reinterpret_cast<const uint4*>(ws_u + ur_u * 64u + (v_base >> 1u) + uc4_u);
        if (tid < kGdnWyChunk) {
            s_sc[tid] = ws_q_scale[tid];
        }
        __syncthreads();

        {
            uint32_t r0 = m0 + g_id;
            uint32_t r1 = r0 + 8u;
#pragma unroll
            for (uint32_t nt = 0u; nt < 2u; ++nt) {
                uint32_t c0 = n_base + nt * 8u + 2u * t_in_g;
                if (r0 < bn) {
                    s_X.u_tmp[r0][c0] = __float2bfloat16(__bfloat162float(s_X.u_tmp[r0][c0]) - acc[nt][0]);
                    s_X.u_tmp[r0][c0 + 1u] = __float2bfloat16(__bfloat162float(s_X.u_tmp[r0][c0 + 1u]) - acc[nt][1]);
                } else {
                    s_X.u_tmp[r0][c0] = __float2bfloat16(0.0f);
                    s_X.u_tmp[r0][c0 + 1u] = __float2bfloat16(0.0f);
                }
                if (r1 < bn) {
                    s_X.u_tmp[r1][c0] = __float2bfloat16(__bfloat162float(s_X.u_tmp[r1][c0]) - acc[nt][2]);
                    s_X.u_tmp[r1][c0 + 1u] = __float2bfloat16(__bfloat162float(s_X.u_tmp[r1][c0 + 1u]) - acc[nt][3]);
                } else {
                    s_X.u_tmp[r1][c0] = __float2bfloat16(0.0f);
                    s_X.u_tmp[r1][c0 + 1u] = __float2bfloat16(0.0f);
                }
            }
        }
        __syncthreads();

        // Pack s_X.u_tmp[64][32] -> transposed BF16x2 s_U_t[32][32] (0-conflict write: warp covers 4 v-cols, lane
        // covers t2!).
        {
            uint32_t v0 = warp * 4u;
#pragma unroll
            for (uint32_t vi = 0u; vi < 4u; ++vi) {
                uint32_t v = v0 + vi;
                __nv_bfloat162 b2 = make_bfloat162(s_X.u_tmp[2u * lane][v], s_X.u_tmp[2u * lane + 1u][v]);
                uint32_t u;
                memcpy(&u, &b2, sizeof(u));
                s_U_t[v][lane] = u;
            }
        }
        __syncthreads();

        // Substep 2.2: O = Q_dec @ S + P @ U_new -> write BF16 a.out_buf.
#pragma unroll
        for (uint32_t ri = 0u; ri < 4u; ++ri) {
            uint32_t r = q8_r0 + ri * 16u;
            if (r < bn) {
                float sc = s_sc[r];
                const __nv_bfloat16* src =
                    a.qkv_conv + static_cast<uint64_t>(t0 + r) * kGdnConvDim + hk * kGdnHeadDim + q8_c_bf;
                uint4 raw = *reinterpret_cast<const uint4*>(src);
                float2 p0 = bf16x2_u32_to_float2(raw.x);
                float2 p1 = bf16x2_u32_to_float2(raw.y);
                float2 p2 = bf16x2_u32_to_float2(raw.z);
                float2 p3 = bf16x2_u32_to_float2(raw.w);
                *reinterpret_cast<uint4*>(&s_X.u32[r][q8_c_u32]) =
                    make_uint4(f32x2_to_bf16x2_u32(p0.x * sc, p0.y * sc), f32x2_to_bf16x2_u32(p1.x * sc, p1.y * sc),
                               f32x2_to_bf16x2_u32(p2.x * sc, p2.y * sc), f32x2_to_bf16x2_u32(p3.x * sc, p3.y * sc));
            } else {
                *reinterpret_cast<uint4*>(&s_X.u32[r][q8_c_u32]) = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        __syncthreads();

        acc[0][0] = 0.0f;
        acc[0][1] = 0.0f;
        acc[0][2] = 0.0f;
        acc[0][3] = 0.0f;
        acc[1][0] = 0.0f;
        acc[1][1] = 0.0f;
        acc[1][2] = 0.0f;
        acc[1][3] = 0.0f;
#pragma unroll
        for (uint32_t k2 = 0u; k2 < 64u; k2 += 8u) {
            uint32_t a0 = s_X.u32[m0 + g_id][k2 + t_in_g];
            uint32_t a1 = s_X.u32[m0 + g_id + 8u][k2 + t_in_g];
            uint32_t a2 = s_X.u32[m0 + g_id][k2 + t_in_g + 4u];
            uint32_t a3 = s_X.u32[m0 + g_id + 8u][k2 + t_in_g + 4u];
#pragma unroll
            for (uint32_t nt = 0u; nt < 2u; ++nt) {
                uint32_t n0 = n_base + nt * 8u;
                uint32_t b0 = s_S_t[n0 + g_id][k2 + t_in_g];
                uint32_t b1 = s_S_t[n0 + g_id][k2 + t_in_g + 4u];
                mma_m16n8k16_bf16(acc[nt][0], acc[nt][1], acc[nt][2], acc[nt][3], a0, a1, a2, a3, b0, b1, acc[nt][0],
                                  acc[nt][1], acc[nt][2], acc[nt][3]);
            }
        }
        __syncthreads();

        // Load P[64, 32] (BF16x2 u32) into s_X and accumulate lower-triangular P @ U_new.
        *reinterpret_cast<uint4*>(&s_X.u32[p4_r0][p4_c0]) = *reinterpret_cast<const uint4*>(ws_p + p4_r0 * 32u + p4_c0);
        *reinterpret_cast<uint4*>(&s_X.u32[p4_r0 + 32u][p4_c0]) =
            *reinterpret_cast<const uint4*>(ws_p + (p4_r0 + 32u) * 32u + p4_c0);
        if (tid < kGdnWyChunk) {
            s_sc[tid] = ws_k_end_scale[tid];
        }
        __syncthreads();

        uint32_t k2_lim_tri = (m0 + 16u) >> 1u;
        for (uint32_t k2 = 0u; k2 < k2_lim_tri; k2 += 8u) {
            uint32_t a0 = s_X.u32[m0 + g_id][k2 + t_in_g];
            uint32_t a1 = s_X.u32[m0 + g_id + 8u][k2 + t_in_g];
            uint32_t a2 = s_X.u32[m0 + g_id][k2 + t_in_g + 4u];
            uint32_t a3 = s_X.u32[m0 + g_id + 8u][k2 + t_in_g + 4u];
#pragma unroll
            for (uint32_t nt = 0u; nt < 2u; ++nt) {
                uint32_t n0 = n_base + nt * 8u;
                uint32_t b0 = s_U_t[n0 + g_id][k2 + t_in_g];
                uint32_t b1 = s_U_t[n0 + g_id][k2 + t_in_g + 4u];
                mma_m16n8k16_bf16(acc[nt][0], acc[nt][1], acc[nt][2], acc[nt][3], a0, a1, a2, a3, b0, b1, acc[nt][0],
                                  acc[nt][1], acc[nt][2], acc[nt][3]);
            }
        }
        __syncthreads();

        // Stage BF16 output in s_X.u_tmp[64][32] for 100% coalesced 64B global stores!
        {
            uint32_t r0 = m0 + g_id;
            uint32_t r1 = r0 + 8u;
#pragma unroll
            for (uint32_t nt = 0u; nt < 2u; ++nt) {
                uint32_t c0 = n_base + nt * 8u + 2u * t_in_g;
                *reinterpret_cast<__nv_bfloat162*>(&s_X.u_tmp[r0][c0]) = __floats2bfloat162_rn(acc[nt][0], acc[nt][1]);
                *reinterpret_cast<__nv_bfloat162*>(&s_X.u_tmp[r1][c0]) = __floats2bfloat162_rn(acc[nt][2], acc[nt][3]);
            }
        }
        __syncthreads();
        if (ur_u < bn) {
            *reinterpret_cast<uint4*>(a.out_buf + static_cast<uint64_t>(t0 + ur_u) * 4096u + hv * kGdnHeadDim + v_base +
                                      uc4_u * 2u) = *reinterpret_cast<const uint4*>(&s_X.u_tmp[ur_u][uc4_u * 2u]);
        }
        __syncthreads();

        // Substep 2.3: S = c_dec * S + K_end^T @ U_new (strictly FP32 state update in s_S[128][33]).
        if (c + 1u < num_chunks || (state_head != nullptr && a.commit_state != 0u)) {
            uint32_t ra = 2u * k_r2;
            uint32_t rb = ra + 1u;
            for (uint32_t h = 0u; h < 2u; ++h) {
                uint32_t d0 = h * 64u;
                float va[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
                float vb[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
                if (ra < bn) {
                    float sa = s_sc[ra];
                    const __nv_bfloat16* src = a.qkv_conv + static_cast<uint64_t>(t0 + ra) * kGdnConvDim + 2048u +
                                               hk * kGdnHeadDim + d0 + k_dc0;
                    uint4 raw = *reinterpret_cast<const uint4*>(src);
                    float2 p0 = bf16x2_u32_to_float2(raw.x);
                    float2 p1 = bf16x2_u32_to_float2(raw.y);
                    float2 p2 = bf16x2_u32_to_float2(raw.z);
                    float2 p3 = bf16x2_u32_to_float2(raw.w);
                    va[0] = p0.x * sa;
                    va[1] = p0.y * sa;
                    va[2] = p1.x * sa;
                    va[3] = p1.y * sa;
                    va[4] = p2.x * sa;
                    va[5] = p2.y * sa;
                    va[6] = p3.x * sa;
                    va[7] = p3.y * sa;
                }
                if (rb < bn) {
                    float sb = s_sc[rb];
                    const __nv_bfloat16* src = a.qkv_conv + static_cast<uint64_t>(t0 + rb) * kGdnConvDim + 2048u +
                                               hk * kGdnHeadDim + d0 + k_dc0;
                    uint4 raw = *reinterpret_cast<const uint4*>(src);
                    float2 p0 = bf16x2_u32_to_float2(raw.x);
                    float2 p1 = bf16x2_u32_to_float2(raw.y);
                    float2 p2 = bf16x2_u32_to_float2(raw.z);
                    float2 p3 = bf16x2_u32_to_float2(raw.w);
                    vb[0] = p0.x * sb;
                    vb[1] = p0.y * sb;
                    vb[2] = p1.x * sb;
                    vb[3] = p1.y * sb;
                    vb[4] = p2.x * sb;
                    vb[5] = p2.y * sb;
                    vb[6] = p3.x * sb;
                    vb[7] = p3.y * sb;
                }
#pragma unroll
                for (uint32_t j = 0u; j < 8u; ++j) {
                    s_X.u32[k_dc0 + j][k_r2] = f32x2_to_bf16x2_u32(va[j], vb[j]);
                }
                __syncthreads();

                uint32_t d_r0 = d0 + m0 + g_id;
                uint32_t d_r1 = d_r0 + 8u;
#pragma unroll
                for (uint32_t nt = 0u; nt < 2u; ++nt) {
                    uint32_t c0 = n_base + nt * 8u + 2u * t_in_g;
                    acc[nt][0] = c_dec * s_S[d_r0][c0];
                    acc[nt][1] = c_dec * s_S[d_r0][c0 + 1u];
                    acc[nt][2] = c_dec * s_S[d_r1][c0];
                    acc[nt][3] = c_dec * s_S[d_r1][c0 + 1u];
                }

#pragma unroll
                for (uint32_t k2 = 0u; k2 < 32u; k2 += 8u) {
                    uint32_t a0 = s_X.u32[m0 + g_id][k2 + t_in_g];
                    uint32_t a1 = s_X.u32[m0 + g_id + 8u][k2 + t_in_g];
                    uint32_t a2 = s_X.u32[m0 + g_id][k2 + t_in_g + 4u];
                    uint32_t a3 = s_X.u32[m0 + g_id + 8u][k2 + t_in_g + 4u];
#pragma unroll
                    for (uint32_t nt = 0u; nt < 2u; ++nt) {
                        uint32_t n0 = n_base + nt * 8u;
                        uint32_t b0 = s_U_t[n0 + g_id][k2 + t_in_g];
                        uint32_t b1 = s_U_t[n0 + g_id][k2 + t_in_g + 4u];
                        mma_m16n8k16_bf16(acc[nt][0], acc[nt][1], acc[nt][2], acc[nt][3], a0, a1, a2, a3, b0, b1,
                                          acc[nt][0], acc[nt][1], acc[nt][2], acc[nt][3]);
                    }
                }

#pragma unroll
                for (uint32_t nt = 0u; nt < 2u; ++nt) {
                    uint32_t c0 = n_base + nt * 8u + 2u * t_in_g;
                    s_S[d_r0][c0] = acc[nt][0];
                    s_S[d_r0][c0 + 1u] = acc[nt][1];
                    s_S[d_r1][c0] = acc[nt][2];
                    s_S[d_r1][c0 + 1u] = acc[nt][3];
                }
                __syncthreads();
            }
        }
    }

    if (state_head != nullptr && a.commit_state != 0u) {
        uint32_t k_row0 = warp * 16u;
        float* dst = state_head + static_cast<uint64_t>(k_row0) * kGdnHeadDim + v_base + lane;
#pragma unroll
        for (uint32_t i = 0u; i < 16u; ++i) {
            dst[i * kGdnHeadDim] = s_S[k_row0 + i][lane];
        }
    }
}

// Packed launch struct for fused 128-CTA M=1 `gdn_conv_recurrence_m1` (112 B).
struct GdnConvRecM1Args {
    const __nv_bfloat16* qkv_in; // [1, 12352] (QKV:0..8191, Z:8192..12287, A:12288..12319, B:12320..12351)
    const __nv_bfloat16* conv_w; // [8192, 4]
    const __nv_bfloat16* a_log;  // [32]
    const __nv_bfloat16* dt_bias;
    const __nv_bfloat16* norm_w; // [128]
    const int32_t* position;     // [1]
    const int32_t* slot;         // [1]
    uint8_t* rec_state;          // per_seq state base (vram_vmm)
    __nv_bfloat16* out_buf;      // [1, 4096]
    uint32_t* sync_buf; // [256] u32 vram_static (0..127: f32 partial_sq[32][4], 128..159: v_done, 160..175: hk_done)
    uint64_t rec_slot_stride;
    uint64_t off_gdn_conv;
    uint64_t off_gdn_ssm;
    uint32_t gdn_layer_idx;
    uint32_t commit_state;
};
static_assert(sizeof(GdnConvRecM1Args) == 112u, "GdnConvRecM1Args size mismatch");

// Fused 128-CTA zero-transpose M=1 GDN Conv1d+SiLU + exact-FP32 Recurrence + Last-Block-Wins RMSNormGated!
// Eliminates all 30 `gdn_conv1d_silu` launches and scales GDN from 32 CTAs (25% SMs) to 128 CTAs (100% SMs),
// High-occupancy 256-CTA M=1 GDN Conv1d + Exact-FP32 Recurrence + RMSNormGated (`tokens == 1`).
// 16 K-slices x 16 V-cols per CTA -> only `st[8]`/thread (<=48 regs, 2x occupancy = 256 CTAs across 128 SMs!).
// Grid: (32, 8, 1), Block: (256, 1, 1).
__global__ void __launch_bounds__(256, 4) gdn_conv_recurrence_m1(GdnConvRecM1Args a) {
    __shared__ float s_q[kGdnHeadDim];
    __shared__ float s_k[kGdnHeadDim];
    __shared__ float s_v[16];
    __shared__ float s_red[16][16];
    __shared__ float s_red2[16][16];
    __shared__ float s_decay;
    __shared__ float s_beta;
    __shared__ uint32_t s_commit_qk;
    __shared__ uint32_t s_is_last;

    uint32_t hv = blockIdx.x;
    uint32_t v_blk = blockIdx.y;
    if (hv >= kGdnVHeads || v_blk >= 8u) {
        return;
    }
    uint32_t hk = hv >> 1u;
    uint32_t v_base = v_blk * 16u;
    uint32_t tid = threadIdx.x;
    uint32_t warp = tid >> 5u; // 0..7
    uint32_t lane = tid & 31u; // 0..31
    uint32_t k_sl = tid >> 4u; // 0..15 -> K-slice k_sl*8 .. k_sl*8+7
    uint32_t v_ln = tid & 15u; // 0..15 -> V-col v_base + v_ln (64B coalesced!)
    uint32_t k_base = k_sl * 8u;

    int32_t sl = a.slot[0];
    int32_t pos0 = a.position[0];
    uint8_t* slot_base = (sl > 0) ? (a.rec_state + static_cast<uint64_t>(sl) * a.rec_slot_stride) : nullptr;
    __nv_bfloat16* st_conv = (slot_base != nullptr) ? (reinterpret_cast<__nv_bfloat16*>(slot_base + a.off_gdn_conv) +
                                                       static_cast<uint64_t>(a.gdn_layer_idx) * kGdnConvElemsPerLayer)
                                                    : nullptr;
    float* state_head = (slot_base != nullptr) ? (reinterpret_cast<float*>(slot_base + a.off_gdn_ssm) +
                                                  static_cast<uint64_t>(a.gdn_layer_idx) * kGdnStateFloatsPerLayer +
                                                  static_cast<uint64_t>(hv) * (kGdnHeadDim * kGdnHeadDim))
                                               : nullptr;

    // 1. Issue 64B-coalesced streaming state loads S[k_base..k_base+7, v_base+v_ln] FIRST!
    float st[8];
    if (state_head != nullptr && pos0 > 0) {
        const float* src = state_head + static_cast<uint64_t>(k_base) * kGdnHeadDim + v_base + v_ln;
#pragma unroll
        for (uint32_t i = 0u; i < 8u; ++i) {
            float v;
            asm volatile("ld.global.cs.f32 %0, [%1];" : "=f"(v) : "l"(src + static_cast<uint64_t>(i) * kGdnHeadDim));
            st[i] = v;
        }
    } else {
#pragma unroll
        for (uint32_t i = 0u; i < 8u; ++i) {
            st[i] = 0.0f;
        }
    }

    // 2. Inline Conv1d + SiLU + L2-norm across Warps 0 (Q), 1 (K), 2 (V + decay/beta), overlapping state DRAM latency!
    constexpr float kInvSqrtD = 0.08838834764831845f; // 1 / sqrt(128)
    __nv_bfloat16 qk_h1[4], qk_h2[4], qk_x[4];

    if (warp < 2u) {
        uint32_t ch_base = (warp == 0u) ? (hk * kGdnHeadDim) : (2048u + hk * kGdnHeadDim);
        float vals[4];
#pragma unroll
        for (uint32_t j = 0u; j < 4u; ++j) {
            uint32_t ch = ch_base + j * 32u + lane;
            __nv_bfloat16 b0 =
                (st_conv != nullptr && pos0 > 0) ? st_conv[0u * kGdnConvDim + ch] : __float2bfloat16(0.0f);
            __nv_bfloat16 b1 =
                (st_conv != nullptr && pos0 > 0) ? st_conv[1u * kGdnConvDim + ch] : __float2bfloat16(0.0f);
            __nv_bfloat16 b2 =
                (st_conv != nullptr && pos0 > 0) ? st_conv[2u * kGdnConvDim + ch] : __float2bfloat16(0.0f);
            __nv_bfloat16 bx = a.qkv_in[ch];
            qk_h1[j] = b1;
            qk_h2[j] = b2;
            qk_x[j] = bx;
            uint2 cw = *reinterpret_cast<const uint2*>(a.conv_w + static_cast<uint64_t>(ch) * 4u);
            float2 w01 = bf16x2_u32_to_float2(cw.x);
            float2 w23 = bf16x2_u32_to_float2(cw.y);
            float cv = w01.x * __bfloat162float(b0) + w01.y * __bfloat162float(b1) + w23.x * __bfloat162float(b2) +
                       w23.y * __bfloat162float(bx);
            vals[j] = __bfloat162float(__float2bfloat16(silu_dev(cv)));
        }
        float sq0 = warp_reduce_sum(vals[0] * vals[0]);
        float sq1 = warp_reduce_sum(vals[1] * vals[1]);
        float sq2 = warp_reduce_sum(vals[2] * vals[2]);
        float sq3 = warp_reduce_sum(vals[3] * vals[3]);
        float norm_sq = __shfl_sync(0xFFFFFFFFu, ((sq0 + sq1) + sq2) + sq3, 0);
        float inv_n = rsqrtf(norm_sq + 1e-6f);
        if (warp == 0u) {
            float sc = inv_n * kInvSqrtD;
            s_q[0u + lane] = vals[0] * sc;
            s_q[32u + lane] = vals[1] * sc;
            s_q[64u + lane] = vals[2] * sc;
            s_q[96u + lane] = vals[3] * sc;
        } else {
            s_k[0u + lane] = vals[0] * inv_n;
            s_k[32u + lane] = vals[1] * inv_n;
            s_k[64u + lane] = vals[2] * inv_n;
            s_k[96u + lane] = vals[3] * inv_n;
        }
    } else if (warp == 2u) {
        if (lane < 16u) {
            uint32_t ch = 4096u + hv * kGdnHeadDim + v_base + lane;
            __nv_bfloat16 b0 =
                (st_conv != nullptr && pos0 > 0) ? st_conv[0u * kGdnConvDim + ch] : __float2bfloat16(0.0f);
            __nv_bfloat16 b1 =
                (st_conv != nullptr && pos0 > 0) ? st_conv[1u * kGdnConvDim + ch] : __float2bfloat16(0.0f);
            __nv_bfloat16 b2 =
                (st_conv != nullptr && pos0 > 0) ? st_conv[2u * kGdnConvDim + ch] : __float2bfloat16(0.0f);
            __nv_bfloat16 bx = a.qkv_in[ch];
            uint2 cw = *reinterpret_cast<const uint2*>(a.conv_w + static_cast<uint64_t>(ch) * 4u);
            float2 w01 = bf16x2_u32_to_float2(cw.x);
            float2 w23 = bf16x2_u32_to_float2(cw.y);
            float cv = w01.x * __bfloat162float(b0) + w01.y * __bfloat162float(b1) + w23.x * __bfloat162float(b2) +
                       w23.y * __bfloat162float(bx);
            s_v[lane] = __bfloat162float(__float2bfloat16(silu_dev(cv)));
            // V channels are 100% unique per `(hv, v_blk)` -> race-free immediate commit!
            if (st_conv != nullptr && a.commit_state != 0u) {
                st_conv[0u * kGdnConvDim + ch] = b1;
                st_conv[1u * kGdnConvDim + ch] = b2;
                st_conv[2u * kGdnConvDim + ch] = bx;
            }
        }
        if (lane == 0u) {
            float neg_exp_a_log = -expf(__bfloat162float(a.a_log[hv]));
            float dt_b = __bfloat162float(a.dt_bias[hv]);
            float a_val = __bfloat162float(a.qkv_in[12288u + hv]);
            float b_val = __bfloat162float(a.qkv_in[12320u + hv]);
            s_decay = expf(neg_exp_a_log * softplus_dev(a_val + dt_b));
            s_beta = sigmoid_dev(b_val);
            s_commit_qk = 0u;
            s_is_last = 0u;
        }
    }
    __syncthreads();

    // All 16 CTAs sharing `hk` have finished reading `st_conv[Q, K]`; the 16th CTA commits Q/K conv taps race-free!
    if (tid == 0u && st_conv != nullptr && a.commit_state != 0u) {
        uint32_t c = atomicAdd(&a.sync_buf[288u + hk], 1u);
        if (c == 15u) {
            s_commit_qk = 1u;
            a.sync_buf[288u + hk] = 0u;
        }
    }

    // 3. Exact-FP32 GDN recurrence (`st[8]`/thread -> <=48 regs, 2x occupancy).
    float dec = s_decay;
    float beta = s_beta;
    float p_kv = 0.0f;
#pragma unroll
    for (uint32_t i = 0u; i < 8u; ++i) {
        st[i] *= dec;
        p_kv = fmaf(st[i], s_k[k_base + i], p_kv);
    }
    s_red[k_sl][v_ln] = p_kv;
    __syncthreads();

    if (s_commit_qk != 0u && warp < 2u) {
        uint32_t ch_base = (warp == 0u) ? (hk * kGdnHeadDim) : (2048u + hk * kGdnHeadDim);
#pragma unroll
        for (uint32_t j = 0u; j < 4u; ++j) {
            uint32_t ch = ch_base + j * 32u + lane;
            st_conv[0u * kGdnConvDim + ch] = qk_h1[j];
            st_conv[1u * kGdnConvDim + ch] = qk_h2[j];
            st_conv[2u * kGdnConvDim + ch] = qk_x[j];
        }
    }

    float kv_mem = (((s_red[0][v_ln] + s_red[1][v_ln]) + (s_red[2][v_ln] + s_red[3][v_ln])) +
                    ((s_red[4][v_ln] + s_red[5][v_ln]) + (s_red[6][v_ln] + s_red[7][v_ln]))) +
                   (((s_red[8][v_ln] + s_red[9][v_ln]) + (s_red[10][v_ln] + s_red[11][v_ln])) +
                    ((s_red[12][v_ln] + s_red[13][v_ln]) + (s_red[14][v_ln] + s_red[15][v_ln])));
    float dv = (s_v[v_ln] - kv_mem) * beta;

    float p_out = 0.0f;
#pragma unroll
    for (uint32_t i = 0u; i < 8u; ++i) {
        float ns = fmaf(s_k[k_base + i], dv, st[i]);
        st[i] = ns;
        p_out = fmaf(ns, s_q[k_base + i], p_out);
    }
    if (state_head != nullptr && a.commit_state != 0u) {
        float* dst = state_head + static_cast<uint64_t>(k_base) * kGdnHeadDim + v_base + v_ln;
#pragma unroll
        for (uint32_t i = 0u; i < 8u; ++i) {
            asm volatile("st.global.cs.f32 [%0], %1;" ::"l"(dst + static_cast<uint64_t>(i) * kGdnHeadDim), "f"(st[i]));
        }
    }
    s_red2[k_sl][v_ln] = p_out;
    __syncthreads();

    // 4. Warp 0 (`lane < 16`) writes BF16 core_attn_out + partial sum_sq; 8th arriving CTA executes fused RMSNormGated!
    if (warp == 0u) {
        float out_f = 0.0f;
        if (lane < 16u) {
            float tot_out = (((s_red2[0][lane] + s_red2[1][lane]) + (s_red2[2][lane] + s_red2[3][lane])) +
                             ((s_red2[4][lane] + s_red2[5][lane]) + (s_red2[6][lane] + s_red2[7][lane]))) +
                            (((s_red2[8][lane] + s_red2[9][lane]) + (s_red2[10][lane] + s_red2[11][lane])) +
                             ((s_red2[12][lane] + s_red2[13][lane]) + (s_red2[14][lane] + s_red2[15][lane])));
            __nv_bfloat16 out_bf = __float2bfloat16(tot_out);
            out_f = __bfloat162float(out_bf);
            a.out_buf[hv * kGdnHeadDim + v_base + lane] = out_bf;
        }
        float sq = warp_reduce_sum(out_f * out_f);
        if (lane == 0u) {
            reinterpret_cast<float*>(a.sync_buf)[hv * 8u + v_blk] = sq;
        }
        __threadfence();
        __syncwarp();
        if (lane == 0u) {
            uint32_t done = atomicAdd(&a.sync_buf[256u + hv], 1u);
            if (done == 7u) {
                s_is_last = 1u;
                a.sync_buf[256u + hv] = 0u;
            }
        }
    }
    __syncthreads();

    if (s_is_last != 0u && tid < kGdnHeadDim) {
        const float* psq = reinterpret_cast<const float*>(a.sync_buf) + hv * 8u;
        float s0 = (__ldcg(psq + 0u) + __ldcg(psq + 1u)) + (__ldcg(psq + 2u) + __ldcg(psq + 3u));
        float s1 = (__ldcg(psq + 4u) + __ldcg(psq + 5u)) + (__ldcg(psq + 6u) + __ldcg(psq + 7u));
        float inv_rms = rsqrtf((s0 + s1) * (1.0f / static_cast<float>(kGdnHeadDim)) + 1e-6f);
        uint16_t raw_o = __ldcg(reinterpret_cast<const uint16_t*>(a.out_buf) + hv * kGdnHeadDim + tid);
        __nv_bfloat16 o_bf;
        memcpy(&o_bf, &raw_o, sizeof(o_bf));
        float n = __bfloat162float(__float2bfloat16(__bfloat162float(o_bf) * inv_rms));
        float nw = __bfloat162float(a.norm_w[tid]);
        float z = __bfloat162float(a.qkv_in[8192u + hv * kGdnHeadDim + tid]);
        a.out_buf[hv * kGdnHeadDim + tid] = __float2bfloat16((nw * n) * sigmoid_dev(z));
    }
}

} // extern "C"
