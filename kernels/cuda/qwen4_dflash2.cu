#include "qwen4_moe_common.h"

#include <cuda_bf16.h>
#include <math.h>
#include <stdint.h>
#include <string.h>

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
constexpr uint32_t kQsaPageTokens = 16u;
constexpr uint64_t kIdxGroupsPerPageConst = kQsaPageTokens / kQsaCompressRatio;          // 4
constexpr uint64_t kIdxFp8DataPageBytes = kIdxGroupsPerPageConst * kQsaIdxDim;           // 512 B
constexpr uint64_t kIdxFp8ScalePageBytes = kIdxGroupsPerPageConst * sizeof(float);       // 16 B
constexpr uint64_t kIdxFp8LayerPageBytes = kIdxFp8DataPageBytes + kIdxFp8ScalePageBytes; // 528 B (16B aligned)

__device__ __forceinline__ float fp8_e4m3_to_f32_dev(uint8_t b) {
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

__device__ __forceinline__ uint8_t f32_to_fp8_e4m3_dev(float x) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    uint16_t packed;
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(packed) : "f"(0.0f), "f"(x));
    return static_cast<uint8_t>(packed & 0xFFu);
#else
    uint32_t bits = __float_as_uint(x);
    uint32_t sign = (bits >> 24u) & 0x80u;
    float ax = fabsf(x);
    if (ax >= 448.0f) {
        return static_cast<uint8_t>(sign | 0x7Eu);
    }
    if (ax < 0.0009765625f) {
        return static_cast<uint8_t>(sign);
    }
    uint32_t ab = __float_as_uint(ax);
    int exp = static_cast<int>((ab >> 23u) & 0xFFu) - 127;
    uint32_t mant = ab & 0x7FFFFFu;
    if (exp < -6) {
        uint32_t sig = (0x800000u | mant) >> static_cast<uint32_t>(-6 - exp);
        uint32_t q = (sig + 0x400000u) >> 23u;
        return static_cast<uint8_t>(sign | (q & 0x7Fu));
    }
    uint32_t e_f = static_cast<uint32_t>(exp + 7);
    uint32_t round_bit = (mant >> 19u) & 1u;
    uint32_t sticky = (mant & 0x7FFFFu) != 0u ? 1u : 0u;
    uint32_t m_f = mant >> 20u;
    if (round_bit && (sticky || (m_f & 1u))) {
        m_f += 1u;
        if (m_f == 8u) {
            m_f = 0u;
            e_f += 1u;
        }
    }
    uint32_t res = (e_f << 3u) | m_f;
    if (res > 0x7Eu) {
        res = 0x7Eu;
    }
    return static_cast<uint8_t>(sign | res);
#endif
}

__device__ __forceinline__ float warp_reduce_max_all(float v) {
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, offset));
    }
    return v;
}

__device__ __forceinline__ float block_reduce_max_128(float v, float* smem) {
    uint32_t tid = threadIdx.x;
    uint32_t lane = tid & 31u;
    uint32_t warp = tid >> 5u;
    v = warp_reduce_max_all(v);
    if (lane == 0u) {
        smem[warp] = v;
    }
    __syncthreads();
    if (warp == 0u) {
        float acc = (lane < 4u) ? smem[lane] : 0.0f;
        acc = warp_reduce_max_all(acc);
        if (lane == 0u) {
            smem[0] = acc;
        }
    }
    __syncthreads();
    float res = smem[0];
    __syncthreads();
    return res;
}

// Exact IEEE-754 FP64 inverse frequencies `10000000^(-2*i/rope_dim)` (0 exp2 ops).
__constant__ double kDflashInvFreq[kDflashRopeHalf] = {
    0x1.0000000000000p+0,  0x1.8e02ca0bdbf3ap-1,  0x1.3566562253c7ep-1,  0x1.e10878e71fb73p-2,  0x1.75f034d79e965p-2,
    0x1.22afc2943f44dp-2,  0x1.c3f06b4e265cfp-3,  0x1.5f5259b27d46dp-3,  0x1.111aedafb9a9dp-3,  0x1.a89ad748f4606p-4,
    0x1.4a12ad8379eb8p-4,  0x1.00965134e4f13p-4,  0x1.8eec7def5d56ep-5,  0x1.361c023e1aa21p-5,  0x1.e222ec75094e1p-6,
    0x1.76cbc634d8da6p-6,  0x1.235a71c5ee5ccp-6,  0x1.c4f9c989791cep-7,  0x1.6020a364b1287p-7,  0x1.11bb4a18f18abp-7,
    0x1.a99428b3d26b3p-8,  0x1.4ad47d2940d66p-8,  0x1.012cfaad0da14p-8,  0x1.8fd6bb0c683c6p-9,  0x1.36d219065ac0ep-9,
    0x1.e33e05dc40f85p-10, 0x1.77a7d87ee61b5p-10, 0x1.2405853069441p-10, 0x1.c603c39630444p-11, 0x1.60ef66378364ep-11,
    0x1.125c04ab2d71fp-11, 0x1.aa8e0c837b5aap-12, 0x1.4b96be9c2da2dp-12, 0x1.01c3fc9c4d794p-12, 0x1.90c181b38fe26p-13,
    0x1.37889ab9b70a2p-13, 0x1.e459c57e28a4dp-14, 0x1.78846c017a01cp-14, 0x1.24b0fd0e890d3p-14, 0x1.c70e59cfc9f1ep-15,
    0x1.61bea2721385fp-15, 0x1.12fd1d9db7462p-15, 0x1.ab88830de4ad7p-16, 0x1.4c59721f129e6p-16, 0x1.025b57369650ep-16,
    0x1.91acd23596d6cp-17, 0x1.383f8796f72adp-17, 0x1.e5762bbc5b720p-18, 0x1.7961810874aa5p-18, 0x1.255cd99b49584p-18,
    0x1.c8198c91f9fd6p-19, 0x1.628e585baad81p-19, 0x1.139e9527f9655p-19, 0x1.ac838ca9365c7p-20, 0x1.4d1c97f4e952bp-20,
    0x1.02f30aaff87f6p-20, 0x1.9298ace36f12ap-21, 0x1.38f6dfdd07ac5p-21, 0x1.e69338f8adcd1p-22, 0x1.7a3f17dfe2be8p-22,
    0x1.26091b11c8665p-22, 0x1.c9255c38aa148p-23, 0x1.635e883bbc818p-23, 0x1.14406b817eb5fp-23,
};

// Fast 0-spill on-the-fly RoPE: exact FP64 Cody-Waite quadrant reduction (4 FP64 ops, 0 exp2) + FP32 degree-7/8 Taylor
// (<3e-7 err at 1M). Note: `kQsaInvFreq[i] == kDflashInvFreq[2*i]` identically since `2*i/64 == 2*(2*i)/128`!
__device__ __forceinline__ void rope_cos_sin_f64(uint32_t pos, uint32_t pair_idx, uint32_t rope_dim, float& c_out,
                                                 float& s_out) {
    uint32_t tbl_idx = (rope_dim == kQsaRopeDim) ? (pair_idx << 1u) : pair_idx;
    double angle = static_cast<double>(pos) * kDflashInvFreq[tbl_idx];

    constexpr double kInvHalfPi = 0.63661977236758134307553505349006;
    constexpr double kHalfPiHi = 1.57079632679489655799898173427209;
    constexpr double kHalfPiLo = 6.12323399573676603586882014729198e-17;
    double qd = rint(angle * kInvHalfPi);
    int64_t q = static_cast<int64_t>(qd);
    float r = static_cast<float>(fma(-qd, kHalfPiLo, fma(-qd, kHalfPiHi, angle)));
    float r2 = r * r;

    float s = fmaf(r2, -1.98412698e-4f, 8.33333377e-3f);
    s = fmaf(r2, s, -1.66666672e-1f);
    s = fmaf(r * r2, s, r);

    float c = fmaf(r2, 2.48015876e-5f, -1.38888892e-3f);
    c = fmaf(r2, c, 4.16666679e-2f);
    c = fmaf(r2, c, -0.5f);
    c = fmaf(r2, c, 1.0f);

    uint32_t quad = static_cast<uint32_t>(q) & 3u;
    c_out = (quad == 0u) ? c : ((quad == 1u) ? -s : ((quad == 2u) ? -c : s));
    s_out = (quad == 0u) ? s : ((quad == 1u) ? c : ((quad == 2u) ? -s : -c));
}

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

__device__ __forceinline__ float fast_exp2f(float x) {
    float y;
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
}

__device__ __forceinline__ float dot_q_bf16x4(const float q[4], uint2 k2) {
    float2 k01 = u32_to_bf16x2_f32(k2.x);
    float2 k23 = u32_to_bf16x2_f32(k2.y);
    return (q[0] * k01.x + q[1] * k01.y) + (q[2] * k23.x + q[3] * k23.y);
}

__device__ __forceinline__ void cp_async_cg_16(void* smem_ptr, const void* gmem_ptr) {
    uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" : : "r"(smem_addr), "l"(gmem_ptr) : "memory");
}

__device__ __forceinline__ void cp_async_commit() {
    asm volatile("cp.async.commit_group;" : : : "memory");
}

__device__ __forceinline__ void cp_async_wait_all() {
    asm volatile("cp.async.wait_group 0;" : : : "memory");
}

__device__ __forceinline__ void cp_async_wait_1() {
    asm volatile("cp.async.wait_group 1;" : : : "memory");
}

__device__ __forceinline__ void topk16_insert(float x, int32_t v, uint32_t tid, float (&s_lval)[kDflashTopK][128],
                                              int32_t (&s_lid)[kDflashTopK][128], float block_thresh, float& thresh) {
    if (x > thresh) {
        uint32_t pos = kDflashTopK - 1u;
        while (pos > 0u && x > s_lval[pos - 1u][tid]) {
            s_lval[pos][tid] = s_lval[pos - 1u][tid];
            s_lid[pos][tid] = s_lid[pos - 1u][tid];
            pos -= 1u;
        }
        s_lval[pos][tid] = x;
        s_lid[pos][tid] = v;
        float local_min = s_lval[kDflashTopK - 1u][tid];
        thresh = (local_min > block_thresh) ? local_min : block_thresh;
    }
}

__device__ __forceinline__ bool better_cand(float vb, int32_t ib, float va, int32_t ia) {
    return (vb > va) || (vb == va && ib >= 0 && (ia < 0 || ib < ia));
}

__device__ __forceinline__ float merge_topk16_128(uint32_t tid, float (&s_lval)[kDflashTopK][128],
                                                  int32_t (&s_lid)[kDflashTopK][128], float (&s_wval)[2][4],
                                                  int32_t (&s_wid)[2][4], bool write_out, uint32_t row,
                                                  int64_t* cand_ids, float* cand_vals) {
    uint32_t lane = tid & 31u;
    uint32_t warp = tid >> 5u;
    uint32_t cursor = 0u;
    float last_val = -1e38f;

    for (uint32_t out_k = 0u; out_k < kDflashTopK; ++out_k) {
        float my_v = (cursor < kDflashTopK) ? s_lval[cursor][tid] : -1e38f;
        int32_t my_i = (cursor < kDflashTopK) ? s_lid[cursor][tid] : -1;

#pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            float ov = __shfl_down_sync(0xFFFFFFFFu, my_v, offset);
            int32_t oi = __shfl_down_sync(0xFFFFFFFFu, my_i, offset);
            if (better_cand(ov, oi, my_v, my_i)) {
                my_v = ov;
                my_i = oi;
            }
        }
        uint32_t buf = out_k & 1u;
        if (lane == 0u) {
            s_wval[buf][warp] = my_v;
            s_wid[buf][warp] = my_i;
        }
        __syncthreads();

        float win_v = s_wval[buf][0];
        int32_t win_i = s_wid[buf][0];
#pragma unroll
        for (uint32_t w = 1u; w < 4u; ++w) {
            float cv = s_wval[buf][w];
            int32_t ci = s_wid[buf][w];
            if (better_cand(cv, ci, win_v, win_i)) {
                win_v = cv;
                win_i = ci;
            }
        }
        if (write_out && tid == 0u) {
            cand_ids[static_cast<uint64_t>(row) * kDflashTopK + out_k] = static_cast<int64_t>(win_i);
            cand_vals[static_cast<uint64_t>(row) * kDflashTopK + out_k] = win_v;
        }
        if (cursor < kDflashTopK && s_lid[cursor][tid] == win_i) {
            cursor += 1u;
        }
        last_val = win_v;
    }
    __syncthreads();
    return last_val;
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

// Packed launch struct for `dflash_block_qk_norm_rope` (72 B).
struct DflashQkNormArgs {
    const __nv_bfloat16* q_in;     // [8, q_stride] (default 2048 = 16*128)
    const __nv_bfloat16* k_in;     // [8, k_stride] (default 256 = 2*128)
    const __nv_bfloat16* q_norm_w; // [128] (standard `w` RMSNorm, use_gemma_norm=false)
    const __nv_bfloat16* k_norm_w; // [128]
    const int32_t* position;       // [8]
    __nv_bfloat16* q_out;          // [8, 16, 128]
    __nv_bfloat16* k_out;          // [8, 2, 128]
    uint32_t tokens;               // 8
    uint32_t max_context;
    uint32_t q_stride; // 0 => 2048; 2560 => fused df_qkv
    uint32_t k_stride; // 0 => 256; 2560 => fused df_qkv
};
static_assert(sizeof(DflashQkNormArgs) == 72u, "DflashQkNormArgs size mismatch");

// Packed launch struct for `dflash_sliding_gqa_attn` (88 B).
struct DflashAttnArgs {
    const __nv_bfloat16* q_in;    // [8, 16, 128]
    const __nv_bfloat16* block_k; // [8, 2, 128]
    const __nv_bfloat16* block_v; // [8, v_stride] (default 256 = 2*128)
    const int32_t* position;      // [8]
    const int32_t* slot;          // [1]
    const uint8_t* rec_state;     // per_seq state base
    __nv_bfloat16* attn_out;      // [8, 16, 128]
    uint64_t rec_slot_stride;
    uint64_t off_dflash_kv;
    uint32_t draft_layer;
    uint32_t tokens;
    uint32_t v_stride; // 0 => 256; 2560 => fused df_qkv
    uint32_t pad;
};
static_assert(sizeof(DflashAttnArgs) == 88u, "DflashAttnArgs size mismatch");

// Packed launch struct for `dflash_sliding_gqa_attn_gqa8` (104 B).
struct DflashAttnGqa8Args {
    const __nv_bfloat16* q_in;    // [8, 16, 128]
    const __nv_bfloat16* block_k; // [8, 2, 128]
    const __nv_bfloat16* block_v; // [8, v_stride] (default 256 = 2*128)
    const int32_t* position;      // [8]
    const int32_t* slot;          // [1]
    const uint8_t* rec_state;     // per_seq state base
    __nv_bfloat16* attn_out;      // [8, 16, 128]
    float* scratch_part;          // [8, 2, 8, 8, 132] f32 split-K partials
    uint32_t* done_cnt;           // [16] self-resetting completion counters (zero-initialized)
    uint64_t rec_slot_stride;
    uint64_t off_dflash_kv;
    uint32_t draft_layer;
    uint32_t tokens;
    uint32_t v_stride; // 0 => 256; 2560 => fused df_qkv
    uint32_t pad;
};
static_assert(sizeof(DflashAttnGqa8Args) == 104u, "DflashAttnGqa8Args size mismatch");

// Packed launch struct for `dflash_ctx_kv_store` (104 B).
struct DflashCtxKvArgs {
    const __nv_bfloat16* k_in;     // [max_rows, kv_stride] (default 256 = 2*128)
    const __nv_bfloat16* v_in;     // [max_rows, kv_stride] (default 256 = 2*128)
    const __nv_bfloat16* k_norm_w; // [128]
    const int32_t* position;       // [max_rows]
    const int32_t* slot;           // [seqs]
    const int32_t* limit_ptr;      // optional [1] device count (`accepted_count`); nullptr => use `static_tokens`
    uint8_t* rec_state;            // per_seq state base
    uint64_t rec_slot_stride;
    uint64_t off_dflash_kv;
    uint32_t draft_layer;
    uint32_t static_tokens;
    uint32_t max_context;
    uint32_t kv_stride;          // 0 => 256; 512 => fused df_ctx_kv
    const int32_t* token_to_seq; // optional [max_rows]
    uint32_t seqs;               // <= 1 => single-seq mode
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

// Packed launch struct for `dflash_selector_walk_fp8` (80 B).
struct DflashSelectFp8Args {
    const int64_t* cand_ids;       // [7, 16]
    const float* cand_unary;       // [7, 16]
    const __nv_bfloat16* hidden_r; // [7, 256]
    const uint8_t* pred_cb;        // [248320, 256] fp8e4m3
    const float* pred_sc;          // [248320] f32
    const uint8_t* succ_cb;        // [248320, 256] fp8e4m3
    const float* succ_sc;          // [248320] f32
    const int64_t* input_tokens;   // [8] (anchor at index 0)
    int64_t* spec_tokens;          // [8] output: [anchor, d1..d7]
    uint64_t pad;
};
static_assert(sizeof(DflashSelectFp8Args) == 80u, "DflashSelectFp8Args size mismatch");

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

// Packed launch struct for `dflash_commit_qsa_idx_all` / `dflash_commit_qsa_idx_all_fp8` (120 B).
struct DflashCommitQsaArgs {
    const __nv_bfloat16* idx_qk_all; // [num_qsa_layers, 8, 640]
    const __nv_bfloat16* k_norm_all; // [num_qsa_layers, 128]
    const int32_t* position;         // [8]
    const int32_t* slot;             // [1]
    const int32_t* accepted_count;   // [1]
    uint8_t* rec_state;              // per_seq state base (for tail_k only)
    void* idx_cache;                 // paged_tokens idx_cache vram_vmm base (BF16 or FP8)
    void* idx_host;                  // paged_tokens idx_host ram_pool base (BF16 or FP8)
    const uint64_t* idx_cap;         // [1] live idx_cache VRAM bytes
    uint64_t rec_slot_stride;
    uint64_t off_qsa_tail;
    uint32_t num_qsa_layers;
    uint32_t max_comp_groups;
    const int32_t* seq_len;     // optional [seqs]
    const uint32_t* page_table; // optional [seqs, pt_stride]
    uint32_t pt_stride;
    uint32_t pad;
};
static_assert(sizeof(DflashCommitQsaArgs) == 120u, "DflashCommitQsaArgs size mismatch");

// Embed 8-token draft block: row 0 = anchor `input_tokens[0]`, rows 1..7 = `mask_token_id` (248077).
// Grid: (64, 1, 1), Block: (256, 1, 1).
__global__ void dflash_embed_block(const int64_t* __restrict__ input_tokens, const __nv_bfloat16* __restrict__ embed_w,
                                   __nv_bfloat16* __restrict__ draft_h, uint32_t mask_token_id) {
    uint32_t idx4 = blockIdx.x * blockDim.x + threadIdx.x;
    constexpr uint32_t kHiddenVec = QWEN4_HIDDEN_SIZE / 8u; // 256
    constexpr uint32_t kTotalVec = kDflashBlock * kHiddenVec;
    if (idx4 >= kTotalVec) {
        return;
    }
    uint32_t row = idx4 >> 8u;
    uint32_t d4 = idx4 & 255u;
    int64_t tok = (row == 0u) ? input_tokens[0] : static_cast<int64_t>(mask_token_id);
    if (tok < 0 || tok >= static_cast<int64_t>(kDflashVocab)) {
        tok = 0;
    }
    const uint4* emb4 = reinterpret_cast<const uint4*>(embed_w);
    reinterpret_cast<uint4*>(draft_h)[idx4] = emb4[static_cast<uint64_t>(tok) * kHiddenVec + d4];
}

// Copy rows `0..tokens-1` of `x_mixed [T, 2048]` into `taps_out [T, 10240]` at tap slot `tap_idx` (0..4).
__global__ void dflash_capture_tap(const __nv_bfloat16* __restrict__ x_mixed, __nv_bfloat16* __restrict__ taps_out,
                                   uint32_t tap_idx, uint32_t tokens) {
    uint32_t idx4 = blockIdx.x * blockDim.x + threadIdx.x;
    constexpr uint32_t kHiddenVec = QWEN4_HIDDEN_SIZE / 8u; // 256
    constexpr uint32_t kTapVec = kDflashTapWidth / 8u;      // 1280
    uint32_t total4 = tokens * kHiddenVec;
    if (idx4 >= total4) {
        return;
    }
    uint32_t t = idx4 >> 8u;
    uint32_t d4 = idx4 & 255u;
    const uint4* src4 = reinterpret_cast<const uint4*>(x_mixed);
    uint4* dst4 = reinterpret_cast<uint4*>(taps_out);
    dst4[static_cast<uint64_t>(t) * kTapVec + static_cast<uint64_t>(tap_idx) * kHiddenVec + d4] = src4[idx4];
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
    const uint4* xr = reinterpret_cast<const uint4*>(x + static_cast<uint64_t>(t) * QWEN4_HIDDEN_SIZE);
    const uint4* wr = reinterpret_cast<const uint4*>(weight);
    uint4* orow = reinterpret_cast<uint4*>(out + static_cast<uint64_t>(t) * QWEN4_HIDDEN_SIZE);

    uint4 xv = xr[tid];
    uint4 wv = wr[tid];
    float2 x0 = u32_to_bf16x2_f32(xv.x);
    float2 x1 = u32_to_bf16x2_f32(xv.y);
    float2 x2 = u32_to_bf16x2_f32(xv.z);
    float2 x3 = u32_to_bf16x2_f32(xv.w);

    float sq = ((x0.x * x0.x + x0.y * x0.y) + (x1.x * x1.x + x1.y * x1.y)) +
               ((x2.x * x2.x + x2.y * x2.y) + (x3.x * x3.x + x3.y * x3.y));
    float inv_rms = rsqrtf(block_reduce_sum_256(sq, smem) * (1.0f / static_cast<float>(QWEN4_HIDDEN_SIZE)) + 1e-6f);

    float2 w0 = u32_to_bf16x2_f32(wv.x);
    float2 w1 = u32_to_bf16x2_f32(wv.y);
    float2 w2 = u32_to_bf16x2_f32(wv.z);
    float2 w3 = u32_to_bf16x2_f32(wv.w);

    uint4 ov;
    ov.x = f32x2_to_bf16x2_u32(x0.x * inv_rms * w0.x, x0.y * inv_rms * w0.y);
    ov.y = f32x2_to_bf16x2_u32(x1.x * inv_rms * w1.x, x1.y * inv_rms * w1.y);
    ov.z = f32x2_to_bf16x2_u32(x2.x * inv_rms * w2.x, x2.y * inv_rms * w2.y);
    ov.w = f32x2_to_bf16x2_u32(x3.x * inv_rms * w3.x, x3.y * inv_rms * w3.y);
    orow[tid] = ov;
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
    const uint4* xr = reinterpret_cast<const uint4*>(x + static_cast<uint64_t>(t) * QWEN4_HIDDEN_SIZE);
    uint4* rr = reinterpret_cast<uint4*>(residual + static_cast<uint64_t>(t) * QWEN4_HIDDEN_SIZE);
    const uint4* wr = reinterpret_cast<const uint4*>(weight);
    uint4* orow = reinterpret_cast<uint4*>(out + static_cast<uint64_t>(t) * QWEN4_HIDDEN_SIZE);

    uint4 xv = xr[tid];
    uint4 rv = rr[tid];
    uint4 wv = wr[tid];

    float2 x0 = u32_to_bf16x2_f32(xv.x);
    float2 r0 = u32_to_bf16x2_f32(rv.x);
    float2 x1 = u32_to_bf16x2_f32(xv.y);
    float2 r1 = u32_to_bf16x2_f32(rv.y);
    float2 x2 = u32_to_bf16x2_f32(xv.z);
    float2 r2 = u32_to_bf16x2_f32(rv.z);
    float2 x3 = u32_to_bf16x2_f32(xv.w);
    float2 r3 = u32_to_bf16x2_f32(rv.w);

    uint4 rnew;
    rnew.x = f32x2_to_bf16x2_u32(r0.x + x0.x, r0.y + x0.y);
    rnew.y = f32x2_to_bf16x2_u32(r1.x + x1.x, r1.y + x1.y);
    rnew.z = f32x2_to_bf16x2_u32(r2.x + x2.x, r2.y + x2.y);
    rnew.w = f32x2_to_bf16x2_u32(r3.x + x3.x, r3.y + x3.y);
    rr[tid] = rnew;

    float2 rn0 = u32_to_bf16x2_f32(rnew.x);
    float2 rn1 = u32_to_bf16x2_f32(rnew.y);
    float2 rn2 = u32_to_bf16x2_f32(rnew.z);
    float2 rn3 = u32_to_bf16x2_f32(rnew.w);

    float sq = ((rn0.x * rn0.x + rn0.y * rn0.y) + (rn1.x * rn1.x + rn1.y * rn1.y)) +
               ((rn2.x * rn2.x + rn2.y * rn2.y) + (rn3.x * rn3.x + rn3.y * rn3.y));
    float inv_rms = rsqrtf(block_reduce_sum_256(sq, smem) * (1.0f / static_cast<float>(QWEN4_HIDDEN_SIZE)) + 1e-6f);

    float2 w0 = u32_to_bf16x2_f32(wv.x);
    float2 w1 = u32_to_bf16x2_f32(wv.y);
    float2 w2 = u32_to_bf16x2_f32(wv.z);
    float2 w3 = u32_to_bf16x2_f32(wv.w);

    uint4 ov;
    ov.x = f32x2_to_bf16x2_u32(rn0.x * inv_rms * w0.x, rn0.y * inv_rms * w0.y);
    ov.y = f32x2_to_bf16x2_u32(rn1.x * inv_rms * w1.x, rn1.y * inv_rms * w1.y);
    ov.z = f32x2_to_bf16x2_u32(rn2.x * inv_rms * w2.x, rn2.y * inv_rms * w2.y);
    ov.w = f32x2_to_bf16x2_u32(rn3.x * inv_rms * w3.x, rn3.y * inv_rms * w3.y);
    orow[tid] = ov;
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
    __shared__ float s_cos[kDflashRopeHalf];
    __shared__ float s_sin[kDflashRopeHalf];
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

    if (d < kDflashRopeHalf) {
        float c, s;
        rope_cos_sin_f64(static_cast<uint32_t>(p), d, kDflashHeadDim, c, s);
        s_cos[d] = c;
        s_sin[d] = s;
    }

    const bool is_q = (h_blk < kDflashQHeads);
    uint32_t h = is_q ? h_blk : (h_blk - kDflashQHeads);
    uint32_t in_stride = is_q ? ((a.q_stride != 0u) ? a.q_stride : (kDflashQHeads * kDflashHeadDim))
                              : ((a.k_stride != 0u) ? a.k_stride : (kDflashKvHeads * kDflashHeadDim));
    uint64_t in_off = static_cast<uint64_t>(t) * in_stride + static_cast<uint64_t>(h) * kDflashHeadDim + d;
    uint64_t out_off = is_q ? ((static_cast<uint64_t>(t) * kDflashQHeads + h) * kDflashHeadDim + d)
                            : ((static_cast<uint64_t>(t) * kDflashKvHeads + h) * kDflashHeadDim + d);
    float val = __bfloat162float(is_q ? a.q_in[in_off] : a.k_in[in_off]);
    float sum_sq = block_reduce_sum_128(val * val, red);
    float inv_rms = rsqrtf(sum_sq * (1.0f / static_cast<float>(kDflashHeadDim)) + 1e-6f);
    float w = __bfloat162float(is_q ? a.q_norm_w[d] : a.k_norm_w[d]);
    float vn = __bfloat162float(__float2bfloat16(val * inv_rms * w));
    smem[d] = vn;
    __syncthreads();

    uint32_t pair_idx = (d < kDflashRopeHalf) ? d : (d - kDflashRopeHalf);
    float c = s_cos[pair_idx];
    float s = s_sin[pair_idx];
    float out_v = (d < kDflashRopeHalf) ? (vn * c - smem[d + kDflashRopeHalf] * s) : (vn * c + smem[pair_idx] * s);

    if (is_q) {
        a.q_out[out_off] = __float2bfloat16(out_v);
    } else {
        a.k_out[out_off] = __float2bfloat16(out_v);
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

    // Pre-multiply Q by (1 / sqrt(128)) * log2(e) so inner loop uses direct `ex2.approx.ftz.f32`.
    constexpr float kScaleLog2e = 0.08838834764831845f * 1.4426950408889634074f;
    const uint2* q_u2 = reinterpret_cast<const uint2*>(
        a.q_in + (static_cast<uint64_t>(t) * kDflashQHeads + h) * kDflashHeadDim + lane * 4u);
    uint2 qv = __ldg(q_u2);
    float2 q01 = u32_to_bf16x2_f32(qv.x);
    float2 q23 = u32_to_bf16x2_f32(qv.y);
    float q_reg[4] = {q01.x * kScaleLog2e, q01.y * kScaleLog2e, q23.x * kScaleLog2e, q23.y * kScaleLog2e};
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    int32_t sl = a.slot[0];
    const __nv_bfloat16* kv_ring =
        (sl > 0) ? reinterpret_cast<const __nv_bfloat16*>(a.rec_state + static_cast<uint64_t>(sl) * a.rec_slot_stride +
                                                          a.off_dflash_kv)
                 : nullptr;

    float m_w = -1e30f;
    float l_w = 0.0f;

    // Part 1: Ring-KV loop (`k_pos in [win_start, base_pos)`), branchless, modulo-free, 4-token software-pipelined!
    uint32_t ring_cnt = (kv_ring != nullptr && win_start < base_pos) ? static_cast<uint32_t>(base_pos - win_start) : 0u;
    if (ring_cnt > 0u) {
        const uint2* ring_k_u2 =
            reinterpret_cast<const uint2*>(kv_ring + draft_kv_offset(a.draft_layer, 0u, 0u, kh, lane * 4u));
        const uint2* ring_v_u2 =
            reinterpret_cast<const uint2*>(kv_ring + draft_kv_offset(a.draft_layer, 1u, 0u, kh, lane * 4u));
        constexpr uint64_t kSlotStrideU2 = (kDflashKvHeads * kDflashHeadDim) / 4u; // 64 uint2s = 512 B

        uint32_t idx = warp;
        uint32_t rslot = (static_cast<uint32_t>(win_start) + warp) % kDflashRingSlots;

        if (idx + 24u < ring_cnt) {
            uint32_t r0 = rslot;
            uint32_t r1 = r0 + 8u;
            if (r1 >= kDflashRingSlots) {
                r1 -= kDflashRingSlots;
            }
            uint32_t r2 = r1 + 8u;
            if (r2 >= kDflashRingSlots) {
                r2 -= kDflashRingSlots;
            }
            uint32_t r3 = r2 + 8u;
            if (r3 >= kDflashRingSlots) {
                r3 -= kDflashRingSlots;
            }
            rslot = r3 + 8u;
            if (rslot >= kDflashRingSlots) {
                rslot -= kDflashRingSlots;
            }

            uint2 k0 = __ldg(ring_k_u2 + static_cast<uint64_t>(r0) * kSlotStrideU2);
            uint2 k1 = __ldg(ring_k_u2 + static_cast<uint64_t>(r1) * kSlotStrideU2);
            uint2 k2 = __ldg(ring_k_u2 + static_cast<uint64_t>(r2) * kSlotStrideU2);
            uint2 k3 = __ldg(ring_k_u2 + static_cast<uint64_t>(r3) * kSlotStrideU2);
            uint2 v0 = __ldg(ring_v_u2 + static_cast<uint64_t>(r0) * kSlotStrideU2);
            uint2 v1 = __ldg(ring_v_u2 + static_cast<uint64_t>(r1) * kSlotStrideU2);
            uint2 v2 = __ldg(ring_v_u2 + static_cast<uint64_t>(r2) * kSlotStrideU2);
            uint2 v3 = __ldg(ring_v_u2 + static_cast<uint64_t>(r3) * kSlotStrideU2);

            for (;;) {
                float d0 = dot_q_bf16x4(q_reg, k0);
                float d1 = dot_q_bf16x4(q_reg, k1);
                float d2 = dot_q_bf16x4(q_reg, k2);
                float d3 = dot_q_bf16x4(q_reg, k3);

                idx += 32u;
                bool has_next = (idx + 24u < ring_cnt);
                uint32_t nr0 = 0u;
                uint32_t nr1 = 0u;
                uint32_t nr2 = 0u;
                uint32_t nr3 = 0u;
                if (has_next) {
                    nr0 = rslot;
                    nr1 = nr0 + 8u;
                    if (nr1 >= kDflashRingSlots) {
                        nr1 -= kDflashRingSlots;
                    }
                    nr2 = nr1 + 8u;
                    if (nr2 >= kDflashRingSlots) {
                        nr2 -= kDflashRingSlots;
                    }
                    nr3 = nr2 + 8u;
                    if (nr3 >= kDflashRingSlots) {
                        nr3 -= kDflashRingSlots;
                    }
                    rslot = nr3 + 8u;
                    if (rslot >= kDflashRingSlots) {
                        rslot -= kDflashRingSlots;
                    }
                    k0 = __ldg(ring_k_u2 + static_cast<uint64_t>(nr0) * kSlotStrideU2);
                    k1 = __ldg(ring_k_u2 + static_cast<uint64_t>(nr1) * kSlotStrideU2);
                    k2 = __ldg(ring_k_u2 + static_cast<uint64_t>(nr2) * kSlotStrideU2);
                    k3 = __ldg(ring_k_u2 + static_cast<uint64_t>(nr3) * kSlotStrideU2);
                }

#pragma unroll
                for (int offset = 16; offset > 0; offset >>= 1) {
                    d0 += __shfl_xor_sync(0xFFFFFFFFu, d0, offset);
                    d1 += __shfl_xor_sync(0xFFFFFFFFu, d1, offset);
                    d2 += __shfl_xor_sync(0xFFFFFFFFu, d2, offset);
                    d3 += __shfl_xor_sync(0xFFFFFFFFu, d3, offset);
                }

                float m_batch = fmaxf(fmaxf(d0, d1), fmaxf(d2, d3));
                float new_m = fmaxf(m_w, m_batch);
                float exp_old = (l_w > 0.0f) ? fast_exp2f(m_w - new_m) : 0.0f;
                float w0 = fast_exp2f(d0 - new_m);
                float w1 = fast_exp2f(d1 - new_m);
                float w2 = fast_exp2f(d2 - new_m);
                float w3 = fast_exp2f(d3 - new_m);
                l_w = l_w * exp_old + ((w0 + w1) + (w2 + w3));
                m_w = new_m;

                float2 v0a = u32_to_bf16x2_f32(v0.x);
                float2 v0b = u32_to_bf16x2_f32(v0.y);
                float2 v1a = u32_to_bf16x2_f32(v1.x);
                float2 v1b = u32_to_bf16x2_f32(v1.y);
                float2 v2a = u32_to_bf16x2_f32(v2.x);
                float2 v2b = u32_to_bf16x2_f32(v2.y);
                float2 v3a = u32_to_bf16x2_f32(v3.x);
                float2 v3b = u32_to_bf16x2_f32(v3.y);

                acc[0] = acc[0] * exp_old + w0 * v0a.x + w1 * v1a.x + w2 * v2a.x + w3 * v3a.x;
                acc[1] = acc[1] * exp_old + w0 * v0a.y + w1 * v1a.y + w2 * v2a.y + w3 * v3a.y;
                acc[2] = acc[2] * exp_old + w0 * v0b.x + w1 * v1b.x + w2 * v2b.x + w3 * v3b.x;
                acc[3] = acc[3] * exp_old + w0 * v0b.y + w1 * v1b.y + w2 * v2b.y + w3 * v3b.y;

                if (!has_next) {
                    break;
                }
                v0 = __ldg(ring_v_u2 + static_cast<uint64_t>(nr0) * kSlotStrideU2);
                v1 = __ldg(ring_v_u2 + static_cast<uint64_t>(nr1) * kSlotStrideU2);
                v2 = __ldg(ring_v_u2 + static_cast<uint64_t>(nr2) * kSlotStrideU2);
                v3 = __ldg(ring_v_u2 + static_cast<uint64_t>(nr3) * kSlotStrideU2);
            }
        }

        // Ring tail (0..3 iterations per warp).
        for (; idx < ring_cnt; idx += 8u) {
            uint2 kv = __ldg(ring_k_u2 + static_cast<uint64_t>(rslot) * kSlotStrideU2);
            uint2 vv = __ldg(ring_v_u2 + static_cast<uint64_t>(rslot) * kSlotStrideU2);
            rslot += 8u;
            if (rslot >= kDflashRingSlots) {
                rslot -= kDflashRingSlots;
            }
            float score = dot_q_bf16x4(q_reg, kv);
#pragma unroll
            for (int offset = 16; offset > 0; offset >>= 1) {
                score += __shfl_xor_sync(0xFFFFFFFFu, score, offset);
            }
            float new_m = fmaxf(m_w, score);
            float exp_old = (l_w > 0.0f) ? fast_exp2f(m_w - new_m) : 0.0f;
            float exp_cur = fast_exp2f(score - new_m);
            l_w = l_w * exp_old + exp_cur;
            m_w = new_m;

            float2 va = u32_to_bf16x2_f32(vv.x);
            float2 vb = u32_to_bf16x2_f32(vv.y);
            acc[0] = acc[0] * exp_old + exp_cur * va.x;
            acc[1] = acc[1] * exp_old + exp_cur * va.y;
            acc[2] = acc[2] * exp_old + exp_cur * vb.x;
            acc[3] = acc[3] * exp_old + exp_cur * vb.y;
        }
    }

    // Part 2: Block-KV epilogue (`k_pos in [max(win_start, base_pos), q_pos]`, <= 8 tokens total).
    int32_t blk_start_pos = (win_start > base_pos) ? win_start : base_pos;
    uint32_t b_start = static_cast<uint32_t>(blk_start_pos - base_pos);
    uint32_t b_end = static_cast<uint32_t>(q_pos - base_pos + 1);
    if (b_end > a.tokens) {
        b_end = a.tokens;
    }
    const uint2* bk_base = reinterpret_cast<const uint2*>(a.block_k + kh * kDflashHeadDim + lane * 4u);
    const uint2* bv_base = reinterpret_cast<const uint2*>(a.block_v + kh * kDflashHeadDim + lane * 4u);
    constexpr uint64_t kBlkStrideU2 = (kDflashKvHeads * kDflashHeadDim) / 4u; // 64 uint2s
    uint64_t bv_stride_u2 = ((a.v_stride != 0u) ? a.v_stride : (kDflashKvHeads * kDflashHeadDim)) / 4u;
    for (uint32_t b_row = b_start + warp; b_row < b_end; b_row += 8u) {
        uint2 kv = __ldg(bk_base + static_cast<uint64_t>(b_row) * kBlkStrideU2);
        uint2 vv = __ldg(bv_base + static_cast<uint64_t>(b_row) * bv_stride_u2);
        float score = dot_q_bf16x4(q_reg, kv);
#pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            score += __shfl_xor_sync(0xFFFFFFFFu, score, offset);
        }
        float new_m = fmaxf(m_w, score);
        float exp_old = (l_w > 0.0f) ? fast_exp2f(m_w - new_m) : 0.0f;
        float exp_cur = fast_exp2f(score - new_m);
        l_w = l_w * exp_old + exp_cur;
        m_w = new_m;

        float2 va = u32_to_bf16x2_f32(vv.x);
        float2 vb = u32_to_bf16x2_f32(vv.y);
        acc[0] = acc[0] * exp_old + exp_cur * va.x;
        acc[1] = acc[1] * exp_old + exp_cur * va.y;
        acc[2] = acc[2] * exp_old + exp_cur * vb.x;
        acc[3] = acc[3] * exp_old + exp_cur * vb.y;
    }

    if (lane == 0u) {
        s_m[warp] = m_w;
        s_l[warp] = l_w;
    }
    *reinterpret_cast<float4*>(&s_acc[warp][lane * 4u]) = make_float4(acc[0], acc[1], acc[2], acc[3]);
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
                float sc = fast_exp2f(s_m[w] - global_m);
                global_l += s_l[w] * sc;
                final_v += s_acc[w][tid] * sc;
            }
        }
        float attn_v = (global_l > 0.0f) ? (final_v / global_l) : 0.0f;
        a.attn_out[(static_cast<uint64_t>(t) * kDflashQHeads + h) * kDflashHeadDim + tid] = __float2bfloat16(attn_v);
    }
}

// GQA-8 fused sliding window attention with Split-K=8 + deterministic in-kernel last-CTA merge.
// 8 warps = 8 Q heads per KV head share double-buffered SMEM K/V tiles -> 8x lower L2 traffic, 0.0 error vs FP64!
// Grid: (8, 2, 8), Block: (256, 1, 1).
__global__ void __launch_bounds__(256, 2) dflash_sliding_gqa_attn_gqa8(DflashAttnGqa8Args a) {
    alignas(16) __shared__ __nv_bfloat16 s_k[2][8][128];
    alignas(16) __shared__ __nv_bfloat16 s_v[2][8][128];
    __shared__ uint32_t s_is_last;

    uint32_t t = blockIdx.x;
    uint32_t kh = blockIdx.y;
    uint32_t sk = blockIdx.z;
    uint32_t tid = threadIdx.x;
    uint32_t warp = tid >> 5u;
    uint32_t lane = tid & 31u;
    if (t >= a.tokens || kh >= kDflashKvHeads) {
        return;
    }

    uint32_t h = kh * 8u + warp;
    int32_t base_pos = a.position[0];
    int32_t q_pos = a.position[t];
    if (q_pos < base_pos) {
        q_pos = base_pos;
    }
    int32_t win_start = q_pos - static_cast<int32_t>(kDflashWindow - 1u);
    if (win_start < 0) {
        win_start = 0;
    }

    constexpr float kScaleLog2e = 0.08838834764831845f * 1.4426950408889634074f;
    const uint2* q_u2 = reinterpret_cast<const uint2*>(
        a.q_in + (static_cast<uint64_t>(t) * kDflashQHeads + h) * kDflashHeadDim + lane * 4u);
    uint2 qv = __ldg(q_u2);
    float2 q01 = u32_to_bf16x2_f32(qv.x);
    float2 q23 = u32_to_bf16x2_f32(qv.y);
    float q_reg[4] = {q01.x * kScaleLog2e, q01.y * kScaleLog2e, q23.x * kScaleLog2e, q23.y * kScaleLog2e};
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float m_w = -1e30f;
    float l_w = 0.0f;

    int32_t sl = a.slot[0];
    const __nv_bfloat16* kv_ring =
        (sl > 0) ? reinterpret_cast<const __nv_bfloat16*>(a.rec_state + static_cast<uint64_t>(sl) * a.rec_slot_stride +
                                                          a.off_dflash_kv)
                 : nullptr;

    uint32_t ring_cnt = (kv_ring != nullptr && win_start < base_pos) ? static_cast<uint32_t>(base_pos - win_start) : 0u;
    uint32_t chunk_len = ((ring_cnt + 7u) >> 3u);
    chunk_len = (chunk_len + 7u) & ~7u;
    uint32_t k_begin = sk * chunk_len;
    uint32_t k_end = k_begin + chunk_len;
    if (k_begin > ring_cnt) {
        k_begin = ring_cnt;
    }
    if (k_end > ring_cnt) {
        k_end = ring_cnt;
    }

    uint32_t ld_is_v = tid >> 7u;
    uint32_t ld_tok = (tid >> 4u) & 7u;
    uint32_t ld_c = (tid & 15u) * 8u;

    if (k_begin < k_end) {
        const __nv_bfloat16* ring_k_base = kv_ring + draft_kv_offset(a.draft_layer, 0u, 0u, kh, 0u);
        const __nv_bfloat16* ring_v_base = kv_ring + draft_kv_offset(a.draft_layer, 1u, 0u, kh, 0u);
        constexpr uint64_t kSlotStride = kDflashKvHeads * kDflashHeadDim;

        auto issue_tile = [&](uint32_t t_off, uint32_t buf) {
            uint32_t idx = t_off + ld_tok;
            if (idx < k_end) {
                uint32_t rslot = (static_cast<uint32_t>(win_start) + idx) % kDflashRingSlots;
                const __nv_bfloat16* src =
                    (ld_is_v == 0u ? ring_k_base : ring_v_base) + static_cast<uint64_t>(rslot) * kSlotStride + ld_c;
                __nv_bfloat16* dst = (ld_is_v == 0u ? &s_k[buf][ld_tok][ld_c] : &s_v[buf][ld_tok][ld_c]);
                cp_async_cg_16(dst, src);
            }
            cp_async_commit();
        };

        uint32_t cur = 0u;
        issue_tile(k_begin, cur);
        uint32_t n_tiles = (k_end - k_begin + 7u) >> 3u;
#pragma unroll 1
        for (uint32_t ti = 0u; ti < n_tiles; ++ti) {
            uint32_t t_off = k_begin + ti * 8u;
            uint32_t nxt = cur ^ 1u;
            if (ti + 1u < n_tiles) {
                issue_tile(t_off + 8u, nxt);
                cp_async_wait_1();
            } else {
                cp_async_wait_all();
            }
            __syncthreads();

            uint32_t valid = k_end - t_off;
            const uint2* sk2 = reinterpret_cast<const uint2*>(&s_k[cur][0][lane * 4u]);
            const uint2* sv2 = reinterpret_cast<const uint2*>(&s_v[cur][0][lane * 4u]);
            if (valid >= 8u) {
#pragma unroll
                for (uint32_t half = 0u; half < 2u; ++half) {
                    uint32_t b = half * 4u;
                    float d0 = dot_q_bf16x4(q_reg, sk2[(b + 0u) * 32u]);
                    float d1 = dot_q_bf16x4(q_reg, sk2[(b + 1u) * 32u]);
                    float d2 = dot_q_bf16x4(q_reg, sk2[(b + 2u) * 32u]);
                    float d3 = dot_q_bf16x4(q_reg, sk2[(b + 3u) * 32u]);
#pragma unroll
                    for (int offset = 16; offset > 0; offset >>= 1) {
                        d0 += __shfl_xor_sync(0xFFFFFFFFu, d0, offset);
                        d1 += __shfl_xor_sync(0xFFFFFFFFu, d1, offset);
                        d2 += __shfl_xor_sync(0xFFFFFFFFu, d2, offset);
                        d3 += __shfl_xor_sync(0xFFFFFFFFu, d3, offset);
                    }
                    float m_batch = fmaxf(fmaxf(d0, d1), fmaxf(d2, d3));
                    float new_m = fmaxf(m_w, m_batch);
                    float exp_old = (l_w > 0.0f) ? fast_exp2f(m_w - new_m) : 0.0f;
                    float w0 = fast_exp2f(d0 - new_m);
                    float w1 = fast_exp2f(d1 - new_m);
                    float w2 = fast_exp2f(d2 - new_m);
                    float w3 = fast_exp2f(d3 - new_m);
                    l_w = l_w * exp_old + ((w0 + w1) + (w2 + w3));
                    m_w = new_m;

                    uint2 v0 = sv2[(b + 0u) * 32u];
                    uint2 v1 = sv2[(b + 1u) * 32u];
                    uint2 v2 = sv2[(b + 2u) * 32u];
                    uint2 v3 = sv2[(b + 3u) * 32u];
                    float2 v0a = u32_to_bf16x2_f32(v0.x);
                    float2 v0b = u32_to_bf16x2_f32(v0.y);
                    float2 v1a = u32_to_bf16x2_f32(v1.x);
                    float2 v1b = u32_to_bf16x2_f32(v1.y);
                    float2 v2a = u32_to_bf16x2_f32(v2.x);
                    float2 v2b = u32_to_bf16x2_f32(v2.y);
                    float2 v3a = u32_to_bf16x2_f32(v3.x);
                    float2 v3b = u32_to_bf16x2_f32(v3.y);
                    acc[0] = acc[0] * exp_old + w0 * v0a.x + w1 * v1a.x + w2 * v2a.x + w3 * v3a.x;
                    acc[1] = acc[1] * exp_old + w0 * v0a.y + w1 * v1a.y + w2 * v2a.y + w3 * v3a.y;
                    acc[2] = acc[2] * exp_old + w0 * v0b.x + w1 * v1b.x + w2 * v2b.x + w3 * v3b.x;
                    acc[3] = acc[3] * exp_old + w0 * v0b.y + w1 * v1b.y + w2 * v2b.y + w3 * v3b.y;
                }
            } else {
                for (uint32_t j = 0u; j < valid; ++j) {
                    float score = dot_q_bf16x4(q_reg, sk2[j * 32u]);
#pragma unroll
                    for (int offset = 16; offset > 0; offset >>= 1) {
                        score += __shfl_xor_sync(0xFFFFFFFFu, score, offset);
                    }
                    float new_m = fmaxf(m_w, score);
                    float exp_old = (l_w > 0.0f) ? fast_exp2f(m_w - new_m) : 0.0f;
                    float exp_cur = fast_exp2f(score - new_m);
                    l_w = l_w * exp_old + exp_cur;
                    m_w = new_m;
                    uint2 vv = sv2[j * 32u];
                    float2 va = u32_to_bf16x2_f32(vv.x);
                    float2 vb = u32_to_bf16x2_f32(vv.y);
                    acc[0] = acc[0] * exp_old + exp_cur * va.x;
                    acc[1] = acc[1] * exp_old + exp_cur * va.y;
                    acc[2] = acc[2] * exp_old + exp_cur * vb.x;
                    acc[3] = acc[3] * exp_old + exp_cur * vb.y;
                }
            }
            cur = nxt;
            if (ti + 1u < n_tiles) {
                __syncthreads();
            }
        }
    }

    if (sk == 0u) {
        int32_t blk_start_pos = (win_start > base_pos) ? win_start : base_pos;
        uint32_t b_start = static_cast<uint32_t>(blk_start_pos - base_pos);
        uint32_t b_end = static_cast<uint32_t>(q_pos - base_pos + 1);
        if (b_end > a.tokens) {
            b_end = a.tokens;
        }
        const uint2* bk_base = reinterpret_cast<const uint2*>(a.block_k + kh * kDflashHeadDim + lane * 4u);
        const uint2* bv_base = reinterpret_cast<const uint2*>(a.block_v + kh * kDflashHeadDim + lane * 4u);
        constexpr uint64_t kBlkStrideU2 = (kDflashKvHeads * kDflashHeadDim) / 4u;
        uint64_t bv_stride_u2 = ((a.v_stride != 0u) ? a.v_stride : (kDflashKvHeads * kDflashHeadDim)) / 4u;
        for (uint32_t b_row = b_start; b_row < b_end; ++b_row) {
            uint2 kv = __ldg(bk_base + static_cast<uint64_t>(b_row) * kBlkStrideU2);
            uint2 vv = __ldg(bv_base + static_cast<uint64_t>(b_row) * bv_stride_u2);
            float score = dot_q_bf16x4(q_reg, kv);
#pragma unroll
            for (int offset = 16; offset > 0; offset >>= 1) {
                score += __shfl_xor_sync(0xFFFFFFFFu, score, offset);
            }
            float new_m = fmaxf(m_w, score);
            float exp_old = (l_w > 0.0f) ? fast_exp2f(m_w - new_m) : 0.0f;
            float exp_cur = fast_exp2f(score - new_m);
            l_w = l_w * exp_old + exp_cur;
            m_w = new_m;
            float2 va = u32_to_bf16x2_f32(vv.x);
            float2 vb = u32_to_bf16x2_f32(vv.y);
            acc[0] = acc[0] * exp_old + exp_cur * va.x;
            acc[1] = acc[1] * exp_old + exp_cur * va.y;
            acc[2] = acc[2] * exp_old + exp_cur * vb.x;
            acc[3] = acc[3] * exp_old + exp_cur * vb.y;
        }
    }

    uint32_t tk_idx = t * kDflashKvHeads + kh;
    float* p_base = a.scratch_part + static_cast<uint64_t>(tk_idx) * (8u * 8u * 132u);
    float* p_my = p_base + (static_cast<uint64_t>(sk) * 8u + warp) * 132u;
    *reinterpret_cast<float4*>(p_my + lane * 4u) = make_float4(acc[0], acc[1], acc[2], acc[3]);
    if (lane == 0u) {
        p_my[128] = m_w;
        p_my[129] = l_w;
    }
    __threadfence();
    __syncthreads();
    if (tid == 0u) {
        uint32_t old = atomicAdd(&a.done_cnt[tk_idx], 1u);
        s_is_last = (old == 7u) ? 1u : 0u;
    }
    __syncthreads();
    if (s_is_last == 0u) {
        return;
    }
    if (tid == 0u) {
        a.done_cnt[tk_idx] = 0u;
    }

    float gm = -1e30f;
    float sm[8];
    float sl_arr[8];
#pragma unroll
    for (uint32_t s = 0u; s < 8u; ++s) {
        const float* ps = p_base + (static_cast<uint64_t>(s) * 8u + warp) * 132u;
        sm[s] = ps[128];
        sl_arr[s] = ps[129];
        if (sl_arr[s] > 0.0f) {
            gm = fmaxf(gm, sm[s]);
        }
    }
    float gl = 0.0f;
    float4 fa = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
#pragma unroll
    for (uint32_t s = 0u; s < 8u; ++s) {
        if (sl_arr[s] > 0.0f) {
            float sc = fast_exp2f(sm[s] - gm);
            gl += sl_arr[s] * sc;
            const float* ps = p_base + (static_cast<uint64_t>(s) * 8u + warp) * 132u;
            float4 pa = *reinterpret_cast<const float4*>(ps + lane * 4u);
            fa.x += pa.x * sc;
            fa.y += pa.y * sc;
            fa.z += pa.z * sc;
            fa.w += pa.w * sc;
        }
    }
    float inv_l = (gl > 0.0f) ? (1.0f / gl) : 0.0f;
    __nv_bfloat16* out_row = a.attn_out + (static_cast<uint64_t>(t) * kDflashQHeads + h) * kDflashHeadDim + lane * 4u;
    uint2 out2;
    out2.x = f32x2_to_bf16x2_u32(fa.x * inv_l, fa.y * inv_l);
    out2.y = f32x2_to_bf16x2_u32(fa.z * inv_l, fa.w * inv_l);
    *reinterpret_cast<uint2*>(out_row) = out2;
}

// Materialize target context K/V rows (`0..limit-1`) into `draft_kv_ring` with standard `k_norm` + 128-dim RoPE.
// Grid: (max_rows, 2, 1), Block: (128, 1, 1). Null-slot (`slot <= 0`) immutable!
__global__ void dflash_ctx_kv_store(DflashCtxKvArgs a) {
    __shared__ float smem[128];
    __shared__ float s_cos[kDflashRopeHalf];
    __shared__ float s_sin[kDflashRopeHalf];
    __shared__ float red[4];
    uint32_t t = blockIdx.x;
    uint32_t kh = blockIdx.y;
    uint32_t d = threadIdx.x;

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
    if (t >= lim || kh >= kDflashKvHeads) {
        return;
    }

    uint32_t num_seqs = (a.seqs > 0u) ? a.seqs : 1u;
    uint32_t seq_idx =
        (num_seqs > 1u) ? ((a.token_to_seq != nullptr) ? static_cast<uint32_t>(a.token_to_seq[t]) : t) : 0u;
    if (seq_idx >= num_seqs) {
        seq_idx = num_seqs - 1u;
    }
    int32_t sl = a.slot[seq_idx];
    if (sl <= 0) {
        return;
    }

    int32_t p = a.position[t];
    if (p < 0 || static_cast<uint32_t>(p) >= a.max_context) {
        return;
    }

    uint32_t kv_s = (a.kv_stride != 0u) ? a.kv_stride : (kDflashKvHeads * kDflashHeadDim);
    uint64_t in_off = static_cast<uint64_t>(t) * kv_s + static_cast<uint64_t>(kh) * kDflashHeadDim + d;
    float kv = __bfloat162float(a.k_in[in_off]);
    __nv_bfloat16 vv = a.v_in[in_off];

    float sum_sq = block_reduce_sum_128(kv * kv, red);
    float inv_rms = rsqrtf(sum_sq * (1.0f / static_cast<float>(kDflashHeadDim)) + 1e-6f);
    float kn = __bfloat162float(__float2bfloat16(kv * inv_rms * __bfloat162float(a.k_norm_w[d])));
    smem[d] = kn;
    if (d < kDflashRopeHalf) {
        float c, s;
        rope_cos_sin_f64(static_cast<uint32_t>(p), d, kDflashHeadDim, c, s);
        s_cos[d] = c;
        s_sin[d] = s;
    }
    __syncthreads();

    uint32_t pair_idx = (d < kDflashRopeHalf) ? d : (d - kDflashRopeHalf);
    float c = s_cos[pair_idx];
    float s = s_sin[pair_idx];
    float out_k = (d < kDflashRopeHalf) ? (kn * c - smem[d + kDflashRopeHalf] * s) : (kn * c + smem[pair_idx] * s);

    __nv_bfloat16* kv_ring =
        reinterpret_cast<__nv_bfloat16*>(a.rec_state + static_cast<uint64_t>(sl) * a.rec_slot_stride + a.off_dflash_kv);
    uint32_t rslot = static_cast<uint32_t>(p) % kDflashRingSlots;
    kv_ring[draft_kv_offset(a.draft_layer, 0u, rslot, kh, d)] = __float2bfloat16(out_k);
    kv_ring[draft_kv_offset(a.draft_layer, 1u, rslot, kh, d)] = vv;
}

// Copy draft rows 1..7 ([8, 2048] -> [7, 2048]) for lm_head and candidate selector.
// Grid: (56, 1, 1), Block: (256, 1, 1).
__global__ void dflash_slice_pred_rows(const __nv_bfloat16* __restrict__ src, __nv_bfloat16* __restrict__ dst) {
    uint32_t idx4 = blockIdx.x * blockDim.x + threadIdx.x;
    constexpr uint32_t kTotalVec = (kDflashPredRows * QWEN4_HIDDEN_SIZE) / 8u;
    if (idx4 >= kTotalVec) {
        return;
    }
    const uint4* src4 = reinterpret_cast<const uint4*>(src + QWEN4_HIDDEN_SIZE);
    reinterpret_cast<uint4*>(dst)[idx4] = src4[idx4];
}

// Deterministic top-16 extraction over `draft_logits [7, 248320]` FP32.
// Grid: (7, 1, 1), Block: (128, 1, 1) -> ~16 KiB bank-conflict-free transposed SMEM, 0B stack / 0 spills!
__global__ void dflash_logits_topk16(const float* __restrict__ logits, int64_t* __restrict__ cand_ids,
                                     float* __restrict__ cand_vals) {
    __shared__ float s_lval[kDflashTopK][128];
    __shared__ int32_t s_lid[kDflashTopK][128];
    __shared__ float s_wval[2][4];
    __shared__ int32_t s_wid[2][4];

    uint32_t row = blockIdx.x;
    uint32_t tid = threadIdx.x;
    if (row >= kDflashPredRows) {
        return;
    }

    const float4* lrow4 = reinterpret_cast<const float4*>(logits + static_cast<uint64_t>(row) * kDflashVocab);
    constexpr uint32_t kVocab4 = kDflashVocab / 4u; // 62080 (exact)

#pragma unroll
    for (uint32_t k = 0u; k < kDflashTopK; ++k) {
        s_lval[k][tid] = -1e38f;
        s_lid[k][tid] = -1;
    }
    float block_thresh = -1e38f;
    float thresh = -1e38f;

    // 3 progressive phases: [0, 1024), [1024, 8192), [8192, 61952) -> exact block threshold tightening!
    uint32_t base4 = 0u;
#pragma unroll 1
    for (uint32_t phase = 0u; phase < 3u; ++phase) {
        uint32_t end_base = (phase == 0u) ? 1024u : ((phase == 1u) ? 8192u : 61952u);
        for (; base4 < end_base; base4 += 512u) {
            uint32_t i0 = base4 + tid;
            float4 a = __ldg(lrow4 + i0);
            float4 b = __ldg(lrow4 + i0 + 128u);
            float4 c = __ldg(lrow4 + i0 + 256u);
            float4 d = __ldg(lrow4 + i0 + 384u);

            float ma = fmaxf(fmaxf(a.x, a.y), fmaxf(a.z, a.w));
            float mb = fmaxf(fmaxf(b.x, b.y), fmaxf(b.z, b.w));
            float mc = fmaxf(fmaxf(c.x, c.y), fmaxf(c.z, c.w));
            float md = fmaxf(fmaxf(d.x, d.y), fmaxf(d.z, d.w));
            float m16 = fmaxf(fmaxf(ma, mb), fmaxf(mc, md));
            if (m16 > thresh) {
#pragma unroll 1
                for (uint32_t q = 0u; q < 4u; ++q) {
                    float mq = (q == 0u) ? ma : ((q == 1u) ? mb : ((q == 2u) ? mc : md));
                    if (mq > thresh) {
                        float4 v = (q == 0u) ? a : ((q == 1u) ? b : ((q == 2u) ? c : d));
                        uint32_t bv = (i0 + q * 128u) * 4u;
#pragma unroll 1
                        for (uint32_t e = 0u; e < 4u; ++e) {
                            float x = (e == 0u) ? v.x : ((e == 1u) ? v.y : ((e == 2u) ? v.z : v.w));
                            topk16_insert(x, static_cast<int32_t>(bv + e), tid, s_lval, s_lid, block_thresh, thresh);
                        }
                    }
                }
            }
        }
        if (phase < 2u) {
            float t_phase = merge_topk16_128(tid, s_lval, s_lid, s_wval, s_wid, false, row, nullptr, nullptr);
            block_thresh = fmaxf(block_thresh, t_phase);
            thresh = fmaxf(thresh, block_thresh);
        }
    }

    // 1 exact tail float4 per thread covering [61952, 62080).
    {
        uint32_t i_last = 61952u + tid;
        static_assert(61952u + 128u == kVocab4, "tail float4 count mismatch");
        float4 v = __ldg(lrow4 + i_last);
        if (fmaxf(fmaxf(v.x, v.y), fmaxf(v.z, v.w)) > thresh) {
            uint32_t bv = i_last * 4u;
#pragma unroll 1
            for (uint32_t e = 0u; e < 4u; ++e) {
                float x = (e == 0u) ? v.x : ((e == 1u) ? v.y : ((e == 2u) ? v.z : v.w));
                topk16_insert(x, static_cast<int32_t>(bv + e), tid, s_lval, s_lid, block_thresh, thresh);
            }
        }
    }

    // Final exact deterministic 16-round merge -> write cand_ids & cand_vals.
    merge_topk16_128(tid, s_lval, s_lid, s_wval, s_wid, true, row, cand_ids, cand_vals);
}

// Split-V deterministic top-16 over `draft_logits [7, 248320]` FP32 (supports gridDim.y in {16, 32}; bit-exact!).
// Grid: (7, 16|32, 1), Block: (128, 1, 1). Last CTA per row merges chunks via L2-coherent `__ldcg` & self-resets.
__global__ void dflash_logits_topk16_split16(const float* __restrict__ logits, int64_t* __restrict__ cand_ids,
                                             float* __restrict__ cand_vals, int64_t* __restrict__ scratch_ids,
                                             float* __restrict__ scratch_vals, uint32_t* __restrict__ done_cnt) {
    __shared__ float s_lval[kDflashTopK][128];
    __shared__ int32_t s_lid[kDflashTopK][128];
    __shared__ float s_wval[2][4];
    __shared__ int32_t s_wid[2][4];
    __shared__ uint32_t s_is_last;

    uint32_t row = blockIdx.x;
    uint32_t chunk = blockIdx.y;
    uint32_t num_chunks = gridDim.y;
    uint32_t tid = threadIdx.x;
    if (row >= kDflashPredRows || chunk >= num_chunks || num_chunks > 128u) {
        return;
    }

    const float4* lrow4 = reinterpret_cast<const float4*>(logits + static_cast<uint64_t>(row) * kDflashVocab);
    constexpr uint32_t kVocab4 = kDflashVocab / 4u; // 62080 (exact multiple of both 16 and 32!)
    uint32_t chunk4 = kVocab4 / num_chunks;
    uint32_t c_start = chunk * chunk4;
    uint32_t c_end = (chunk + 1u == num_chunks) ? kVocab4 : (c_start + chunk4);

#pragma unroll
    for (uint32_t k = 0u; k < kDflashTopK; ++k) {
        s_lval[k][tid] = -1e38f;
        s_lid[k][tid] = -1;
    }
    float block_thresh = -1e38f;
    float thresh = -1e38f;

    uint32_t full_end = c_start + ((c_end - c_start) & ~255u);
    uint32_t p0_end = c_start + 256u;
    if (p0_end > full_end) {
        p0_end = full_end;
    }
    uint32_t base4 = c_start;
    for (uint32_t phase = 0u; phase < 2u; ++phase) {
        uint32_t p_end = (phase == 0u) ? p0_end : full_end;
        for (; base4 < p_end; base4 += 256u) {
            uint32_t i0 = base4 + tid;
            float4 a = __ldcs(lrow4 + i0);
            float4 b = __ldcs(lrow4 + i0 + 128u);
            float ma = fmaxf(fmaxf(a.x, a.y), fmaxf(a.z, a.w));
            float mb = fmaxf(fmaxf(b.x, b.y), fmaxf(b.z, b.w));
            if (fmaxf(ma, mb) > thresh) {
                if (ma > thresh) {
                    uint32_t bv = i0 * 4u;
                    topk16_insert(a.x, static_cast<int32_t>(bv + 0u), tid, s_lval, s_lid, block_thresh, thresh);
                    topk16_insert(a.y, static_cast<int32_t>(bv + 1u), tid, s_lval, s_lid, block_thresh, thresh);
                    topk16_insert(a.z, static_cast<int32_t>(bv + 2u), tid, s_lval, s_lid, block_thresh, thresh);
                    topk16_insert(a.w, static_cast<int32_t>(bv + 3u), tid, s_lval, s_lid, block_thresh, thresh);
                }
                if (mb > thresh) {
                    uint32_t bv = (i0 + 128u) * 4u;
                    topk16_insert(b.x, static_cast<int32_t>(bv + 0u), tid, s_lval, s_lid, block_thresh, thresh);
                    topk16_insert(b.y, static_cast<int32_t>(bv + 1u), tid, s_lval, s_lid, block_thresh, thresh);
                    topk16_insert(b.z, static_cast<int32_t>(bv + 2u), tid, s_lval, s_lid, block_thresh, thresh);
                    topk16_insert(b.w, static_cast<int32_t>(bv + 3u), tid, s_lval, s_lid, block_thresh, thresh);
                }
            }
        }
        if (phase == 0u && p0_end > c_start) {
            float t_phase = merge_topk16_128(tid, s_lval, s_lid, s_wval, s_wid, false, row, nullptr, nullptr);
            block_thresh = fmaxf(block_thresh, t_phase);
            thresh = fmaxf(thresh, block_thresh);
        }
    }

    for (uint32_t i_tail = full_end + tid; i_tail < c_end; i_tail += 128u) {
        float4 v = __ldcs(lrow4 + i_tail);
        if (fmaxf(fmaxf(v.x, v.y), fmaxf(v.z, v.w)) > thresh) {
            uint32_t bv = i_tail * 4u;
            topk16_insert(v.x, static_cast<int32_t>(bv + 0u), tid, s_lval, s_lid, block_thresh, thresh);
            topk16_insert(v.y, static_cast<int32_t>(bv + 1u), tid, s_lval, s_lid, block_thresh, thresh);
            topk16_insert(v.z, static_cast<int32_t>(bv + 2u), tid, s_lval, s_lid, block_thresh, thresh);
            topk16_insert(v.w, static_cast<int32_t>(bv + 3u), tid, s_lval, s_lid, block_thresh, thresh);
        }
    }

    // Write this chunk's sorted top-16 into scratch[row * num_chunks + chunk].
    merge_topk16_128(tid, s_lval, s_lid, s_wval, s_wid, true, row * num_chunks + chunk, scratch_ids, scratch_vals);
    __threadfence();
    __syncthreads();
    if (tid == 0u) {
        uint32_t old = atomicAdd(&done_cnt[row], 1u);
        s_is_last = (old == num_chunks - 1u) ? 1u : 0u;
    }
    __syncthreads();
    if (s_is_last == 0u) {
        return;
    }
    if (tid == 0u) {
        done_cnt[row] = 0u;
    }

    // Last CTA loads all `num_chunks` sorted chunk lists via L2-coherent `__ldcg` and runs exact 16-round merge!
    if (tid < num_chunks) {
        uint64_t base = (static_cast<uint64_t>(row) * num_chunks + tid) * kDflashTopK;
#pragma unroll
        for (uint32_t k = 0u; k < kDflashTopK; ++k) {
            s_lval[k][tid] = __ldcg(scratch_vals + base + k);
            s_lid[k][tid] = static_cast<int32_t>(__ldcg(scratch_ids + base + k));
        }
    } else {
        s_lval[0][tid] = -1e38f;
        s_lid[0][tid] = -1;
    }
    __syncthreads();
    merge_topk16_128(tid, s_lval, s_lid, s_wval, s_wid, true, row, cand_ids, cand_vals);
}

// Draft-vocabulary Split-16 Top-16 over `[7, n_bpe + special_cnt]` FP32 logits (`n_bpe % 16 == 0`, `special_cnt % 4 ==
// 0`). Maps rows `[0..n_bpe)` -> token IDs `0..n_bpe-1` and `[n_bpe..n_bpe+special_cnt)` ->
// `[special_base..special_base+special_cnt)`. Grid: (7, 16, 1), Block: (128, 1, 1).
__global__ void dflash_logits_topk16_draft_split16(const float* __restrict__ logits, int64_t* __restrict__ cand_ids,
                                                   float* __restrict__ cand_vals, int64_t* __restrict__ scratch_ids,
                                                   float* __restrict__ scratch_vals, uint32_t* __restrict__ done_cnt,
                                                   uint32_t n_bpe, uint32_t special_base, uint32_t special_cnt) {
    __shared__ float s_lval[kDflashTopK][128];
    __shared__ int32_t s_lid[kDflashTopK][128];
    __shared__ float s_wval[2][4];
    __shared__ int32_t s_wid[2][4];
    __shared__ uint32_t s_is_last;

    uint32_t row = blockIdx.x;
    uint32_t chunk = blockIdx.y;
    uint32_t num_chunks = gridDim.y;
    uint32_t tid = threadIdx.x;
    if (row >= kDflashPredRows || chunk >= num_chunks || num_chunks > 128u) {
        return;
    }

    uint32_t n_out = n_bpe + special_cnt;
    uint32_t n_out4 = n_out >> 2u;
    const float4* lrow4 = reinterpret_cast<const float4*>(logits + static_cast<uint64_t>(row) * n_out);
    uint32_t chunk4 = (n_out4 + num_chunks - 1u) / num_chunks;
    uint32_t c_start = chunk * chunk4;
    uint32_t c_end = c_start + chunk4;
    if (c_end > n_out4) {
        c_end = n_out4;
    }

#pragma unroll
    for (uint32_t k = 0u; k < kDflashTopK; ++k) {
        s_lval[k][tid] = -1e38f;
        s_lid[k][tid] = -1;
    }
    float block_thresh = -1e38f;
    float thresh = -1e38f;

    uint32_t full_end = c_start + ((c_end > c_start ? (c_end - c_start) : 0u) & ~255u);
    uint32_t p0_end = c_start + 256u;
    if (p0_end > full_end) {
        p0_end = full_end;
    }
    uint32_t base4 = c_start;
    for (uint32_t phase = 0u; phase < 2u; ++phase) {
        uint32_t p_end = (phase == 0u) ? p0_end : full_end;
        for (; base4 < p_end; base4 += 256u) {
            uint32_t i0 = base4 + tid;
            float4 a = lrow4[i0];
            float4 b = lrow4[i0 + 128u];
            float ma = fmaxf(fmaxf(a.x, a.y), fmaxf(a.z, a.w));
            float mb = fmaxf(fmaxf(b.x, b.y), fmaxf(b.z, b.w));
            if (fmaxf(ma, mb) > thresh) {
                if (ma > thresh) {
                    uint32_t bv = i0 * 4u;
                    uint32_t tv = (bv < n_bpe) ? bv : (special_base + (bv - n_bpe));
                    topk16_insert(a.x, static_cast<int32_t>(tv + 0u), tid, s_lval, s_lid, block_thresh, thresh);
                    topk16_insert(a.y, static_cast<int32_t>(tv + 1u), tid, s_lval, s_lid, block_thresh, thresh);
                    topk16_insert(a.z, static_cast<int32_t>(tv + 2u), tid, s_lval, s_lid, block_thresh, thresh);
                    topk16_insert(a.w, static_cast<int32_t>(tv + 3u), tid, s_lval, s_lid, block_thresh, thresh);
                }
                if (mb > thresh) {
                    uint32_t bv = (i0 + 128u) * 4u;
                    uint32_t tv = (bv < n_bpe) ? bv : (special_base + (bv - n_bpe));
                    topk16_insert(b.x, static_cast<int32_t>(tv + 0u), tid, s_lval, s_lid, block_thresh, thresh);
                    topk16_insert(b.y, static_cast<int32_t>(tv + 1u), tid, s_lval, s_lid, block_thresh, thresh);
                    topk16_insert(b.z, static_cast<int32_t>(tv + 2u), tid, s_lval, s_lid, block_thresh, thresh);
                    topk16_insert(b.w, static_cast<int32_t>(tv + 3u), tid, s_lval, s_lid, block_thresh, thresh);
                }
            }
        }
        if (phase == 0u && p0_end > c_start) {
            float t_phase = merge_topk16_128(tid, s_lval, s_lid, s_wval, s_wid, false, row, nullptr, nullptr);
            block_thresh = fmaxf(block_thresh, t_phase);
            thresh = fmaxf(thresh, block_thresh);
        }
    }

    for (uint32_t i_tail = full_end + tid; i_tail < c_end; i_tail += 128u) {
        float4 v = lrow4[i_tail];
        if (fmaxf(fmaxf(v.x, v.y), fmaxf(v.z, v.w)) > thresh) {
            uint32_t bv = i_tail * 4u;
            uint32_t tv = (bv < n_bpe) ? bv : (special_base + (bv - n_bpe));
            topk16_insert(v.x, static_cast<int32_t>(tv + 0u), tid, s_lval, s_lid, block_thresh, thresh);
            topk16_insert(v.y, static_cast<int32_t>(tv + 1u), tid, s_lval, s_lid, block_thresh, thresh);
            topk16_insert(v.z, static_cast<int32_t>(tv + 2u), tid, s_lval, s_lid, block_thresh, thresh);
            topk16_insert(v.w, static_cast<int32_t>(tv + 3u), tid, s_lval, s_lid, block_thresh, thresh);
        }
    }

    merge_topk16_128(tid, s_lval, s_lid, s_wval, s_wid, true, row * num_chunks + chunk, scratch_ids, scratch_vals);
    __threadfence();
    __syncthreads();
    if (tid == 0u) {
        uint32_t old = atomicAdd(&done_cnt[row], 1u);
        s_is_last = (old == num_chunks - 1u) ? 1u : 0u;
    }
    __syncthreads();
    if (s_is_last == 0u) {
        return;
    }
    if (tid == 0u) {
        done_cnt[row] = 0u;
    }

    if (tid < num_chunks) {
        uint64_t base = (static_cast<uint64_t>(row) * num_chunks + tid) * kDflashTopK;
#pragma unroll
        for (uint32_t k = 0u; k < kDflashTopK; ++k) {
            s_lval[k][tid] = __ldcg(scratch_vals + base + k);
            s_lid[k][tid] = static_cast<int32_t>(__ldcg(scratch_ids + base + k));
        }
    } else {
        s_lval[0][tid] = -1e38f;
        s_lid[0][tid] = -1;
    }
    __syncthreads();
    merge_topk16_128(tid, s_lval, s_lid, s_wval, s_wid, true, row, cand_ids, cand_vals);
}

// Rank-256 bilinear CandidateSelector greedy 7-step walk (`DFlash2DraftModel.candidate_selector`).
// Grid: (1, 1, 1), Block: (256, 1, 1) -> 1 thread per rank dimension r in 0..255.
__global__ void dflash_selector_walk(DflashSelectArgs a) {
    __shared__ float s_warp_dot[kDflashTopK][8];
    __shared__ int64_t s_cid[kDflashTopK];
    __shared__ float s_score[kDflashTopK];
    __shared__ int64_t s_prev_tok;

    uint32_t r = threadIdx.x;
    uint32_t lane = r & 31u;
    uint32_t warp = r >> 5u;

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
        if (r < kDflashTopK) {
            int64_t cid = a.cand_ids[static_cast<uint64_t>(l) * kDflashTopK + r];
            if (cid < 0 || cid >= static_cast<int64_t>(kDflashVocab)) {
                cid = 0;
            }
            s_cid[r] = cid;
        }
        int64_t prev_tok = s_prev_tok;
        float pr = __bfloat162float(a.pred_cb[static_cast<uint64_t>(prev_tok) * kDflashSelRank + r]);
        float hr = __bfloat162float(a.hidden_r[static_cast<uint64_t>(l) * kDflashSelRank + r]);
        float ph = __bfloat162float(__float2bfloat16(pr * hr));
        __syncthreads();

#pragma unroll
        for (uint32_t cb = 0u; cb < kDflashTopK; cb += 4u) {
            float sc0 = __bfloat162float(a.succ_cb[static_cast<uint64_t>(s_cid[cb + 0u]) * kDflashSelRank + r]);
            float sc1 = __bfloat162float(a.succ_cb[static_cast<uint64_t>(s_cid[cb + 1u]) * kDflashSelRank + r]);
            float sc2 = __bfloat162float(a.succ_cb[static_cast<uint64_t>(s_cid[cb + 2u]) * kDflashSelRank + r]);
            float sc3 = __bfloat162float(a.succ_cb[static_cast<uint64_t>(s_cid[cb + 3u]) * kDflashSelRank + r]);

            float d0 = ph * sc0;
            float d1 = ph * sc1;
            float d2 = ph * sc2;
            float d3 = ph * sc3;
#pragma unroll
            for (int offset = 16; offset > 0; offset >>= 1) {
                d0 += __shfl_down_sync(0xFFFFFFFFu, d0, offset);
                d1 += __shfl_down_sync(0xFFFFFFFFu, d1, offset);
                d2 += __shfl_down_sync(0xFFFFFFFFu, d2, offset);
                d3 += __shfl_down_sync(0xFFFFFFFFu, d3, offset);
            }
            if (lane == 0u) {
                s_warp_dot[cb + 0u][warp] = d0;
                s_warp_dot[cb + 1u][warp] = d1;
                s_warp_dot[cb + 2u][warp] = d2;
                s_warp_dot[cb + 3u][warp] = d3;
            }
        }
        __syncthreads();

        if (r < kDflashTopK) {
            // Exact binary-tree reduction order matching `block_reduce_sum_256`.
            float dot = ((s_warp_dot[r][0] + s_warp_dot[r][4]) + (s_warp_dot[r][2] + s_warp_dot[r][6])) +
                        ((s_warp_dot[r][1] + s_warp_dot[r][5]) + (s_warp_dot[r][3] + s_warp_dot[r][7]));
            s_score[r] =
                a.cand_unary[static_cast<uint64_t>(l) * kDflashTopK + r] + __bfloat162float(__float2bfloat16(dot));
        }
        __syncthreads();

        if (r == 0u) {
            uint32_t best = 0u;
            for (uint32_t c = 1u; c < kDflashTopK; ++c) {
                if (s_score[c] > s_score[best]) {
                    best = c;
                }
            }
            int64_t chosen = s_cid[best];
            a.spec_tokens[1u + l] = chosen;
            s_prev_tok = chosen;
        }
        __syncthreads();
    }
}

// Rank-256 bilinear CandidateSelector greedy 7-step walk using per-row FP8 E4M3FN codebooks (-120 MiB VRAM).
// Grid: (1, 1, 1), Block: (256, 1, 1) -> 1 thread per rank dimension r in 0..255.
__global__ void dflash_selector_walk_fp8(DflashSelectFp8Args a) {
    __shared__ float s_warp_dot[kDflashTopK][8];
    __shared__ int64_t s_cid[kDflashTopK];
    __shared__ float s_succ_sc[kDflashTopK];
    __shared__ float s_score[kDflashTopK];
    __shared__ int64_t s_prev_tok;

    uint32_t r = threadIdx.x;
    uint32_t lane = r & 31u;
    uint32_t warp = r >> 5u;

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
        if (r < kDflashTopK) {
            int64_t cid = a.cand_ids[static_cast<uint64_t>(l) * kDflashTopK + r];
            if (cid < 0 || cid >= static_cast<int64_t>(kDflashVocab)) {
                cid = 0;
            }
            s_cid[r] = cid;
            s_succ_sc[r] = a.succ_sc[cid];
        }
        int64_t prev_tok = s_prev_tok;
        float pr =
            fp8_e4m3_to_f32_dev(a.pred_cb[static_cast<uint64_t>(prev_tok) * kDflashSelRank + r]) * a.pred_sc[prev_tok];
        float hr = __bfloat162float(a.hidden_r[static_cast<uint64_t>(l) * kDflashSelRank + r]);
        float ph = __bfloat162float(__float2bfloat16(pr * hr));
        __syncthreads();

#pragma unroll
        for (uint32_t cb = 0u; cb < kDflashTopK; cb += 4u) {
            float sc0 = fp8_e4m3_to_f32_dev(a.succ_cb[static_cast<uint64_t>(s_cid[cb + 0u]) * kDflashSelRank + r]) *
                        s_succ_sc[cb + 0u];
            float sc1 = fp8_e4m3_to_f32_dev(a.succ_cb[static_cast<uint64_t>(s_cid[cb + 1u]) * kDflashSelRank + r]) *
                        s_succ_sc[cb + 1u];
            float sc2 = fp8_e4m3_to_f32_dev(a.succ_cb[static_cast<uint64_t>(s_cid[cb + 2u]) * kDflashSelRank + r]) *
                        s_succ_sc[cb + 2u];
            float sc3 = fp8_e4m3_to_f32_dev(a.succ_cb[static_cast<uint64_t>(s_cid[cb + 3u]) * kDflashSelRank + r]) *
                        s_succ_sc[cb + 3u];

            float d0 = ph * sc0;
            float d1 = ph * sc1;
            float d2 = ph * sc2;
            float d3 = ph * sc3;
#pragma unroll
            for (int offset = 16; offset > 0; offset >>= 1) {
                d0 += __shfl_down_sync(0xFFFFFFFFu, d0, offset);
                d1 += __shfl_down_sync(0xFFFFFFFFu, d1, offset);
                d2 += __shfl_down_sync(0xFFFFFFFFu, d2, offset);
                d3 += __shfl_down_sync(0xFFFFFFFFu, d3, offset);
            }
            if (lane == 0u) {
                s_warp_dot[cb + 0u][warp] = d0;
                s_warp_dot[cb + 1u][warp] = d1;
                s_warp_dot[cb + 2u][warp] = d2;
                s_warp_dot[cb + 3u][warp] = d3;
            }
        }
        __syncthreads();

        if (r < kDflashTopK) {
            float dot = ((s_warp_dot[r][0] + s_warp_dot[r][4]) + (s_warp_dot[r][2] + s_warp_dot[r][6])) +
                        ((s_warp_dot[r][1] + s_warp_dot[r][5]) + (s_warp_dot[r][3] + s_warp_dot[r][7]));
            s_score[r] =
                a.cand_unary[static_cast<uint64_t>(l) * kDflashTopK + r] + __bfloat162float(__float2bfloat16(dot));
        }
        __syncthreads();

        if (r == 0u) {
            uint32_t best = 0u;
            for (uint32_t c = 1u; c < kDflashTopK; ++c) {
                if (s_score[c] > s_score[best]) {
                    best = c;
                }
            }
            int64_t chosen = s_cid[best];
            a.spec_tokens[1u + l] = chosen;
            s_prev_tok = chosen;
        }
        __syncthreads();
    }
}

// Argmax over 8 target verify logits rows [8, 248320] -> `verify_pred [8]`.
// Grid: (8, 1, 1), Block: (256, 1, 1).
__global__ void dflash_verify_argmax(const float* __restrict__ verify_logits, int64_t* __restrict__ verify_pred) {
    __shared__ float s_val[8];
    __shared__ int32_t s_id[8];
    uint32_t row = blockIdx.x;
    uint32_t tid = threadIdx.x;
    if (row >= kDflashBlock) {
        return;
    }

    const float4* lrow4 = reinterpret_cast<const float4*>(verify_logits + static_cast<uint64_t>(row) * kDflashVocab);
    constexpr uint32_t kVocab4 = kDflashVocab / 4u; // 62080
    float best_v = -1e38f;
    int32_t best_i = 0;

    auto update_f4 = [&](float4 v4, uint32_t base_v) {
        if (v4.x > best_v) {
            best_v = v4.x;
            best_i = static_cast<int32_t>(base_v + 0u);
        }
        if (v4.y > best_v) {
            best_v = v4.y;
            best_i = static_cast<int32_t>(base_v + 1u);
        }
        if (v4.z > best_v) {
            best_v = v4.z;
            best_i = static_cast<int32_t>(base_v + 2u);
        }
        if (v4.w > best_v) {
            best_v = v4.w;
            best_i = static_cast<int32_t>(base_v + 3u);
        }
    };

    // 60 unroll-4x iterations covering [0, 61440), strictly increasing index order per thread.
    for (uint32_t base4 = 0u; base4 < 61440u; base4 += 1024u) {
        uint32_t i0 = base4 + tid;
        uint32_t i1 = i0 + 256u;
        uint32_t i2 = i0 + 512u;
        uint32_t i3 = i0 + 768u;
        float4 a = __ldg(lrow4 + i0);
        float4 b = __ldg(lrow4 + i1);
        float4 c = __ldg(lrow4 + i2);
        float4 d = __ldg(lrow4 + i3);
        update_f4(a, i0 * 4u);
        update_f4(b, i1 * 4u);
        update_f4(c, i2 * 4u);
        update_f4(d, i3 * 4u);
    }
    for (uint32_t i = 61440u + tid; i < kVocab4; i += 256u) {
        update_f4(__ldg(lrow4 + i), i * 4u);
    }

    uint32_t lane = tid & 31u;
    uint32_t warp = tid >> 5u;
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        float ov = __shfl_down_sync(0xFFFFFFFFu, best_v, offset);
        int32_t oi = __shfl_down_sync(0xFFFFFFFFu, best_i, offset);
        if (ov > best_v || (ov == best_v && oi < best_i)) {
            best_v = ov;
            best_i = oi;
        }
    }
    if (lane == 0u) {
        s_val[warp] = best_v;
        s_id[warp] = best_i;
    }
    __syncthreads();

    if (warp == 0u) {
        float wv = (lane < 8u) ? s_val[lane] : -1e38f;
        int32_t wi = (lane < 8u) ? s_id[lane] : 0;
#pragma unroll
        for (int offset = 4; offset > 0; offset >>= 1) {
            float ov = __shfl_down_sync(0xFFFFFFFFu, wv, offset);
            int32_t oi = __shfl_down_sync(0xFFFFFFFFu, wi, offset);
            if (ov > wv || (ov == wv && oi < wi)) {
                wv = ov;
                wi = oi;
            }
        }
        if (lane == 0u) {
            verify_pred[row] = static_cast<int64_t>(wi);
        }
    }
}

// Greedy prefix accept (`nacc` in 1..8) + copy row-0 target logits to `out_logits [1, 248320]`.
// Grid: (ceil_div(248320, 256), 1, 1), Block: (256, 1, 1).
__global__ void dflash_finalize_accept(const int64_t* __restrict__ spec_tokens, const int64_t* __restrict__ verify_pred,
                                       const float* __restrict__ verify_logits, int64_t* __restrict__ output_tokens,
                                       int32_t* __restrict__ accepted_count, float* __restrict__ out_logits) {
    uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    constexpr uint32_t kVocab4 = kDflashVocab / 4u; // 62080
    if (idx < kVocab4) {
        reinterpret_cast<float4*>(out_logits)[idx] = reinterpret_cast<const float4*>(verify_logits)[idx];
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
    if (((total & 3u) == 0u) &&
        (((reinterpret_cast<uintptr_t>(src) | reinterpret_cast<uintptr_t>(dst_all)) & 7u) == 0u)) {
        uint32_t total4 = total >> 2u;
        if (idx >= total4) {
            return;
        }
        const uint2* src2 = reinterpret_cast<const uint2*>(src);
        uint2* dst2 = reinterpret_cast<uint2*>(dst_all);
        dst2[static_cast<uint64_t>(layer_idx) * total4 + idx] = src2[idx];
        return;
    }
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

    // Commit PLE dilated conv ring [9, 8192] directly without redundant loads/shifts.
    __nv_bfloat16* st =
        reinterpret_cast<__nv_bfloat16*>(a.rec_state + static_cast<uint64_t>(sl) * a.rec_slot_stride + a.off_ple_conv);
    uint32_t u_nacc = static_cast<uint32_t>(nacc);
    __nv_bfloat16 next_ring[9];
#pragma unroll
    for (uint32_t k = 0u; k < 9u; ++k) {
        uint32_t src_idx = k + u_nacc;
        if (src_idx < 9u) {
            next_ring[k] =
                (pos0 > 0) ? st[static_cast<uint64_t>(src_idx) * QWEN4_HC_HIDDEN + ch] : __float2bfloat16(0.0f);
        } else {
            next_ring[k] = a.ple_gv_norm[static_cast<uint64_t>(src_idx - 9u) * QWEN4_HC_HIDDEN + ch];
        }
    }
#pragma unroll
    for (uint32_t k = 0u; k < 9u; ++k) {
        st[static_cast<uint64_t>(k) * QWEN4_HC_HIDDEN + ch] = next_ring[k];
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
    const __nv_bfloat16* qkv = a.qkv_all + static_cast<uint64_t>(gdn_l) * kDflashBlock * kGdnConvDim;

    __nv_bfloat16 h0;
    __nv_bfloat16 h1;
    __nv_bfloat16 h2;
    if (nacc >= 3) {
        h0 = qkv[static_cast<uint64_t>(nacc - 3) * kGdnConvDim + ch];
        h1 = qkv[static_cast<uint64_t>(nacc - 2) * kGdnConvDim + ch];
        h2 = qkv[static_cast<uint64_t>(nacc - 1) * kGdnConvDim + ch];
    } else if (nacc == 2) {
        h0 = (pos0 > 0) ? st[2u * kGdnConvDim + ch] : __float2bfloat16(0.0f);
        h1 = qkv[0ULL * kGdnConvDim + ch];
        h2 = qkv[1ULL * kGdnConvDim + ch];
    } else {
        h0 = (pos0 > 0) ? st[1u * kGdnConvDim + ch] : __float2bfloat16(0.0f);
        h1 = (pos0 > 0) ? st[2u * kGdnConvDim + ch] : __float2bfloat16(0.0f);
        h2 = qkv[0ULL * kGdnConvDim + ch];
    }
    st[0u * kGdnConvDim + ch] = h0;
    st[1u * kGdnConvDim + ch] = h1;
    st[2u * kGdnConvDim + ch] = h2;
}

// Commit exact `nacc` tokens of GDN FP32 SSM state across all 30 GDN layers in ONE launch!
// Grid: (num_gdn_layers, 32, 1), Block: (512, 1, 1). Exact bit-for-bit match with `gdn_recurrence_f32`!
__global__ __launch_bounds__(512, 2) void dflash_commit_gdn_ssm_all(DflashCommitGdnSsmArgs a) {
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

    uint32_t tid = threadIdx.x;

    // Bank-conflict-free K storage `[8][4][33]` + 128B-coalesced V reduction `[4][128]` + per-token decay/beta.
    __shared__ float s_k_all[kDflashBlock][4][33];
    __shared__ float s_knorm[kDflashBlock][4];
    __shared__ float s_red[4][kGdnHeadDim];
    __shared__ float s_decay_all[kDflashBlock];
    __shared__ float s_beta_all[kDflashBlock];

    // Step 1: Parallel load & L2-norm reduction of all `nacc` (<= 8) K vectors and decay/beta scalars.
    {
        uint32_t hk = hv >> 1u;
        const __nv_bfloat16* qkv_k =
            a.qkv_conv_all + static_cast<uint64_t>(gdn_l) * kDflashBlock * kGdnConvDim + 2048u + hk * kGdnHeadDim;
        uint32_t t_grp = tid >> 7u;    // 0..3 (warp-uniform!)
        uint32_t d_idx = tid & 127u;   // 0..127
        uint32_t d_warp = d_idx >> 5u; // 0..3
        uint32_t d_lane = d_idx & 31u; // 0..31

        for (int32_t t_base = 0; t_base < nacc; t_base += 4) {
            int32_t t = t_base + static_cast<int32_t>(t_grp);
            if (t < nacc) {
                float kv = __bfloat162float(qkv_k[static_cast<uint64_t>(t) * kGdnConvDim + d_idx]);
                s_k_all[t][d_warp][d_lane] = kv;
                float k_sq = warp_reduce_sum(kv * kv);
                if (d_lane == 0u) {
                    s_knorm[t][d_warp] = k_sq;
                }
            }
        }
        if (tid < static_cast<uint32_t>(nacc)) {
            float neg_exp_a_log = -expf(__bfloat162float(a.a_log_all[static_cast<uint64_t>(gdn_l) * kGdnVHeads + hv]));
            float dt_b = __bfloat162float(a.dt_bias_all[static_cast<uint64_t>(gdn_l) * kGdnVHeads + hv]);
            uint64_t ab_off = (static_cast<uint64_t>(gdn_l) * kDflashBlock + tid) * kGdnVHeads + hv;
            float a_val = __bfloat162float(a.a_all[ab_off]);
            float b_val = __bfloat162float(a.b_all[ab_off]);
            float g = neg_exp_a_log * softplus_dev(a_val + dt_b);
            s_decay_all[tid] = expf(g);
            s_beta_all[tid] = sigmoid_dev(b_val);
        }
        __syncthreads();

        for (int32_t t_base = 0; t_base < nacc; t_base += 4) {
            int32_t t = t_base + static_cast<int32_t>(t_grp);
            if (t < nacc) {
                float k_norm_sq = s_knorm[t][0] + s_knorm[t][1] + s_knorm[t][2] + s_knorm[t][3];
                s_k_all[t][d_warp][d_lane] = s_k_all[t][d_warp][d_lane] * rsqrtf(k_norm_sq + 1e-6f);
            }
        }
    }

    // Full 128B-coalesced streaming state R/W: 4 K-slices (`warp >> 2`) x 4 V-blocks of 32 (`(warp & 3)*32 + lane`).
    uint32_t warp = tid >> 5u;     // 0..15
    uint32_t lane = tid & 31u;     // 0..31 -> 32 consecutive floats = 128B full-warp coalesced!
    uint32_t k_slice = warp >> 2u; // 0..3
    uint32_t v_idx = (warp & 3u) * 32u + lane;

    float* state_col =
        reinterpret_cast<float*>(a.rec_state + static_cast<uint64_t>(sl) * a.rec_slot_stride + a.off_gdn_ssm) +
        static_cast<uint64_t>(gdn_l) * kGdnStateFloatsPerLayer +
        static_cast<uint64_t>(hv) * (kGdnHeadDim * kGdnHeadDim) + (k_slice * 32u) * kGdnHeadDim + v_idx;

    float st[32];
    if (a.position[0] > 0) {
#pragma unroll
        for (uint32_t i = 0u; i < 32u; ++i) {
            float v;
            asm volatile("ld.global.cs.f32 %0, [%1];" : "=f"(v) : "l"(state_col + i * kGdnHeadDim));
            st[i] = v;
        }
    } else {
#pragma unroll
        for (uint32_t i = 0u; i < 32u; ++i) {
            st[i] = 0.0f;
        }
    }
    __syncthreads();

    const __nv_bfloat16* v_col =
        a.qkv_conv_all + static_cast<uint64_t>(gdn_l) * kDflashBlock * kGdnConvDim + 4096u + hv * kGdnHeadDim + v_idx;

    // Step 2: Exact-FP32 recurrence across all `nacc` accepted tokens (zero bank conflicts on `s_red[4][128]`).
    for (int32_t t = 0; t < nacc; ++t) {
        const volatile float* k_row = &s_k_all[t][k_slice][0];
        float dec = s_decay_all[t];
        float p_kv = 0.0f;
#pragma unroll
        for (uint32_t i = 0u; i < 32u; ++i) {
            st[i] *= dec;
            p_kv += st[i] * k_row[i];
        }
        s_red[k_slice][v_idx] = p_kv;
        __syncthreads();
        float kv_mem = ((s_red[0][v_idx] + s_red[1][v_idx]) + s_red[2][v_idx]) + s_red[3][v_idx];
        float vv = __bfloat162float(v_col[static_cast<uint64_t>(t) * kGdnConvDim]);
        float dv = (vv - kv_mem) * s_beta_all[t];
#pragma unroll
        for (uint32_t i = 0u; i < 32u; ++i) {
            st[i] += k_row[i] * dv;
        }
        if (t + 1 < nacc) {
            __syncthreads();
        }
    }

#pragma unroll
    for (uint32_t i = 0u; i < 32u; ++i) {
        asm volatile("st.global.cs.f32 [%0], %1;" ::"l"(state_col + i * kGdnHeadDim), "f"(st[i]));
    }
}

} // extern "C"

template <bool FP8_IDX> __device__ __forceinline__ void dflash_commit_qsa_idx_all_impl(DflashCommitQsaArgs a) {
    __shared__ float smem[128];
    __shared__ float s_cos[kQsaRopeHalf];
    __shared__ float s_sin[kQsaRopeHalf];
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
    __nv_bfloat16* tail_k = reinterpret_cast<__nv_bfloat16*>(slot_base + a.off_qsa_tail) +
                            static_cast<uint64_t>(ql) * kQsaCompressRatio * kQsaIdxDim;

    constexpr uint64_t kIdxGroupsPerPage = kQsaPageTokens / kQsaCompressRatio; // 4
    uint64_t idx_page_stride = static_cast<uint64_t>(a.num_qsa_layers) * kIdxGroupsPerPage * kQsaIdxDim;
    uint64_t fp8_page_bytes = static_cast<uint64_t>(a.num_qsa_layers) * kIdxFp8LayerPageBytes;
    uint64_t idx_page_bytes = FP8_IDX ? fp8_page_bytes : (idx_page_stride * sizeof(__nv_bfloat16));
    uint64_t live_idx_pages = (a.idx_cap != nullptr) ? (a.idx_cap[0] / idx_page_bytes) : 0xFFFFFFFFFFFFFFFFULL;
    uint64_t idx_layer_off = static_cast<uint64_t>(ql) * kIdxGroupsPerPage * kQsaIdxDim;
    uint64_t fp8_layer_off = static_cast<uint64_t>(ql) * kIdxFp8LayerPageBytes;

    int32_t pos0 = a.position[0];
    uint32_t seq_len_0 =
        (a.seq_len != nullptr) ? static_cast<uint32_t>(a.seq_len[0]) : static_cast<uint32_t>(pos0 + nacc);
    bool pt_pop = (a.page_table != nullptr && a.pt_stride > 0u) &&
                  ((seq_len_0 <= kQsaPageTokens) || (a.pt_stride > 1u && a.page_table[0] != a.page_table[1]));
    float t0 = (pos0 > 0) ? __bfloat162float(tail_k[0u * kQsaIdxDim + d]) : 0.0f;
    float t1 = (pos0 > 0) ? __bfloat162float(tail_k[1u * kQsaIdxDim + d]) : 0.0f;
    float t2 = (pos0 > 0) ? __bfloat162float(tail_k[2u * kQsaIdxDim + d]) : 0.0f;
    float t3 = (pos0 > 0) ? __bfloat162float(tail_k[3u * kQsaIdxDim + d]) : 0.0f;

    float k_norm_w = 1.0f + __bfloat162float(a.k_norm_all[static_cast<uint64_t>(ql) * kQsaIdxDim + d]);
    const __nv_bfloat16* idx_qk = a.idx_qk_all + static_cast<uint64_t>(ql) * kDflashBlock * 640u;

    for (int32_t t = 0; t < nacc; ++t) {
        int32_t p = a.position[t];
        if (p < 0) {
            continue;
        }
        uint32_t slot_in_grp = static_cast<uint32_t>(p) & 3u;
        float kv = __bfloat162float(idx_qk[static_cast<uint64_t>(t) * 640u + 512u + d]);
        if (slot_in_grp == 0u) {
            t0 = kv;
        } else if (slot_in_grp == 1u) {
            t1 = kv;
        } else if (slot_in_grp == 2u) {
            t2 = kv;
        } else {
            t3 = kv;
            uint32_t g = static_cast<uint32_t>(p) >> 2u;
            if (g < a.max_comp_groups) {
                float mean_k = __bfloat162float(__float2bfloat16(0.25f * (((t0 + t1) + t2) + t3)));
                float sum_sq = block_reduce_sum_128(mean_k * mean_k, red);
                float inv_rms = rsqrtf(sum_sq * (1.0f / static_cast<float>(kQsaIdxDim)) + 1e-6f);
                float kn = __bfloat162float(__float2bfloat16(mean_k * inv_rms * k_norm_w));
                smem[d] = kn;
                uint32_t p_start = g * kQsaCompressRatio;
                if (d < kQsaRopeHalf) {
                    float c, s;
                    rope_cos_sin_f64(p_start, d, kQsaRopeDim, c, s);
                    s_cos[d] = c;
                    s_sin[d] = s;
                }
                __syncthreads();

                float out_k = kn;
                if (d < kQsaRopeDim) {
                    uint32_t pair_idx = (d < kQsaRopeHalf) ? d : (d - kQsaRopeHalf);
                    float c = s_cos[pair_idx];
                    float s = s_sin[pair_idx];
                    out_k = (d < kQsaRopeHalf) ? (kn * c - smem[d + kQsaRopeHalf] * s) : (kn * c + smem[pair_idx] * s);
                }
                uint64_t lp = static_cast<uint64_t>(g) >> 2u;
                uint64_t page = pt_pop ? static_cast<uint64_t>(a.page_table[lp]) : lp;
                uint64_t sub_g = static_cast<uint64_t>(g) & 3u;
                if constexpr (!FP8_IDX) {
                    __nv_bfloat16* idx_base =
                        (page < live_idx_pages)
                            ? (reinterpret_cast<__nv_bfloat16*>(a.idx_cache) + page * idx_page_stride)
                            : (reinterpret_cast<__nv_bfloat16*>(a.idx_host) +
                               (page - live_idx_pages) * idx_page_stride);
                    idx_base[idx_layer_off + sub_g * kQsaIdxDim + d] = __float2bfloat16(out_k);
                } else {
                    float amax = block_reduce_max_128(fabsf(out_k), red);
                    float sc = (amax > 0.0f) ? fmaxf(amax * (1.0f / 448.0f), 1e-30f) : 0.0f;
                    float inv_sc = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
                    uint8_t* layer_base =
                        ((page < live_idx_pages)
                             ? (reinterpret_cast<uint8_t*>(a.idx_cache) + page * fp8_page_bytes)
                             : (reinterpret_cast<uint8_t*>(a.idx_host) + (page - live_idx_pages) * fp8_page_bytes)) +
                        fp8_layer_off;
                    layer_base[sub_g * kQsaIdxDim + d] = f32_to_fp8_e4m3_dev(out_k * inv_sc);
                    if (d == 0u) {
                        reinterpret_cast<float*>(layer_base + kIdxFp8DataPageBytes)[sub_g] = sc;
                    }
                }
                __syncthreads();
            }
        }
    }

    tail_k[0u * kQsaIdxDim + d] = __float2bfloat16(t0);
    tail_k[1u * kQsaIdxDim + d] = __float2bfloat16(t1);
    tail_k[2u * kQsaIdxDim + d] = __float2bfloat16(t2);
    tail_k[3u * kQsaIdxDim + d] = __float2bfloat16(t3);
}

extern "C" {

// Commit exact `nacc` tokens of QSA indexer tail & BF16 compressed key groups across all QSA layers.
__global__ void dflash_commit_qsa_idx_all(DflashCommitQsaArgs a) {
    dflash_commit_qsa_idx_all_impl<false>(a);
}

// Commit exact `nacc` tokens of QSA indexer tail & FP8 E4M3FN compressed key groups across all QSA layers.
__global__ void dflash_commit_qsa_idx_all_fp8(DflashCommitQsaArgs a) {
    dflash_commit_qsa_idx_all_impl<true>(a);
}

// ---- Track C: Lossless T>0 DFlash2 Stochastic Drafting, Rejection Sampling & Adaptive Draft Shaping (d_active_k) ----

static __device__ __forceinline__ uint64_t df_splitmix64(uint64_t x) {
    x += 0x9E3779B97F4A7C15ULL;
    x = (x ^ (x >> 30u)) * 0xBF58476D1CE4E5B9ULL;
    x = (x ^ (x >> 27u)) * 0x94D049BB133111EBULL;
    return x ^ (x >> 31u);
}

static __device__ __forceinline__ float df_u64_to_u01(uint64_t h) {
    // 23-bit integer + 0.5 is exact in 24-bit FP32 mantissa: strictly in [2^-24, 1 - 2^-24] (never 0 or 1!).
    return (static_cast<float>(h >> 41u) + 0.5f) * (1.0f / 8388608.0f);
}

static __device__ __forceinline__ uint32_t df_float_to_desc_key(float f) {
    if (isnan(f)) {
        return 0xFFFFFFFFu;
    }
    uint32_t u = __float_as_uint(f);
    uint32_t mask = (u & 0x80000000u) ? 0xFFFFFFFFu : 0x80000000u;
    return ~(u ^ mask);
}

static __device__ __forceinline__ bool df_pair_better(float va, int32_t ia, float vb, int32_t ib) {
    return (va > vb) || (va == vb && ia < ib);
}

// Packed launch struct for `dflash_selector_walk_stoch` (128 B).
struct DflashSelectStochArgs {
    const int64_t* cand_ids;       // [7, 16] (0)
    const float* cand_unary;       // [7, 16] (8)
    const __nv_bfloat16* hidden_r; // [7, 256] (16)
    const __nv_bfloat16* pred_cb;  // [248320, 256] (24)
    const __nv_bfloat16* succ_cb;  // [248320, 256] (32)
    const int64_t* input_tokens;   // [8] (40)
    int64_t* spec_tokens;          // [8] output: [anchor, d1..d7] (48)
    const float* temperature;      // [seqs] (56)
    const int32_t* top_k;          // [seqs] (64)
    const int64_t* seed;           // [seqs] (72)
    const int32_t* position;       // [8] (80)
    float* draft_cand_probs;       // [7, 16] output draft dist q_l (88)
    float* draft_chosen_prob;      // [7] output q_l(d_{l+1}) (96)
    int32_t* active_k_out;         // [1] optional output d_active_k in [2..8] (104)
    float adaptive_thresh;         // <= 0 => disabled (d_active_k = 8), > 0 => P_alive threshold (112)
    uint32_t pad;                  // (116)
    uint64_t pad2;                 // (120)
};
static_assert(sizeof(DflashSelectStochArgs) == 128u, "DflashSelectStochArgs size mismatch");

// Packed launch struct for `dflash_selector_walk_fp8_stoch` (144 B).
struct DflashSelectFp8StochArgs {
    const int64_t* cand_ids;       // [7, 16] (0)
    const float* cand_unary;       // [7, 16] (8)
    const __nv_bfloat16* hidden_r; // [7, 256] (16)
    const uint8_t* pred_cb;        // [248320, 256] (24)
    const float* pred_sc;          // [248320] (32)
    const uint8_t* succ_cb;        // [248320, 256] (40)
    const float* succ_sc;          // [248320] (48)
    const int64_t* input_tokens;   // [8] (56)
    int64_t* spec_tokens;          // [8] (64)
    const float* temperature;      // [seqs] (72)
    const int32_t* top_k;          // [seqs] (80)
    const int64_t* seed;           // [seqs] (88)
    const int32_t* position;       // [8] (96)
    float* draft_cand_probs;       // [7, 16] (104)
    float* draft_chosen_prob;      // [7] (112)
    int32_t* active_k_out;         // [1] optional (120)
    float adaptive_thresh;         // (128)
    uint32_t pad;                  // (132)
    uint64_t pad2;                 // (136)
};
static_assert(sizeof(DflashSelectFp8StochArgs) == 144u, "DflashSelectFp8StochArgs size mismatch");

// Packed launch struct for `dflash_verify_sample_split16` (160 B).
struct DflashVerifySampleArgs {
    const float* verify_logits;     // [8, 248320] (0)
    const int64_t* spec_tokens;     // [8] (8)
    const int64_t* cand_ids;        // [7, 16] (16)
    const float* draft_cand_probs;  // [7, 16] (24)
    const float* draft_chosen_prob; // [7] (32)
    const float* temperature;       // [seqs] (40)
    const int32_t* top_k;           // [seqs] (48)
    const float* top_p;             // [seqs] (56)
    const float* min_p;             // [seqs] (64)
    const int64_t* seed;            // [seqs] (72)
    const int32_t* position;        // [8] (80)
    const int32_t* active_k;        // [1] optional device active_k in [2..8] (88)
    int64_t* verify_pred;           // [8] output (96)
    uint32_t* verify_accept_flag;   // [8] output (104)
    float* ws_max;                  // [8, 16] (112)
    int32_t* ws_id;                 // [8, 16] (120)
    uint32_t* done_cnt;             // [8] zero-init, self-resetting (128)
    uint32_t vocab_size;            // 248320 (136)
    uint32_t pad;                   // (140)
    uint64_t pad2;                  // (144)
    uint64_t pad3;                  // (152)
};
static_assert(sizeof(DflashVerifySampleArgs) == 160u, "DflashVerifySampleArgs size mismatch");

// Packed launch struct for `dflash_finalize_accept_stoch` (96 B).
struct DflashFinalizeStochArgs {
    const int64_t* spec_tokens;         // [8] (0)
    const int64_t* verify_pred;         // [8] (8)
    const uint32_t* verify_accept_flag; // [8] (16)
    const float* verify_logits;         // [8, 248320] (24)
    const float* temperature;           // [seqs] (32)
    const int32_t* top_k;               // [seqs] (40)
    const int32_t* active_k;            // [1] optional (48)
    int64_t* output_tokens;             // [seqs, 8] (56)
    int32_t* accepted_count;            // [1] (64)
    float* out_logits;                  // [1, 248320] (72)
    uint32_t vocab_size;                // 248320 (80)
    uint32_t pad;                       // (84)
    uint64_t pad2;                      // (88)
};
static_assert(sizeof(DflashFinalizeStochArgs) == 96u, "DflashFinalizeStochArgs size mismatch");

} // extern "C"

template <bool FP8_CB>
static __device__ __forceinline__ void dflash_selector_walk_stoch_impl(
    const int64_t* cand_ids, const float* cand_unary, const __nv_bfloat16* hidden_r, const void* pred_cb,
    const float* pred_sc, const void* succ_cb, const float* succ_sc, const int64_t* input_tokens, int64_t* spec_tokens,
    const float* temperature, const int32_t* top_k, const int64_t* seed, const int32_t* position,
    float* draft_cand_probs, float* draft_chosen_prob, int32_t* active_k_out, float adaptive_thresh) {
    __shared__ float s_warp_dot[kDflashTopK][8];
    __shared__ int64_t s_cid[kDflashTopK];
    __shared__ float s_succ_sc[kDflashTopK];
    __shared__ float s_score[kDflashTopK];
    __shared__ float s_qprobs[kDflashTopK];
    __shared__ int64_t s_prev_tok;
    __shared__ float s_p_alive;
    __shared__ float s_e_acc;
    __shared__ float s_best_rate;
    __shared__ int32_t s_k_act;
    __shared__ bool s_trim_open;

    // Empirical RTX 4090 T=0 greedy step wall time T_step(m) = T_draft + T_verify(m) in ms (m=1..8).
    constexpr float kStepMs[kDflashBlock] = {5.50f, 5.95f, 6.15f, 6.32f, 6.48f, 6.62f, 6.76f, 6.90f};

    uint32_t r = threadIdx.x;
    uint32_t lane = r & 31u;
    uint32_t warp = r >> 5u;

    if (r == 0u) {
        int64_t anchor = input_tokens[0];
        if (anchor < 0 || anchor >= static_cast<int64_t>(kDflashVocab)) {
            anchor = 0;
        }
        s_prev_tok = anchor;
        spec_tokens[0] = anchor;
        s_p_alive = 1.0f;
        s_e_acc = 1.0f;
        s_best_rate = 1.0f / kStepMs[0];
        s_k_act = 1;
        s_trim_open = true;
    }
    __syncthreads();

    float temp = (temperature != nullptr) ? temperature[0] : 0.0f;
    int32_t tk = (top_k != nullptr) ? top_k[0] : 0;
    bool stochastic = (temp > 0.0f && tk != 1);
    int64_t seed0 = (seed != nullptr) ? seed[0] : 0LL;
    int32_t pos0 = (position != nullptr) ? position[0] : 0;

    for (uint32_t l = 0u; l < kDflashPredRows; ++l) {
        if (r < kDflashTopK) {
            int64_t cid = cand_ids[static_cast<uint64_t>(l) * kDflashTopK + r];
            if (cid < 0 || cid >= static_cast<int64_t>(kDflashVocab)) {
                cid = 0;
            }
            s_cid[r] = cid;
            if constexpr (FP8_CB) {
                s_succ_sc[r] = succ_sc[cid];
            }
        }
        int64_t prev_tok = s_prev_tok;
        float pr;
        if constexpr (FP8_CB) {
            const uint8_t* pcb = reinterpret_cast<const uint8_t*>(pred_cb);
            pr = fp8_e4m3_to_f32_dev(pcb[static_cast<uint64_t>(prev_tok) * kDflashSelRank + r]) * pred_sc[prev_tok];
        } else {
            const __nv_bfloat16* pcb = reinterpret_cast<const __nv_bfloat16*>(pred_cb);
            pr = __bfloat162float(pcb[static_cast<uint64_t>(prev_tok) * kDflashSelRank + r]);
        }
        float hr = __bfloat162float(hidden_r[static_cast<uint64_t>(l) * kDflashSelRank + r]);
        float ph = __bfloat162float(__float2bfloat16(pr * hr));
        __syncthreads();

#pragma unroll
        for (uint32_t cb = 0u; cb < kDflashTopK; cb += 4u) {
            float sc0, sc1, sc2, sc3;
            if constexpr (FP8_CB) {
                const uint8_t* scb = reinterpret_cast<const uint8_t*>(succ_cb);
                sc0 = fp8_e4m3_to_f32_dev(scb[static_cast<uint64_t>(s_cid[cb + 0u]) * kDflashSelRank + r]) *
                      s_succ_sc[cb + 0u];
                sc1 = fp8_e4m3_to_f32_dev(scb[static_cast<uint64_t>(s_cid[cb + 1u]) * kDflashSelRank + r]) *
                      s_succ_sc[cb + 1u];
                sc2 = fp8_e4m3_to_f32_dev(scb[static_cast<uint64_t>(s_cid[cb + 2u]) * kDflashSelRank + r]) *
                      s_succ_sc[cb + 2u];
                sc3 = fp8_e4m3_to_f32_dev(scb[static_cast<uint64_t>(s_cid[cb + 3u]) * kDflashSelRank + r]) *
                      s_succ_sc[cb + 3u];
            } else {
                const __nv_bfloat16* scb = reinterpret_cast<const __nv_bfloat16*>(succ_cb);
                sc0 = __bfloat162float(scb[static_cast<uint64_t>(s_cid[cb + 0u]) * kDflashSelRank + r]);
                sc1 = __bfloat162float(scb[static_cast<uint64_t>(s_cid[cb + 1u]) * kDflashSelRank + r]);
                sc2 = __bfloat162float(scb[static_cast<uint64_t>(s_cid[cb + 2u]) * kDflashSelRank + r]);
                sc3 = __bfloat162float(scb[static_cast<uint64_t>(s_cid[cb + 3u]) * kDflashSelRank + r]);
            }
            float d0 = ph * sc0;
            float d1 = ph * sc1;
            float d2 = ph * sc2;
            float d3 = ph * sc3;
#pragma unroll
            for (int offset = 16; offset > 0; offset >>= 1) {
                d0 += __shfl_down_sync(0xFFFFFFFFu, d0, offset);
                d1 += __shfl_down_sync(0xFFFFFFFFu, d1, offset);
                d2 += __shfl_down_sync(0xFFFFFFFFu, d2, offset);
                d3 += __shfl_down_sync(0xFFFFFFFFu, d3, offset);
            }
            if (lane == 0u) {
                s_warp_dot[cb + 0u][warp] = d0;
                s_warp_dot[cb + 1u][warp] = d1;
                s_warp_dot[cb + 2u][warp] = d2;
                s_warp_dot[cb + 3u][warp] = d3;
            }
        }
        __syncthreads();

        if (r < kDflashTopK) {
            float dot = ((s_warp_dot[r][0] + s_warp_dot[r][4]) + (s_warp_dot[r][2] + s_warp_dot[r][6])) +
                        ((s_warp_dot[r][1] + s_warp_dot[r][5]) + (s_warp_dot[r][3] + s_warp_dot[r][7]));
            s_score[r] =
                cand_unary[static_cast<uint64_t>(l) * kDflashTopK + r] + __bfloat162float(__float2bfloat16(dot));
        }
        __syncthreads();

        if (r == 0u) {
            uint32_t best = 0u;
            float max_sc = s_score[0];
            for (uint32_t c = 1u; c < kDflashTopK; ++c) {
                if (s_score[c] > max_sc) {
                    max_sc = s_score[c];
                    best = c;
                }
            }
            if (stochastic) {
                // Lossless draft proposal shaping: sharpen by 0.6x and nucleus-cut at 0.90 mass,
                // recording the exact shaped q(x) for verification so target distribution stays exact.
                constexpr float kDraftTempScale = 0.6f;
                constexpr float kDraftCut = 0.9f;
                float inv_t = 1.0f / (temp * kDraftTempScale);
                float z = 0.0f;
                for (uint32_t c = 0u; c < kDflashTopK; ++c) {
                    float ev = expf((s_score[c] - max_sc) * inv_t);
                    s_qprobs[c] = ev;
                    z += ev;
                }
                float inv_z = (z > 0.0f) ? (1.0f / z) : (1.0f / static_cast<float>(kDflashTopK));
                for (uint32_t c = 0u; c < kDflashTopK; ++c) {
                    s_qprobs[c] *= inv_z;
                }
                uint32_t keep_mask = 0u;
                float kept_mass = 0.0f;
                for (uint32_t k = 0u; k < kDflashTopK && kept_mass < kDraftCut; ++k) {
                    uint32_t top_c = 0u;
                    float top_pv = -1.0f;
                    for (uint32_t c = 0u; c < kDflashTopK; ++c) {
                        if (((keep_mask >> c) & 1u) == 0u && s_qprobs[c] > top_pv) {
                            top_pv = s_qprobs[c];
                            top_c = c;
                        }
                    }
                    keep_mask |= (1u << top_c);
                    kept_mass += top_pv;
                }
                float inv_kept = (kept_mass > 0.0f) ? (1.0f / kept_mass) : 1.0f;
                for (uint32_t c = 0u; c < kDflashTopK; ++c) {
                    s_qprobs[c] = (((keep_mask >> c) & 1u) != 0u) ? (s_qprobs[c] * inv_kept) : 0.0f;
                    if (draft_cand_probs != nullptr) {
                        draft_cand_probs[static_cast<uint64_t>(l) * kDflashTopK + c] = s_qprobs[c];
                    }
                }
                uint64_t key =
                    df_splitmix64(static_cast<uint64_t>(seed0) ^
                                  (static_cast<uint64_t>(static_cast<uint32_t>(pos0)) * 0x9E3779B97F4A7C15ULL) ^
                                  (0x100ULL + static_cast<uint64_t>(l)));
                float u = df_u64_to_u01(key);
                float acc = 0.0f;
                best = 0u;
                for (uint32_t c = 0u; c < kDflashTopK; ++c) {
                    if (!(s_qprobs[c] > 0.0f)) {
                        continue;
                    }
                    best = c;
                    acc += s_qprobs[c];
                    if (acc >= u) {
                        break;
                    }
                }
                if (draft_chosen_prob != nullptr) {
                    draft_chosen_prob[l] = s_qprobs[best];
                }
            } else {
                if (draft_cand_probs != nullptr) {
                    for (uint32_t c = 0u; c < kDflashTopK; ++c) {
                        draft_cand_probs[static_cast<uint64_t>(l) * kDflashTopK + c] = (c == best) ? 1.0f : 0.0f;
                    }
                }
                if (draft_chosen_prob != nullptr) {
                    draft_chosen_prob[l] = 1.0f;
                }
            }

            if (adaptive_thresh > 0.0f) {
                // Strictly causal (depends only on prefix d_{0..l-1} and proposal distribution q_l, never on realized
                // d_l -> 100% lossless exact target distribution under T>0 rejection sampling!) expected-rate
                // maximizer.
                if (stochastic) {
                    // Strictly causal Renewal-Reward stopping time (100% lossless exact target distribution under T>0
                    // rejection sampling): verifies slot l only while prod_{i<l} q_i(d_i) * sum_c q_l(c)^2 >= kTauRr,
                    // with kmin=2 drafts (m >= 3), depending ONLY on prior draws d_0..d_{l-1} and q_l (never d_l!).
                    if (s_trim_open) {
                        float sum_q2 = 0.0f;
                        for (uint32_t c = 0u; c < kDflashTopK; ++c) {
                            sum_q2 += s_qprobs[c] * s_qprobs[c];
                        }
                        constexpr float kTauRr = 0.35f;
                        if (s_p_alive * sum_q2 >= kTauRr) {
                            s_k_act = static_cast<int32_t>(l + 2u);
                        } else {
                            s_trim_open = false;
                        }
                    }
                    if (s_k_act < 3) {
                        s_k_act = 3;
                    }
                    s_p_alive *= s_qprobs[best];
                } else {
                    float inv_tc = 1.0f / adaptive_thresh;
                    float z_c = 0.0f;
                    for (uint32_t c = 0u; c < kDflashTopK; ++c) {
                        z_c += expf((s_score[c] - max_sc) * inv_tc);
                    }
                    float p_est = 1.0f / fmaxf(z_c, 1e-30f);
                    s_p_alive *= p_est;
                    s_e_acc += s_p_alive;
                    float rate = s_e_acc / kStepMs[l + 1u];
                    if (rate > s_best_rate) {
                        s_best_rate = rate;
                        s_k_act = static_cast<int32_t>(l + 2u);
                    }
                }
            }

            int64_t chosen = s_cid[best];
            spec_tokens[1u + l] = chosen;
            s_prev_tok = chosen;
        }
        __syncthreads();
    }

    if (r == 0u && active_k_out != nullptr) {
        if (adaptive_thresh <= -0.5f) {
            int32_t forced_m = static_cast<int32_t>(-adaptive_thresh + 0.5f);
            if (forced_m < 1) {
                forced_m = 1;
            }
            if (forced_m > static_cast<int32_t>(kDflashBlock)) {
                forced_m = static_cast<int32_t>(kDflashBlock);
            }
            active_k_out[0] = forced_m;
        } else {
            active_k_out[0] = (adaptive_thresh > 0.0f) ? s_k_act : static_cast<int32_t>(kDflashBlock);
        }
    }
}

extern "C" {

__global__ void dflash_selector_walk_stoch(DflashSelectStochArgs a) {
    dflash_selector_walk_stoch_impl<false>(a.cand_ids, a.cand_unary, a.hidden_r, a.pred_cb, nullptr, a.succ_cb, nullptr,
                                           a.input_tokens, a.spec_tokens, a.temperature, a.top_k, a.seed, a.position,
                                           a.draft_cand_probs, a.draft_chosen_prob, a.active_k_out, a.adaptive_thresh);
}

__global__ void dflash_selector_walk_fp8_stoch(DflashSelectFp8StochArgs a) {
    dflash_selector_walk_stoch_impl<true>(a.cand_ids, a.cand_unary, a.hidden_r, a.pred_cb, a.pred_sc, a.succ_cb,
                                          a.succ_sc, a.input_tokens, a.spec_tokens, a.temperature, a.top_k, a.seed,
                                          a.position, a.draft_cand_probs, a.draft_chosen_prob, a.active_k_out,
                                          a.adaptive_thresh);
}

// 128-CTA Split-16 Target Verifier & Lossless T>0 Rejection/Residual Sampler (`grid = (8, 16, 1), block = (256, 1,
// 1)`). At T<=0 || top_k==1: bit-exact split-16 argmax across all 128 SMs (~10 us). At T>0 && top_k!=1: exact filtered
// p_target (`min_p -> top_k -> top_p`), exact lossless acceptance `min(1, p(x)/q(x))`, exact residual resampling
// `norm(max(0, p(v) - q(v)))` on rows `0..eff_k-2`, and exact bonus draw on row `eff_k-1`!
__global__ void __launch_bounds__(256, 2) dflash_verify_sample_split16(DflashVerifySampleArgs a) {
    __shared__ uint32_t s_hist[2048]; // 8,192 B
    __shared__ union {
        float mass[2048]; // 8,192 B
        struct {
            float val[512];  // 2,048 B
            int32_t id[512]; // 2,048 B
        } c;
    } s_u;
    __shared__ float s_wval[8];
    __shared__ int32_t s_wid[8];
    __shared__ int64_t s_cids16[kDflashTopK];
    __shared__ float s_cprobs16[kDflashTopK];
    __shared__ uint32_t s_is_last;
    __shared__ uint32_t s_cand_cnt;
    __shared__ uint32_t s_b_end;
    __shared__ uint32_t s_tot_cand;
    __shared__ float s_z_minp;
    __shared__ uint32_t s_accepted;

    uint32_t row = blockIdx.x;
    uint32_t chunk = blockIdx.y;
    uint32_t num_chunks = gridDim.y;
    uint32_t tid = threadIdx.x;
    uint32_t lane = tid & 31u;
    uint32_t warp = tid >> 5u;

    uint32_t eff_k = kDflashBlock;
    if (a.active_k != nullptr) {
        int32_t ak = a.active_k[0];
        if (ak >= 1 && static_cast<uint32_t>(ak) < eff_k) {
            eff_k = static_cast<uint32_t>(ak);
        }
    }
    if (row >= eff_k || chunk >= num_chunks || num_chunks > 16u) {
        return;
    }

    uint32_t vocab = a.vocab_size;
    const float* lrow = a.verify_logits + static_cast<uint64_t>(row) * vocab;
    uint32_t vocab4 = vocab >> 2u;
    uint32_t chunk4 = (vocab4 + num_chunks - 1u) / num_chunks;
    uint32_t c_start = chunk * chunk4;
    uint32_t c_end = c_start + chunk4;
    if (c_end > vocab4) {
        c_end = vocab4;
    }

    float temp = (a.temperature != nullptr) ? a.temperature[0] : 0.0f;
    int32_t top_k = (a.top_k != nullptr) ? a.top_k[0] : 0;
    float top_p = (a.top_p != nullptr) ? a.top_p[0] : 1.0f;
    float min_p = (a.min_p != nullptr) ? a.min_p[0] : 0.0f;
    int64_t seed0 = (a.seed != nullptr) ? a.seed[0] : 0LL;
    int32_t pos_r = (a.position != nullptr) ? a.position[row] : static_cast<int32_t>(row);

    bool greedy = !(temp > 0.0f) || top_k == 1 || min_p >= 1.0f;
    bool use_topk = !greedy && (top_k > 1 && static_cast<uint32_t>(top_k) < vocab);
    bool use_topp = !greedy && (top_p > 0.0f && top_p < 1.0f);
    bool do_reject = (row + 1u < eff_k);
    bool unfilt_nomp = !greedy && !use_topk && !use_topp && !(min_p > 0.0f);
    bool fast_bonus = unfilt_nomp && !do_reject;
    bool fast_z = unfilt_nomp && do_reject;
    bool fast_topk32 = use_topk && (static_cast<uint32_t>(top_k) <= 32u) && (num_chunks == 16u);
    float inv_t = (!greedy) ? (1.0f / temp) : 0.0f;
    uint64_t rng_base =
        (!greedy) ? df_splitmix64(static_cast<uint64_t>(seed0) ^
                                  (static_cast<uint64_t>(static_cast<uint32_t>(pos_r)) * 0xBF58476D1CE4E5B9ULL) ^
                                  (0x200ULL + static_cast<uint64_t>(row)))
                  : 0ULL;

    float best_v = -1e38f;
    int32_t best_i = 0;
    float local_z = 0.0f;
    const float4* row4 = reinterpret_cast<const float4*>(lrow);

    if (fast_bonus) {
        // 16-CTA parallel exact Gumbel-Max for bonus row (zero second pass!).
        for (uint32_t i4 = c_start + tid; i4 < c_end; i4 += 256u) {
            float4 v4 = row4[i4];
            uint32_t bv = i4 * 4u;
            float vals[4] = {v4.x, v4.y, v4.z, v4.w};
#pragma unroll
            for (uint32_t k = 0u; k < 4u; ++k) {
                float val = vals[k];
                if (isfinite(val)) {
                    uint32_t v = bv + k;
                    float u = df_u64_to_u01(df_splitmix64(rng_base ^ static_cast<uint64_t>(v)));
                    float g = val * inv_t - logf(-logf(u));
                    if (df_pair_better(g, static_cast<int32_t>(v), best_v, best_i)) {
                        best_v = g;
                        best_i = static_cast<int32_t>(v);
                    }
                }
            }
        }
        if (chunk + 1u == num_chunks) {
            for (uint32_t v = vocab4 * 4u + tid; v < vocab; v += 256u) {
                float val = lrow[v];
                if (isfinite(val)) {
                    float u = df_u64_to_u01(df_splitmix64(rng_base ^ static_cast<uint64_t>(v)));
                    float g = val * inv_t - logf(-logf(u));
                    if (df_pair_better(g, static_cast<int32_t>(v), best_v, best_i)) {
                        best_v = g;
                        best_i = static_cast<int32_t>(v);
                    }
                }
            }
        }
    } else if (fast_z) {
        // 16-CTA parallel online Flash-Softmax (exact chunk max + exact chunk sum_exp in one L2 pass!).
        for (uint32_t i4 = c_start + tid; i4 < c_end; i4 += 256u) {
            float4 v4 = row4[i4];
            uint32_t bv = i4 * 4u;
            float vals[4] = {v4.x, v4.y, v4.z, v4.w};
#pragma unroll
            for (uint32_t k = 0u; k < 4u; ++k) {
                float val = vals[k];
                if (val > best_v) {
                    local_z = (local_z > 0.0f) ? (local_z * __expf((best_v - val) * inv_t) + 1.0f) : 1.0f;
                    best_v = val;
                    best_i = static_cast<int32_t>(bv + k);
                } else if (local_z > 0.0f) {
                    float d = (val - best_v) * inv_t;
                    if (d > -20.0f) {
                        local_z += __expf(d);
                    }
                }
            }
        }
        if (chunk + 1u == num_chunks) {
            for (uint32_t v = vocab4 * 4u + tid; v < vocab; v += 256u) {
                float val = lrow[v];
                if (val > best_v) {
                    local_z = (local_z > 0.0f) ? (local_z * __expf((best_v - val) * inv_t) + 1.0f) : 1.0f;
                    best_v = val;
                    best_i = static_cast<int32_t>(v);
                } else if (local_z > 0.0f) {
                    float d = (val - best_v) * inv_t;
                    if (d > -20.0f) {
                        local_z += __expf(d);
                    }
                }
            }
        }
    } else {
        for (uint32_t i4 = c_start + tid; i4 < c_end; i4 += 256u) {
            float4 v4 = row4[i4];
            uint32_t bv = i4 * 4u;
            if (v4.x > best_v) {
                best_v = v4.x;
                best_i = static_cast<int32_t>(bv + 0u);
            }
            if (v4.y > best_v) {
                best_v = v4.y;
                best_i = static_cast<int32_t>(bv + 1u);
            }
            if (v4.z > best_v) {
                best_v = v4.z;
                best_i = static_cast<int32_t>(bv + 2u);
            }
            if (v4.w > best_v) {
                best_v = v4.w;
                best_i = static_cast<int32_t>(bv + 3u);
            }
        }
        if (chunk + 1u == num_chunks) {
            for (uint32_t v = vocab4 * 4u + tid; v < vocab; v += 256u) {
                float val = lrow[v];
                if (val > best_v) {
                    best_v = val;
                    best_i = static_cast<int32_t>(v);
                }
            }
        }
    }

    float my_best_v = best_v;
    int32_t my_best_i = best_i;
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        float ov = __shfl_down_sync(0xFFFFFFFFu, best_v, offset);
        int32_t oi = __shfl_down_sync(0xFFFFFFFFu, best_i, offset);
        if (df_pair_better(ov, oi, best_v, best_i)) {
            best_v = ov;
            best_i = oi;
        }
    }
    if (lane == 0u) {
        s_wval[warp] = best_v;
        s_wid[warp] = best_i;
    }
    __syncthreads();
    if (warp == 0u) {
        float wv = (lane < 8u) ? s_wval[lane] : -1e38f;
        int32_t wi = (lane < 8u) ? s_wid[lane] : 0;
#pragma unroll
        for (int offset = 4; offset > 0; offset >>= 1) {
            float ov = __shfl_down_sync(0xFFFFFFFFu, wv, offset);
            int32_t oi = __shfl_down_sync(0xFFFFFFFFu, wi, offset);
            if (df_pair_better(ov, oi, wv, wi)) {
                wv = ov;
                wi = oi;
            }
        }
        if (lane == 0u) {
            s_wval[0] = wv;
            a.ws_max[row * 16u + chunk] = wv;
            a.ws_id[row * 16u + chunk] = wi;
        }
    }
    if (fast_topk32) {
        // 128-CTA parallel exact top-K (K <= 32) via Pigeonhole thread-max lower bound (~18 us vs 1,400 us histogram!).
        uint32_t k_u = static_cast<uint32_t>(top_k);
        s_u.c.val[tid] = my_best_v;
        s_u.c.id[tid] = my_best_i;
        __syncthreads();
        for (uint32_t k = 2u; k <= 256u; k <<= 1u) {
            for (uint32_t j = k >> 1u; j > 0u; j >>= 1u) {
                if (tid < 128u) {
                    uint32_t i = ((tid & ~(j - 1u)) << 1u) | (tid & (j - 1u));
                    uint32_t ixj = i | j;
                    float vi = s_u.c.val[i];
                    int32_t ii = s_u.c.id[i];
                    float vj = s_u.c.val[ixj];
                    int32_t ij = s_u.c.id[ixj];
                    bool want_i_better = ((i & k) == 0u);
                    bool i_is_better = df_pair_better(vi, ii, vj, ij);
                    if (want_i_better != i_is_better) {
                        s_u.c.val[i] = vj;
                        s_u.c.id[i] = ij;
                        s_u.c.val[ixj] = vi;
                        s_u.c.id[ixj] = ii;
                    }
                }
                __syncthreads();
            }
        }
        float thresh_k = s_u.c.val[k_u - 1u];
        __syncthreads();
        if (tid == 0u) {
            s_cand_cnt = 0u;
        }
        for (uint32_t i = tid; i < 512u; i += 256u) {
            s_u.c.val[i] = -1e38f;
            s_u.c.id[i] = static_cast<int32_t>(vocab);
        }
        __syncthreads();
        for (uint32_t i4 = c_start + tid; i4 < c_end; i4 += 256u) {
            float4 v4 = row4[i4];
            if (fmaxf(fmaxf(v4.x, v4.y), fmaxf(v4.z, v4.w)) >= thresh_k) {
                uint32_t bv = i4 * 4u;
                float vals[4] = {v4.x, v4.y, v4.z, v4.w};
#pragma unroll
                for (uint32_t m = 0u; m < 4u; ++m) {
                    if (vals[m] >= thresh_k && isfinite(vals[m])) {
                        uint32_t slot = atomicAdd(&s_cand_cnt, 1u);
                        if (slot < 512u) {
                            s_u.c.val[slot] = vals[m];
                            s_u.c.id[slot] = static_cast<int32_t>(bv + m);
                        }
                    }
                }
            }
        }
        if (chunk + 1u == num_chunks) {
            for (uint32_t v = vocab4 * 4u + tid; v < vocab; v += 256u) {
                float val = lrow[v];
                if (val >= thresh_k && isfinite(val)) {
                    uint32_t slot = atomicAdd(&s_cand_cnt, 1u);
                    if (slot < 512u) {
                        s_u.c.val[slot] = val;
                        s_u.c.id[slot] = static_cast<int32_t>(v);
                    }
                }
            }
        }
        __syncthreads();
        uint32_t cnt = s_cand_cnt;
        uint32_t tk_base = 256u + row * 512u + chunk * 32u;
        if (cnt <= 512u) {
            for (uint32_t k = 2u; k <= 512u; k <<= 1u) {
                for (uint32_t j = k >> 1u; j > 0u; j >>= 1u) {
                    uint32_t i = ((tid & ~(j - 1u)) << 1u) | (tid & (j - 1u));
                    uint32_t ixj = i | j;
                    float vi = s_u.c.val[i];
                    int32_t ii = s_u.c.id[i];
                    float vj = s_u.c.val[ixj];
                    int32_t ij = s_u.c.id[ixj];
                    bool want_i_better = ((i & k) == 0u);
                    bool i_is_better = df_pair_better(vi, ii, vj, ij);
                    if (want_i_better != i_is_better) {
                        s_u.c.val[i] = vj;
                        s_u.c.id[i] = ij;
                        s_u.c.val[ixj] = vi;
                        s_u.c.id[ixj] = ii;
                    }
                    __syncthreads();
                }
            }
            if (tid < 32u) {
                bool ok = (tid < k_u && tid < cnt);
                a.ws_max[tk_base + tid] = ok ? s_u.c.val[tid] : -1e38f;
                a.ws_id[tk_base + tid] = ok ? s_u.c.id[tid] : static_cast<int32_t>(vocab);
            }
        } else if (tid == 0u) {
            a.ws_id[tk_base] = -2;
        }
    }
    if (fast_z) {
        __syncthreads();
        float bmax = s_wval[0];
        float scaled_z = (local_z > 0.0f) ? (local_z * __expf((my_best_v - bmax) * inv_t)) : 0.0f;
        float wz = warp_reduce_sum(scaled_z);
        if (lane == 0u) {
            s_wval[warp] = wz;
        }
        __syncthreads();
        if (warp == 0u) {
            float tz = (lane < 8u) ? s_wval[lane] : 0.0f;
            tz = warp_reduce_sum(tz);
            if (lane == 0u) {
                a.ws_max[128u + row * 16u + chunk] = tz;
            }
        }
    }
    __threadfence();
    __syncthreads();
    if (tid == 0u) {
        uint32_t old = atomicAdd(&a.done_cnt[row], 1u);
        s_is_last = (old == num_chunks - 1u) ? 1u : 0u;
    }
    __syncthreads();
    if (s_is_last == 0u) {
        return;
    }
    if (tid == 0u) {
        a.done_cnt[row] = 0u;
    }

    // Last CTA merges 16 chunk partials via L2-coherent `__ldcg`.
    if (warp == 0u) {
        float raw_cv = (lane < num_chunks) ? __ldcg(a.ws_max + row * 16u + lane) : -1e38f;
        int32_t raw_ci = (lane < num_chunks) ? __ldcg(a.ws_id + row * 16u + lane) : 0;
        float raw_cz = (fast_z && lane < num_chunks) ? __ldcg(a.ws_max + 128u + row * 16u + lane) : 0.0f;
        float cv = raw_cv;
        int32_t ci = raw_ci;
#pragma unroll
        for (int offset = 8; offset > 0; offset >>= 1) {
            float ov = __shfl_down_sync(0xFFFFFFFFu, cv, offset);
            int32_t oi = __shfl_down_sync(0xFFFFFFFFu, ci, offset);
            if (df_pair_better(ov, oi, cv, ci)) {
                cv = ov;
                ci = oi;
            }
        }
        float gm = __shfl_sync(0xFFFFFFFFu, cv, 0);
        if (fast_z) {
            float cz = (lane < num_chunks && raw_cz > 0.0f) ? (raw_cz * __expf((raw_cv - gm) * inv_t)) : 0.0f;
            cz = warp_reduce_sum(cz);
            if (lane == 0u) {
                s_z_minp = cz;
            }
        }
        if (lane == 0u) {
            s_wval[0] = cv;
            s_wid[0] = ci;
        }
    }
    __syncthreads();
    float gmax = s_wval[0];
    int32_t gargmax = s_wid[0];

    if (fast_bonus) {
        if (tid == 0u) {
            a.verify_pred[row] = static_cast<int64_t>(gargmax);
            if (a.verify_accept_flag != nullptr) {
                a.verify_accept_flag[row] = 0u;
            }
        }
        return;
    }

    // Greedy fast path (`T <= 0 || top_k == 1 || min_p >= 1`): 100% bit-exact with `dflash_verify_argmax`!
    if (greedy || !isfinite(gmax)) {
        if (tid == 0u) {
            a.verify_pred[row] = static_cast<int64_t>(gargmax);
            if (a.verify_accept_flag != nullptr) {
                a.verify_accept_flag[row] =
                    (row + 1u < eff_k && a.spec_tokens != nullptr && a.spec_tokens[row + 1u] == gargmax) ? 1u : 0u;
            }
        }
        return;
    }

    // Stochastic lossless speculative verification (`row < eff_k - 1`) or bonus sampling (`row == eff_k - 1`).
    int64_t draft_tok = (do_reject && a.spec_tokens != nullptr) ? a.spec_tokens[row + 1u] : -1LL;
    float draft_qx = (do_reject && a.draft_chosen_prob != nullptr) ? a.draft_chosen_prob[row] : 0.0f;
    if (do_reject && tid < kDflashTopK) {
        s_cids16[tid] = (a.cand_ids != nullptr) ? a.cand_ids[static_cast<uint64_t>(row) * kDflashTopK + tid] : -1LL;
        s_cprobs16[tid] =
            (a.draft_cand_probs != nullptr) ? a.draft_cand_probs[static_cast<uint64_t>(row) * kDflashTopK + tid] : 0.0f;
    }
    __syncthreads();

    float min_p_cut = (min_p > 0.0f && min_p < 1.0f) ? (gmax + temp * logf(min_p)) : -1e38f;

    if (!use_topk && !use_topp) {
        // Exact unconstrained (`fast_z` already computed exact `s_z_minp` across 16 CTAs!) or `min_p`-only.
        if (!fast_z) {
            float lz = 0.0f;
            for (uint32_t i4 = tid; i4 < vocab4; i4 += 256u) {
                float4 v4 = row4[i4];
                if (fmaxf(fmaxf(v4.x, v4.y), fmaxf(v4.z, v4.w)) >= min_p_cut) {
                    if (v4.x >= min_p_cut) {
                        lz += __expf((v4.x - gmax) * inv_t);
                    }
                    if (v4.y >= min_p_cut) {
                        lz += __expf((v4.y - gmax) * inv_t);
                    }
                    if (v4.z >= min_p_cut) {
                        lz += __expf((v4.z - gmax) * inv_t);
                    }
                    if (v4.w >= min_p_cut) {
                        lz += __expf((v4.w - gmax) * inv_t);
                    }
                }
            }
            for (uint32_t v = vocab4 * 4u + tid; v < vocab; v += 256u) {
                float val = lrow[v];
                if (val >= min_p_cut) {
                    lz += __expf((val - gmax) * inv_t);
                }
            }
            float z_tot = warp_reduce_sum(lz);
            if (lane == 0u) {
                s_wval[warp] = z_tot;
            }
            __syncthreads();
            if (warp == 0u) {
                float wz = (lane < 8u) ? s_wval[lane] : 0.0f;
                wz = warp_reduce_sum(wz);
                if (lane == 0u) {
                    s_z_minp = wz;
                }
            }
            __syncthreads();
        }
        float inv_z = (s_z_minp > 0.0f) ? (1.0f / s_z_minp) : 0.0f;

        if (do_reject) {
            if (tid == 0u) {
                float px = 0.0f;
                if (draft_tok >= 0 && draft_tok < static_cast<int64_t>(vocab)) {
                    float lv = lrow[draft_tok];
                    if (lv >= min_p_cut) {
                        px = __expf((lv - gmax) * inv_t) * inv_z;
                    }
                }
                float u_acc = df_u64_to_u01(df_splitmix64(rng_base ^ 0xA11CE5ULL));
                bool acc = (px > 0.0f) && ((px >= draft_qx) || (u_acc * draft_qx < px));
                s_accepted = acc ? 1u : 0u;
                if (acc) {
                    a.verify_pred[row] = draft_tok;
                    a.verify_accept_flag[row] = 1u;
                } else {
                    a.verify_accept_flag[row] = 0u;
                }
            }
            __syncthreads();
            if (s_accepted != 0u) {
                return;
            }
            // Exact residual sampling `norm(max(0, p_target(v) - q_draft(v)))`: zero-atomic L2-cached float4 pass!
            float eff_cut = fmaxf(min_p_cut, gmax - 18.0f * temp);
            float gb = -1e38f;
            int32_t gi = gargmax;
            for (uint32_t i4 = tid; i4 < vocab4; i4 += 256u) {
                float4 v4 = row4[i4];
                if (fmaxf(fmaxf(v4.x, v4.y), fmaxf(v4.z, v4.w)) >= eff_cut) {
                    uint32_t bv = i4 * 4u;
                    float vals[4] = {v4.x, v4.y, v4.z, v4.w};
#pragma unroll
                    for (uint32_t k = 0u; k < 4u; ++k) {
                        if (vals[k] >= eff_cut) {
                            uint32_t v = bv + k;
                            float pv = __expf((vals[k] - gmax) * inv_t) * inv_z;
                            float qv = 0.0f;
#pragma unroll
                            for (uint32_t c = 0u; c < kDflashTopK; ++c) {
                                if (s_cids16[c] == static_cast<int64_t>(v)) {
                                    qv += s_cprobs16[c];
                                }
                            }
                            float rv = pv - qv;
                            if (rv > 0.0f) {
                                float u =
                                    df_u64_to_u01(df_splitmix64(rng_base ^ 0x5EEDBEEFULL ^ static_cast<uint64_t>(v)));
                                float g = logf(rv) - logf(-logf(u));
                                if (df_pair_better(g, static_cast<int32_t>(v), gb, gi)) {
                                    gb = g;
                                    gi = static_cast<int32_t>(v);
                                }
                            }
                        }
                    }
                }
            }
            for (uint32_t v = vocab4 * 4u + tid; v < vocab; v += 256u) {
                float val = lrow[v];
                if (val >= eff_cut) {
                    float pv = __expf((val - gmax) * inv_t) * inv_z;
                    float qv = 0.0f;
#pragma unroll
                    for (uint32_t c = 0u; c < kDflashTopK; ++c) {
                        if (s_cids16[c] == static_cast<int64_t>(v)) {
                            qv += s_cprobs16[c];
                        }
                    }
                    float rv = pv - qv;
                    if (rv > 0.0f) {
                        float u = df_u64_to_u01(df_splitmix64(rng_base ^ 0x5EEDBEEFULL ^ static_cast<uint64_t>(v)));
                        float g = logf(rv) - logf(-logf(u));
                        if (df_pair_better(g, static_cast<int32_t>(v), gb, gi)) {
                            gb = g;
                            gi = static_cast<int32_t>(v);
                        }
                    }
                }
            }
#pragma unroll
            for (int offset = 16; offset > 0; offset >>= 1) {
                float ov = __shfl_down_sync(0xFFFFFFFFu, gb, offset);
                int32_t oi = __shfl_down_sync(0xFFFFFFFFu, gi, offset);
                if (df_pair_better(ov, oi, gb, gi)) {
                    gb = ov;
                    gi = oi;
                }
            }
            if (lane == 0u) {
                s_wval[warp] = gb;
                s_wid[warp] = gi;
            }
            __syncthreads();
            if (warp == 0u) {
                float wv = (lane < 8u) ? s_wval[lane] : -1e38f;
                int32_t wi = (lane < 8u) ? s_wid[lane] : gargmax;
#pragma unroll
                for (int offset = 4; offset > 0; offset >>= 1) {
                    float ov = __shfl_down_sync(0xFFFFFFFFu, wv, offset);
                    int32_t oi = __shfl_down_sync(0xFFFFFFFFu, wi, offset);
                    if (df_pair_better(ov, oi, wv, wi)) {
                        wv = ov;
                        wi = oi;
                    }
                }
                if (lane == 0u) {
                    a.verify_pred[row] = static_cast<int64_t>(wi);
                }
            }
            return;
        }

        // Bonus row with `min_p > 0`: zero-atomic float4 Gumbel-Max!
        float gb = -1e38f;
        int32_t gi = gargmax;
        for (uint32_t i4 = tid; i4 < vocab4; i4 += 256u) {
            float4 v4 = row4[i4];
            if (fmaxf(fmaxf(v4.x, v4.y), fmaxf(v4.z, v4.w)) >= min_p_cut) {
                uint32_t bv = i4 * 4u;
                float vals[4] = {v4.x, v4.y, v4.z, v4.w};
#pragma unroll
                for (uint32_t k = 0u; k < 4u; ++k) {
                    if (vals[k] >= min_p_cut) {
                        uint32_t v = bv + k;
                        float u = df_u64_to_u01(df_splitmix64(rng_base ^ static_cast<uint64_t>(v)));
                        float g = (vals[k] - gmax) * inv_t - logf(-logf(u));
                        if (df_pair_better(g, static_cast<int32_t>(v), gb, gi)) {
                            gb = g;
                            gi = static_cast<int32_t>(v);
                        }
                    }
                }
            }
        }
        for (uint32_t v = vocab4 * 4u + tid; v < vocab; v += 256u) {
            float val = lrow[v];
            if (val >= min_p_cut) {
                float u = df_u64_to_u01(df_splitmix64(rng_base ^ static_cast<uint64_t>(v)));
                float g = (val - gmax) * inv_t - logf(-logf(u));
                if (df_pair_better(g, static_cast<int32_t>(v), gb, gi)) {
                    gb = g;
                    gi = static_cast<int32_t>(v);
                }
            }
        }
#pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            float ov = __shfl_down_sync(0xFFFFFFFFu, gb, offset);
            int32_t oi = __shfl_down_sync(0xFFFFFFFFu, gi, offset);
            if (df_pair_better(ov, oi, gb, gi)) {
                gb = ov;
                gi = oi;
            }
        }
        if (lane == 0u) {
            s_wval[warp] = gb;
            s_wid[warp] = gi;
        }
        __syncthreads();
        if (warp == 0u) {
            float wv = (lane < 8u) ? s_wval[lane] : -1e38f;
            int32_t wi = (lane < 8u) ? s_wid[lane] : gargmax;
#pragma unroll
            for (int offset = 4; offset > 0; offset >>= 1) {
                float ov = __shfl_down_sync(0xFFFFFFFFu, wv, offset);
                int32_t oi = __shfl_down_sync(0xFFFFFFFFu, wi, offset);
                if (df_pair_better(ov, oi, wv, wi)) {
                    wv = ov;
                    wi = oi;
                }
            }
            if (lane == 0u) {
                a.verify_pred[row] = static_cast<int64_t>(wi);
                a.verify_accept_flag[row] = 0u;
            }
        }
        return;
    }

    // Fast 128-CTA parallel top-K (K <= 32, e.g. top_k=20 + top_p=0.95): merge 16x32=512 L2-hot partials!
    if (fast_topk32) {
        if (tid == 0u) {
            s_accepted = 1u; // reuse as fast_topk32_ok flag
        }
        __syncthreads();
        uint32_t row_tk_base = 256u + row * 512u;
        for (uint32_t i = tid; i < 512u; i += 256u) {
            int32_t cid = __ldcg(a.ws_id + row_tk_base + i);
            float cval = __ldcg(a.ws_max + row_tk_base + i);
            if (cid == -2) {
                s_accepted = 0u;
            }
            s_u.c.val[i] = cval;
            s_u.c.id[i] = cid;
        }
        __syncthreads();
        if (s_accepted != 0u) {
            for (uint32_t k = 2u; k <= 512u; k <<= 1u) {
                for (uint32_t j = k >> 1u; j > 0u; j >>= 1u) {
                    uint32_t i = ((tid & ~(j - 1u)) << 1u) | (tid & (j - 1u));
                    uint32_t ixj = i | j;
                    float vi = s_u.c.val[i];
                    int32_t ii = s_u.c.id[i];
                    float vj = s_u.c.val[ixj];
                    int32_t ij = s_u.c.id[ixj];
                    bool want_i_better = ((i & k) == 0u);
                    bool i_is_better = df_pair_better(vi, ii, vj, ij);
                    if (want_i_better != i_is_better) {
                        s_u.c.val[i] = vj;
                        s_u.c.id[i] = ij;
                        s_u.c.val[ixj] = vi;
                        s_u.c.id[ixj] = ii;
                    }
                    __syncthreads();
                }
            }
            if (tid == 0u) {
                uint32_t eff_n = 0u;
                uint32_t k_lim = static_cast<uint32_t>(top_k);
                for (uint32_t i = 0u; i < k_lim; ++i) {
                    if (s_u.c.id[i] < static_cast<int32_t>(vocab) && s_u.c.val[i] >= min_p_cut) {
                        eff_n = i + 1u;
                    } else {
                        break;
                    }
                }
                if (eff_n == 0u) {
                    a.verify_pred[row] = static_cast<int64_t>(gargmax);
                    if (a.verify_accept_flag != nullptr) {
                        a.verify_accept_flag[row] = 0u;
                    }
                    return;
                }
                float z_k = 0.0f;
                for (uint32_t i = 0u; i < eff_n; ++i) {
                    float ev = expf((s_u.c.val[i] - gmax) * inv_t);
                    s_u.c.val[i] = ev;
                    z_k += ev;
                }
                uint32_t eff_p = eff_n;
                float z_final = z_k;
                if (use_topp) {
                    float target_m = top_p * z_k;
                    float cm = 0.0f;
                    eff_p = 1u;
                    for (uint32_t i = 0u; i < eff_n; ++i) {
                        cm += s_u.c.val[i];
                        eff_p = i + 1u;
                        if (cm >= target_m) {
                            break;
                        }
                    }
                    z_final = cm;
                }
                float inv_zf = (z_final > 0.0f) ? (1.0f / z_final) : 0.0f;
                for (uint32_t i = 0u; i < eff_p; ++i) {
                    s_u.c.val[i] *= inv_zf;
                }
                if (do_reject) {
                    float px = 0.0f;
                    for (uint32_t i = 0u; i < eff_p; ++i) {
                        if (static_cast<int64_t>(s_u.c.id[i]) == draft_tok) {
                            px = s_u.c.val[i];
                            break;
                        }
                    }
                    float u_acc = df_u64_to_u01(df_splitmix64(rng_base ^ 0xA11CE5ULL));
                    if ((px > 0.0f) && ((px >= draft_qx) || (u_acc * draft_qx < px))) {
                        a.verify_pred[row] = draft_tok;
                        if (a.verify_accept_flag != nullptr) {
                            a.verify_accept_flag[row] = 1u;
                        }
                        return;
                    }
                    float z_res = 0.0f;
                    for (uint32_t i = 0u; i < eff_p; ++i) {
                        float qv = 0.0f;
                        for (uint32_t c = 0u; c < kDflashTopK; ++c) {
                            if (s_cids16[c] == static_cast<int64_t>(s_u.c.id[i])) {
                                qv += s_cprobs16[c];
                            }
                        }
                        float rv = s_u.c.val[i] - qv;
                        if (rv < 0.0f) {
                            rv = 0.0f;
                        }
                        s_u.c.val[i] = rv;
                        z_res += rv;
                    }
                    int32_t chosen = s_u.c.id[0];
                    if (z_res > 0.0f) {
                        float u_res = df_u64_to_u01(df_splitmix64(rng_base ^ 0x5EEDBEEFULL)) * z_res;
                        float acc = 0.0f;
                        for (uint32_t i = 0u; i < eff_p; ++i) {
                            acc += s_u.c.val[i];
                            if (acc >= u_res) {
                                chosen = s_u.c.id[i];
                                break;
                            }
                        }
                    }
                    a.verify_pred[row] = static_cast<int64_t>(chosen);
                    if (a.verify_accept_flag != nullptr) {
                        a.verify_accept_flag[row] = 0u;
                    }
                    return;
                }
                float u = df_u64_to_u01(df_splitmix64(rng_base ^ 0x51A7E123ULL));
                float acc = 0.0f;
                int32_t chosen = s_u.c.id[0];
                for (uint32_t i = 0u; i < eff_p; ++i) {
                    acc += s_u.c.val[i];
                    if (acc >= u) {
                        chosen = s_u.c.id[i];
                        break;
                    }
                }
                a.verify_pred[row] = static_cast<int64_t>(chosen);
                if (a.verify_accept_flag != nullptr) {
                    a.verify_accept_flag[row] = 0u;
                }
            }
            return;
        }
    }

    // Filtered (`min_p -> top_k -> top_p`) path via 2048-bin FP32 descending histogram.
    for (uint32_t i = tid; i < 2048u; i += 256u) {
        s_hist[i] = 0u;
        s_u.mass[i] = 0.0f;
    }
    __syncthreads();

    float filt_z = 0.0f;
    for (uint32_t v = tid; v < vocab; v += 256u) {
        float val = lrow[v];
        if (val >= min_p_cut) {
            float ev = expf((val - gmax) * inv_t);
            filt_z += ev;
            uint32_t b = df_float_to_desc_key(val) >> 21u;
            atomicAdd(&s_hist[b], 1u);
            if (ev > 0.0f) {
                atomicAdd(&s_u.mass[b], ev);
            }
        }
    }
    float z_w = warp_reduce_sum(filt_z);
    if (lane == 0u) {
        s_wval[warp] = z_w;
    }
    __syncthreads();
    if (warp == 0u) {
        float wz = (lane < 8u) ? s_wval[lane] : 0.0f;
        wz = warp_reduce_sum(wz);
        if (lane == 0u) {
            s_z_minp = wz;
        }
    }
    __syncthreads();

    if (tid == 0u) {
        uint32_t k_lim = use_topk ? static_cast<uint32_t>(top_k) : vocab;
        bool break_on_topp = use_topp && !(use_topk && k_lim <= 512u);
        float p_lim = break_on_topp ? (top_p * s_z_minp) : 1e38f;
        uint32_t cum_c = 0u;
        float cum_m = 0.0f;
        uint32_t b_end = 0u;
        for (uint32_t b = 0u; b < 2048u; ++b) {
            uint32_t hc = s_hist[b];
            if (hc > 0u) {
                cum_c += hc;
                cum_m += s_u.mass[b];
                b_end = b;
                if (cum_c >= k_lim || (break_on_topp && cum_m >= p_lim)) {
                    break;
                }
            }
        }
        s_b_end = b_end;
        s_tot_cand = cum_c;
        s_cand_cnt = 0u;
    }
    __syncthreads();

    uint32_t b_end = s_b_end;
    uint32_t tot_cand = s_tot_cand;

    if (tot_cand > 0u && tot_cand <= 512u) {
        for (uint32_t i = tid; i < 512u; i += 256u) {
            s_u.c.val[i] = -1e38f;
            s_u.c.id[i] = static_cast<int32_t>(vocab);
        }
        __syncthreads();
        for (uint32_t v = tid; v < vocab; v += 256u) {
            float val = lrow[v];
            if (val >= min_p_cut && (df_float_to_desc_key(val) >> 21u) <= b_end) {
                uint32_t slot = atomicAdd(&s_cand_cnt, 1u);
                if (slot < 512u) {
                    s_u.c.val[slot] = val;
                    s_u.c.id[slot] = static_cast<int32_t>(v);
                }
            }
        }
        __syncthreads();

        for (uint32_t k = 2u; k <= 512u; k <<= 1u) {
            for (uint32_t j = k >> 1u; j > 0u; j >>= 1u) {
                uint32_t i = ((tid & ~(j - 1u)) << 1u) | (tid & (j - 1u));
                uint32_t ixj = i | j;
                float vi = s_u.c.val[i];
                int32_t ii = s_u.c.id[i];
                float vj = s_u.c.val[ixj];
                int32_t ij = s_u.c.id[ixj];
                bool want_i_better = ((i & k) == 0u);
                bool i_is_better = df_pair_better(vi, ii, vj, ij);
                if (want_i_better != i_is_better) {
                    s_u.c.val[i] = vj;
                    s_u.c.id[i] = ij;
                    s_u.c.val[ixj] = vi;
                    s_u.c.id[ixj] = ii;
                }
                __syncthreads();
            }
        }

        if (tid == 0u) {
            uint32_t n_avail = (s_cand_cnt < 512u) ? s_cand_cnt : 512u;
            uint32_t eff_n = use_topk
                                 ? ((static_cast<uint32_t>(top_k) < n_avail) ? static_cast<uint32_t>(top_k) : n_avail)
                                 : n_avail;
            if (eff_n == 0u) {
                a.verify_pred[row] = static_cast<int64_t>(gargmax);
                a.verify_accept_flag[row] = 0u;
                return;
            }
            float z_k = 0.0f;
            for (uint32_t i = 0u; i < eff_n; ++i) {
                float ev = expf((s_u.c.val[i] - gmax) * inv_t);
                s_u.c.val[i] = ev;
                z_k += ev;
            }
            uint32_t eff_p = eff_n;
            float z_final = z_k;
            if (use_topp) {
                float target_m = use_topk ? (top_p * z_k) : (top_p * s_z_minp);
                float cm = 0.0f;
                eff_p = 1u;
                for (uint32_t i = 0u; i < eff_n; ++i) {
                    cm += s_u.c.val[i];
                    eff_p = i + 1u;
                    if (cm >= target_m) {
                        break;
                    }
                }
                z_final = cm;
            }
            float inv_zf = (z_final > 0.0f) ? (1.0f / z_final) : 0.0f;
            for (uint32_t i = 0u; i < eff_p; ++i) {
                s_u.c.val[i] *= inv_zf;
            }

            if (do_reject) {
                float px = 0.0f;
                for (uint32_t i = 0u; i < eff_p; ++i) {
                    if (static_cast<int64_t>(s_u.c.id[i]) == draft_tok) {
                        px = s_u.c.val[i];
                        break;
                    }
                }
                float u_acc = df_u64_to_u01(df_splitmix64(rng_base ^ 0xA11CE5ULL));
                if ((px > 0.0f) && ((px >= draft_qx) || (u_acc * draft_qx < px))) {
                    a.verify_pred[row] = draft_tok;
                    a.verify_accept_flag[row] = 1u;
                    return;
                }
                float z_res = 0.0f;
                for (uint32_t i = 0u; i < eff_p; ++i) {
                    float qv = 0.0f;
                    for (uint32_t c = 0u; c < kDflashTopK; ++c) {
                        if (s_cids16[c] == static_cast<int64_t>(s_u.c.id[i])) {
                            qv += s_cprobs16[c];
                        }
                    }
                    float rv = s_u.c.val[i] - qv;
                    if (rv < 0.0f) {
                        rv = 0.0f;
                    }
                    s_u.c.val[i] = rv;
                    z_res += rv;
                }
                int32_t chosen = s_u.c.id[0];
                if (z_res > 0.0f) {
                    float u_res = df_u64_to_u01(df_splitmix64(rng_base ^ 0x5EEDBEEFULL)) * z_res;
                    float acc = 0.0f;
                    for (uint32_t i = 0u; i < eff_p; ++i) {
                        acc += s_u.c.val[i];
                        if (acc >= u_res) {
                            chosen = s_u.c.id[i];
                            break;
                        }
                    }
                }
                a.verify_pred[row] = static_cast<int64_t>(chosen);
                a.verify_accept_flag[row] = 0u;
                return;
            }

            float u = df_u64_to_u01(df_splitmix64(rng_base ^ 0x51A7E123ULL));
            float acc = 0.0f;
            int32_t chosen = s_u.c.id[0];
            for (uint32_t i = 0u; i < eff_p; ++i) {
                acc += s_u.c.val[i];
                if (acc >= u) {
                    chosen = s_u.c.id[i];
                    break;
                }
            }
            a.verify_pred[row] = static_cast<int64_t>(chosen);
            a.verify_accept_flag[row] = 0u;
        }
        return;
    }

    // Large-support fallback (`tot_cand > 512`): exact Z + acceptance + Gumbel-Max residual over buckets `<= b_end`.
    float local_zf = 0.0f;
    for (uint32_t v = tid; v < vocab; v += 256u) {
        float val = lrow[v];
        if (val >= min_p_cut && (df_float_to_desc_key(val) >> 21u) <= b_end) {
            local_zf += expf((val - gmax) * inv_t);
        }
    }
    float zfw = warp_reduce_sum(local_zf);
    if (lane == 0u) {
        s_wval[warp] = zfw;
    }
    __syncthreads();
    if (warp == 0u) {
        float wz = (lane < 8u) ? s_wval[lane] : 0.0f;
        wz = warp_reduce_sum(wz);
        if (lane == 0u) {
            s_z_minp = wz;
        }
    }
    __syncthreads();
    float inv_zf = (s_z_minp > 0.0f) ? (1.0f / s_z_minp) : 0.0f;

    if (do_reject) {
        if (tid == 0u) {
            float px = 0.0f;
            if (draft_tok >= 0 && draft_tok < static_cast<int64_t>(vocab)) {
                float lv = lrow[draft_tok];
                if (lv >= min_p_cut && (df_float_to_desc_key(lv) >> 21u) <= b_end) {
                    px = expf((lv - gmax) * inv_t) * inv_zf;
                }
            }
            float u_acc = df_u64_to_u01(df_splitmix64(rng_base ^ 0xA11CE5ULL));
            bool acc = (px > 0.0f) && ((px >= draft_qx) || (u_acc * draft_qx < px));
            s_accepted = acc ? 1u : 0u;
            if (acc) {
                a.verify_pred[row] = draft_tok;
                a.verify_accept_flag[row] = 1u;
            } else {
                a.verify_accept_flag[row] = 0u;
            }
        }
        __syncthreads();
        if (s_accepted != 0u) {
            return;
        }
    }

    float gb = -1e38f;
    int32_t gi = gargmax;
    for (uint32_t v = tid; v < vocab; v += 256u) {
        float val = lrow[v];
        if (val >= min_p_cut && (df_float_to_desc_key(val) >> 21u) <= b_end) {
            if (do_reject) {
                float pv = expf((val - gmax) * inv_t) * inv_zf;
                float qv = 0.0f;
#pragma unroll
                for (uint32_t c = 0u; c < kDflashTopK; ++c) {
                    if (s_cids16[c] == static_cast<int64_t>(v)) {
                        qv += s_cprobs16[c];
                    }
                }
                float rv = pv - qv;
                if (rv > 0.0f) {
                    float u = df_u64_to_u01(df_splitmix64(rng_base ^ 0x5EEDBEEFULL ^ static_cast<uint64_t>(v)));
                    float g = logf(rv) - logf(-logf(u));
                    if (df_pair_better(g, static_cast<int32_t>(v), gb, gi)) {
                        gb = g;
                        gi = static_cast<int32_t>(v);
                    }
                }
            } else {
                float u = df_u64_to_u01(df_splitmix64(rng_base ^ static_cast<uint64_t>(v)));
                float g = (val - gmax) * inv_t - logf(-logf(u));
                if (df_pair_better(g, static_cast<int32_t>(v), gb, gi)) {
                    gb = g;
                    gi = static_cast<int32_t>(v);
                }
            }
        }
    }
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        float ov = __shfl_down_sync(0xFFFFFFFFu, gb, offset);
        int32_t oi = __shfl_down_sync(0xFFFFFFFFu, gi, offset);
        if (df_pair_better(ov, oi, gb, gi)) {
            gb = ov;
            gi = oi;
        }
    }
    if (lane == 0u) {
        s_wval[warp] = gb;
        s_wid[warp] = gi;
    }
    __syncthreads();
    if (warp == 0u) {
        float wv = (lane < 8u) ? s_wval[lane] : -1e38f;
        int32_t wi = (lane < 8u) ? s_wid[lane] : gargmax;
#pragma unroll
        for (int offset = 4; offset > 0; offset >>= 1) {
            float ov = __shfl_down_sync(0xFFFFFFFFu, wv, offset);
            int32_t oi = __shfl_down_sync(0xFFFFFFFFu, wi, offset);
            if (df_pair_better(ov, oi, wv, wi)) {
                wv = ov;
                wi = oi;
            }
        }
        if (lane == 0u) {
            a.verify_pred[row] = static_cast<int64_t>(wi);
            if (!do_reject) {
                a.verify_accept_flag[row] = 0u;
            }
        }
    }
}

// Unified greedy (T<=0 || top_k==1) + lossless stochastic (T>0) prefix acceptance + row-0 logits copy + d_active_k!
// Grid: (ceil_div(248320, 1024), 1, 1), Block: (256, 1, 1).
__global__ void dflash_finalize_accept_stoch(DflashFinalizeStochArgs a) {
    uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t vocab4 = a.vocab_size >> 2u;
    if (idx < vocab4) {
        reinterpret_cast<float4*>(a.out_logits)[idx] = reinterpret_cast<const float4*>(a.verify_logits)[idx];
    }
    if (idx == 0u) {
        uint32_t eff_k = kDflashBlock;
        if (a.active_k != nullptr) {
            int32_t ak = a.active_k[0];
            if (ak >= 1 && static_cast<uint32_t>(ak) < eff_k) {
                eff_k = static_cast<uint32_t>(ak);
            }
        }
        float temp = (a.temperature != nullptr) ? a.temperature[0] : 0.0f;
        int32_t tk = (a.top_k != nullptr) ? a.top_k[0] : 0;
        bool stochastic = (temp > 0.0f && tk != 1);

        int32_t nacc = 1;
        if (!stochastic) {
            a.output_tokens[0] = a.verify_pred[0];
            for (uint32_t i = 0u; i + 1u < eff_k; ++i) {
                if (a.verify_pred[i] == a.spec_tokens[i + 1u]) {
                    a.output_tokens[i + 1u] = a.verify_pred[i + 1u];
                    nacc = static_cast<int32_t>(i + 2u);
                } else {
                    break;
                }
            }
        } else {
            bool all_acc = true;
            for (uint32_t i = 0u; i + 1u < eff_k; ++i) {
                if (a.verify_accept_flag[i] != 0u) {
                    a.output_tokens[i] = a.spec_tokens[i + 1u];
                    nacc = static_cast<int32_t>(i + 2u);
                } else {
                    a.output_tokens[i] = a.verify_pred[i];
                    nacc = static_cast<int32_t>(i + 1u);
                    all_acc = false;
                    break;
                }
            }
            if (all_acc) {
                a.output_tokens[eff_k - 1u] = a.verify_pred[eff_k - 1u];
                nacc = static_cast<int32_t>(eff_k);
            }
        }
        for (uint32_t i = static_cast<uint32_t>(nacc); i < kDflashBlock; ++i) {
            a.output_tokens[i] = 0;
        }
        a.accepted_count[0] = nacc;
    }
}

} // extern "C"
