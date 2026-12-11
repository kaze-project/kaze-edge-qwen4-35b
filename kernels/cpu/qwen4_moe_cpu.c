#include "qwen4_moe_common.h"

#include <kern_edge_cpu_abi.h>
#include <math.h>
#include <stddef.h>
#include <stdint.h>

#if defined(__AVX512F__) || defined(__AVX2__)
#include <immintrin.h>
#endif

typedef union FloatBits {
    uint32_t u;
    float f;
} FloatBits;

// Exact 16-entry NVFP4 E2M1 lookup table (nibbles 0..15).
static const float kNvfp4Lut[16] = {
    0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f, -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f,
};

// Exact OCP FP8 E4M3FN byte -> FP32 converter.
static float fp8_e4m3_decode(uint8_t b) {
    uint32_t sign = (uint32_t)(b >> 7u);
    uint32_t exp = (uint32_t)((b >> 3u) & 0x0Fu);
    uint32_t mant = (uint32_t)(b & 0x07u);
    if (exp == 0u) {
        float val = (float)mant * (1.0f / 512.0f);
        return sign ? -val : val;
    }
    if (exp == 15u && mant == 7u) {
        return 0.0f;
    }
    FloatBits fb;
    fb.u = (sign << 31u) | ((exp + 120u) << 23u) | (mant << 20u);
    return fb.f;
}

static inline float bf16_to_f32(uint16_t h) {
    FloatBits fb;
    fb.u = ((uint32_t)h) << 16u;
    return fb.f;
}

static inline float round_to_bf16_f32(float x) {
    FloatBits fb;
    fb.f = x;
    if ((fb.u & 0x7F800000u) == 0x7F800000u) {
        return x;
    }
    uint32_t lsb = (fb.u >> 16u) & 1u;
    fb.u += 0x7FFFu + lsb;
    fb.u &= 0xFFFF0000u;
    return fb.f;
}

static inline float silu_f32(float x) {
    return x / (1.0f + expf(-x));
}

// Compute dot product of a single NVFP4 row (K elements = K/2 bytes, K/16 FP8 scales) with FP32 x[K].
// Uses native AVX-512F vpermps + vfmadd231ps when compiled for avx512 / avx512_vnni (zero forbidden
// avx512_bf16 instructions), with clean AVX2 and portable scalar fallbacks.
static float nvfp4_row_dot_f32(const uint8_t* w_row, const uint8_t* s_row, const float* x, uint32_t k_dim,
                               const float* fp8_lut) {
    uint32_t num_groups = k_dim / 16u;
#if defined(__AVX512F__)
    __m512 lut = _mm512_loadu_ps(kNvfp4Lut);
    __m512i mask_lo = _mm512_set1_epi32(0x0F);
    __m512 acc = _mm512_setzero_ps();
    for (uint32_t g = 0u; g < num_groups; ++g) {
        // 8 packed bytes -> 16 interleaved 4-bit nibbles [lo0, hi0, lo1, hi1, ...].
        __m128i b8 = _mm_loadl_epi64((const __m128i*)(w_row + (size_t)g * 8u));
        // Unpack each byte into two bytes: lo byte and hi byte.
        __m128i b8_hi = _mm_srli_epi16(b8, 4);
        __m128i interleaved = _mm_unpacklo_epi8(b8, b8_hi);
        __m512i nibbles = _mm512_and_si512(_mm512_cvtepu8_epi32(interleaved), mask_lo);
        __m512 w16 = _mm512_permutexvar_ps(nibbles, lut);
        __m512 x16 = _mm512_loadu_ps(x + (size_t)g * 16u);
        __m512 sc = _mm512_set1_ps(fp8_lut[s_row[g]]);
        __m512 ws = _mm512_mul_ps(w16, sc);
        acc = _mm512_fmadd_ps(ws, x16, acc);
    }
    return _mm512_reduce_add_ps(acc);
#elif defined(__AVX2__)
    __m256 acc = _mm256_setzero_ps();
    for (uint32_t g = 0u; g < num_groups; ++g) {
        float sc = fp8_lut[s_row[g]];
        float w_buf[16];
        const uint8_t* wp = w_row + (size_t)g * 8u;
        for (uint32_t i = 0u; i < 8u; ++i) {
            uint8_t byte_val = wp[i];
            w_buf[2u * i] = kNvfp4Lut[byte_val & 0x0Fu] * sc;
            w_buf[2u * i + 1u] = kNvfp4Lut[(byte_val >> 4u) & 0x0Fu] * sc;
        }
        __m256 w0 = _mm256_loadu_ps(w_buf);
        __m256 w1 = _mm256_loadu_ps(w_buf + 8);
        __m256 x0 = _mm256_loadu_ps(x + (size_t)g * 16u);
        __m256 x1 = _mm256_loadu_ps(x + (size_t)g * 16u + 8u);
        acc = _mm256_fmadd_ps(w0, x0, acc);
        acc = _mm256_fmadd_ps(w1, x1, acc);
    }
    __m128 hi = _mm256_extractf128_ps(acc, 1);
    __m128 lo = _mm256_castps256_ps128(acc);
    __m128 sum4 = _mm_add_ps(lo, hi);
    __m128 shuf = _mm_movehdup_ps(sum4);
    __m128 sum2 = _mm_add_ps(sum4, shuf);
    shuf = _mm_movehl_ps(shuf, sum2);
    return _mm_cvtss_f32(_mm_add_ss(sum2, shuf));
#else
    float acc = 0.0f;
    for (uint32_t g = 0u; g < num_groups; ++g) {
        float sc = fp8_lut[s_row[g]];
        const uint8_t* wp = w_row + (size_t)g * 8u;
        const float* xp = x + (size_t)g * 16u;
        float blk = 0.0f;
        for (size_t i = 0u; i < 8u; ++i) {
            uint8_t byte_val = wp[i];
            blk += kNvfp4Lut[byte_val & 0x0Fu] * xp[2u * i];
            blk += kNvfp4Lut[(byte_val >> 4u) & 0x0Fu] * xp[2u * i + 1u];
        }
        acc += blk * sc;
    }
    return acc;
#endif
}

static void convert_bf16_row_to_f32(const uint16_t* src, float* dst, uint32_t len) {
#if defined(__AVX512F__)
    uint32_t i = 0u;
    for (; i + 16u <= len; i += 16u) {
        __m256i h16 = _mm256_loadu_si256((const __m256i*)(src + i));
        __m512i u32 = _mm512_slli_epi32(_mm512_cvtepu16_epi32(h16), 16);
        _mm512_storeu_ps(dst + i, _mm512_castsi512_ps(u32));
    }
    for (; i < len; ++i) {
        dst[i] = bf16_to_f32(src[i]);
    }
#elif defined(__AVX2__)
    uint32_t i = 0u;
    for (; i + 8u <= len; i += 8u) {
        __m128i h8 = _mm_loadu_si128((const __m128i*)(src + i));
        __m256i u32 = _mm256_slli_epi32(_mm256_cvtepu16_epi32(h8), 16);
        _mm256_storeu_ps(dst + i, _mm256_castsi256_ps(u32));
    }
    for (; i < len; ++i) {
        dst[i] = bf16_to_f32(src[i]);
    }
#else
    for (uint32_t i = 0u; i < len; ++i) {
        dst[i] = bf16_to_f32(src[i]);
    }
#endif
}

typedef struct MoeDispatchCtx {
    const uint8_t* layer_experts;
    const float* layer_scale2;
    const Qwen4CpuMoePlan* plan;
    const uint16_t* io_x;
    float* cpu_inter;
    float* cpu_slot_out;
    float* io_y;
    const KernCpuCtx* cpu_ctx;
    uint32_t gate_tiles_per_expert;
    uint32_t down_tiles_per_expert;
    float fp8_lut[256];
} MoeDispatchCtx;

// Pass 1: Gate + Up + SiLU*Up into `cpu_inter[assign, 512]` (rounded to BF16 in FP32).
// Chunks = num_cpu_experts * gate_tiles_per_expert (tile = 64 rows of 512).
static void moe_gate_up_task(uint32_t worker_idx, uint32_t chunk_id, void* user_ctx) {
    const MoeDispatchCtx* d = (const MoeDispatchCtx*)user_ctx;
    uint32_t task_idx = chunk_id / d->gate_tiles_per_expert;
    uint32_t tile_idx = chunk_id % d->gate_tiles_per_expert;
    if (task_idx >= d->plan->num_cpu_experts) {
        return;
    }

    const Qwen4CpuExpertTask* t = &d->plan->tasks[task_idx];
    uint32_t r_start = tile_idx * 64u;
    uint32_t r_end = r_start + 64u;
    if (r_end > QWEN4_MOE_INTER) {
        r_end = QWEN4_MOE_INTER;
    }

    const uint8_t* exp_base = d->layer_experts + (size_t)t->expert_id * (size_t)QWEN4_EXPERT_BYTES;
    const uint8_t* gate_w = exp_base + QWEN4_OFF_GATE_W;
    const uint8_t* gate_s = exp_base + QWEN4_OFF_GATE_S;
    const uint8_t* up_w = exp_base + QWEN4_OFF_UP_W;
    const uint8_t* up_s = exp_base + QWEN4_OFF_UP_S;
    float gate_s2 = d->layer_scale2[(size_t)t->expert_id * 3u + 0u];
    float up_s2 = d->layer_scale2[(size_t)t->expert_id * 3u + 1u];

    size_t scratch_bytes = 0u;
    float* x_f32 = NULL;
    float stack_x[QWEN4_HIDDEN_SIZE];
    if (d->cpu_ctx->thread_scratch != NULL) {
        void* sc = d->cpu_ctx->thread_scratch(d->cpu_ctx->pool_handle, worker_idx, &scratch_bytes);
        if (sc != NULL && (((uintptr_t)sc & 63u) == 0u) && scratch_bytes >= QWEN4_HIDDEN_SIZE * sizeof(float)) {
            x_f32 = (float*)sc;
        }
    }
    if (x_f32 == NULL) {
        x_f32 = stack_x;
    }

    for (uint32_t a = 0u; a < t->assign_cnt; ++a) {
        uint32_t assign_idx = t->assign_off + a;
        uint32_t tok = d->plan->token_idx[assign_idx];
        convert_bf16_row_to_f32(d->io_x + (size_t)tok * QWEN4_HIDDEN_SIZE, x_f32, QWEN4_HIDDEN_SIZE);
        float* inter_dst = d->cpu_inter + (size_t)assign_idx * QWEN4_MOE_INTER;

        for (uint32_t r = r_start; r < r_end; ++r) {
            float g_val = nvfp4_row_dot_f32(gate_w + (size_t)r * 1024u, gate_s + (size_t)r * 128u, x_f32,
                                            QWEN4_HIDDEN_SIZE, d->fp8_lut) *
                          gate_s2;
            float u_val = nvfp4_row_dot_f32(up_w + (size_t)r * 1024u, up_s + (size_t)r * 128u, x_f32, QWEN4_HIDDEN_SIZE,
                                            d->fp8_lut) *
                          up_s2;
            float h_val = silu_f32(g_val) * u_val;
            inter_dst[r] = round_to_bf16_f32(h_val);
        }
    }
}

// Pass 2: Down projection weighted by routing weight into `cpu_slot_out[tok * 8 + topk_slot, 2048]`.
// Chunks = num_cpu_experts * down_tiles_per_expert (tile = 128 rows of 2048).
static void moe_down_task(uint32_t worker_idx, uint32_t chunk_id, void* user_ctx) {
    (void)worker_idx;
    const MoeDispatchCtx* d = (const MoeDispatchCtx*)user_ctx;
    uint32_t task_idx = chunk_id / d->down_tiles_per_expert;
    uint32_t tile_idx = chunk_id % d->down_tiles_per_expert;
    if (task_idx >= d->plan->num_cpu_experts) {
        return;
    }

    const Qwen4CpuExpertTask* t = &d->plan->tasks[task_idx];
    uint32_t r_start = tile_idx * 128u;
    uint32_t r_end = r_start + 128u;
    if (r_end > QWEN4_HIDDEN_SIZE) {
        r_end = QWEN4_HIDDEN_SIZE;
    }

    const uint8_t* exp_base = d->layer_experts + (size_t)t->expert_id * (size_t)QWEN4_EXPERT_BYTES;
    const uint8_t* down_w = exp_base + QWEN4_OFF_DOWN_W;
    const uint8_t* down_s = exp_base + QWEN4_OFF_DOWN_S;
    float down_s2 = d->layer_scale2[(size_t)t->expert_id * 3u + 2u];

    for (uint32_t a = 0u; a < t->assign_cnt; ++a) {
        uint32_t assign_idx = t->assign_off + a;
        uint32_t tok = d->plan->token_idx[assign_idx];
        uint32_t k_slot = d->plan->topk_slot[assign_idx];
        float rw = d->plan->token_weight[assign_idx] * down_s2;
        const float* h_ptr = d->cpu_inter + (size_t)assign_idx * QWEN4_MOE_INTER;
        float* out_dst = d->cpu_slot_out + ((size_t)tok * QWEN4_TOP_K + (size_t)k_slot) * QWEN4_HIDDEN_SIZE;

        for (uint32_t r = r_start; r < r_end; ++r) {
            float y_val = nvfp4_row_dot_f32(down_w + (size_t)r * 256u, down_s + (size_t)r * 32u, h_ptr, QWEN4_MOE_INTER,
                                            d->fp8_lut);
            out_dst[r] = y_val * rw;
        }
    }
}

// Pass 3: Deterministic fixed-order (k = 0..7) reduction into `io_y[tok, 2048]` FP32.
// Chunks = tokens * 4 (512 elements per chunk).
static void moe_reduce_task(uint32_t worker_idx, uint32_t chunk_id, void* user_ctx) {
    (void)worker_idx;
    const MoeDispatchCtx* d = (const MoeDispatchCtx*)user_ctx;
    uint32_t tok = chunk_id / 4u;
    uint32_t col_tile = chunk_id % 4u;
    if (tok >= d->plan->tokens) {
        return;
    }

    uint32_t c_start = col_tile * 512u;
    uint32_t c_end = c_start + 512u;
    float* dst = d->io_y + (size_t)tok * QWEN4_HIDDEN_SIZE;
    const uint8_t* mask = d->plan->cpu_slot_mask + (size_t)tok * QWEN4_TOP_K;

    for (uint32_t c = c_start; c < c_end; ++c) {
        dst[c] = 0.0f;
    }
    for (uint32_t k = 0u; k < QWEN4_TOP_K; ++k) {
        if (mask[k] == 0u) {
            continue;
        }
        const float* src = d->cpu_slot_out + ((size_t)tok * QWEN4_TOP_K + (size_t)k) * QWEN4_HIDDEN_SIZE;
#if defined(__AVX512F__)
        for (uint32_t c = c_start; c < c_end; c += 16u) {
            __m512 a_vec = _mm512_loadu_ps(dst + c);
            __m512 b_vec = _mm512_loadu_ps(src + c);
            _mm512_storeu_ps(dst + c, _mm512_add_ps(a_vec, b_vec));
        }
#else
        for (uint32_t c = c_start; c < c_end; ++c) {
            dst[c] += src[c];
        }
#endif
    }
}

uint32_t kern_edge_cpu_abi_version(void) {
    return KERN_EDGE_CPU_ABI_VERSION;
}

int32_t kern_cpu_qwen4_moe_nvfp4(const uint8_t* args_pack, uint32_t args_size, const KernCpuCtx* ctx) {
    if (args_pack == NULL || ctx == NULL) {
        return -1;
    }
    if (ctx->abi_version != KERN_EDGE_CPU_ABI_VERSION || ctx->struct_size < sizeof(KernCpuCtx)) {
        return -2;
    }
    if (args_size < sizeof(Qwen4CpuMoeArgs)) {
        return -3;
    }
    if (ctx->parallel_for == NULL || ctx->parallel_steal == NULL) {
        return -4;
    }

    const Qwen4CpuMoeArgs* a = (const Qwen4CpuMoeArgs*)args_pack;
    if (a->watch_value != ctx->watch_value) {
        return -5;
    }
    if (a->moe_experts == NULL || a->moe_scale2 == NULL || a->cpu_plan == NULL || a->io_x == NULL ||
        a->cpu_inter == NULL || a->cpu_slot_out == NULL || a->io_y == NULL) {
        return -6;
    }

    const Qwen4CpuMoePlan* plan = (const Qwen4CpuMoePlan*)a->cpu_plan;
    if (plan->tokens == 0u || plan->tokens > QWEN4_MAX_TOKENS || plan->num_cpu_experts > QWEN4_NUM_EXPERTS) {
        return -7;
    }

    if (plan->num_cpu_experts == 0u) {
        size_t total_out = (size_t)plan->tokens * (size_t)QWEN4_HIDDEN_SIZE;
        for (size_t i = 0u; i < total_out; ++i) {
            a->io_y[i] = 0.0f;
        }
        return 0;
    }

    MoeDispatchCtx d;
    d.layer_experts = a->moe_experts + (size_t)plan->layer * (size_t)QWEN4_NUM_EXPERTS * (size_t)QWEN4_EXPERT_BYTES;
    d.layer_scale2 = a->moe_scale2 + (size_t)plan->layer * (size_t)QWEN4_NUM_EXPERTS * 3u;
    d.plan = plan;
    d.io_x = a->io_x;
    d.cpu_inter = a->cpu_inter;
    d.cpu_slot_out = a->cpu_slot_out;
    d.io_y = a->io_y;
    d.cpu_ctx = ctx;
    d.gate_tiles_per_expert = QWEN4_MOE_INTER / 64u;    // 8 tiles
    d.down_tiles_per_expert = QWEN4_HIDDEN_SIZE / 128u; // 16 tiles
    for (uint32_t i = 0u; i < 256u; ++i) {
        d.fp8_lut[i] = fp8_e4m3_decode((uint8_t)i);
    }

    ctx->parallel_steal(ctx->pool_handle, plan->num_cpu_experts * d.gate_tiles_per_expert, moe_gate_up_task, &d);
    ctx->parallel_steal(ctx->pool_handle, plan->num_cpu_experts * d.down_tiles_per_expert, moe_down_task, &d);
    ctx->parallel_for(ctx->pool_handle, plan->tokens * 4u, moe_reduce_task, &d);
    return 0;
}
