#include "qwen4_moe_common.h"

#include <cuda_bf16.h>
#include <math.h>
#include <stdint.h>

namespace {

__device__ __constant__ float kNvfp4LutDev[16] = {
    0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f, -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f,
};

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

__device__ __forceinline__ float silu_dev(float x) {
    return x / (1.0f + expf(-x));
}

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

__device__ __forceinline__ float warp_reduce_max(float v) {
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        v = fmaxf(v, __shfl_down_sync(0xFFFFFFFFu, v, offset));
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

__device__ __forceinline__ float block_reduce_max_256(float v, float* smem) {
    uint32_t tid = threadIdx.x;
    uint32_t lane = tid & 31u;
    uint32_t warp = tid >> 5u;
    v = warp_reduce_max(v);
    if (lane == 0u) {
        smem[warp] = v;
    }
    __syncthreads();
    if (warp == 0u) {
        float acc = (lane < 8u) ? smem[lane] : -1e30f;
        acc = warp_reduce_max(acc);
        if (lane == 0u) {
            smem[0] = acc;
        }
    }
    __syncthreads();
    float res = smem[0];
    __syncthreads();
    return res;
}

// Non-allocating L1 global 16B load (prevents UVA PCIe gather from thrashing GPU L1 cache).
__device__ __forceinline__ uint4 ld_global_noalloc_u4(const uint4* ptr) {
    uint4 out;
    asm volatile("ld.global.L1::no_allocate.v4.b32 {%0, %1, %2, %3}, [%4];"
                 : "=r"(out.x), "=r"(out.y), "=r"(out.z), "=r"(out.w)
                 : "l"(ptr));
    return out;
}

// Write-through global 16B store into VRAM expert cache.
__device__ __forceinline__ void st_global_wt_u4(uint4* ptr, uint4 val) {
    asm volatile("st.global.wt.v4.b32 [%0], {%1, %2, %3, %4};"
                 :
                 : "l"(ptr), "r"(val.x), "r"(val.y), "r"(val.z), "r"(val.w));
}

} // namespace

extern "C" {

// 24-byte hardware DMA Copy Engine plan entry matching `extern:dma_gather_batch`.
struct DmaBatchEntry {
    uint64_t src_offset;
    uint64_t dst_offset;
    uint64_t num_bytes;
};
static_assert(sizeof(DmaBatchEntry) == 24u, "DmaBatchEntry size mismatch");

// Packed launch struct for `moe_plan_and_publish` (136 B).
struct MoePlanArgs {
    const __nv_bfloat16* x_in;      // [tokens, 2048]
    const int32_t* top_ids;         // [tokens, 8]
    const float* top_weights;       // [tokens, 8]
    const uint64_t* expert_cap;     // [1] live byte_pool bytes (fill: state_capacity)
    const uint32_t* offload_policy; // [2] [frac_q16, promote_min_k] (fill: offload_policy)
    int32_t* cache_slot_owner;      // [max_cache_slots] (fill: cache_slot_owner)
    int32_t* expert_to_slot;        // [num_layers, 256]
    uint64_t* slot_last_used;       // [max_cache_slots]
    uint64_t* lru_clock;            // [1]
    Qwen4GpuMoePlan* gpu_plan;      // vram_static
    Qwen4CpuMoePlan* mb_cpu_plan;   // host_mapped
    __nv_bfloat16* mb_io_x;         // host_mapped [tokens, 2048]
    uint64_t* mb_cpu_done;          // host_mapped [1]
    uint64_t* mb_cpu_ready;         // host_mapped [1]
    uint64_t* mb_dma_plan;          // host_mapped (ignored when write_dma_plan == 0)
    uint32_t layer;
    uint32_t tokens;
    uint32_t max_cache_slots;
    uint32_t write_dma_plan;
};
static_assert(sizeof(MoePlanArgs) == 136u, "MoePlanArgs size mismatch");

// Packed launch struct for `moe_gpu_nvfp4_gate_up` (56 B).
struct MoeGpuGateUpArgs {
    const __nv_bfloat16* x_in;   // [tokens, 2048]
    const uint8_t* expert_cache; // vram_vmm byte_pool
    const float* moe_scale2_dev; // [num_layers, 256, 3]
    const Qwen4GpuMoePlan* plan; // vram_static
    __nv_bfloat16* gpu_inter;    // [QWEN4_MAX_ASSIGN, 512]
    uint32_t layer;
    uint32_t pad;
    uint64_t pad2;
};
static_assert(sizeof(MoeGpuGateUpArgs) == 56u, "MoeGpuGateUpArgs size mismatch");

// Packed launch struct for `moe_gpu_nvfp4_down` (56 B).
struct MoeGpuDownArgs {
    const __nv_bfloat16* gpu_inter; // [QWEN4_MAX_ASSIGN, 512]
    const uint8_t* expert_cache;    // vram_vmm byte_pool
    const float* moe_scale2_dev;    // [num_layers, 256, 3]
    const Qwen4GpuMoePlan* plan;    // vram_static
    float* gpu_slot_out;            // [QWEN4_MAX_ASSIGN, 2048] FP32
    uint32_t layer;
    uint32_t pad;
    uint64_t pad2;
};
static_assert(sizeof(MoeGpuDownArgs) == 56u, "MoeGpuDownArgs size mismatch");

// Packed launch struct for `moe_combine_shared` (64 B).
struct MoeCombineArgs {
    const __nv_bfloat16* x_in;       // [tokens, 2048]
    const __nv_bfloat16* shared_out; // [tokens, 2048]
    const __nv_bfloat16* shared_gw;  // [1, 2048]
    const float* gpu_slot_out;       // [tokens, 8, 2048] FP32
    const float* mb_io_y;            // host_mapped [tokens, 2048] FP32
    const Qwen4GpuMoePlan* gpu_plan; // vram_static
    const Qwen4CpuMoePlan* cpu_plan; // host_mapped
    __nv_bfloat16* block_out;        // [tokens, 2048]
};
static_assert(sizeof(MoeCombineArgs) == 64u, "MoeCombineArgs size mismatch");

// Initialize persistent LRU expert cache metadata (`init` program, `preserve_on_reset: true`).
__global__ void moe_init_cache_tables(int32_t* cache_slot_owner, int32_t* expert_to_slot, uint64_t* slot_last_used,
                                      uint64_t* lru_clock, uint32_t max_cache_slots, uint32_t num_layers) {
    uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < max_cache_slots) {
        cache_slot_owner[idx] = -1;
        slot_last_used[idx] = 0ULL;
    }
    uint32_t total_exp = num_layers * QWEN4_NUM_EXPERTS;
    if (idx < total_exp) {
        expert_to_slot[idx] = -1;
    }
    if (idx == 0u) {
        lru_clock[0] = 1ULL;
    }
}

// Router FP32 softmax + deterministic top-8 selection + probability renormalization (`norm_topk_prob = True`).
// Grid: (tokens, 1, 1), Block: (256, 1, 1).
__global__ void moe_router_topk(const float* __restrict__ router_logits, int32_t* __restrict__ top_ids,
                                float* __restrict__ top_weights, uint32_t tokens) {
    __shared__ float s_probs[QWEN4_NUM_EXPERTS];
    __shared__ float s_red[8];
    uint32_t t = blockIdx.x;
    uint32_t e = threadIdx.x;
    if (t >= tokens) {
        return;
    }

    float val = router_logits[static_cast<uint64_t>(t) * QWEN4_NUM_EXPERTS + e];
    float max_v = block_reduce_max_256(val, s_red);
    float ex = expf(val - max_v);
    float sum_e = block_reduce_sum_256(ex, s_red);
    s_probs[e] = ex / sum_e;
    __syncthreads();

    // Deterministic top-8 scan on thread 0 (256 * 8 = 2048 comparisons, < 1 us, exact tie-breaking).
    if (e == 0u) {
        int32_t ids[QWEN4_TOP_K];
        float vals[QWEN4_TOP_K];
        float sum_top = 0.0f;
        for (uint32_t k = 0u; k < QWEN4_TOP_K; ++k) {
            float best_v = -1.0f;
            int32_t best_i = 0;
            for (uint32_t i = 0u; i < QWEN4_NUM_EXPERTS; ++i) {
                float p = s_probs[i];
                if (p > best_v) {
                    best_v = p;
                    best_i = static_cast<int32_t>(i);
                }
            }
            ids[k] = best_i;
            vals[k] = best_v;
            s_probs[best_i] = -2.0f;
            sum_top += best_v;
        }
        float inv_sum = (sum_top > 0.0f) ? (1.0f / sum_top) : 0.0f;
        for (uint32_t k = 0u; k < QWEN4_TOP_K; ++k) {
            top_ids[static_cast<uint64_t>(t) * QWEN4_TOP_K + k] = ids[k];
            // Match HF `router_top_value.to(router_logits.dtype)` (BF16 rounding after FP32 renorm).
            top_weights[static_cast<uint64_t>(t) * QWEN4_TOP_K + k] =
                __bfloat162float(__float2bfloat16(vals[k] * inv_sum));
        }
    }
}

// Single-block LRU ExpertCache planner + GPU/CPU offload split + host_mapped doorbell publish.
// Grid: (1, 1, 1), Block: (256, 1, 1).
__global__ void moe_plan_and_publish(MoePlanArgs a) {
    __shared__ uint32_t s_cnt[QWEN4_NUM_EXPERTS];
    __shared__ uint32_t s_need_cpu;
    __shared__ uint32_t s_layer_experts_active[QWEN4_NUM_EXPERTS];
    __shared__ uint32_t hit_ids[QWEN4_NUM_EXPERTS];
    __shared__ uint32_t hit_slots[QWEN4_NUM_EXPERTS];
    __shared__ uint32_t miss_ids[QWEN4_NUM_EXPERTS];
    __shared__ uint32_t fetch_slots[QWEN4_NUM_EXPERTS];
    __shared__ uint32_t exp_role[QWEN4_NUM_EXPERTS];
    __shared__ uint32_t exp_cursor[QWEN4_NUM_EXPERTS];

    uint32_t tid = threadIdx.x;
    uint32_t total_assigns = a.tokens * QWEN4_TOP_K;
    s_cnt[tid] = 0u;
    s_layer_experts_active[tid] = 0u;
    exp_role[tid] = 0u;
    exp_cursor[tid] = 0u;
    for (uint32_t i = tid; i < total_assigns; i += 256u) {
        a.gpu_plan->gpu_slot_mask[i] = 0u;
        a.mb_cpu_plan->cpu_slot_mask[i] = 0u;
    }
    __syncthreads();

    if (tid == 0u) {
        uint64_t cap_bytes = a.expert_cap[0];
        uint32_t live_slots = static_cast<uint32_t>(cap_bytes / static_cast<uint64_t>(QWEN4_EXPERT_BYTES));
        if (live_slots > a.max_cache_slots) {
            live_slots = a.max_cache_slots;
        }
        uint32_t frac_q16 = a.offload_policy[0];
        if (frac_q16 > 65536u) {
            frac_q16 = 65536u;
        }

        // Invalidate any slots above `live_slots` after VMM tail shrink.
        for (uint32_t s = live_slots; s < a.max_cache_slots; ++s) {
            int32_t owner = a.cache_slot_owner[s];
            if (owner >= 0) {
                a.expert_to_slot[owner] = -1;
                a.cache_slot_owner[s] = -1;
                a.slot_last_used[s] = 0ULL;
            }
        }

        // Tally per-expert token counts in this layer.
        for (uint32_t i = 0u; i < total_assigns; ++i) {
            int32_t eid = a.top_ids[i];
            if (eid >= 0 && eid < static_cast<int32_t>(QWEN4_NUM_EXPERTS)) {
                s_cnt[eid] += 1u;
                s_layer_experts_active[eid] = 1u;
            }
        }

        uint32_t n_hits = 0u;
        uint32_t n_miss = 0u;
        uint64_t clk = a.lru_clock[0];

        uint32_t layer_base_gid = a.layer * QWEN4_NUM_EXPERTS;
        for (uint32_t e = 0u; e < QWEN4_NUM_EXPERTS; ++e) {
            if (s_cnt[e] == 0u) {
                continue;
            }
            int32_t gid = static_cast<int32_t>(layer_base_gid + e);
            int32_t sl = a.expert_to_slot[gid];
            if (sl >= 0 && static_cast<uint32_t>(sl) < live_slots && a.cache_slot_owner[sl] == gid) {
                hit_ids[n_hits] = e;
                hit_slots[n_hits] = static_cast<uint32_t>(sl);
                n_hits += 1u;
                a.slot_last_used[sl] = ++clk;
            } else {
                miss_ids[n_miss++] = e;
            }
        }

        // Compute GPU fetch count `q` out of `n_miss` misses (FreeToken anti-starvation floor).
        uint32_t q = (n_miss * frac_q16) >> 16u;
        if (n_miss > 0u && q == 0u && live_slots > 0u && frac_q16 > 0u) {
            q = 1u;
        }
        if (frac_q16 >= 65536u) {
            q = n_miss;
        }
        uint32_t avail_slots = (live_slots > n_hits) ? (live_slots - n_hits) : 0u;
        if (q > avail_slots) {
            q = avail_slots;
        }

        // Promote `q` misses into LRU victim slots (never evicting an active expert in this layer).
        uint32_t actual_q = 0u;
        for (uint32_t i = 0u; i < q; ++i) {
            uint32_t e = miss_ids[i];
            int32_t gid = static_cast<int32_t>(layer_base_gid + e);
            int32_t victim = -1;
            uint64_t best_ts = 0xFFFFFFFFFFFFFFFFULL;
            for (uint32_t s = 0u; s < live_slots; ++s) {
                int32_t own = a.cache_slot_owner[s];
                if (own < 0) {
                    victim = static_cast<int32_t>(s);
                    break;
                }
                if (own >= static_cast<int32_t>(layer_base_gid) &&
                    own < static_cast<int32_t>(layer_base_gid + QWEN4_NUM_EXPERTS) &&
                    s_layer_experts_active[own - static_cast<int32_t>(layer_base_gid)] != 0u) {
                    continue;
                }
                uint64_t ts = a.slot_last_used[s];
                if (ts < best_ts) {
                    best_ts = ts;
                    victim = static_cast<int32_t>(s);
                }
            }
            if (victim < 0) {
                break;
            }
            int32_t old_owner = a.cache_slot_owner[victim];
            if (old_owner >= 0) {
                a.expert_to_slot[old_owner] = -1;
            }
            a.cache_slot_owner[victim] = gid;
            a.expert_to_slot[gid] = victim;
            a.slot_last_used[victim] = ++clk;
            a.gpu_plan->fetch_expert_id[actual_q] = e;
            a.gpu_plan->fetch_cache_slot[actual_q] = static_cast<uint32_t>(victim);
            fetch_slots[actual_q] = static_cast<uint32_t>(victim);
            if (a.write_dma_plan != 0u) {
                DmaBatchEntry* entries = reinterpret_cast<DmaBatchEntry*>(a.mb_dma_plan + 1u);
                entries[actual_q].src_offset = static_cast<uint64_t>(gid) * static_cast<uint64_t>(QWEN4_EXPERT_BYTES);
                entries[actual_q].dst_offset =
                    static_cast<uint64_t>(victim) * static_cast<uint64_t>(QWEN4_EXPERT_BYTES);
                entries[actual_q].num_bytes = static_cast<uint64_t>(QWEN4_EXPERT_BYTES);
            }
            actual_q += 1u;
        }
        a.lru_clock[0] = clk;

        if (a.write_dma_plan != 0u) {
            // Header: lower 32 bits = count, upper 32 bits = flags (1 = HtoD).
            a.mb_dma_plan[0] = (1ULL << 32) | static_cast<uint64_t>(actual_q);
        }

        // Build per-expert assignment offsets for GPU tasks (hits + fetched misses) and CPU tasks.
        uint32_t gpu_task_cnt = 0u;
        uint32_t gpu_off = 0u;
        for (uint32_t i = 0u; i < n_hits; ++i) {
            uint32_t e = hit_ids[i];
            exp_role[e] = 1u;
            exp_cursor[e] = gpu_off;
            a.gpu_plan->tasks[gpu_task_cnt].expert_id = e;
            a.gpu_plan->tasks[gpu_task_cnt].cache_slot = hit_slots[i];
            a.gpu_plan->tasks[gpu_task_cnt].assign_off = gpu_off;
            a.gpu_plan->tasks[gpu_task_cnt].assign_cnt = s_cnt[e];
            gpu_off += s_cnt[e];
            gpu_task_cnt += 1u;
        }
        for (uint32_t i = 0u; i < actual_q; ++i) {
            uint32_t e = miss_ids[i];
            exp_role[e] = 1u;
            exp_cursor[e] = gpu_off;
            a.gpu_plan->tasks[gpu_task_cnt].expert_id = e;
            a.gpu_plan->tasks[gpu_task_cnt].cache_slot = fetch_slots[i];
            a.gpu_plan->tasks[gpu_task_cnt].assign_off = gpu_off;
            a.gpu_plan->tasks[gpu_task_cnt].assign_cnt = s_cnt[e];
            gpu_off += s_cnt[e];
            gpu_task_cnt += 1u;
        }

        uint32_t cpu_task_cnt = 0u;
        uint32_t cpu_off = 0u;
        for (uint32_t i = actual_q; i < n_miss; ++i) {
            uint32_t e = miss_ids[i];
            exp_role[e] = 2u;
            exp_cursor[e] = cpu_off;
            a.mb_cpu_plan->tasks[cpu_task_cnt].expert_id = e;
            a.mb_cpu_plan->tasks[cpu_task_cnt].assign_off = cpu_off;
            a.mb_cpu_plan->tasks[cpu_task_cnt].assign_cnt = s_cnt[e];
            a.mb_cpu_plan->tasks[cpu_task_cnt].pad = 0u;
            cpu_off += s_cnt[e];
            cpu_task_cnt += 1u;
        }

        // Scatter token assignments into GPU and CPU plans.
        for (uint32_t i = 0u; i < total_assigns; ++i) {
            uint32_t tok = i >> 3u;
            uint32_t k_slot = i & 7u;
            int32_t eid = a.top_ids[i];
            float rw = a.top_weights[i];
            if (eid < 0 || eid >= static_cast<int32_t>(QWEN4_NUM_EXPERTS)) {
                continue;
            }
            uint32_t role = exp_role[eid];
            if (role == 1u) {
                uint32_t pos = exp_cursor[eid]++;
                a.gpu_plan->token_idx[pos] = tok;
                a.gpu_plan->topk_slot[pos] = k_slot;
                a.gpu_plan->token_weight[pos] = rw;
                a.gpu_plan->gpu_slot_mask[i] = 1u;
            } else if (role == 2u) {
                uint32_t pos = exp_cursor[eid]++;
                a.mb_cpu_plan->token_idx[pos] = tok;
                a.mb_cpu_plan->topk_slot[pos] = k_slot;
                a.mb_cpu_plan->token_weight[pos] = rw;
                a.mb_cpu_plan->cpu_slot_mask[i] = 1u;
            }
        }

        a.gpu_plan->num_fetch = actual_q;
        a.gpu_plan->num_gpu_experts = gpu_task_cnt;
        a.gpu_plan->tokens = a.tokens;
        a.gpu_plan->layer = a.layer;

        a.mb_cpu_plan->layer = a.layer;
        a.mb_cpu_plan->tokens = a.tokens;
        a.mb_cpu_plan->num_cpu_experts = cpu_task_cnt;
        a.mb_cpu_plan->total_cpu_assigns = cpu_off;
        s_need_cpu = (cpu_task_cnt > 0u) ? 1u : 0u;
    }
    __syncthreads();

    // Copy input activations to host_mapped bridge only when CPU has work.
    if (s_need_cpu != 0u) {
        uint32_t total_u4 = (a.tokens * QWEN4_HIDDEN_SIZE) / 8u; // 8 bf16 = 16 B
        const uint4* src = reinterpret_cast<const uint4*>(a.x_in);
        uint4* dst = reinterpret_cast<uint4*>(a.mb_io_x);
        for (uint32_t i = tid; i < total_u4; i += 256u) {
            dst[i] = src[i];
        }
    }
    __syncthreads();

    if (tid == 0u) {
        *reinterpret_cast<volatile uint64_t*>(a.mb_cpu_done) = 0ULL;
        __threadfence_system();
        if (s_need_cpu == 0u) {
            *reinterpret_cast<volatile uint64_t*>(a.mb_cpu_done) = 1ULL;
        } else {
            uint64_t payload = (static_cast<uint64_t>(a.layer + 1u) << 32) | static_cast<uint64_t>(a.tokens);
            *reinterpret_cast<volatile uint64_t*>(a.mb_cpu_ready) = payload;
        }
    }
}

// Ring hardware DMA Copy Engine worker doorbell (`dma` topology only).
// Grid: (1, 1, 1), Block: (1, 1, 1).
__global__ void moe_trigger_dma(const Qwen4GpuMoePlan* gpu_plan, uint64_t* mb_dma_done, uint64_t* mb_dma_ready,
                                uint32_t layer) {
    uint32_t q = gpu_plan->num_fetch;
    *reinterpret_cast<volatile uint64_t*>(mb_dma_done) = 0ULL;
    __threadfence_system();
    if (q == 0u) {
        *reinterpret_cast<volatile uint64_t*>(mb_dma_done) = 1ULL;
    } else {
        uint64_t payload = (static_cast<uint64_t>(layer + 1u) << 32) | static_cast<uint64_t>(q);
        *reinterpret_cast<volatile uint64_t*>(mb_dma_ready) = payload;
    }
}

// UVA non-allocating PCIe gather of promoted experts from `host_pinned` into `vram_vmm` `expert_cache`.
// Grid: (64, 1, 1), Block: (256, 1, 1).
__global__ void moe_uva_gather_experts(const uint8_t* __restrict__ host_experts, uint8_t* __restrict__ expert_cache,
                                       const Qwen4GpuMoePlan* __restrict__ plan, uint32_t layer) {
    uint32_t q = plan->num_fetch;
    if (q == 0u) {
        return;
    }
    constexpr uint32_t kU4PerExpert = QWEN4_EXPERT_BYTES / 16u; // 110,592 uint4s
    uint32_t total_u4 = q * kU4PerExpert;
    uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t stride = gridDim.x * blockDim.x;
    uint64_t layer_base_gid = static_cast<uint64_t>(layer) * QWEN4_NUM_EXPERTS;

    for (uint32_t idx = tid; idx < total_u4; idx += stride) {
        uint32_t f_idx = idx / kU4PerExpert;
        uint32_t u4_off = idx % kU4PerExpert;
        uint32_t eid = plan->fetch_expert_id[f_idx];
        uint32_t slot = plan->fetch_cache_slot[f_idx];
        const uint4* src = reinterpret_cast<const uint4*>(host_experts + (layer_base_gid + eid) *
                                                                             static_cast<uint64_t>(QWEN4_EXPERT_BYTES));
        uint4* dst = reinterpret_cast<uint4*>(expert_cache +
                                              static_cast<uint64_t>(slot) * static_cast<uint64_t>(QWEN4_EXPERT_BYTES));
        uint4 v = ld_global_noalloc_u4(src + u4_off);
        st_global_wt_u4(dst + u4_off, v);
    }
}

// Persistent GPU NVFP4 Gate+Up+SiLU*Up over all GPU-assigned experts in `expert_cache`.
// Grid: (128, 1, 1), Block: (256, 1, 1) -> 8 warps; each work unit = (expert_task, assign, 32-row tile of 512).
__global__ void moe_gpu_nvfp4_gate_up(MoeGpuGateUpArgs a) {
    __shared__ float s_x[QWEN4_HIDDEN_SIZE];
    uint32_t num_exp = a.plan->num_gpu_experts;
    if (num_exp == 0u) {
        return;
    }

    uint32_t tid = threadIdx.x;
    uint32_t warp = tid >> 5u;
    uint32_t lane = tid & 31u;
    constexpr uint32_t kTilesPerAssign = QWEN4_MOE_INTER / 32u; // 16 tiles of 32 rows

    // Count total assignments across GPU tasks (small loop <= 256).
    uint32_t total_assigns = 0u;
    for (uint32_t t = 0u; t < num_exp; ++t) {
        total_assigns += a.plan->tasks[t].assign_cnt;
    }
    uint32_t total_units = total_assigns * kTilesPerAssign;
    const float* layer_s2 = a.moe_scale2_dev + static_cast<uint64_t>(a.layer) * QWEN4_NUM_EXPERTS * 3u;

    for (uint32_t unit = blockIdx.x; unit < total_units; unit += gridDim.x) {
        uint32_t assign_idx = unit / kTilesPerAssign;
        uint32_t tile = unit % kTilesPerAssign;
        uint32_t r_base = tile * 32u;

        // Locate owning expert task via linear scan (usually <= 8 tasks at decode).
        uint32_t task_idx = 0u;
        while (task_idx + 1u < num_exp &&
               assign_idx >= a.plan->tasks[task_idx].assign_off + a.plan->tasks[task_idx].assign_cnt) {
            task_idx += 1u;
        }
        const Qwen4GpuExpertTask tk = a.plan->tasks[task_idx];
        uint32_t tok = a.plan->token_idx[assign_idx];

        // Load x[tok, 0..2047] into shared memory once per block.
        const __nv_bfloat16* x_row = a.x_in + static_cast<uint64_t>(tok) * QWEN4_HIDDEN_SIZE;
#pragma unroll
        for (uint32_t i = 0u; i < 8u; ++i) {
            uint32_t d = tid + i * 256u;
            s_x[d] = __bfloat162float(x_row[d]);
        }
        __syncthreads();

        const uint8_t* exp_ptr =
            a.expert_cache + static_cast<uint64_t>(tk.cache_slot) * static_cast<uint64_t>(QWEN4_EXPERT_BYTES);
        const uint8_t* gate_w = exp_ptr + QWEN4_OFF_GATE_W;
        const uint8_t* gate_s = exp_ptr + QWEN4_OFF_GATE_S;
        const uint8_t* up_w = exp_ptr + QWEN4_OFF_UP_W;
        const uint8_t* up_s = exp_ptr + QWEN4_OFF_UP_S;
        float s2_g = layer_s2[static_cast<uint64_t>(tk.expert_id) * 3u + 0u];
        float s2_u = layer_s2[static_cast<uint64_t>(tk.expert_id) * 3u + 1u];

        // 4 iterations of 8 warps = 32 rows. Each lane processes 4 block-16 groups (64 K-elements).
        for (uint32_t iter = 0u; iter < 4u; ++iter) {
            uint32_t row = r_base + iter * 8u + warp;
            const uint64_t* gw64 = reinterpret_cast<const uint64_t*>(gate_w + static_cast<uint64_t>(row) * 1024u);
            const uint8_t* gs = gate_s + static_cast<uint64_t>(row) * 128u;
            const uint64_t* uw64 = reinterpret_cast<const uint64_t*>(up_w + static_cast<uint64_t>(row) * 1024u);
            const uint8_t* us = up_s + static_cast<uint64_t>(row) * 128u;

            float g_acc = 0.0f;
            float u_acc = 0.0f;
#pragma unroll
            for (uint32_t g_step = 0u; g_step < 4u; ++g_step) {
                uint32_t g = lane + g_step * 32u; // 0..127
                uint64_t gp = gw64[g];
                uint64_t up = uw64[g];
                float g_sc = fp8_e4m3_to_f32(gs[g]);
                float u_sc = fp8_e4m3_to_f32(us[g]);
                const float* xp = s_x + g * 16u;

                float g_blk = 0.0f;
                float u_blk = 0.0f;
#pragma unroll
                for (uint32_t b = 0u; b < 8u; ++b) {
                    uint32_t gb = static_cast<uint32_t>((gp >> (b * 8u)) & 0xFFu);
                    uint32_t ub = static_cast<uint32_t>((up >> (b * 8u)) & 0xFFu);
                    float x0 = xp[2u * b];
                    float x1 = xp[2u * b + 1u];
                    g_blk += kNvfp4LutDev[gb & 0x0Fu] * x0 + kNvfp4LutDev[(gb >> 4u) & 0x0Fu] * x1;
                    u_blk += kNvfp4LutDev[ub & 0x0Fu] * x0 + kNvfp4LutDev[(ub >> 4u) & 0x0Fu] * x1;
                }
                g_acc += g_blk * g_sc;
                u_acc += u_blk * u_sc;
            }
            g_acc = warp_reduce_sum(g_acc);
            u_acc = warp_reduce_sum(u_acc);
            if (lane == 0u) {
                float h_val = silu_dev(g_acc * s2_g) * (u_acc * s2_u);
                a.gpu_inter[static_cast<uint64_t>(assign_idx) * QWEN4_MOE_INTER + row] = __float2bfloat16(h_val);
            }
        }
        __syncthreads();
    }
}

// Persistent GPU NVFP4 Down projection weighted by routing weight into deterministic `gpu_slot_out[tok*8 + k, 2048]`.
// Grid: (128, 1, 1), Block: (256, 1, 1) -> 8 warps; each work unit = (assign, 128-row tile of 2048).
__global__ void moe_gpu_nvfp4_down(MoeGpuDownArgs a) {
    __shared__ float s_h[QWEN4_MOE_INTER];
    uint32_t num_exp = a.plan->num_gpu_experts;
    if (num_exp == 0u) {
        return;
    }

    uint32_t tid = threadIdx.x;
    uint32_t warp = tid >> 5u;
    uint32_t lane = tid & 31u;
    constexpr uint32_t kTilesPerAssign = QWEN4_HIDDEN_SIZE / 128u; // 16 tiles of 128 rows

    uint32_t total_assigns = 0u;
    for (uint32_t t = 0u; t < num_exp; ++t) {
        total_assigns += a.plan->tasks[t].assign_cnt;
    }
    uint32_t total_units = total_assigns * kTilesPerAssign;
    const float* layer_s2 = a.moe_scale2_dev + static_cast<uint64_t>(a.layer) * QWEN4_NUM_EXPERTS * 3u;

    for (uint32_t unit = blockIdx.x; unit < total_units; unit += gridDim.x) {
        uint32_t assign_idx = unit / kTilesPerAssign;
        uint32_t tile = unit % kTilesPerAssign;
        uint32_t r_base = tile * 128u;

        uint32_t task_idx = 0u;
        while (task_idx + 1u < num_exp &&
               assign_idx >= a.plan->tasks[task_idx].assign_off + a.plan->tasks[task_idx].assign_cnt) {
            task_idx += 1u;
        }
        const Qwen4GpuExpertTask tk = a.plan->tasks[task_idx];
        uint32_t tok = a.plan->token_idx[assign_idx];
        uint32_t k_slot = a.plan->topk_slot[assign_idx];
        float rw_scale = a.plan->token_weight[assign_idx] * layer_s2[static_cast<uint64_t>(tk.expert_id) * 3u + 2u];

        const __nv_bfloat16* h_row = a.gpu_inter + static_cast<uint64_t>(assign_idx) * QWEN4_MOE_INTER;
        s_h[tid] = __bfloat162float(h_row[tid]);
        s_h[tid + 256u] = __bfloat162float(h_row[tid + 256u]);
        __syncthreads();

        const uint8_t* exp_ptr =
            a.expert_cache + static_cast<uint64_t>(tk.cache_slot) * static_cast<uint64_t>(QWEN4_EXPERT_BYTES);
        const uint8_t* down_w = exp_ptr + QWEN4_OFF_DOWN_W;
        const uint8_t* down_s = exp_ptr + QWEN4_OFF_DOWN_S;
        float* dst = a.gpu_slot_out + (static_cast<uint64_t>(tok) * QWEN4_TOP_K + k_slot) * QWEN4_HIDDEN_SIZE;

        // K = 512 -> 32 block-16 groups -> EXACTLY 1 group per warp lane!
        for (uint32_t iter = 0u; iter < 16u; ++iter) {
            uint32_t row = r_base + iter * 8u + warp;
            const uint64_t* dw64 = reinterpret_cast<const uint64_t*>(down_w + static_cast<uint64_t>(row) * 256u);
            const uint8_t* ds = down_s + static_cast<uint64_t>(row) * 32u;

            uint64_t dp = dw64[lane];
            float d_sc = fp8_e4m3_to_f32(ds[lane]);
            const float* hp = s_h + lane * 16u;
            float blk = 0.0f;
#pragma unroll
            for (uint32_t b = 0u; b < 8u; ++b) {
                uint32_t db = static_cast<uint32_t>((dp >> (b * 8u)) & 0xFFu);
                blk += kNvfp4LutDev[db & 0x0Fu] * hp[2u * b] + kNvfp4LutDev[(db >> 4u) & 0x0Fu] * hp[2u * b + 1u];
            }
            float acc = warp_reduce_sum(blk * d_sc);
            if (lane == 0u) {
                dst[row] = acc * rw_scale;
            }
        }
        __syncthreads();
    }
}

// Deterministic combine of GPU routed experts (fixed k=0..7 order), CPU routed experts (`mb_io_y`),
// and sigmoid-gated shared expert output into `block_out [tokens, 2048]`.
// Grid: (tokens, 1, 1), Block: (256, 1, 1).
__global__ void moe_combine_shared(MoeCombineArgs a) {
    __shared__ float s_red[8];
    uint32_t t = blockIdx.x;
    uint32_t tid = threadIdx.x;
    if (t >= a.gpu_plan->tokens) {
        return;
    }

    const __nv_bfloat16* xr = a.x_in + static_cast<uint64_t>(t) * QWEN4_HIDDEN_SIZE;
    float dot = 0.0f;
#pragma unroll
    for (uint32_t i = 0u; i < 8u; ++i) {
        uint32_t d = tid + i * 256u;
        dot += __bfloat162float(xr[d]) * __bfloat162float(a.shared_gw[d]);
    }
    float sg = sigmoid_dev(block_reduce_sum_256(dot, s_red));

    uint32_t has_cpu = (a.cpu_plan->num_cpu_experts > 0u) ? 1u : 0u;
    const uint8_t* gpu_mask = a.gpu_plan->gpu_slot_mask + static_cast<uint64_t>(t) * QWEN4_TOP_K;
    const float* cpu_y = a.mb_io_y + static_cast<uint64_t>(t) * QWEN4_HIDDEN_SIZE;
    const __nv_bfloat16* sh_row = a.shared_out + static_cast<uint64_t>(t) * QWEN4_HIDDEN_SIZE;
    __nv_bfloat16* dst = a.block_out + static_cast<uint64_t>(t) * QWEN4_HIDDEN_SIZE;

#pragma unroll
    for (uint32_t i = 0u; i < 8u; ++i) {
        uint32_t d = tid + i * 256u;
        float acc = 0.0f;
#pragma unroll
        for (uint32_t k = 0u; k < QWEN4_TOP_K; ++k) {
            if (gpu_mask[k] != 0u) {
                acc += a.gpu_slot_out[(static_cast<uint64_t>(t) * QWEN4_TOP_K + k) * QWEN4_HIDDEN_SIZE + d];
            }
        }
        if (has_cpu != 0u) {
            acc += cpu_y[d];
        }
        acc += sg * __bfloat162float(sh_row[d]);
        dst[d] = __float2bfloat16(acc);
    }
}

} // extern "C"
