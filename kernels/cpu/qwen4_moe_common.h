#ifndef QWEN4_MOE_COMMON_H
#define QWEN4_MOE_COMMON_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

// Qwen4-35B-A3B-NVFP4 architectural constants (text-only language model).
#define QWEN4_HIDDEN_SIZE 2048u
#define QWEN4_HC_COUNT 4u
#define QWEN4_HC_HIDDEN (QWEN4_HIDDEN_SIZE * QWEN4_HC_COUNT) // 8192
#define QWEN4_HC_LOWRANK 256u
#define QWEN4_MOE_INTER 512u
#define QWEN4_SHARED_INTER 512u
#define QWEN4_NUM_EXPERTS 256u
#define QWEN4_TOP_K 8u
#define QWEN4_MAX_TOKENS 2048u
#define QWEN4_MAX_ASSIGN (QWEN4_MAX_TOKENS * QWEN4_TOP_K) // 16384
#define QWEN4_VOCAB_SIZE 248320u
#define QWEN4_EOS_TOKEN_ID 248044LL

// Single-copy NVFP4 expert layout:
//   - Host RAM (`ram.moe_weights`, U8):       [gate_w (512 KiB), up_w (512 KiB), down_w (512 KiB)] = 1,572,864 B
//   - Host RAM (`ram.moe_scales`, FP8 E4M3):  [gate_s (64 KiB),  up_s (64 KiB),  down_s (64 KiB)]  =   196,608 B
//   - VRAM cache (`expert_cache`, byte_pool): weights block [0..1,572,864) followed by scales block
//   [1,572,864..1,769,472)
//     gate_proj.weight       [512, 1024]  U8        = 524,288 B  (cache offset 0,         w_off 0)
//     up_proj.weight         [512, 1024]  U8        = 524,288 B  (cache offset 524,288,   w_off 524,288)
//     down_proj.weight       [2048, 256]  U8        = 524,288 B  (cache offset 1,048,576, w_off 1,048,576)
//     gate_proj.weight_scale [512, 128]   FP8 E4M3  =  65,536 B  (cache offset 1,572,864, s_off 0)
//     up_proj.weight_scale   [512, 128]   FP8 E4M3  =  65,536 B  (cache offset 1,638,400, s_off 65,536)
//     down_proj.weight_scale [2048, 32]   FP8 E4M3  =  65,536 B  (cache offset 1,703,936, s_off 131,072)
// Total = 1,769,472 B (1,728 KiB), 64 KiB aligned.
#define QWEN4_EXPERT_W_BYTES 1572864u
#define QWEN4_EXPERT_S_BYTES 196608u
#define QWEN4_OFF_GATE_W 0u
#define QWEN4_OFF_UP_W 524288u
#define QWEN4_OFF_DOWN_W 1048576u
#define QWEN4_OFF_GATE_S 1572864u
#define QWEN4_OFF_UP_S 1638400u
#define QWEN4_OFF_DOWN_S 1703936u
#define QWEN4_SOFF_GATE_S 0u
#define QWEN4_SOFF_UP_S 65536u
#define QWEN4_SOFF_DOWN_S 131072u
#define QWEN4_EXPERT_BYTES 1769472u

// Per-expert task descriptor inside host_mapped CPU MoE plan.
typedef struct Qwen4CpuExpertTask {
    uint32_t expert_id;  // 0..255
    uint32_t assign_off; // starting index into token_idx / topk_slot / token_weight
    uint32_t assign_cnt; // number of tokens routed to this expert (>= 1)
    uint32_t pad;
} Qwen4CpuExpertTask;

// Host-mapped plan written by GPU `moe_plan_and_publish` and read by `kern_cpu_qwen4_moe_nvfp4`.
// Total size = 16 + 256*16 + 16384*4*3 + 16384 + 48 = 217,152 bytes (64B aligned).
typedef struct Qwen4CpuMoePlan {
    uint32_t layer;
    uint32_t tokens;
    uint32_t num_cpu_experts;
    uint32_t total_cpu_assigns;
    Qwen4CpuExpertTask tasks[QWEN4_NUM_EXPERTS];
    uint32_t token_idx[QWEN4_MAX_ASSIGN];
    uint32_t topk_slot[QWEN4_MAX_ASSIGN];
    float token_weight[QWEN4_MAX_ASSIGN];
    uint8_t cpu_slot_mask[QWEN4_MAX_ASSIGN]; // 1 if (tok * 8 + slot) is owned by CPU
    uint8_t pad_tail[48];
} Qwen4CpuMoePlan;

// Per-expert task descriptor for GPU NVFP4 MoE execution (vram_static).
typedef struct Qwen4GpuExpertTask {
    uint32_t expert_id;  // 0..255
    uint32_t cache_slot; // 0..live_slots-1 in expert_cache byte_pool
    uint32_t assign_off; // starting index into token_idx / topk_slot / token_weight
    uint32_t assign_cnt; // number of tokens routed to this expert (>= 1)
} Qwen4GpuExpertTask;

// Device-side plan written by GPU `moe_plan_and_publish` and consumed by GPU gather/MoE/combine.
// Total size = 16 + 256*4*2 + 256*16 + 16384*12 + 16384 + 48 = 219,200 bytes (64B aligned).
typedef struct Qwen4GpuMoePlan {
    uint32_t num_fetch;
    uint32_t num_gpu_experts;
    uint32_t tokens;
    uint32_t layer;
    uint32_t fetch_expert_id[QWEN4_NUM_EXPERTS];
    uint32_t fetch_cache_slot[QWEN4_NUM_EXPERTS];
    Qwen4GpuExpertTask tasks[QWEN4_NUM_EXPERTS];
    uint32_t token_idx[QWEN4_MAX_ASSIGN];
    uint32_t topk_slot[QWEN4_MAX_ASSIGN];
    float token_weight[QWEN4_MAX_ASSIGN];
    uint8_t gpu_slot_mask[QWEN4_MAX_ASSIGN]; // 1 if (tok * 8 + slot) is owned by GPU
    uint8_t pad_tail[48];
} Qwen4GpuMoePlan;

// Packed 72-byte C-ABI arguments for `kern_cpu_qwen4_moe_nvfp4`.
typedef struct Qwen4CpuMoeArgs {
    const uint8_t* moe_weights; // host_pinned [NUM_LAYERS, 256, 1572864] U8
    const uint8_t* moe_scales;  // host_pinned [NUM_LAYERS, 256, 196608] FP8 E4M3
    const float* moe_scale2;    // host_pinned [NUM_LAYERS, 256, 3] (gate, up, down)
    const void* cpu_plan;       // host_mapped Qwen4CpuMoePlan
    const uint16_t* io_x;       // host_mapped [tokens, 2048] BF16
    float* cpu_inter;           // host_pinned [QWEN4_MAX_ASSIGN, 512] FP32
    float* cpu_slot_out;        // host_pinned [QWEN4_MAX_ASSIGN, 2048] FP32
    float* io_y;                // host_mapped [tokens, 2048] FP32
    uint64_t watch_value;       // doorbell payload
} Qwen4CpuMoeArgs;

#if defined(__STDC_VERSION__) && __STDC_VERSION__ >= 201112L
_Static_assert(sizeof(Qwen4CpuExpertTask) == 16u, "Qwen4CpuExpertTask size mismatch");
_Static_assert(sizeof(Qwen4CpuMoePlan) == 217152u, "Qwen4CpuMoePlan size mismatch");
_Static_assert(sizeof(Qwen4GpuExpertTask) == 16u, "Qwen4GpuExpertTask size mismatch");
_Static_assert(sizeof(Qwen4GpuMoePlan) == 219200u, "Qwen4GpuMoePlan size mismatch");
_Static_assert(sizeof(Qwen4CpuMoeArgs) == 72u, "Qwen4CpuMoeArgs size mismatch");
#elif defined(__cplusplus) && __cplusplus >= 201103L
static_assert(sizeof(Qwen4CpuExpertTask) == 16u, "Qwen4CpuExpertTask size mismatch");
static_assert(sizeof(Qwen4CpuMoePlan) == 217152u, "Qwen4CpuMoePlan size mismatch");
static_assert(sizeof(Qwen4GpuExpertTask) == 16u, "Qwen4GpuExpertTask size mismatch");
static_assert(sizeof(Qwen4GpuMoePlan) == 219200u, "Qwen4GpuMoePlan size mismatch");
static_assert(sizeof(Qwen4CpuMoeArgs) == 72u, "Qwen4CpuMoeArgs size mismatch");
#endif

#ifdef __cplusplus
}
#endif

#endif // QWEN4_MOE_COMMON_H
