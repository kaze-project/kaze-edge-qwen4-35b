#include <kern_edge_cpu_abi.h>
#include <stddef.h>
#include <stdint.h>

typedef struct ExampleCpuArgs {
    const float* ram_w;
    const float* io_x;
    float* io_y;
    uint64_t watch_value;
    uint32_t frac_q16;
    uint32_t pad;
} ExampleCpuArgs;

typedef struct ExampleStealCtx {
    const float* w_row;
    const float* io_x;
    float* io_y;
    uint32_t layer;
    uint32_t dim;
    uint32_t total_elems;
    uint32_t chunk_elems;
    const KernCpuCtx* cpu_ctx;
} ExampleStealCtx;

static void example_steal_task(uint32_t worker_idx, uint32_t chunk_id, void* user_ctx) {
    const ExampleStealCtx* s = (const ExampleStealCtx*)user_ctx;
    uint32_t start = chunk_id * s->chunk_elems;
    if (start >= s->total_elems) {
        return;
    }
    uint32_t end = start + s->chunk_elems;
    if (end > s->total_elems) {
        end = s->total_elems;
    }

    uint32_t count = end - start;
    float bias = (float)(s->layer + 1u) * 0.25f;

    size_t scratch_bytes = 0;
    float* scratch = NULL;
    if (s->cpu_ctx->thread_scratch != NULL) {
        scratch = (float*)s->cpu_ctx->thread_scratch(s->cpu_ctx->pool_handle, worker_idx, &scratch_bytes);
    }

    if (scratch != NULL && (((uintptr_t)scratch & 63u) == 0u) && scratch_bytes >= (size_t)count * sizeof(float)) {
        for (uint32_t i = 0; i < count; ++i) {
            uint32_t idx = start + i;
            uint32_t col = idx % s->dim;
            scratch[i] = s->io_x[idx] * s->w_row[col] + bias;
        }
        for (uint32_t i = 0; i < count; ++i) {
            s->io_y[start + i] = scratch[i];
        }
    } else {
        for (uint32_t idx = start; idx < end; ++idx) {
            uint32_t col = idx % s->dim;
            s->io_y[idx] = s->io_x[idx] * s->w_row[col] + bias;
        }
    }
}

uint32_t kern_edge_cpu_abi_version(void) {
    return KERN_EDGE_CPU_ABI_VERSION;
}

int32_t kern_cpu_example_op(const uint8_t* args_pack, uint32_t args_size, const KernCpuCtx* ctx) {
    if (args_pack == NULL || ctx == NULL) {
        return -1;
    }
    if (ctx->abi_version != KERN_EDGE_CPU_ABI_VERSION || ctx->struct_size < sizeof(KernCpuCtx)) {
        return -2;
    }
    if (args_size < sizeof(ExampleCpuArgs)) {
        return -3;
    }
    if (ctx->parallel_steal == NULL) {
        return -4;
    }

    const ExampleCpuArgs* a = (const ExampleCpuArgs*)args_pack;
    if (a->watch_value != ctx->watch_value) {
        return -5;
    }

    uint32_t layer_plus_1 = (uint32_t)(ctx->watch_value >> 48);
    uint32_t rows = (uint32_t)((ctx->watch_value >> 32) & 0xFFFFu);
    uint32_t dim = (uint32_t)(ctx->watch_value & 0xFFFFFFFFu);
    if (layer_plus_1 == 0u || rows == 0u || dim == 0u) {
        return -6;
    }

    uint64_t total_u64 = (uint64_t)rows * (uint64_t)dim;
    if (total_u64 > 0xFFFFFFFFULL) {
        return -7;
    }
    uint32_t total_elems = (uint32_t)total_u64;
    uint32_t layer = layer_plus_1 - 1u;
    uint32_t chunk_elems = 32u;
    uint32_t total_chunks = (total_elems + chunk_elems - 1u) / chunk_elems;

    ExampleStealCtx s;
    s.w_row = a->ram_w + (size_t)layer * (size_t)dim;
    s.io_x = a->io_x;
    s.io_y = a->io_y;
    s.layer = layer;
    s.dim = dim;
    s.total_elems = total_elems;
    s.chunk_elems = chunk_elems;
    s.cpu_ctx = ctx;

    ctx->parallel_steal(ctx->pool_handle, total_chunks, example_steal_task, &s);
    return 0;
}
