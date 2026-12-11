#include <stdint.h>

extern "C" {

// Packed launch struct for `embed_step` (exercises `update_node` via `max_ctx` and VMM `state_capacity`).
struct EmbedArgs {
    const int64_t* token_ids;
    const int32_t* position;
    const uint64_t* expert_cap;
    uint64_t* expert_cache;
    float* x_buf;
    uint32_t rows;
    uint32_t dim;
    uint32_t max_ctx;
    uint32_t pad;
};

// Packed launch struct for `publish_layer` (1-block GPU->CPU doorbell publisher).
struct PublishArgs {
    const float* x_buf;
    float* gpu_out;
    float* mb_io_x;
    uint64_t* mb_done;
    uint64_t* mb_ready;
    uint32_t layer;
    uint32_t rows;
    uint32_t dim;
    uint32_t frac_q16;
};

__global__ void init_ram_weights(float* ram_w, uint32_t num_layers, uint32_t dim) {
    uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t total = num_layers * dim;
    if (idx < total) {
        uint32_t layer = idx / dim;
        uint32_t col = idx % dim;
        ram_w[idx] = static_cast<float>(layer + 1u) * 0.5f + static_cast<float>(col % 7u) * 0.125f;
    }
}

__global__ void embed_step(EmbedArgs a) {
    uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx == 0u) {
        // Verify VMM byte_pool pointer and live state_capacity buffer are readable and writable.
        a.expert_cache[0] = a.expert_cap[0];
    }
    uint32_t total = a.rows * a.dim;
    if (idx < total) {
        uint32_t row = idx / a.dim;
        uint32_t col = idx % a.dim;
        int64_t tok = a.token_ids[row];
        int32_t pos = a.position[row];
        a.x_buf[idx] = static_cast<float>(tok + static_cast<int64_t>(pos)) * 0.01f + static_cast<float>(col) * 0.001f +
                       static_cast<float>(a.max_ctx) * 0.0001f;
    }
}

__global__ void publish_layer(PublishArgs a) {
    // Runs as a single block so __syncthreads() ensures all payload writes land
    // before __threadfence_system() and the doorbell store.
    uint32_t total = a.rows * a.dim;
    float gpu_scale = 1.0f + 0.25f * static_cast<float>(a.layer + 1u);
    for (uint32_t i = threadIdx.x; i < total; i += blockDim.x) {
        float v = a.x_buf[i];
        a.gpu_out[i] = v * gpu_scale;
        a.mb_io_x[i] = v;
    }
    __syncthreads();
    if (threadIdx.x == 0u) {
        // Reset completion flag before publishing doorbell, ordered by a system-scope fence.
        *reinterpret_cast<volatile uint64_t*>(a.mb_done) = 0ULL;
        __threadfence_system();
        if (total == 0u) {
            // Empty-work bypass path (`bypass_signals: ["mb.done"]`).
            *reinterpret_cast<volatile uint64_t*>(a.mb_done) = 1ULL;
        } else {
            // Pack (layer + 1) in [63:48], rows in [47:32], dim in [31:0] (strictly non-zero).
            uint64_t payload = (static_cast<uint64_t>(a.layer + 1u) << 48) |
                               ((static_cast<uint64_t>(a.rows) & 0xFFFFULL) << 32) | static_cast<uint64_t>(a.dim);
            *reinterpret_cast<volatile uint64_t*>(a.mb_ready) = payload;
        }
    }
}

// Runs concurrently on side lane 1 while the CPU worker computes its routed slice.
__global__ void shared_branch(const float* x_buf, float* shared_out, uint32_t layer, uint32_t rows, uint32_t dim) {
    uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t total = rows * dim;
    if (idx < total) {
        shared_out[idx] = x_buf[idx] * 0.5f + static_cast<float>(layer + 1u);
    }
}

// Combines GPU branch, CPU branch (`mb_io_y`), and side-lane shared branch into `x_out`.
__global__ void combine_layer(const float* gpu_out, const float* mb_io_y, const float* shared_out, float* x_out,
                              uint32_t rows, uint32_t dim) {
    uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t total = rows * dim;
    if (idx < total) {
        x_out[idx] = gpu_out[idx] + mb_io_y[idx] + shared_out[idx];
    }
}

__global__ void copy_output(const float* x_buf, float* out_logits, uint32_t rows, uint32_t dim) {
    uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t total = rows * dim;
    if (idx < total) {
        out_logits[idx] = x_buf[idx];
    }
}

} // extern "C"
