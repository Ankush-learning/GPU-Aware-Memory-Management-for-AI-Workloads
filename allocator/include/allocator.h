#pragma once

#include "cuda_runtime_loader.h"
#include "memory_pool.h"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_map>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct GpuAwareConfigC {
    uint64_t alignment;
    uint64_t min_split_bytes;
    uint64_t max_split_size;
    uint64_t small_alloc_threshold;
    uint64_t small_slab_bytes;
    uint64_t large_slab_bytes;
    uint64_t large_alloc_granularity;
    double memory_fraction;
    int32_t enable_stream_safety;
} GpuAwareConfigC;

typedef struct GpuAwareStatsC {
    int32_t device_id;
    uint64_t reserved_bytes;
    uint64_t allocated_bytes;
    uint64_t requested_bytes;
    uint64_t free_bytes;
    uint64_t pending_free_bytes;
    uint64_t largest_free_block_bytes;
    uint64_t free_block_count;
    uint64_t allocated_block_count;
    uint64_t pending_free_block_count;
    uint64_t internal_fragmentation_bytes;
    double internal_fragmentation_ratio;
    double external_fragmentation_ratio;
    double pool_utilization_ratio;
    uint64_t peak_allocated_bytes;
    uint64_t peak_reserved_bytes;
    uint64_t total_alloc_requests;
    uint64_t cache_hits;
    uint64_t cache_misses;
    uint64_t total_frees;
    uint64_t double_free_errors;
    uint64_t invalid_free_errors;
    uint64_t split_count;
    uint64_t coalesce_count;
    uint64_t segment_count;
    uint64_t cuda_malloc_calls;
    uint64_t cuda_free_calls;
    uint64_t cuda_malloc_bytes;
    uint64_t oom_events;
    uint64_t oom_recoveries;
    uint64_t deferred_free_events;
    uint64_t completed_free_events;
    uint64_t cross_stream_syncs;
    uint64_t cuda_errors;
    uint64_t physical_vram_free_bytes;
    uint64_t physical_vram_total_bytes;
} GpuAwareStatsC;

// PyTorch CUDAPluggableAllocator ABI (Proposed C: GPU-Aware Allocator)
GPU_AWARE_API void* gpu_aware_alloc(std::size_t size, int device, void* stream);
GPU_AWARE_API void gpu_aware_free(void* ptr, std::size_t size, int device, void* stream);

// Baseline A: Naive direct cudaMalloc / cudaFree (no pooling/caching)
GPU_AWARE_API void* gpu_aware_naive_alloc(std::size_t size, int device, void* stream);
GPU_AWARE_API void gpu_aware_naive_free(void* ptr, std::size_t size, int device, void* stream);
GPU_AWARE_API void gpu_aware_naive_get_counts(
    uint64_t* allocs,
    uint64_t* frees,
    uint64_t* bytes_allocd,
    uint64_t* oom_errors
);
GPU_AWARE_API void gpu_aware_naive_get_mem_stats(
    uint64_t* live_bytes,
    uint64_t* peak_bytes
);
GPU_AWARE_API void gpu_aware_naive_reset_counts();

// Lifecycle, configuration, stream hooks & stats C-API
GPU_AWARE_API int gpu_aware_init(const char* cudart_path);
GPU_AWARE_API int gpu_aware_configure(const GpuAwareConfigC* config);
GPU_AWARE_API void gpu_aware_record_stream(void* ptr, int device, void* stream);
GPU_AWARE_API void gpu_aware_empty_cache(int device);
GPU_AWARE_API int gpu_aware_get_stats(int device, GpuAwareStatsC* out_stats);
GPU_AWARE_API void gpu_aware_reset_stats(int device);
GPU_AWARE_API int gpu_aware_validate_invariants(int device);
GPU_AWARE_API void gpu_aware_shutdown();
GPU_AWARE_API const char* gpu_aware_last_error();

typedef struct GpuAwarePredictorWeightsC {
    int32_t enabled;
    double bias;
    double w_alloc_mb;
    double w_delta_alloc_mb;
    double w_alloc_rate_kops;
    double w_mean_req_mb;
    double w_free_ratio;
    double reclaim_threshold_mb;
    double min_free_ratio_to_reclaim;
    uint32_t sample_interval_ops;
    uint32_t model_version;
} GpuAwarePredictorWeightsC;

GPU_AWARE_API int gpu_aware_set_predictor_weights(const GpuAwarePredictorWeightsC* weights);
GPU_AWARE_API void gpu_aware_enable_trace(int enable);
GPU_AWARE_API int gpu_aware_get_trace_json(int device, char* buf, int buf_len);
GPU_AWARE_API int gpu_aware_get_blocks_json(int device, char* buf, int buf_len);
GPU_AWARE_API void gpu_aware_get_predictor_stats(
    int device,
    uint64_t* predictions_made,
    uint64_t* preemptive_reclaims,
    uint64_t* bytes_reclaimed,
    double* last_predicted_mb
);

#ifdef __cplusplus
}
#endif

namespace gpu_aware {

class GpuAwareAllocator {
public:
    static GpuAwareAllocator& instance();

    bool initialize(const char* cudart_path = nullptr);
    bool configure(const MemoryPoolConfig& config);

    void* allocate(std::size_t size, int device, cudaStream_t stream);
    FreeStatus deallocate(void* ptr, std::size_t size, int device, cudaStream_t stream);
    void record_stream(void* ptr, int device, cudaStream_t stream);
    void empty_cache(int device);

    bool get_stats(int device, DevicePoolStats* out_stats, bool query_physical_vram = true);
    void reset_stats(int device);
    bool validate_invariants(int device, std::string* error_out = nullptr);
    void shutdown();

    void set_predictor_weights(const PredictorWeights& w);
    void set_trace_enabled(bool enabled);
    std::string export_trace_json(int device);
    std::string export_blocks_json(int device);
    void get_predictor_stats(
        int device,
        uint64_t* predictions_made,
        uint64_t* preemptive_reclaims,
        uint64_t* bytes_reclaimed,
        double* last_predicted_mb
    );

    const MemoryPoolConfig& config() const noexcept { return config_; }

private:
    GpuAwareAllocator() = default;
    ~GpuAwareAllocator() = default;

    DeviceMemoryPool* get_or_create_pool(int device);
    DeviceMemoryPool* find_pool(int device);

    std::mutex mutex_;
    MemoryPoolConfig config_{};
    PredictorWeights predictor_weights_{};
    bool trace_enabled_ = false;
    std::unordered_map<int, std::unique_ptr<DeviceMemoryPool>> pools_;
};

} // namespace gpu_aware
