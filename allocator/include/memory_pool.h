#pragma once

#include "block_manager.h"
#include "cuda_runtime_loader.h"
#include "predictor.h"

#include <cstddef>
#include <cstdint>
#include <deque>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

namespace gpu_aware {

struct MemoryPoolConfig {
    BlockManagerConfig block_config{};
    std::size_t small_alloc_threshold = 1 * 1024 * 1024;    // 1 MiB
    std::size_t small_slab_bytes = 2 * 1024 * 1024;         // 2 MiB
    std::size_t large_slab_bytes = 20 * 1024 * 1024;        // 20 MiB
    std::size_t large_alloc_granularity = 2 * 1024 * 1024;  // 2 MiB
    double memory_fraction = 1.0;                           // (0.0, 1.0] of dynamic VRAM
    bool enable_stream_safety = true;
};

struct DevicePoolStats {
    BlockManagerStats core;
    int device_id = 0;
    uint64_t cuda_malloc_calls = 0;
    uint64_t cuda_free_calls = 0;
    uint64_t cuda_malloc_bytes = 0;
    uint64_t oom_events = 0;
    uint64_t oom_recoveries = 0;
    uint64_t deferred_free_events = 0;
    uint64_t completed_free_events = 0;
    uint64_t cross_stream_syncs = 0;
    uint64_t cuda_errors = 0;
    std::size_t physical_vram_free_bytes = 0;
    std::size_t physical_vram_total_bytes = 0;
};

/**
 * Thread-safe, stream-aware per-device GPU memory pool backed by real CUDA
 * Runtime allocations (via CudaRuntime) and BlockManager splitting/coalescing.
 */
class DeviceMemoryPool {
public:
    explicit DeviceMemoryPool(int device_id, const MemoryPoolConfig& config = MemoryPoolConfig{});
    ~DeviceMemoryPool();

    DeviceMemoryPool(const DeviceMemoryPool&) = delete;
    DeviceMemoryPool& operator=(const DeviceMemoryPool&) = delete;

    void* allocate(std::size_t requested_bytes, cudaStream_t stream);
    FreeStatus deallocate(void* ptr, std::size_t size, cudaStream_t stream);
    void record_stream(void* ptr, cudaStream_t stream);
    void process_pending_events();
    void empty_cache();

    DevicePoolStats get_stats(bool query_physical_vram = true);
    void reset_counters();
    bool validate_invariants(std::string* error_out = nullptr);

    int device_id() const noexcept { return device_id_; }
    const MemoryPoolConfig& config() const noexcept { return config_; }

    void set_predictor_weights(const PredictorWeights& w);
    void set_trace_enabled(bool enabled);
    std::string export_trace_json();
    std::string export_blocks_json();
    void predictor_stats(
        uint64_t* predictions_made,
        uint64_t* preemptive_reclaims,
        uint64_t* bytes_reclaimed,
        double* last_predicted_mb
    );

private:
    struct PendingFreeEntry {
        void* ptr = nullptr;
        std::vector<cudaEvent_t> events;
    };

    std::size_t compute_slab_size(std::size_t aligned_bytes) const noexcept;
    bool within_memory_fraction_locked(std::size_t additional_bytes);
    bool allocate_new_segment_locked(std::size_t slab_size);
    std::size_t reclaim_free_segments_locked();

    void process_events_locked();
    void drain_all_pending_events_locked();
    cudaEvent_t acquire_event_locked();
    void recycle_event_locked(cudaEvent_t ev);

    int device_id_ = 0;
    MemoryPoolConfig config_;
    BlockManager block_manager_;
    PredictorEngine predictor_;
    std::mutex mutex_;

    std::unordered_map<uint64_t, void*> segment_ptrs_;
    std::unordered_map<void*, std::vector<cudaStream_t>> recorded_streams_;
    std::deque<PendingFreeEntry> pending_frees_;
    std::vector<cudaEvent_t> event_pool_;

    uint64_t cuda_malloc_calls_ = 0;
    uint64_t cuda_free_calls_ = 0;
    uint64_t cuda_malloc_bytes_ = 0;
    uint64_t oom_events_ = 0;
    uint64_t oom_recoveries_ = 0;
    uint64_t deferred_free_events_ = 0;
    uint64_t completed_free_events_ = 0;
    uint64_t cross_stream_syncs_ = 0;
    uint64_t cuda_errors_ = 0;
};

} // namespace gpu_aware
