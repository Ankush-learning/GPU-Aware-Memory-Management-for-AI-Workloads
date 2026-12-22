#include "allocator.h"

#include <atomic>
#include <cstring>

namespace gpu_aware {

namespace {

thread_local std::string g_last_error;

std::atomic<uint64_t> g_naive_allocs{0};
std::atomic<uint64_t> g_naive_frees{0};
std::atomic<uint64_t> g_naive_bytes{0};
std::atomic<uint64_t> g_naive_oom_errors{0};
std::atomic<uint64_t> g_naive_live_bytes{0};
std::atomic<uint64_t> g_naive_peak_bytes{0};

void set_last_error(const std::string& msg) {
    g_last_error = msg;
}

class NaiveDeviceGuard {
public:
    explicit NaiveDeviceGuard(int device) {
        auto& rt = CudaRuntime::instance();
        if (!rt.is_available()) return;
        int cur = -1;
        if (rt.get_device(&cur) == kCudaSuccess && cur != device) {
            if (rt.set_device(device) == kCudaSuccess) {
                prev_ = cur;
                switched_ = true;
            }
        }
    }
    ~NaiveDeviceGuard() {
        if (switched_) {
            auto& rt = CudaRuntime::instance();
            if (rt.is_available()) {
                rt.set_device(prev_);
            }
        }
    }
private:
    int prev_ = 0;
    bool switched_ = false;
};

} // namespace

GpuAwareAllocator& GpuAwareAllocator::instance() {
    static GpuAwareAllocator inst;
    return inst;
}

bool GpuAwareAllocator::initialize(const char* cudart_path) {
    auto& rt = CudaRuntime::instance();
    if (!rt.initialize(cudart_path)) {
        set_last_error(rt.last_error());
        return false;
    }
    g_last_error.clear();
    return true;
}

bool GpuAwareAllocator::configure(const MemoryPoolConfig& config) {
    try {
        SizeBuckets validate_buckets(config.block_config.bucket_config);
        (void)validate_buckets;
        if (config.memory_fraction <= 0.0 || config.memory_fraction > 1.0) {
            throw std::invalid_argument("memory_fraction must be in (0.0, 1.0]");
        }
    } catch (const std::exception& ex) {
        set_last_error(ex.what());
        return false;
    }

    std::lock_guard<std::mutex> lock(mutex_);
    for (const auto& kv : pools_) {
        DevicePoolStats s = kv.second->get_stats(/*query_physical_vram=*/false);
        if (s.core.fragmentation.allocated_block_count > 0 ||
            s.core.fragmentation.pending_free_block_count > 0) {
            set_last_error("Cannot reconfigure GpuAwareAllocator while allocations are active");
            return false;
        }
    }
    pools_.clear();
    config_ = config;
    g_last_error.clear();
    return true;
}

DeviceMemoryPool* GpuAwareAllocator::get_or_create_pool(int device) {
    std::lock_guard<std::mutex> lock(mutex_);
    auto it = pools_.find(device);
    if (it != pools_.end()) {
        return it->second.get();
    }
    auto pool = std::make_unique<DeviceMemoryPool>(device, config_);
    pool->set_predictor_weights(predictor_weights_);
    pool->set_trace_enabled(trace_enabled_);
    DeviceMemoryPool* raw = pool.get();
    pools_.emplace(device, std::move(pool));
    return raw;
}

DeviceMemoryPool* GpuAwareAllocator::find_pool(int device) {
    std::lock_guard<std::mutex> lock(mutex_);
    auto it = pools_.find(device);
    return (it != pools_.end()) ? it->second.get() : nullptr;
}

void* GpuAwareAllocator::allocate(std::size_t size, int device, cudaStream_t stream) {
    if (size == 0) {
        return nullptr;
    }
    if (!CudaRuntime::instance().is_available() && !initialize(nullptr)) {
        return nullptr;
    }
    if (device < 0) {
        int cur = 0;
        if (CudaRuntime::instance().get_device(&cur) == kCudaSuccess) {
            device = cur;
        } else {
            device = 0;
        }
    }
    DeviceMemoryPool* pool = get_or_create_pool(device);
    return pool->allocate(size, stream);
}

FreeStatus GpuAwareAllocator::deallocate(void* ptr, std::size_t size, int device, cudaStream_t stream) {
    if (ptr == nullptr) {
        return FreeStatus::kNullPointer;
    }
    DeviceMemoryPool* pool = find_pool(device);
    if (pool == nullptr) {
        set_last_error("No memory pool initialized for specified CUDA device");
        return FreeStatus::kInvalidPointer;
    }
    return pool->deallocate(ptr, size, stream);
}

void GpuAwareAllocator::record_stream(void* ptr, int device, cudaStream_t stream) {
    DeviceMemoryPool* pool = find_pool(device);
    if (pool != nullptr) {
        pool->record_stream(ptr, stream);
    }
}

void GpuAwareAllocator::empty_cache(int device) {
    if (device < 0) {
        std::vector<DeviceMemoryPool*> all;
        {
            std::lock_guard<std::mutex> lock(mutex_);
            for (const auto& kv : pools_) {
                all.push_back(kv.second.get());
            }
        }
        for (DeviceMemoryPool* p : all) {
            p->empty_cache();
        }
        return;
    }
    DeviceMemoryPool* pool = find_pool(device);
    if (pool != nullptr) {
        pool->empty_cache();
    }
}

bool GpuAwareAllocator::get_stats(int device, DevicePoolStats* out_stats, bool query_physical_vram) {
    if (out_stats == nullptr) {
        return false;
    }
    DeviceMemoryPool* pool = find_pool(device);
    if (pool == nullptr) {
        *out_stats = DevicePoolStats{};
        out_stats->device_id = device;
        if (query_physical_vram && CudaRuntime::instance().is_available()) {
            NaiveDeviceGuard guard(device);
            std::size_t free_b = 0;
            std::size_t total_b = 0;
            if (CudaRuntime::instance().mem_get_info(&free_b, &total_b) == kCudaSuccess) {
                out_stats->physical_vram_free_bytes = free_b;
                out_stats->physical_vram_total_bytes = total_b;
            }
        }
        return true;
    }
    *out_stats = pool->get_stats(query_physical_vram);
    return true;
}

void GpuAwareAllocator::reset_stats(int device) {
    DeviceMemoryPool* pool = find_pool(device);
    if (pool != nullptr) {
        pool->reset_counters();
    }
}

bool GpuAwareAllocator::validate_invariants(int device, std::string* error_out) {
    DeviceMemoryPool* pool = find_pool(device);
    if (pool == nullptr) {
        return true;
    }
    return pool->validate_invariants(error_out);
}

void GpuAwareAllocator::shutdown() {
    std::lock_guard<std::mutex> lock(mutex_);
    pools_.clear();
}

void GpuAwareAllocator::set_predictor_weights(const PredictorWeights& w) {
    std::lock_guard<std::mutex> lock(mutex_);
    predictor_weights_ = w;
    for (const auto& kv : pools_) {
        kv.second->set_predictor_weights(w);
    }
}

void GpuAwareAllocator::set_trace_enabled(bool enabled) {
    std::lock_guard<std::mutex> lock(mutex_);
    trace_enabled_ = enabled;
    for (const auto& kv : pools_) {
        kv.second->set_trace_enabled(enabled);
    }
}

std::string GpuAwareAllocator::export_trace_json(int device) {
    DeviceMemoryPool* pool = find_pool(device);
    if (pool == nullptr) {
        return "{\"device_id\":" + std::to_string(device) + ",\"samples\":[]}";
    }
    return pool->export_trace_json();
}

std::string GpuAwareAllocator::export_blocks_json(int device) {
    DeviceMemoryPool* pool = find_pool(device);
    if (pool == nullptr) {
        return "{\"device_id\":" + std::to_string(device) + ",\"segments\":[],\"blocks\":[]}";
    }
    return pool->export_blocks_json();
}

void GpuAwareAllocator::get_predictor_stats(
    int device,
    uint64_t* predictions_made,
    uint64_t* preemptive_reclaims,
    uint64_t* bytes_reclaimed,
    double* last_predicted_mb
) {
    DeviceMemoryPool* pool = find_pool(device);
    if (pool == nullptr) {
        if (predictions_made) *predictions_made = 0;
        if (preemptive_reclaims) *preemptive_reclaims = 0;
        if (bytes_reclaimed) *bytes_reclaimed = 0;
        if (last_predicted_mb) *last_predicted_mb = 0.0;
        return;
    }
    pool->predictor_stats(predictions_made, preemptive_reclaims, bytes_reclaimed, last_predicted_mb);
}

} // namespace gpu_aware

using namespace gpu_aware;

extern "C" {

GPU_AWARE_API void* gpu_aware_alloc(std::size_t size, int device, void* stream) {
    return GpuAwareAllocator::instance().allocate(size, device, stream);
}

GPU_AWARE_API void gpu_aware_free(void* ptr, std::size_t size, int device, void* stream) {
    GpuAwareAllocator::instance().deallocate(ptr, size, device, stream);
}

GPU_AWARE_API void* gpu_aware_naive_alloc(std::size_t size, int device, void* stream) {
    (void)stream;
    if (size == 0) {
        return nullptr;
    }
    auto& rt = CudaRuntime::instance();
    if (!rt.is_available() && !GpuAwareAllocator::instance().initialize(nullptr)) {
        g_naive_oom_errors.fetch_add(1, std::memory_order_relaxed);
        return nullptr;
    }
    NaiveDeviceGuard guard(device);
    void* ptr = nullptr;
    if (rt.malloc(&ptr, size) != kCudaSuccess || ptr == nullptr) {
        rt.get_last_error();
        g_naive_oom_errors.fetch_add(1, std::memory_order_relaxed);
        return nullptr;
    }
    g_naive_allocs.fetch_add(1, std::memory_order_relaxed);
    g_naive_bytes.fetch_add(static_cast<uint64_t>(size), std::memory_order_relaxed);
    const uint64_t live_after =
        g_naive_live_bytes.fetch_add(static_cast<uint64_t>(size), std::memory_order_relaxed) +
        static_cast<uint64_t>(size);
    uint64_t prev_peak = g_naive_peak_bytes.load(std::memory_order_relaxed);
    while (live_after > prev_peak &&
           !g_naive_peak_bytes.compare_exchange_weak(prev_peak, live_after, std::memory_order_relaxed)) {}
    return ptr;
}

GPU_AWARE_API void gpu_aware_naive_free(void* ptr, std::size_t size, int device, void* stream) {
    (void)stream;
    if (ptr == nullptr) {
        return;
    }
    auto& rt = CudaRuntime::instance();
    if (!rt.is_available()) {
        return;
    }
    NaiveDeviceGuard guard(device);
    if (rt.free(ptr) != kCudaSuccess) {
        rt.get_last_error();
        return;
    }
    g_naive_frees.fetch_add(1, std::memory_order_relaxed);
    const uint64_t sub = static_cast<uint64_t>(size);
    uint64_t cur = g_naive_live_bytes.load(std::memory_order_relaxed);
    while (cur >= sub &&
           !g_naive_live_bytes.compare_exchange_weak(cur, cur - sub, std::memory_order_relaxed)) {}
}

GPU_AWARE_API void gpu_aware_naive_get_counts(
    uint64_t* allocs,
    uint64_t* frees,
    uint64_t* bytes_allocd,
    uint64_t* oom_errors
) {
    if (allocs) *allocs = g_naive_allocs.load(std::memory_order_relaxed);
    if (frees) *frees = g_naive_frees.load(std::memory_order_relaxed);
    if (bytes_allocd) *bytes_allocd = g_naive_bytes.load(std::memory_order_relaxed);
    if (oom_errors) *oom_errors = g_naive_oom_errors.load(std::memory_order_relaxed);
}

GPU_AWARE_API void gpu_aware_naive_get_mem_stats(
    uint64_t* live_bytes,
    uint64_t* peak_bytes
) {
    if (live_bytes) *live_bytes = g_naive_live_bytes.load(std::memory_order_relaxed);
    if (peak_bytes) *peak_bytes = g_naive_peak_bytes.load(std::memory_order_relaxed);
}

GPU_AWARE_API void gpu_aware_naive_reset_counts() {
    g_naive_allocs.store(0, std::memory_order_relaxed);
    g_naive_frees.store(0, std::memory_order_relaxed);
    g_naive_bytes.store(0, std::memory_order_relaxed);
    g_naive_oom_errors.store(0, std::memory_order_relaxed);
    g_naive_peak_bytes.store(g_naive_live_bytes.load(std::memory_order_relaxed), std::memory_order_relaxed);
}

GPU_AWARE_API int gpu_aware_init(const char* cudart_path) {
    return GpuAwareAllocator::instance().initialize(cudart_path) ? 0 : -1;
}

GPU_AWARE_API int gpu_aware_configure(const GpuAwareConfigC* cfg) {
    if (cfg == nullptr) {
        set_last_error("Null GpuAwareConfigC pointer");
        return -1;
    }
    MemoryPoolConfig pool_cfg;
    if (cfg->alignment > 0) {
        pool_cfg.block_config.bucket_config.alignment = static_cast<std::size_t>(cfg->alignment);
    }
    if (cfg->min_split_bytes > 0) {
        pool_cfg.block_config.min_split_bytes = static_cast<std::size_t>(cfg->min_split_bytes);
    }
    pool_cfg.block_config.max_split_size = static_cast<std::size_t>(cfg->max_split_size);
    if (cfg->small_alloc_threshold > 0) {
        pool_cfg.small_alloc_threshold = static_cast<std::size_t>(cfg->small_alloc_threshold);
    }
    if (cfg->small_slab_bytes > 0) {
        pool_cfg.small_slab_bytes = static_cast<std::size_t>(cfg->small_slab_bytes);
    }
    if (cfg->large_slab_bytes > 0) {
        pool_cfg.large_slab_bytes = static_cast<std::size_t>(cfg->large_slab_bytes);
    }
    if (cfg->large_alloc_granularity > 0) {
        pool_cfg.large_alloc_granularity = static_cast<std::size_t>(cfg->large_alloc_granularity);
    }
    if (cfg->memory_fraction > 0.0) {
        pool_cfg.memory_fraction = cfg->memory_fraction;
    }
    pool_cfg.enable_stream_safety = (cfg->enable_stream_safety != 0);

    return GpuAwareAllocator::instance().configure(pool_cfg) ? 0 : -1;
}

GPU_AWARE_API void gpu_aware_record_stream(void* ptr, int device, void* stream) {
    GpuAwareAllocator::instance().record_stream(ptr, device, stream);
}

GPU_AWARE_API void gpu_aware_empty_cache(int device) {
    GpuAwareAllocator::instance().empty_cache(device);
}

GPU_AWARE_API int gpu_aware_get_stats(int device, GpuAwareStatsC* out) {
    if (out == nullptr) {
        return -1;
    }
    std::memset(out, 0, sizeof(GpuAwareStatsC));
    DevicePoolStats st;
    if (!GpuAwareAllocator::instance().get_stats(device, &st, true)) {
        return -1;
    }
    const auto& f = st.core.fragmentation;
    out->device_id = st.device_id;
    out->reserved_bytes = f.total_reserved_bytes;
    out->allocated_bytes = f.total_allocated_bytes;
    out->requested_bytes = f.total_requested_bytes;
    out->free_bytes = f.total_free_bytes;
    out->pending_free_bytes = f.pending_free_bytes;
    out->largest_free_block_bytes = f.largest_free_block_bytes;
    out->free_block_count = f.free_block_count;
    out->allocated_block_count = f.allocated_block_count;
    out->pending_free_block_count = f.pending_free_block_count;
    out->internal_fragmentation_bytes = f.internal_fragmentation_bytes;
    out->internal_fragmentation_ratio = f.internal_fragmentation_ratio;
    out->external_fragmentation_ratio = f.external_fragmentation_ratio;
    out->pool_utilization_ratio = f.pool_utilization_ratio;
    out->peak_allocated_bytes = st.core.peak_allocated_bytes;
    out->peak_reserved_bytes = st.core.peak_reserved_bytes;
    out->total_alloc_requests = st.core.total_alloc_requests;
    out->cache_hits = st.core.cache_hits;
    out->cache_misses = st.core.cache_misses;
    out->total_frees = st.core.total_frees;
    out->double_free_errors = st.core.double_free_errors;
    out->invalid_free_errors = st.core.invalid_free_errors;
    out->split_count = st.core.split_count;
    out->coalesce_count = st.core.coalesce_count;
    out->segment_count = st.core.segment_count;
    out->cuda_malloc_calls = st.cuda_malloc_calls;
    out->cuda_free_calls = st.cuda_free_calls;
    out->cuda_malloc_bytes = st.cuda_malloc_bytes;
    out->oom_events = st.oom_events;
    out->oom_recoveries = st.oom_recoveries;
    out->deferred_free_events = st.deferred_free_events;
    out->completed_free_events = st.completed_free_events;
    out->cross_stream_syncs = st.cross_stream_syncs;
    out->cuda_errors = st.cuda_errors;
    out->physical_vram_free_bytes = st.physical_vram_free_bytes;
    out->physical_vram_total_bytes = st.physical_vram_total_bytes;
    return 0;
}

GPU_AWARE_API void gpu_aware_reset_stats(int device) {
    GpuAwareAllocator::instance().reset_stats(device);
}

GPU_AWARE_API int gpu_aware_validate_invariants(int device) {
    std::string err;
    if (!GpuAwareAllocator::instance().validate_invariants(device, &err)) {
        set_last_error(err);
        return 0;
    }
    return 1;
}

GPU_AWARE_API void gpu_aware_shutdown() {
    GpuAwareAllocator::instance().shutdown();
}

GPU_AWARE_API const char* gpu_aware_last_error() {
    return g_last_error.c_str();
}

GPU_AWARE_API int gpu_aware_set_predictor_weights(const GpuAwarePredictorWeightsC* weights) {
    if (weights == nullptr) return -1;
    PredictorWeights pw;
    pw.enabled = (weights->enabled != 0);
    pw.bias = weights->bias;
    pw.w_alloc_mb = weights->w_alloc_mb;
    pw.w_delta_alloc_mb = weights->w_delta_alloc_mb;
    pw.w_alloc_rate_kops = weights->w_alloc_rate_kops;
    pw.w_mean_req_mb = weights->w_mean_req_mb;
    pw.w_free_ratio = weights->w_free_ratio;
    pw.reclaim_threshold_mb = weights->reclaim_threshold_mb;
    pw.min_free_ratio_to_reclaim = weights->min_free_ratio_to_reclaim;
    pw.sample_interval_ops = weights->sample_interval_ops;
    pw.model_version = weights->model_version > 0 ? weights->model_version : 1;
    GpuAwareAllocator::instance().set_predictor_weights(pw);
    return 0;
}

GPU_AWARE_API void gpu_aware_enable_trace(int enable) {
    GpuAwareAllocator::instance().set_trace_enabled(enable != 0);
}

GPU_AWARE_API int gpu_aware_get_trace_json(int device, char* buf, int buf_len) {
    std::string json = GpuAwareAllocator::instance().export_trace_json(device);
    const int needed = static_cast<int>(json.size()) + 1;
    if (buf != nullptr && buf_len > 0) {
        const std::size_t copy_len = std::min<std::size_t>(json.size(), static_cast<std::size_t>(buf_len - 1));
        std::memcpy(buf, json.data(), copy_len);
        buf[copy_len] = '\0';
    }
    return needed;
}

GPU_AWARE_API int gpu_aware_get_blocks_json(int device, char* buf, int buf_len) {
    std::string json = GpuAwareAllocator::instance().export_blocks_json(device);
    const int needed = static_cast<int>(json.size()) + 1;
    if (buf != nullptr && buf_len > 0) {
        const std::size_t copy_len = std::min<std::size_t>(json.size(), static_cast<std::size_t>(buf_len - 1));
        std::memcpy(buf, json.data(), copy_len);
        buf[copy_len] = '\0';
    }
    return needed;
}

GPU_AWARE_API void gpu_aware_get_predictor_stats(
    int device,
    uint64_t* predictions_made,
    uint64_t* preemptive_reclaims,
    uint64_t* bytes_reclaimed,
    double* last_predicted_mb
) {
    GpuAwareAllocator::instance().get_predictor_stats(
        device, predictions_made, preemptive_reclaims, bytes_reclaimed, last_predicted_mb
    );
}

} // extern "C"
