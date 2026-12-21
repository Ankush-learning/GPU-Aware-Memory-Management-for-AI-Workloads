#include "memory_pool.h"

#include <algorithm>
#include <chrono>
#include <iomanip>
#include <limits>
#include <sstream>
#include <stdexcept>

namespace gpu_aware {

namespace {

inline uint64_t steady_now_ns() noexcept {
    return static_cast<uint64_t>(
        std::chrono::duration_cast<std::chrono::nanoseconds>(
            std::chrono::steady_clock::now().time_since_epoch()
        ).count()
    );
}

std::string json_escape(const std::string& s) {
    std::string out;
    out.reserve(s.size() + 4);
    for (char c : s) {
        if (c == '"') out += "\\\"";
        else if (c == '\\') out += "\\\\";
        else if (c == '\n') out += "\\n";
        else if (c == '\r') out += "\\r";
        else out += c;
    }
    return out;
}

class DeviceGuard {
public:
    explicit DeviceGuard(int target_device) : target_device_(target_device) {
        if (target_device_ < 0) {
            return;
        }
        auto& rt = CudaRuntime::instance();
        if (!rt.is_available()) {
            valid_ = false;
            return;
        }
        int cur = -1;
        if (rt.get_device(&cur) != kCudaSuccess) {
            rt.get_last_error();
            valid_ = false;
            return;
        }
        if (cur != target_device_) {
            if (rt.set_device(target_device_) == kCudaSuccess) {
                prev_device_ = cur;
                switched_ = true;
            } else {
                rt.get_last_error();
                valid_ = false;
            }
        }
    }

    ~DeviceGuard() {
        if (switched_) {
            auto& rt = CudaRuntime::instance();
            if (rt.is_available()) {
                rt.set_device(prev_device_);
            }
        }
    }

    bool valid() const noexcept { return valid_; }

    DeviceGuard(const DeviceGuard&) = delete;
    DeviceGuard& operator=(const DeviceGuard&) = delete;

private:
    int target_device_ = 0;
    int prev_device_ = 0;
    bool switched_ = false;
    bool valid_ = true;
};

} // namespace

DeviceMemoryPool::DeviceMemoryPool(int device_id, const MemoryPoolConfig& config)
    : device_id_(device_id),
      config_(config),
      block_manager_(config.block_config),
      controller_(config.adaptive_config) {
    if (config_.memory_fraction <= 0.0 || config_.memory_fraction > 1.0) {
        throw std::invalid_argument("DeviceMemoryPool memory_fraction must be in (0.0, 1.0]");
    }
    PolicyState init_pol;
    init_pol.min_split_bytes = config_.block_config.min_split_bytes;
    init_pol.small_slab_bytes = config_.small_slab_bytes;
    init_pol.large_slab_bytes = config_.large_slab_bytes;
    init_pol.retention_threshold = config_.adaptive_config.retention_threshold;
    controller_.configure(config_.adaptive_config, init_pol);
}

DeviceMemoryPool::~DeviceMemoryPool() {
    std::lock_guard<std::mutex> lock(mutex_);
    auto& rt = CudaRuntime::instance();
    if (!rt.is_available()) {
        pending_frees_.clear();
        event_pool_.clear();
        segment_ptrs_.clear();
        return;
    }

    DeviceGuard guard(device_id_);
    rt.device_synchronize();

    for (auto& entry : pending_frees_) {
        for (cudaEvent_t ev : entry.events) {
            if (ev != nullptr) {
                rt.event_destroy(ev);
            }
        }
    }
    pending_frees_.clear();

    for (cudaEvent_t ev : event_pool_) {
        if (ev != nullptr) {
            rt.event_destroy(ev);
        }
    }
    event_pool_.clear();

    for (const auto& kv : segment_ptrs_) {
        if (kv.second != nullptr) {
            rt.free(kv.second);
        }
    }
    segment_ptrs_.clear();
}

std::size_t DeviceMemoryPool::compute_slab_size(std::size_t aligned_bytes) const noexcept {
    if (aligned_bytes <= config_.small_alloc_threshold) {
        return std::max(aligned_bytes, config_.small_slab_bytes);
    }
    if (aligned_bytes <= config_.large_slab_bytes) {
        return config_.large_slab_bytes;
    }
    const std::size_t gran = std::max<std::size_t>(
        config_.large_alloc_granularity,
        block_manager_.size_buckets().alignment()
    );
    const std::size_t rem = aligned_bytes % gran;
    if (rem == 0) {
        return aligned_bytes;
    }
    const std::size_t add = gran - rem;
    if (aligned_bytes > (std::numeric_limits<std::size_t>::max)() - add) {
        return aligned_bytes;
    }
    return aligned_bytes + add;
}

bool DeviceMemoryPool::within_memory_fraction_locked(std::size_t additional_bytes) {
    if (config_.memory_fraction >= 1.0) {
        return true;
    }
    auto& rt = CudaRuntime::instance();
    std::size_t free_b = 0;
    std::size_t total_b = 0;
    if (rt.mem_get_info(&free_b, &total_b) != kCudaSuccess || total_b == 0) {
        return true;
    }
    const std::size_t budget = static_cast<std::size_t>(
        static_cast<double>(total_b) * config_.memory_fraction
    );
    const std::size_t current_reserved = block_manager_.fragmentation_metrics().total_reserved_bytes;
    if (additional_bytes > budget || current_reserved > budget - additional_bytes) {
        return false;
    }
    return true;
}

bool DeviceMemoryPool::allocate_new_segment_locked(std::size_t slab_size) {
    if (!within_memory_fraction_locked(slab_size)) {
        return false;
    }

    auto& rt = CudaRuntime::instance();
    void* dev_ptr = nullptr;
    const cudaError_t rc = rt.malloc(&dev_ptr, slab_size);
    if (rc != kCudaSuccess || dev_ptr == nullptr) {
        rt.get_last_error(); // Clear sticky CUDA OOM error state
        return false;
    }

    const uint64_t seg_id = block_manager_.register_segment(
        dev_ptr,
        slab_size,
        device_id_,
        stream_neutral_sentinel()
    );
    if (seg_id == 0) {
        rt.free(dev_ptr);
        cuda_errors_ += 1;
        return false;
    }

    segment_ptrs_[seg_id] = dev_ptr;
    cuda_malloc_calls_ += 1;
    cuda_malloc_bytes_ += static_cast<uint64_t>(slab_size);
    return true;
}

std::size_t DeviceMemoryPool::reclaim_free_segments_locked() {
    auto& rt = CudaRuntime::instance();
    const std::vector<uint64_t> reclaimable = block_manager_.find_reclaimable_segments();
    std::size_t reclaimed_bytes = 0;
    for (uint64_t seg_id : reclaimable) {
        void* base_ptr = nullptr;
        std::size_t seg_size = 0;
        if (block_manager_.unregister_segment(seg_id, &base_ptr, &seg_size)) {
            segment_ptrs_.erase(seg_id);
            if (base_ptr != nullptr) {
                const cudaError_t rc = rt.free(base_ptr);
                if (rc != kCudaSuccess) {
                    rt.get_last_error();
                    cuda_errors_ += 1;
                } else {
                    cuda_free_calls_ += 1;
                    reclaimed_bytes += seg_size;
                }
            }
        }
    }
    return reclaimed_bytes;
}

cudaEvent_t DeviceMemoryPool::acquire_event_locked() {
    if (!event_pool_.empty()) {
        cudaEvent_t ev = event_pool_.back();
        event_pool_.pop_back();
        return ev;
    }
    cudaEvent_t ev = nullptr;
    if (CudaRuntime::instance().event_create_disable_timing(&ev) == kCudaSuccess) {
        return ev;
    }
    CudaRuntime::instance().get_last_error();
    cuda_errors_ += 1;
    return nullptr;
}

void DeviceMemoryPool::recycle_event_locked(cudaEvent_t ev) {
    if (ev != nullptr) {
        event_pool_.push_back(ev);
    }
}

void DeviceMemoryPool::process_events_locked() {
    if (pending_frees_.empty()) {
        return;
    }
    auto& rt = CudaRuntime::instance();

    std::size_t idx = 0;
    while (idx < pending_frees_.size()) {
        PendingFreeEntry& entry = pending_frees_[idx];
        bool all_ready = true;
        bool entry_failed = false;

        std::size_t ev_i = 0;
        while (ev_i < entry.events.size()) {
            cudaEvent_t ev = entry.events[ev_i];
            if (ev == nullptr) {
                // Null sentinel means a prior fallback failed; must verify via device_synchronize
                if (rt.device_synchronize() == kCudaSuccess) {
                    cross_stream_syncs_ += 1;
                    entry.events.erase(entry.events.begin() + static_cast<std::ptrdiff_t>(ev_i));
                } else {
                    rt.get_last_error();
                    cuda_errors_ += 1;
                    all_ready = false;
                    entry_failed = true;
                    ++ev_i;
                }
                continue;
            }

            const cudaError_t q = rt.event_query(ev);
            if (q == kCudaSuccess) {
                recycle_event_locked(ev);
                entry.events.erase(entry.events.begin() + static_cast<std::ptrdiff_t>(ev_i));
            } else if (q == kCudaErrorNotReady) {
                all_ready = false;
                ++ev_i;
            } else {
                // Unexpected CUDA event query error: never treat as completed without fallback sync
                rt.get_last_error();
                cuda_errors_ += 1;
                if (rt.event_synchronize(ev) == kCudaSuccess || rt.device_synchronize() == kCudaSuccess) {
                    cross_stream_syncs_ += 1;
                    recycle_event_locked(ev);
                    entry.events.erase(entry.events.begin() + static_cast<std::ptrdiff_t>(ev_i));
                } else {
                    rt.get_last_error();
                    cuda_errors_ += 1;
                    all_ready = false;
                    entry_failed = true;
                    ++ev_i;
                }
            }
        }

        if (all_ready && !entry_failed && entry.events.empty()) {
            block_manager_.complete_deferred_free(entry.ptr, /*make_stream_neutral=*/true);
            completed_free_events_ += 1;
            pending_frees_.erase(pending_frees_.begin() + static_cast<std::ptrdiff_t>(idx));
        } else {
            ++idx;
        }
    }
}

void DeviceMemoryPool::drain_all_pending_events_locked() {
    if (pending_frees_.empty()) {
        return;
    }
    auto& rt = CudaRuntime::instance();
    std::deque<PendingFreeEntry> remaining;

    while (!pending_frees_.empty()) {
        PendingFreeEntry entry = std::move(pending_frees_.front());
        pending_frees_.pop_front();
        bool all_synced = true;

        std::size_t ev_i = 0;
        while (ev_i < entry.events.size()) {
            cudaEvent_t ev = entry.events[ev_i];
            if (ev == nullptr) {
                if (rt.device_synchronize() == kCudaSuccess) {
                    cross_stream_syncs_ += 1;
                    entry.events.erase(entry.events.begin() + static_cast<std::ptrdiff_t>(ev_i));
                } else {
                    rt.get_last_error();
                    cuda_errors_ += 1;
                    all_synced = false;
                    ++ev_i;
                }
                continue;
            }

            const cudaError_t rc = rt.event_synchronize(ev);
            if (rc == kCudaSuccess) {
                recycle_event_locked(ev);
                entry.events.erase(entry.events.begin() + static_cast<std::ptrdiff_t>(ev_i));
            } else {
                rt.get_last_error();
                cuda_errors_ += 1;
                if (rt.device_synchronize() == kCudaSuccess) {
                    cross_stream_syncs_ += 1;
                    recycle_event_locked(ev);
                    entry.events.erase(entry.events.begin() + static_cast<std::ptrdiff_t>(ev_i));
                } else {
                    rt.get_last_error();
                    cuda_errors_ += 1;
                    all_synced = false;
                    ++ev_i;
                }
            }
        }

        if (all_synced && entry.events.empty()) {
            block_manager_.complete_deferred_free(entry.ptr, /*make_stream_neutral=*/true);
            completed_free_events_ += 1;
        } else {
            remaining.push_back(std::move(entry));
        }
    }

    pending_frees_ = std::move(remaining);
}

void* DeviceMemoryPool::allocate(std::size_t requested_bytes, cudaStream_t stream) {
    if (requested_bytes == 0) {
        return nullptr;
    }

    auto& rt = CudaRuntime::instance();
    if (!rt.is_available()) {
        return nullptr;
    }

    std::lock_guard<std::mutex> lock(mutex_);
    DeviceGuard guard(device_id_);
    if (!guard.valid()) {
        cuda_errors_ += 1;
        return nullptr;
    }

    process_events_locked();

    const bool adaptive_active = config_.adaptive_config.enable_adaptive ||
                                 config_.adaptive_config.enable_predictive_reclamation ||
                                 config_.adaptive_config.enable_lifetime_awareness ||
                                 config_.enable_telemetry_logs;
    const uint64_t ts_ns = adaptive_active ? steady_now_ns() : 0;
    const bool use_first_fit = config_.adaptive_config.enable_adaptive &&
                               (controller_.policy().search_strategy == SearchStrategy::kFirstFit);
    const bool use_lifetime = config_.adaptive_config.enable_lifetime_awareness;
    if (config_.adaptive_config.enable_adaptive) {
        block_manager_.set_min_split_bytes(controller_.policy().min_split_bytes);
        config_.small_slab_bytes = controller_.policy().small_slab_bytes;
    }

    // 1. Fast path: reuse an existing free block compatible with this stream
    AllocateResult res = block_manager_.allocate(
        requested_bytes,
        stream,
        config_.enable_stream_safety,
        use_first_fit,
        use_lifetime,
        ts_ns,
        config_.enable_telemetry_logs
    );

    if (adaptive_active) {
        const FragmentationMetrics frag = block_manager_.fragmentation_metrics();
        controller_.record_alloc(
            requested_bytes,
            stream,
            res.success,
            ts_ns,
            frag.internal_fragmentation_ratio,
            frag.external_fragmentation_ratio,
            frag.total_reserved_bytes,
            frag.total_free_bytes,
            0,
            0,
            oom_events_
        );
        if (controller_.evaluate_and_adapt(
                ts_ns,
                frag.total_reserved_bytes,
                frag.total_free_bytes,
                0,
                0,
                oom_events_)) {
            const uint64_t r_start = steady_now_ns();
            const std::size_t reclaimed = reclaim_free_segments_locked();
            const double lat_us = static_cast<double>(steady_now_ns() - r_start) / 1000.0;
            if (reclaimed > 0) {
                controller_.record_reclamation(
                    ts_ns,
                    reclaimed,
                    lat_us,
                    "Predicted memory pressure exceeded threshold"
                );
                if (config_.enable_telemetry_logs) {
                    block_manager_.record_timeline_event(ts_ns, "reclaim", 0, reclaimed, 0, stream);
                }
            }
        }
    }

    if (res.success) {
        return res.ptr;
    }

    const std::size_t aligned = block_manager_.size_buckets().align_size(requested_bytes);
    const std::size_t slab_size = compute_slab_size(aligned);

    // 2. Allocate a new GPU slab and retry
    if (allocate_new_segment_locked(slab_size)) {
        res = block_manager_.allocate(requested_bytes, stream, config_.enable_stream_safety);
        if (res.success) {
            return res.ptr;
        }
    }

    // 3. Multi-stage OOM recovery before giving up
    // Stage 3a: Wait for any deferred stream-free events and retry
    if (!pending_frees_.empty()) {
        drain_all_pending_events_locked();
        res = block_manager_.allocate(requested_bytes, stream, config_.enable_stream_safety);
        if (res.success) {
            oom_recoveries_ += 1;
            return res.ptr;
        }
    }

    // Stage 3b: Synchronize device so blocks from other streams become safe to merge & reuse
    if (config_.enable_stream_safety && block_manager_.fragmentation_metrics().total_free_bytes > 0) {
        if (rt.device_synchronize() == kCudaSuccess) {
            cross_stream_syncs_ += 1;
            block_manager_.mark_all_free_blocks_stream_neutral();
            res = block_manager_.allocate(requested_bytes, stream, false);
            if (res.success) {
                oom_recoveries_ += 1;
                return res.ptr;
            }
        } else {
            rt.get_last_error();
        }
    }

    // Stage 3c: Free completely idle cached segments back to CUDA and retry
    if (reclaim_free_segments_locked() > 0) {
        if (allocate_new_segment_locked(slab_size)) {
            res = block_manager_.allocate(requested_bytes, stream, config_.enable_stream_safety);
            if (res.success) {
                oom_recoveries_ += 1;
                return res.ptr;
            }
        }
    }

    // Stage 3d: Exact-fit fallback if slab_size exceeded aligned_bytes
    if (slab_size > aligned && allocate_new_segment_locked(aligned)) {
        res = block_manager_.allocate(requested_bytes, stream, config_.enable_stream_safety);
        if (res.success) {
            oom_recoveries_ += 1;
            return res.ptr;
        }
    }

    oom_events_ += 1;
    return nullptr;
}

FreeStatus DeviceMemoryPool::deallocate(void* ptr, std::size_t size, cudaStream_t stream) {
    (void)size;
    if (ptr == nullptr) {
        return FreeStatus::kNullPointer;
    }

    std::lock_guard<std::mutex> lock(mutex_);
    DeviceGuard guard(device_id_);
    if (!guard.valid()) {
        cuda_errors_ += 1;
        return FreeStatus::kDeviceMismatch;
    }

    process_events_locked();

    const bool track_life = config_.adaptive_config.enable_adaptive ||
                            config_.adaptive_config.enable_predictive_reclamation ||
                            config_.adaptive_config.enable_lifetime_awareness ||
                            config_.enable_telemetry_logs;
    const uint64_t ts_ns = track_life ? steady_now_ns() : 0;

    MemoryBlock blk;
    if (!block_manager_.lookup_block(ptr, &blk) || !blk.allocated) {
        return block_manager_.free_block(ptr, device_id_, /*defer_coalesce=*/false, nullptr, nullptr, nullptr, ts_ns, config_.enable_telemetry_logs);
    }

    std::vector<cudaStream_t> extra_streams;
    auto rec_it = recorded_streams_.find(ptr);
    if (rec_it != recorded_streams_.end()) {
        extra_streams = std::move(rec_it->second);
        recorded_streams_.erase(rec_it);
    }

    const bool cross_stream = config_.enable_stream_safety &&
                              (!extra_streams.empty() || stream != blk.stream);

    uint64_t alloc_ts = 0;
    if (!cross_stream) {
        const FreeStatus fst = block_manager_.free_block(
            ptr, device_id_, /*defer_coalesce=*/false, nullptr, nullptr, &alloc_ts, ts_ns, config_.enable_telemetry_logs
        );
        if (fst == FreeStatus::kOk && track_life && alloc_ts > 0 && ts_ns > alloc_ts) {
            controller_.record_free(ts_ns - alloc_ts, ts_ns);
        }
        return fst;
    }

    const FreeStatus st = block_manager_.free_block(
        ptr, device_id_, /*defer_coalesce=*/true, nullptr, nullptr, &alloc_ts, ts_ns, config_.enable_telemetry_logs
    );
    if (st == FreeStatus::kOk && track_life && alloc_ts > 0 && ts_ns > alloc_ts) {
        controller_.record_free(ts_ns - alloc_ts, ts_ns);
    }
    if (st != FreeStatus::kOk) {
        return st;
    }

    std::vector<cudaStream_t> involved;
    auto add_unique_stream = [&](cudaStream_t s) {
        if (s == stream_neutral_sentinel()) {
            return;
        }
        if (std::find(involved.begin(), involved.end(), s) == involved.end()) {
            involved.push_back(s);
        }
    };
    add_unique_stream(blk.stream);
    add_unique_stream(stream);
    for (cudaStream_t s : extra_streams) {
        add_unique_stream(s);
    }

    auto& rt = CudaRuntime::instance();
    PendingFreeEntry entry;
    entry.ptr = ptr;
    bool fallback_sync_needed = false;
    bool fallback_sync_ok = true;

    for (cudaStream_t s : involved) {
        cudaEvent_t ev = acquire_event_locked();
        if (ev != nullptr) {
            if (rt.event_record(ev, s) == kCudaSuccess) {
                entry.events.push_back(ev);
                continue;
            }
            rt.get_last_error();
            recycle_event_locked(ev);
            cuda_errors_ += 1;
        }
        // Event creation or recording failed: fall back to explicit synchronization
        fallback_sync_needed = true;
        const cudaError_t s_rc = (s != nullptr) ? rt.stream_synchronize(s) : rt.device_synchronize();
        if (s_rc == kCudaSuccess) {
            cross_stream_syncs_ += 1;
        } else {
            rt.get_last_error();
            cuda_errors_ += 1;
            if (rt.device_synchronize() == kCudaSuccess) {
                cross_stream_syncs_ += 1;
            } else {
                rt.get_last_error();
                cuda_errors_ += 1;
                fallback_sync_ok = false;
            }
        }
    }

    if (!entry.events.empty() || (fallback_sync_needed && !fallback_sync_ok)) {
        if (fallback_sync_needed && !fallback_sync_ok) {
            // Retain block in non-reusable pending state until device_synchronize succeeds
            entry.events.push_back(nullptr);
        }
        pending_frees_.push_back(std::move(entry));
        deferred_free_events_ += 1;
    } else {
        block_manager_.complete_deferred_free(ptr, /*make_stream_neutral=*/true);
    }
    return FreeStatus::kOk;
}

void DeviceMemoryPool::record_stream(void* ptr, cudaStream_t stream) {
    if (ptr == nullptr || !config_.enable_stream_safety) {
        return;
    }
    std::lock_guard<std::mutex> lock(mutex_);
    MemoryBlock blk;
    if (!block_manager_.lookup_block(ptr, &blk) || !blk.allocated) {
        return;
    }
    if (stream == blk.stream) {
        return;
    }
    auto& list = recorded_streams_[ptr];
    if (std::find(list.begin(), list.end(), stream) == list.end()) {
        list.push_back(stream);
    }
}

void DeviceMemoryPool::process_pending_events() {
    std::lock_guard<std::mutex> lock(mutex_);
    DeviceGuard guard(device_id_);
    if (!guard.valid()) {
        cuda_errors_ += 1;
        return;
    }
    process_events_locked();
}

void DeviceMemoryPool::empty_cache() {
    std::lock_guard<std::mutex> lock(mutex_);
    auto& rt = CudaRuntime::instance();
    if (!rt.is_available()) {
        return;
    }
    DeviceGuard guard(device_id_);
    if (!guard.valid()) {
        cuda_errors_ += 1;
        return;
    }

    drain_all_pending_events_locked();
    if (rt.device_synchronize() == kCudaSuccess) {
        cross_stream_syncs_ += 1;
        block_manager_.mark_all_free_blocks_stream_neutral();
    } else {
        rt.get_last_error();
    }
    reclaim_free_segments_locked();
}

DevicePoolStats DeviceMemoryPool::get_stats(bool query_physical_vram) {
    std::lock_guard<std::mutex> lock(mutex_);
    DeviceGuard guard(device_id_);
    process_events_locked();

    DevicePoolStats out;
    out.core = block_manager_.stats();
    out.device_id = device_id_;
    out.cuda_malloc_calls = cuda_malloc_calls_;
    out.cuda_free_calls = cuda_free_calls_;
    out.cuda_malloc_bytes = cuda_malloc_bytes_;
    out.oom_events = oom_events_;
    out.oom_recoveries = oom_recoveries_;
    out.deferred_free_events = deferred_free_events_;
    out.completed_free_events = completed_free_events_;
    out.cross_stream_syncs = cross_stream_syncs_;
    out.cuda_errors = cuda_errors_;

    if (query_physical_vram && CudaRuntime::instance().is_available()) {
        std::size_t free_b = 0;
        std::size_t total_b = 0;
        if (CudaRuntime::instance().mem_get_info(&free_b, &total_b) == kCudaSuccess) {
            out.physical_vram_free_bytes = free_b;
            out.physical_vram_total_bytes = total_b;
        } else {
            CudaRuntime::instance().get_last_error();
        }
    }
    return out;
}

void DeviceMemoryPool::reset_counters() {
    std::lock_guard<std::mutex> lock(mutex_);
    block_manager_.reset_counters();
    cuda_malloc_calls_ = 0;
    cuda_free_calls_ = 0;
    cuda_malloc_bytes_ = 0;
    oom_events_ = 0;
    oom_recoveries_ = 0;
    deferred_free_events_ = 0;
    completed_free_events_ = 0;
    cross_stream_syncs_ = 0;
    cuda_errors_ = 0;
}

bool DeviceMemoryPool::validate_invariants(std::string* error_out) {
    std::lock_guard<std::mutex> lock(mutex_);
    return block_manager_.validate_invariants(error_out);
}

void DeviceMemoryPool::set_adaptive_config(const AdaptiveConfig& cfg, bool enable_telemetry_logs) {
    std::lock_guard<std::mutex> lock(mutex_);
    config_.adaptive_config = cfg;
    config_.enable_telemetry_logs = enable_telemetry_logs;
    PolicyState pol = controller_.policy();
    pol.retention_threshold = cfg.retention_threshold;
    controller_.configure(cfg, pol);
}

WorkloadSnapshot DeviceMemoryPool::workload_snapshot() {
    std::lock_guard<std::mutex> lock(mutex_);
    return controller_.snapshot();
}

PolicyState DeviceMemoryPool::current_policy() {
    std::lock_guard<std::mutex> lock(mutex_);
    return controller_.policy();
}

std::string DeviceMemoryPool::export_telemetry_json() {
    std::lock_guard<std::mutex> lock(mutex_);
    std::vector<SegmentSnapshot> segs;
    std::vector<BlockSnapshot> blks;
    block_manager_.snapshot_blocks(segs, blks);
    const auto timeline = block_manager_.timeline_events();
    const auto decisions = block_manager_.decision_logs();
    const auto ws = controller_.snapshot();
    const auto pol = controller_.policy();
    const auto phist = controller_.policy_history();
    const auto rhist = controller_.reclamation_history();

    std::ostringstream os;
    os << std::fixed << std::setprecision(4);
    os << "{";
    os << "\"device_id\":" << device_id_ << ",";
    os << "\"adaptive_config\":{"
       << "\"enable_adaptive\":" << (config_.adaptive_config.enable_adaptive ? "true" : "false") << ","
       << "\"enable_predictive_reclamation\":" << (config_.adaptive_config.enable_predictive_reclamation ? "true" : "false") << ","
       << "\"enable_lifetime_awareness\":" << (config_.adaptive_config.enable_lifetime_awareness ? "true" : "false") << ","
       << "\"enable_telemetry_logs\":" << (config_.enable_telemetry_logs ? "true" : "false") << ","
       << "\"pressure_threshold\":" << config_.adaptive_config.pressure_threshold << ","
       << "\"retention_threshold\":" << config_.adaptive_config.retention_threshold
       << "},";
    os << "\"policy\":{"
       << "\"min_split_bytes\":" << pol.min_split_bytes << ","
       << "\"small_slab_bytes\":" << pol.small_slab_bytes << ","
       << "\"large_slab_bytes\":" << pol.large_slab_bytes << ","
       << "\"retention_threshold\":" << pol.retention_threshold << ","
       << "\"search_strategy\":\"" << (pol.search_strategy == SearchStrategy::kFirstFit ? "FirstFit" : "BestFit") << "\""
       << "},";
    os << "\"workload\":{"
       << "\"classification\":\"" << workload_class_name(ws.classification) << "\","
       << "\"classification_reason\":\"" << json_escape(ws.classification_reason) << "\","
       << "\"total_ops_observed\":" << ws.total_ops_observed << ","
       << "\"alloc_freq_ops_per_sec\":" << ws.alloc_freq_ops_per_sec << ","
       << "\"avg_alloc_bytes\":" << ws.avg_alloc_bytes << ","
       << "\"size_stddev_ratio\":" << ws.size_stddev_ratio << ","
       << "\"avg_lifetime_us\":" << ws.avg_lifetime_us << ","
       << "\"cache_hit_rate\":" << ws.cache_hit_rate << ","
       << "\"external_fragmentation\":" << ws.external_fragmentation << ","
       << "\"internal_fragmentation\":" << ws.internal_fragmentation << ","
       << "\"active_streams\":" << ws.active_streams << ","
       << "\"predicted_pressure\":" << ws.predicted_pressure << ","
       << "\"actual_pressure\":" << ws.actual_pressure << ","
       << "\"prediction_accuracy\":" << ws.prediction_accuracy << ","
       << "\"small_allocs\":" << ws.small_allocs << ","
       << "\"medium_allocs\":" << ws.medium_allocs << ","
       << "\"large_allocs\":" << ws.large_allocs << ","
       << "\"reclamation_count\":" << ws.reclamation_count << ","
       << "\"reclaimed_bytes_total\":" << ws.reclaimed_bytes_total << ","
       << "\"last_reclamation_latency_us\":" << ws.last_reclamation_latency_us
       << "},";

    os << "\"segments\":[";
    for (std::size_t i = 0; i < segs.size(); ++i) {
        if (i > 0) os << ",";
        os << "{\"segment_id\":" << segs[i].segment_id
           << ",\"base_address\":" << segs[i].base_address
           << ",\"size\":" << segs[i].size
           << ",\"device_id\":" << segs[i].device_id << "}";
    }
    os << "],";

    os << "\"blocks\":[";
    for (std::size_t i = 0; i < blks.size(); ++i) {
        if (i > 0) os << ",";
        os << "{\"address\":" << blks[i].address
           << ",\"size\":" << blks[i].size
           << ",\"requested_size\":" << blks[i].requested_size
           << ",\"segment_id\":" << blks[i].segment_id
           << ",\"device_id\":" << blks[i].device_id
           << ",\"stream_id\":" << blks[i].stream_id
           << ",\"state\":\"" << blks[i].state << "\""
           << ",\"alloc_timestamp_ns\":" << blks[i].alloc_timestamp_ns
           << ",\"lifetime_class\":" << static_cast<int>(blks[i].lifetime_class)
           << ",\"split_generations\":" << blks[i].split_generations
           << ",\"coalesce_generations\":" << blks[i].coalesce_generations << "}";
    }
    os << "],";

    os << "\"timeline\":[";
    for (std::size_t i = 0; i < timeline.size(); ++i) {
        if (i > 0) os << ",";
        os << "{\"timestamp_ns\":" << timeline[i].timestamp_ns
           << ",\"event_type\":\"" << timeline[i].event_type << "\""
           << ",\"address\":" << timeline[i].address
           << ",\"size\":" << timeline[i].size
           << ",\"segment_id\":" << timeline[i].segment_id
           << ",\"stream_id\":" << timeline[i].stream_id << "}";
    }
    os << "],";

    os << "\"decisions\":[";
    for (std::size_t i = 0; i < decisions.size(); ++i) {
        if (i > 0) os << ",";
        os << "{\"timestamp_ns\":" << decisions[i].timestamp_ns
           << ",\"requested_size\":" << decisions[i].requested_size
           << ",\"aligned_size\":" << decisions[i].aligned_size
           << ",\"candidates_scanned\":" << decisions[i].candidates_scanned
           << ",\"selected_address\":" << decisions[i].selected_address
           << ",\"selected_size\":" << decisions[i].selected_size
           << ",\"strategy\":\"" << decisions[i].strategy << "\""
           << ",\"reason\":\"" << json_escape(decisions[i].reason) << "\""
           << ",\"was_split\":" << (decisions[i].was_split ? "true" : "false")
           << ",\"cuda_malloc_required\":" << (decisions[i].cuda_malloc_required ? "true" : "false") << "}";
    }
    os << "],";

    os << "\"policy_history\":[";
    for (std::size_t i = 0; i < phist.size(); ++i) {
        if (i > 0) os << ",";
        os << "{\"timestamp_ns\":" << phist[i].timestamp_ns
           << ",\"parameter\":\"" << phist[i].parameter << "\""
           << ",\"previous_value\":\"" << json_escape(phist[i].previous_value) << "\""
           << ",\"new_value\":\"" << json_escape(phist[i].new_value) << "\""
           << ",\"trigger_metric\":\"" << json_escape(phist[i].trigger_metric) << "\""
           << ",\"reason\":\"" << json_escape(phist[i].reason) << "\""
           << ",\"workload_class\":\"" << workload_class_name(phist[i].workload_class) << "\"}";
    }
    os << "],";

    os << "\"reclamation_history\":[";
    for (std::size_t i = 0; i < rhist.size(); ++i) {
        if (i > 0) os << ",";
        os << "{\"timestamp_ns\":" << rhist[i].timestamp_ns
           << ",\"predicted_pressure\":" << rhist[i].predicted_pressure
           << ",\"actual_pressure\":" << rhist[i].actual_pressure
           << ",\"reclaimed_bytes\":" << rhist[i].reclaimed_bytes
           << ",\"latency_us\":" << rhist[i].latency_us
           << ",\"reason\":\"" << json_escape(rhist[i].reason) << "\"}";
    }
    os << "]";
    os << "}";
    return os.str();
}

} // namespace gpu_aware
