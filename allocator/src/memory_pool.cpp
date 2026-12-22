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

    class DeviceGuard {
public:
    explicit DeviceGuard(int target_device) : target_device_(target_device) {
        if (target_device_ < 0) {
            return;
        }
        auto& rt = CudaRuntime::instance();
        if (!rt.is_available()) {
            return;
        }
        int cur = -1;
        if (rt.get_device(&cur) == kCudaSuccess && cur != target_device_) {
            if (rt.set_device(target_device_) == kCudaSuccess) {
                prev_device_ = cur;
                switched_ = true;
            } else {
                rt.get_last_error();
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

    DeviceGuard(const DeviceGuard&) = delete;
    DeviceGuard& operator=(const DeviceGuard&) = delete;

private:
    int target_device_ = 0;
    int prev_device_ = 0;
    bool switched_ = false;
};

} // namespace

DeviceMemoryPool::DeviceMemoryPool(int device_id, const MemoryPoolConfig& config)
    : device_id_(device_id),
      config_(config),
      block_manager_(config.block_config) {
    if (config_.memory_fraction <= 0.0 || config_.memory_fraction > 1.0) {
        throw std::invalid_argument("DeviceMemoryPool memory_fraction must be in (0.0, 1.0]");
    }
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
    std::size_t effective_large_slab = config_.large_slab_bytes;
    if (predictor_.weights().enabled && predictor_.last_predicted_mb() > 1024.0) {
        effective_large_slab = config_.large_slab_bytes * 2;
    }
    if (aligned_bytes <= effective_large_slab) {
        return effective_large_slab;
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

        std::size_t ev_i = 0;
        while (ev_i < entry.events.size()) {
            cudaEvent_t ev = entry.events[ev_i];
            const cudaError_t q = rt.event_query(ev);
            if (q == kCudaSuccess) {
                recycle_event_locked(ev);
                entry.events.erase(entry.events.begin() + static_cast<std::ptrdiff_t>(ev_i));
            } else if (q == kCudaErrorNotReady) {
                all_ready = false;
                ++ev_i;
            } else {
                rt.get_last_error();
                recycle_event_locked(ev);
                entry.events.erase(entry.events.begin() + static_cast<std::ptrdiff_t>(ev_i));
                cuda_errors_ += 1;
            }
        }

        if (all_ready && entry.events.empty()) {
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
    while (!pending_frees_.empty()) {
        PendingFreeEntry entry = std::move(pending_frees_.front());
        pending_frees_.pop_front();
        for (cudaEvent_t ev : entry.events) {
            if (ev != nullptr) {
                const cudaError_t rc = rt.event_synchronize(ev);
                if (rc != kCudaSuccess) {
                    rt.get_last_error();
                    cuda_errors_ += 1;
                }
                recycle_event_locked(ev);
            }
        }
        block_manager_.complete_deferred_free(entry.ptr, /*make_stream_neutral=*/true);
        completed_free_events_ += 1;
    }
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

    process_events_locked();

    // 1. Fast path: reuse an existing free block compatible with this stream
    AllocateResult res = block_manager_.allocate(
        requested_bytes,
        stream,
        config_.enable_stream_safety
    );

    if (predictor_.weights().enabled || predictor_.trace_enabled()) {
        const FragmentationMetrics fm = block_manager_.fragmentation_metrics();
        if (predictor_.on_operation(
                steady_now_ns(),
                fm.total_allocated_bytes,
                fm.total_reserved_bytes,
                fm.total_free_bytes,
                requested_bytes)) {
            const uint64_t t_rec0 = steady_now_ns();
            const std::size_t reclaimed = reclaim_free_segments_locked();
            const uint64_t t_rec1 = steady_now_ns();
            if (reclaimed > 0) {
                predictor_.record_reclamation(reclaimed, t_rec1 >= t_rec0 ? (t_rec1 - t_rec0) : 0);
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

    process_events_locked();

    MemoryBlock blk;
    if (!block_manager_.lookup_block(ptr, &blk) || !blk.allocated) {
        return block_manager_.free_block(ptr, device_id_, /*defer_coalesce=*/false);
    }

    std::vector<cudaStream_t> extra_streams;
    auto rec_it = recorded_streams_.find(ptr);
    if (rec_it != recorded_streams_.end()) {
        extra_streams = std::move(rec_it->second);
        recorded_streams_.erase(rec_it);
    }

    const bool cross_stream = config_.enable_stream_safety &&
                              (!extra_streams.empty() || stream != blk.stream);

    if (!cross_stream) {
        const FreeStatus fst = block_manager_.free_block(ptr, device_id_, /*defer_coalesce=*/false);
        if (fst == FreeStatus::kOk && (predictor_.weights().enabled || predictor_.trace_enabled())) {
            const FragmentationMetrics fm = block_manager_.fragmentation_metrics();
            if (predictor_.on_operation(steady_now_ns(), fm.total_allocated_bytes, fm.total_reserved_bytes, fm.total_free_bytes, 0)) {
                const uint64_t t_rec0 = steady_now_ns();
                const std::size_t reclaimed = reclaim_free_segments_locked();
                const uint64_t t_rec1 = steady_now_ns();
                if (reclaimed > 0) {
                    predictor_.record_reclamation(reclaimed, t_rec1 >= t_rec0 ? (t_rec1 - t_rec0) : 0);
                }
            }
        }
        return fst;
    }

    const FreeStatus st = block_manager_.free_block(ptr, device_id_, /*defer_coalesce=*/true);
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

    for (cudaStream_t s : involved) {
        cudaEvent_t ev = acquire_event_locked();
        if (ev != nullptr) {
            if (rt.event_record(ev, s) == kCudaSuccess) {
                entry.events.push_back(ev);
            } else {
                rt.get_last_error();
                recycle_event_locked(ev);
                cuda_errors_ += 1;
            }
        }
    }

    if (entry.events.empty()) {
        if (!involved.empty() && rt.is_available()) {
            // Safe fallback: if CUDA event creation/recording failed for cross-stream free,
            // synchronize device before making the block reusable.
            if (rt.device_synchronize() == kCudaSuccess) {
                cross_stream_syncs_ += 1;
            } else {
                rt.get_last_error();
                cuda_errors_ += 1;
            }
        }
        block_manager_.complete_deferred_free(ptr, /*make_stream_neutral=*/true);
    } else {
        pending_frees_.push_back(std::move(entry));
        deferred_free_events_ += 1;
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
    process_events_locked();
}

void DeviceMemoryPool::empty_cache() {
    std::lock_guard<std::mutex> lock(mutex_);
    auto& rt = CudaRuntime::instance();
    if (!rt.is_available()) {
        return;
    }
    DeviceGuard guard(device_id_);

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

void DeviceMemoryPool::set_predictor_weights(const PredictorWeights& w) {
    std::lock_guard<std::mutex> lock(mutex_);
    predictor_.set_weights(w);
}

void DeviceMemoryPool::set_trace_enabled(bool enabled) {
    std::lock_guard<std::mutex> lock(mutex_);
    predictor_.set_trace_enabled(enabled);
}

std::string DeviceMemoryPool::export_trace_json() {
    std::lock_guard<std::mutex> lock(mutex_);
    return predictor_.export_trace_json(device_id_);
}

void DeviceMemoryPool::predictor_stats(
    uint64_t* predictions_made,
    uint64_t* preemptive_reclaims,
    uint64_t* bytes_reclaimed,
    double* last_predicted_mb
) {
    std::lock_guard<std::mutex> lock(mutex_);
    if (predictions_made) *predictions_made = predictor_.predictions_made();
    if (preemptive_reclaims) *preemptive_reclaims = predictor_.preemptive_reclaims();
    if (bytes_reclaimed) *bytes_reclaimed = predictor_.bytes_reclaimed();
    if (last_predicted_mb) *last_predicted_mb = predictor_.last_predicted_mb();
}

std::string DeviceMemoryPool::export_blocks_json() {
    std::lock_guard<std::mutex> lock(mutex_);
    std::vector<SegmentSnapshot> segs;
    std::vector<BlockSnapshot> blks;
    block_manager_.snapshot_blocks(segs, blks);
    const BlockManagerStats bstats = block_manager_.stats();
    const FragmentationMetrics& fm = bstats.fragmentation;

    std::ostringstream os;
    os << std::fixed << std::setprecision(4);
    os << "{";
    os << "\"device_id\":" << device_id_ << ",";
    os << "\"reserved_bytes\":" << fm.total_reserved_bytes << ",";
    os << "\"allocated_bytes\":" << fm.total_allocated_bytes << ",";
    os << "\"requested_bytes\":" << fm.total_requested_bytes << ",";
    os << "\"free_bytes\":" << fm.total_free_bytes << ",";
    os << "\"pending_free_bytes\":" << fm.pending_free_bytes << ",";
    os << "\"largest_free_block_bytes\":" << fm.largest_free_block_bytes << ",";
    os << "\"internal_fragmentation_ratio\":" << fm.internal_fragmentation_ratio << ",";
    os << "\"external_fragmentation_ratio\":" << fm.external_fragmentation_ratio << ",";
    os << "\"split_count\":" << bstats.split_count << ",";
    os << "\"coalesce_count\":" << bstats.coalesce_count << ",";
    os << "\"predictor\":{"
       << "\"enabled\":" << (predictor_.weights().enabled ? "true" : "false") << ","
       << "\"predictions_made\":" << predictor_.predictions_made() << ","
       << "\"preemptive_reclaims\":" << predictor_.preemptive_reclaims() << ","
       << "\"bytes_reclaimed\":" << predictor_.bytes_reclaimed() << ","
       << "\"last_predicted_mb\":" << predictor_.last_predicted_mb()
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
           << ",\"state\":\"" << blks[i].state << "\"}";
    }
    os << "]}";
    return os.str();
}

} // namespace gpu_aware
