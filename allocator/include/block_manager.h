#pragma once

#include "fragmentation.h"
#include "size_buckets.h"

#include <cstddef>
#include <cstdint>
#include <deque>
#include <memory>
#include <set>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace gpu_aware {

// Distinct sentinel representing a stream-neutral (guaranteed-idle) block,
// avoiding collision with CUDA's default stream (nullptr / 0).
inline void* stream_neutral_sentinel() noexcept {
    return reinterpret_cast<void*>(static_cast<std::uintptr_t>(-1));
}

struct BlockManagerConfig {
    SizeBucketConfig bucket_config{};
    std::size_t min_split_bytes = 512;
    std::size_t max_split_size = 0; // 0 = no upper split limit
};

enum class FreeStatus {
    kOk = 0,
    kNullPointer,
    kInvalidPointer,
    kDoubleFree,
    kDeviceMismatch,
    kNotDeferred,
};

struct MemoryBlock {
    std::uintptr_t address = 0;
    std::size_t size = 0;
    std::size_t requested_size = 0;
    uint64_t segment_id = 0;
    int device_id = 0;
    void* stream = nullptr;
    bool allocated = false;
    bool in_free_list = false;
    bool pending_free = false;
    std::size_t bucket_index = 0;
    uint64_t alloc_timestamp_ns = 0;
    uint8_t lifetime_class = 0; // 0 = neutral, 1 = short-lived, 2 = long-lived
    uint32_t split_generations = 0;
    uint32_t coalesce_generations = 0;
    MemoryBlock* prev = nullptr;
    MemoryBlock* next = nullptr;
};

struct SegmentSnapshot {
    uint64_t segment_id = 0;
    std::uintptr_t base_address = 0;
    std::size_t size = 0;
    int device_id = 0;
};

struct BlockSnapshot {
    std::uintptr_t address = 0;
    std::size_t size = 0;
    std::size_t requested_size = 0;
    uint64_t segment_id = 0;
    int device_id = 0;
    std::uintptr_t stream_id = 0;
    std::string state; // "allocated", "free", "pending_free"
    uint64_t alloc_timestamp_ns = 0;
    uint8_t lifetime_class = 0;
    uint32_t split_generations = 0;
    uint32_t coalesce_generations = 0;
};

struct MemoryTimelineEvent {
    uint64_t timestamp_ns = 0;
    std::string event_type; // "alloc", "free", "split", "coalesce", "reclaim", "segment_alloc"
    std::uintptr_t address = 0;
    std::size_t size = 0;
    uint64_t segment_id = 0;
    std::uintptr_t stream_id = 0;
};

struct AllocationDecisionRecord {
    uint64_t timestamp_ns = 0;
    std::size_t requested_size = 0;
    std::size_t aligned_size = 0;
    std::size_t candidates_scanned = 0;
    std::uintptr_t selected_address = 0;
    std::size_t selected_size = 0;
    std::string strategy;
    std::string reason;
    bool was_split = false;
    bool cuda_malloc_required = false;
    double decision_latency_ns = 0.0;
};

struct BlockSizeAddrCompare {
    bool operator()(const MemoryBlock* a, const MemoryBlock* b) const noexcept {
        if (a->size != b->size) {
            return a->size < b->size;
        }
        return a->address < b->address;
    }
};

struct AllocateResult {
    void* ptr = nullptr;
    std::size_t allocated_size = 0;
    std::size_t requested_size = 0;
    uint64_t segment_id = 0;
    bool success = false;
    bool cache_hit = false;
    bool was_split = false;
};

struct BlockManagerStats {
    FragmentationMetrics fragmentation;
    uint64_t total_alloc_requests = 0;
    uint64_t cache_hits = 0;
    uint64_t cache_misses = 0;
    uint64_t total_frees = 0;
    uint64_t double_free_errors = 0;
    uint64_t invalid_free_errors = 0;
    uint64_t split_count = 0;
    uint64_t coalesce_count = 0;
    std::size_t segment_count = 0;
    std::size_t peak_allocated_bytes = 0;
    std::size_t peak_reserved_bytes = 0;
    std::vector<BucketUtilization> bucket_stats;
};

/**
 * Manages block metadata, size-bucketed free lists, splitting, segment-bounded
 * coalescing, deferred stream-safe retirement, and fragmentation metrics.
 *
 * Invariants:
 *  1. Every block belongs to exactly one registered segment and stays strictly
 *     within [segment.base_address, segment.base_address + segment.size).
 *  2. Blocks within each segment form a contiguous, non-overlapping doubly-linked list.
 *  3. Blocks never coalesce across distinct segment_id boundaries.
 *  4. Every block is in exactly one state: allocated, in_free_list, or pending_free.
 *  5. total_reserved_bytes == total_allocated_bytes + total_free_bytes + pending_free_bytes.
 */
class BlockManager {
public:
    explicit BlockManager(const BlockManagerConfig& config = BlockManagerConfig{});

    uint64_t register_segment(
        void* base_ptr,
        std::size_t size,
        int device_id = 0,
        void* stream = stream_neutral_sentinel()
    );

    bool unregister_segment(
        uint64_t segment_id,
        void** out_base_ptr = nullptr,
        std::size_t* out_size = nullptr
    );

    std::vector<uint64_t> find_reclaimable_segments() const;

    AllocateResult allocate(
        std::size_t requested_bytes,
        void* stream = nullptr,
        bool require_same_stream = false,
        bool use_first_fit = false,
        bool enable_lifetime_awareness = false,
        uint64_t timestamp_ns = 0,
        bool record_telemetry = false
    );

    FreeStatus free_block(
        void* ptr,
        int device_id = -1,
        bool defer_coalesce = false,
        void** out_stream = nullptr,
        std::size_t* out_size = nullptr,
        uint64_t* out_alloc_ts_ns = nullptr,
        uint64_t timestamp_ns = 0,
        bool record_telemetry = false
    );

    FreeStatus complete_deferred_free(void* ptr, bool make_stream_neutral = false);

    void mark_all_free_blocks_stream_neutral();

    bool lookup_block(void* ptr, MemoryBlock* out_copy) const;

    void set_min_split_bytes(std::size_t bytes);
    void record_timeline_event(
        uint64_t ts_ns,
        const std::string& type,
        std::uintptr_t addr,
        std::size_t size,
        uint64_t seg_id,
        void* stream
    );
    void record_decision(const AllocationDecisionRecord& rec);
    void snapshot_blocks(
        std::vector<SegmentSnapshot>& out_segments,
        std::vector<BlockSnapshot>& out_blocks
    ) const;
    std::vector<MemoryTimelineEvent> timeline_events() const;
    std::vector<AllocationDecisionRecord> decision_logs() const;

    FragmentationMetrics fragmentation_metrics() const;
    BlockManagerStats stats() const;
    void reset_counters();
    const SizeBuckets& size_buckets() const noexcept { return buckets_; }
    std::size_t min_split_bytes() const noexcept { return min_split_bytes_; }
    std::size_t max_split_size() const noexcept { return max_split_size_; }

    bool validate_invariants(std::string* error_out = nullptr) const;

private:
    struct SegmentMeta {
        uint64_t id = 0;
        std::uintptr_t base_address = 0;
        std::size_t size = 0;
        int device_id = 0;
        MemoryBlock* head = nullptr;
    };

    void insert_free_block(MemoryBlock* block);
    void remove_free_block(MemoryBlock* block);
    void coalesce_and_insert(MemoryBlock* block);
    void destroy_block_node(MemoryBlock* block);

    SizeBuckets buckets_;
    std::size_t min_split_bytes_ = 512;
    std::size_t max_split_size_ = 0;

    uint64_t next_segment_id_ = 1;
    std::unordered_map<uint64_t, SegmentMeta> segments_;
    std::unordered_map<MemoryBlock*, std::unique_ptr<MemoryBlock>> all_blocks_;
    std::unordered_map<std::uintptr_t, MemoryBlock*> blocks_by_addr_;
    std::unordered_set<std::uintptr_t> previously_freed_ptrs_;

    std::vector<std::set<MemoryBlock*, BlockSizeAddrCompare>> free_lists_;
    std::set<MemoryBlock*, BlockSizeAddrCompare> all_free_by_size_;

    std::vector<uint64_t> bucket_hits_;
    std::vector<uint64_t> bucket_misses_;

    std::size_t total_reserved_bytes_ = 0;
    std::size_t total_allocated_bytes_ = 0;
    std::size_t total_requested_bytes_ = 0;
    std::size_t total_free_bytes_ = 0;
    std::size_t pending_free_bytes_ = 0;
    std::size_t free_block_count_ = 0;
    std::size_t allocated_block_count_ = 0;
    std::size_t pending_free_block_count_ = 0;

    std::size_t peak_allocated_bytes_ = 0;
    std::size_t peak_reserved_bytes_ = 0;

    uint64_t total_alloc_requests_ = 0;
    uint64_t cache_hits_ = 0;
    uint64_t cache_misses_ = 0;
    uint64_t total_frees_ = 0;
    uint64_t double_free_errors_ = 0;
    uint64_t invalid_free_errors_ = 0;
    uint64_t split_count_ = 0;
    uint64_t coalesce_count_ = 0;

    std::vector<double> bucket_ema_lifetime_ns_;
    std::deque<MemoryTimelineEvent> timeline_;
    std::deque<AllocationDecisionRecord> decisions_;
    static constexpr std::size_t kMaxTimelineEvents = 256;
    static constexpr std::size_t kMaxDecisionRecords = 128;
};

} // namespace gpu_aware
