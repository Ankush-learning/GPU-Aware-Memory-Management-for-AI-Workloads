#include "block_manager.h"

#include <algorithm>
#include <limits>
#include <sstream>

namespace gpu_aware {

namespace {

bool streams_can_coalesce(void* a, void* b) noexcept {
    void* neutral = stream_neutral_sentinel();
    return a == b || a == neutral || b == neutral;
}

void* merged_stream(void* a, void* b) noexcept {
    void* neutral = stream_neutral_sentinel();
    if (a == neutral) return b;
    return a;
}

} // namespace

BlockManager::BlockManager(const BlockManagerConfig& config)
    : buckets_(config.bucket_config),
      min_split_bytes_(std::max(buckets_.alignment(), buckets_.align_size(config.min_split_bytes))),
      max_split_size_(config.max_split_size),
      free_lists_(buckets_.bucket_count()),
      bucket_hits_(buckets_.bucket_count(), 0),
      bucket_misses_(buckets_.bucket_count(), 0),
      bucket_ema_lifetime_ns_(buckets_.bucket_count(), 0.0) {}

void BlockManager::insert_free_block(MemoryBlock* block) {
    block->allocated = false;
    block->pending_free = false;
    block->in_free_list = true;
    block->bucket_index = buckets_.bucket_for_size(block->size);

    free_lists_[block->bucket_index].insert(block);
    all_free_by_size_.insert(block);

    total_free_bytes_ += block->size;
    free_block_count_ += 1;
}

void BlockManager::remove_free_block(MemoryBlock* block) {
    if (!block->in_free_list) {
        return;
    }
    free_lists_[block->bucket_index].erase(block);
    all_free_by_size_.erase(block);

    block->in_free_list = false;
    total_free_bytes_ -= block->size;
    free_block_count_ -= 1;
}

void BlockManager::destroy_block_node(MemoryBlock* block) {
    blocks_by_addr_.erase(block->address);
    all_blocks_.erase(block);
}

void BlockManager::coalesce_and_insert(MemoryBlock* block) {
    // 1. Coalesce with right neighbor if in the same segment, free, and stream-compatible
    if (block->next != nullptr) {
        MemoryBlock* right = block->next;
        if (!right->allocated &&
            right->in_free_list &&
            !right->pending_free &&
            right->segment_id == block->segment_id &&
            block->address + block->size == right->address &&
            streams_can_coalesce(block->stream, right->stream)) {
            remove_free_block(right);
            block->size += right->size;
            block->stream = merged_stream(block->stream, right->stream);
            block->next = right->next;
            if (right->next != nullptr) {
                right->next->prev = block;
            }
            // Note: right->address stays in previously_freed_ptrs_ so post-coalesce
            // double-free attempts on the absorbed pointer are still caught.
            destroy_block_node(right);
            block->coalesce_generations += 1;
            coalesce_count_ += 1;
        }
    }

    // 2. Coalesce with left neighbor if in the same segment, free, and stream-compatible
    if (block->prev != nullptr) {
        MemoryBlock* left = block->prev;
        if (!left->allocated &&
            left->in_free_list &&
            !left->pending_free &&
            left->segment_id == block->segment_id &&
            left->address + left->size == block->address &&
            streams_can_coalesce(left->stream, block->stream)) {
            remove_free_block(left);
            left->size += block->size;
            left->stream = merged_stream(left->stream, block->stream);
            left->next = block->next;
            if (block->next != nullptr) {
                block->next->prev = left;
            }
            destroy_block_node(block);
            block = left;
            block->coalesce_generations += 1;
            coalesce_count_ += 1;
        }
    }

    insert_free_block(block);
}

uint64_t BlockManager::register_segment(
    void* base_ptr,
    std::size_t size,
    int device_id,
    void* stream
) {
    if (base_ptr == nullptr || size < buckets_.alignment()) {
        return 0;
    }

    const std::uintptr_t addr = reinterpret_cast<std::uintptr_t>(base_ptr);
    if (size > (std::numeric_limits<std::uintptr_t>::max)() - addr) {
        return 0;
    }
    const std::uintptr_t end_addr = addr + size;

    // Reject overlapping virtual address ranges
    for (const auto& kv : segments_) {
        const SegmentMeta& seg = kv.second;
        const std::uintptr_t seg_end = seg.base_address + seg.size;
        if (addr < seg_end && seg.base_address < end_addr) {
            return 0;
        }
    }

    const uint64_t seg_id = next_segment_id_++;

    auto node = std::make_unique<MemoryBlock>();
    node->address = addr;
    node->size = size;
    node->requested_size = 0;
    node->segment_id = seg_id;
    node->device_id = device_id;
    node->stream = stream;

    MemoryBlock* raw = node.get();
    all_blocks_.emplace(raw, std::move(node));
    blocks_by_addr_[addr] = raw;

    SegmentMeta meta;
    meta.id = seg_id;
    meta.base_address = addr;
    meta.size = size;
    meta.device_id = device_id;
    meta.head = raw;
    segments_.emplace(seg_id, meta);

    total_reserved_bytes_ += size;
    peak_reserved_bytes_ = std::max(peak_reserved_bytes_, total_reserved_bytes_);

    insert_free_block(raw);
    return seg_id;
}

bool BlockManager::unregister_segment(
    uint64_t segment_id,
    void** out_base_ptr,
    std::size_t* out_size
) {
    auto seg_it = segments_.find(segment_id);
    if (seg_it == segments_.end()) {
        return false;
    }

    SegmentMeta& seg = seg_it->second;
    MemoryBlock* head = seg.head;
    if (head == nullptr ||
        head->allocated ||
        head->pending_free ||
        !head->in_free_list ||
        head->prev != nullptr ||
        head->next != nullptr ||
        head->size != seg.size) {
        return false;
    }

    if (out_base_ptr != nullptr) {
        *out_base_ptr = reinterpret_cast<void*>(seg.base_address);
    }
    if (out_size != nullptr) {
        *out_size = seg.size;
    }

    remove_free_block(head);
    previously_freed_ptrs_.erase(head->address);
    destroy_block_node(head);

    total_reserved_bytes_ -= seg.size;
    segments_.erase(seg_it);
    return true;
}

std::vector<uint64_t> BlockManager::find_reclaimable_segments() const {
    std::vector<uint64_t> result;
    for (const auto& kv : segments_) {
        const SegmentMeta& seg = kv.second;
        MemoryBlock* head = seg.head;
        if (head != nullptr &&
            !head->allocated &&
            !head->pending_free &&
            head->in_free_list &&
            head->prev == nullptr &&
            head->next == nullptr &&
            head->size == seg.size) {
            result.push_back(seg.id);
        }
    }
    return result;
}

AllocateResult BlockManager::allocate(
    std::size_t requested_bytes,
    void* stream,
    bool require_same_stream,
    bool use_first_fit,
    bool enable_lifetime_awareness,
    uint64_t timestamp_ns,
    bool record_telemetry
) {
    AllocateResult res;
    if (requested_bytes == 0) {
        return res;
    }

    const std::size_t aligned = buckets_.align_size(requested_bytes);
    if (aligned == 0) {
        return res;
    }

    total_alloc_requests_ += 1;
    const std::size_t target_bucket = buckets_.bucket_for_size(aligned);

    // Determine expected lifetime class from bucket EMA (0 = neutral, 1 = short < 2ms, 2 = long >= 2ms)
    uint8_t desired_lifetime = 0;
    if (enable_lifetime_awareness && bucket_ema_lifetime_ns_[target_bucket] > 0.0) {
        desired_lifetime = (bucket_ema_lifetime_ns_[target_bucket] < 2000000.0) ? 1 : 2;
    }

    MemoryBlock* chosen = nullptr;
    MemoryBlock* fallback_chosen = nullptr;
    MemoryBlock probe;
    probe.size = aligned;
    probe.address = 0;
    std::size_t scanned = 0;

    for (std::size_t b = target_bucket; b < free_lists_.size(); ++b) {
        auto& fl = free_lists_[b];
        if (fl.empty()) {
            continue;
        }
        auto it = (!use_first_fit && b == target_bucket) ? fl.lower_bound(&probe) : fl.begin();
        for (; it != fl.end(); ++it) {
            MemoryBlock* cand = *it;
            scanned += 1;
            if (cand->size < aligned) {
                continue;
            }
            if (require_same_stream &&
                cand->stream != stream &&
                cand->stream != stream_neutral_sentinel()) {
                continue;
            }
            if (!enable_lifetime_awareness || desired_lifetime == 0 ||
                cand->lifetime_class == desired_lifetime || cand->lifetime_class == 0) {
                chosen = cand;
                break;
            }
            if (fallback_chosen == nullptr) {
                fallback_chosen = cand;
            }
        }
        if (chosen != nullptr) {
            break;
        }
    }
    if (chosen == nullptr) {
        chosen = fallback_chosen;
    }

    if (chosen == nullptr) {
        cache_misses_ += 1;
        bucket_misses_[target_bucket] += 1;
        if (record_telemetry) {
            AllocationDecisionRecord d;
            d.timestamp_ns = timestamp_ns;
            d.requested_size = requested_bytes;
            d.aligned_size = aligned;
            d.candidates_scanned = scanned;
            d.strategy = use_first_fit ? "FirstFit" : "BestFit";
            d.reason = "No compatible free block found; driver cudaMalloc required";
            d.cuda_malloc_required = true;
            record_decision(d);
        }
        return res;
    }

    remove_free_block(chosen);

    const bool can_split =
        (chosen->size >= aligned + min_split_bytes_) &&
        (max_split_size_ == 0 || chosen->size <= max_split_size_);

    if (can_split) {
        auto rem = std::make_unique<MemoryBlock>();
        rem->address = chosen->address + aligned;
        rem->size = chosen->size - aligned;
        rem->requested_size = 0;
        rem->segment_id = chosen->segment_id;
        rem->device_id = chosen->device_id;
        rem->stream = chosen->stream;
        rem->lifetime_class = chosen->lifetime_class;
        rem->split_generations = chosen->split_generations + 1;
        rem->prev = chosen;
        rem->next = chosen->next;

        MemoryBlock* rem_raw = rem.get();
        if (chosen->next != nullptr) {
            chosen->next->prev = rem_raw;
        }
        chosen->next = rem_raw;
        chosen->size = aligned;
        chosen->split_generations += 1;

        all_blocks_.emplace(rem_raw, std::move(rem));
        blocks_by_addr_[rem_raw->address] = rem_raw;
        previously_freed_ptrs_.erase(rem_raw->address);
        insert_free_block(rem_raw);

        split_count_ += 1;
        res.was_split = true;
        if (record_telemetry) {
            record_timeline_event(timestamp_ns, "split", rem_raw->address, rem_raw->size, chosen->segment_id, stream);
        }
    }

    chosen->allocated = true;
    chosen->in_free_list = false;
    chosen->pending_free = false;
    chosen->requested_size = requested_bytes;
    chosen->stream = stream;
    chosen->alloc_timestamp_ns = timestamp_ns;
    if (desired_lifetime != 0) {
        chosen->lifetime_class = desired_lifetime;
    }
    previously_freed_ptrs_.erase(chosen->address);

    total_allocated_bytes_ += chosen->size;
    total_requested_bytes_ += requested_bytes;
    allocated_block_count_ += 1;
    peak_allocated_bytes_ = std::max(peak_allocated_bytes_, total_allocated_bytes_);

    cache_hits_ += 1;
    bucket_hits_[target_bucket] += 1;

    if (record_telemetry) {
        record_timeline_event(timestamp_ns, "alloc", chosen->address, chosen->size, chosen->segment_id, stream);
        AllocationDecisionRecord d;
        d.timestamp_ns = timestamp_ns;
        d.requested_size = requested_bytes;
        d.aligned_size = aligned;
        d.candidates_scanned = scanned;
        d.selected_address = chosen->address;
        d.selected_size = chosen->size;
        d.strategy = use_first_fit ? "FirstFit" : "BestFit";
        d.reason = res.was_split
            ? "Selected compatible free block and split remainder"
            : "Selected compatible free block without splitting";
        d.was_split = res.was_split;
        d.cuda_malloc_required = false;
        record_decision(d);
    }

    res.ptr = reinterpret_cast<void*>(chosen->address);
    res.allocated_size = chosen->size;
    res.requested_size = requested_bytes;
    res.segment_id = chosen->segment_id;
    res.success = true;
    res.cache_hit = true;
    return res;
}

FreeStatus BlockManager::free_block(
    void* ptr,
    int device_id,
    bool defer_coalesce,
    void** out_stream,
    std::size_t* out_size,
    uint64_t* out_alloc_ts_ns,
    uint64_t timestamp_ns,
    bool record_telemetry
) {
    if (ptr == nullptr) {
        return FreeStatus::kNullPointer;
    }

    const std::uintptr_t addr = reinterpret_cast<std::uintptr_t>(ptr);
    auto it = blocks_by_addr_.find(addr);
    if (it == blocks_by_addr_.end()) {
        if (previously_freed_ptrs_.count(addr) > 0) {
            double_free_errors_ += 1;
            return FreeStatus::kDoubleFree;
        }
        invalid_free_errors_ += 1;
        return FreeStatus::kInvalidPointer;
    }

    MemoryBlock* block = it->second;
    if (!block->allocated) {
        double_free_errors_ += 1;
        return FreeStatus::kDoubleFree;
    }

    if (device_id >= 0 && block->device_id != device_id) {
        invalid_free_errors_ += 1;
        return FreeStatus::kDeviceMismatch;
    }

    if (out_stream != nullptr) {
        *out_stream = block->stream;
    }
    if (out_size != nullptr) {
        *out_size = block->size;
    }
    if (out_alloc_ts_ns != nullptr) {
        *out_alloc_ts_ns = block->alloc_timestamp_ns;
    }
    if (timestamp_ns > block->alloc_timestamp_ns && block->alloc_timestamp_ns > 0) {
        const std::size_t b_idx = buckets_.bucket_for_size(block->size);
        const double life_ns = static_cast<double>(timestamp_ns - block->alloc_timestamp_ns);
        bucket_ema_lifetime_ns_[b_idx] = (bucket_ema_lifetime_ns_[b_idx] == 0.0)
            ? life_ns
            : (0.8 * bucket_ema_lifetime_ns_[b_idx] + 0.2 * life_ns);
    }

    total_allocated_bytes_ -= block->size;
    total_requested_bytes_ -= block->requested_size;
    allocated_block_count_ -= 1;
    total_frees_ += 1;

    if (record_telemetry) {
        record_timeline_event(timestamp_ns, "free", block->address, block->size, block->segment_id, block->stream);
    }

    block->allocated = false;
    block->requested_size = 0;
    previously_freed_ptrs_.insert(block->address);

    if (defer_coalesce) {
        block->in_free_list = false;
        block->pending_free = true;
        pending_free_bytes_ += block->size;
        pending_free_block_count_ += 1;
    } else {
        coalesce_and_insert(block);
    }

    return FreeStatus::kOk;
}

FreeStatus BlockManager::complete_deferred_free(void* ptr, bool make_stream_neutral) {
    if (ptr == nullptr) {
        return FreeStatus::kNullPointer;
    }

    const std::uintptr_t addr = reinterpret_cast<std::uintptr_t>(ptr);
    auto it = blocks_by_addr_.find(addr);
    if (it == blocks_by_addr_.end()) {
        return FreeStatus::kInvalidPointer;
    }

    MemoryBlock* block = it->second;
    if (!block->pending_free || block->allocated || block->in_free_list) {
        return FreeStatus::kNotDeferred;
    }

    pending_free_bytes_ -= block->size;
    pending_free_block_count_ -= 1;
    block->pending_free = false;
    if (make_stream_neutral) {
        block->stream = stream_neutral_sentinel();
    }

    coalesce_and_insert(block);
    return FreeStatus::kOk;
}

void BlockManager::mark_all_free_blocks_stream_neutral() {
    void* neutral = stream_neutral_sentinel();
    for (auto& kv : segments_) {
        MemoryBlock* cur = kv.second.head;
        while (cur != nullptr) {
            if (cur->in_free_list) {
                cur->stream = neutral;
                if (cur->next != nullptr &&
                    cur->next->in_free_list &&
                    cur->next->segment_id == cur->segment_id &&
                    cur->address + cur->size == cur->next->address) {
                    remove_free_block(cur);
                    while (cur->next != nullptr &&
                           cur->next->in_free_list &&
                           cur->next->segment_id == cur->segment_id &&
                           cur->address + cur->size == cur->next->address) {
                        MemoryBlock* right = cur->next;
                        remove_free_block(right);
                        cur->size += right->size;
                        cur->next = right->next;
                        if (right->next != nullptr) {
                            right->next->prev = cur;
                        }
                        destroy_block_node(right);
                        coalesce_count_ += 1;
                    }
                    insert_free_block(cur);
                }
            }
            cur = cur->next;
        }
    }
}

bool BlockManager::lookup_block(void* ptr, MemoryBlock* out_copy) const {
    if (ptr == nullptr) {
        return false;
    }
    const std::uintptr_t addr = reinterpret_cast<std::uintptr_t>(ptr);
    auto it = blocks_by_addr_.find(addr);
    if (it == blocks_by_addr_.end()) {
        return false;
    }
    if (out_copy != nullptr) {
        *out_copy = *(it->second);
    }
    return true;
}

FragmentationMetrics BlockManager::fragmentation_metrics() const {
    std::size_t largest_free = 0;
    if (!all_free_by_size_.empty()) {
        largest_free = (*all_free_by_size_.rbegin())->size;
    }
    return compute_fragmentation_metrics(
        total_reserved_bytes_,
        total_allocated_bytes_,
        total_requested_bytes_,
        total_free_bytes_,
        pending_free_bytes_,
        largest_free,
        free_block_count_,
        allocated_block_count_,
        pending_free_block_count_
    );
}

BlockManagerStats BlockManager::stats() const {
    BlockManagerStats s;
    s.fragmentation = fragmentation_metrics();
    s.total_alloc_requests = total_alloc_requests_;
    s.cache_hits = cache_hits_;
    s.cache_misses = cache_misses_;
    s.total_frees = total_frees_;
    s.double_free_errors = double_free_errors_;
    s.invalid_free_errors = invalid_free_errors_;
    s.split_count = split_count_;
    s.coalesce_count = coalesce_count_;
    s.segment_count = segments_.size();
    s.peak_allocated_bytes = peak_allocated_bytes_;
    s.peak_reserved_bytes = peak_reserved_bytes_;

    s.bucket_stats.resize(free_lists_.size());
    for (std::size_t b = 0; b < free_lists_.size(); ++b) {
        BucketUtilization bu;
        bu.bucket_index = b;
        bu.upper_bound_bytes = buckets_.bucket_upper_bound(b);
        bu.free_block_count = free_lists_[b].size();
        std::size_t bytes = 0;
        for (const MemoryBlock* blk : free_lists_[b]) {
            bytes += blk->size;
        }
        bu.free_bytes = bytes;
        bu.allocation_hits = bucket_hits_[b];
        bu.allocation_misses = bucket_misses_[b];
        s.bucket_stats[b] = bu;
    }

    return s;
}

void BlockManager::reset_counters() {
    peak_allocated_bytes_ = total_allocated_bytes_;
    peak_reserved_bytes_ = total_reserved_bytes_;
    total_alloc_requests_ = 0;
    cache_hits_ = 0;
    cache_misses_ = 0;
    total_frees_ = 0;
    double_free_errors_ = 0;
    invalid_free_errors_ = 0;
    split_count_ = 0;
    coalesce_count_ = 0;
    std::fill(bucket_hits_.begin(), bucket_hits_.end(), 0);
    std::fill(bucket_misses_.begin(), bucket_misses_.end(), 0);
}

bool BlockManager::validate_invariants(std::string* error_out) const {
    auto fail = [&](const std::string& msg) {
        if (error_out) {
            *error_out = msg;
        }
        return false;
    };

    std::size_t sum_reserved = 0;
    std::size_t sum_alloc = 0;
    std::size_t sum_req = 0;
    std::size_t sum_free = 0;
    std::size_t sum_pending = 0;
    std::size_t cnt_alloc = 0;
    std::size_t cnt_free = 0;
    std::size_t cnt_pending = 0;
    std::size_t cnt_nodes = 0;

    for (const auto& kv : segments_) {
        const SegmentMeta& seg = kv.second;
        sum_reserved += seg.size;

        MemoryBlock* cur = seg.head;
        if (cur == nullptr || cur->prev != nullptr) {
            return fail("Segment head missing or has non-null prev");
        }
        std::uintptr_t expected_addr = seg.base_address;
        std::size_t seg_bytes = 0;

        while (cur != nullptr) {
            cnt_nodes += 1;
            if (cur->segment_id != seg.id) {
                return fail("Block segment_id mismatch");
            }
            if (cur->address != expected_addr) {
                return fail("Contiguity violation inside segment");
            }
            if (cur->size == 0) {
                return fail("Zero-sized block detected");
            }
            const int state_count =
                (cur->allocated ? 1 : 0) +
                (cur->in_free_list ? 1 : 0) +
                (cur->pending_free ? 1 : 0);
            if (state_count != 1) {
                return fail("Block must be in exactly one state");
            }

            if (cur->allocated) {
                sum_alloc += cur->size;
                sum_req += cur->requested_size;
                cnt_alloc += 1;
            } else if (cur->in_free_list) {
                sum_free += cur->size;
                cnt_free += 1;
                if (free_lists_[cur->bucket_index].count(cur) != 1 ||
                    all_free_by_size_.count(cur) != 1) {
                    return fail("Free block missing from free_lists_ or all_free_by_size_");
                }
            } else {
                sum_pending += cur->size;
                cnt_pending += 1;
            }

            // Two adjacent blocks in the same segment must not both be active free-list blocks
            // if their streams are coalesce-compatible
            if (cur->next != nullptr) {
                if (cur->next->prev != cur) {
                    return fail("Doubly-linked list prev/next asymmetry");
                }
                if (cur->in_free_list && cur->next->in_free_list &&
                    streams_can_coalesce(cur->stream, cur->next->stream)) {
                    return fail("Adjacent uncoalesced stream-compatible free blocks inside the same segment");
                }
            }

            expected_addr += cur->size;
            seg_bytes += cur->size;
            cur = cur->next;
        }

        if (seg_bytes != seg.size) {
            return fail("Segment block sizes do not sum to segment size");
        }
    }

    if (cnt_nodes != all_blocks_.size() || cnt_nodes != blocks_by_addr_.size()) {
        return fail("Orphaned block node in all_blocks_ or blocks_by_addr_");
    }
    if (sum_reserved != total_reserved_bytes_ ||
        sum_alloc != total_allocated_bytes_ ||
        sum_req != total_requested_bytes_ ||
        sum_free != total_free_bytes_ ||
        sum_pending != pending_free_bytes_ ||
        cnt_alloc != allocated_block_count_ ||
        cnt_free != free_block_count_ ||
        cnt_pending != pending_free_block_count_) {
        return fail("Accounting counter mismatch with segment walk");
    }
    if (total_reserved_bytes_ != total_allocated_bytes_ + total_free_bytes_ + pending_free_bytes_) {
        return fail("Reserved != allocated + free + pending");
    }
    if (all_free_by_size_.size() != free_block_count_) {
        return fail("all_free_by_size_ size mismatch");
    }

    return true;
}

void BlockManager::set_min_split_bytes(std::size_t bytes) {
    min_split_bytes_ = std::max(buckets_.alignment(), buckets_.align_size(bytes));
}

void BlockManager::record_timeline_event(
    uint64_t ts_ns,
    const std::string& type,
    std::uintptr_t addr,
    std::size_t size,
    uint64_t seg_id,
    void* stream
) {
    MemoryTimelineEvent ev;
    ev.timestamp_ns = ts_ns;
    ev.event_type = type;
    ev.address = addr;
    ev.size = size;
    ev.segment_id = seg_id;
    ev.stream_id = reinterpret_cast<std::uintptr_t>(stream);
    timeline_.push_back(std::move(ev));
    if (timeline_.size() > kMaxTimelineEvents) {
        timeline_.pop_front();
    }
}

void BlockManager::record_decision(const AllocationDecisionRecord& rec) {
    decisions_.push_back(rec);
    if (decisions_.size() > kMaxDecisionRecords) {
        decisions_.pop_front();
    }
}

void BlockManager::snapshot_blocks(
    std::vector<SegmentSnapshot>& out_segments,
    std::vector<BlockSnapshot>& out_blocks
) const {
    out_segments.clear();
    out_blocks.clear();
    for (const auto& kv : segments_) {
        const SegmentMeta& seg = kv.second;
        SegmentSnapshot ss;
        ss.segment_id = seg.id;
        ss.base_address = seg.base_address;
        ss.size = seg.size;
        ss.device_id = seg.device_id;
        out_segments.push_back(ss);

        MemoryBlock* cur = seg.head;
        while (cur != nullptr) {
            BlockSnapshot bs;
            bs.address = cur->address;
            bs.size = cur->size;
            bs.requested_size = cur->requested_size;
            bs.segment_id = cur->segment_id;
            bs.device_id = cur->device_id;
            bs.stream_id = reinterpret_cast<std::uintptr_t>(cur->stream);
            bs.state = cur->allocated ? "allocated" : (cur->pending_free ? "pending_free" : "free");
            bs.alloc_timestamp_ns = cur->alloc_timestamp_ns;
            bs.lifetime_class = cur->lifetime_class;
            bs.split_generations = cur->split_generations;
            bs.coalesce_generations = cur->coalesce_generations;
            out_blocks.push_back(std::move(bs));
            cur = cur->next;
        }
    }
}

std::vector<MemoryTimelineEvent> BlockManager::timeline_events() const {
    return {timeline_.begin(), timeline_.end()};
}

std::vector<AllocationDecisionRecord> BlockManager::decision_logs() const {
    return {decisions_.begin(), decisions_.end()};
}

} // namespace gpu_aware
