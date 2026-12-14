#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

namespace gpu_aware {

struct SizeBucketConfig {
    std::size_t alignment = 512;
    std::vector<std::size_t> upper_bounds;
};

struct BucketUtilization {
    std::size_t bucket_index = 0;
    std::size_t upper_bound_bytes = 0;  // 0 indicates overflow (unbounded) bucket
    std::size_t free_block_count = 0;
    std::size_t free_bytes = 0;
    uint64_t allocation_hits = 0;
    uint64_t allocation_misses = 0;
};

/**
 * Manages power-of-two (or user-configured) size classes and alignment rounding
 * for GPU memory pool free lists.
 */
class SizeBuckets {
public:
    explicit SizeBuckets(const SizeBucketConfig& config = SizeBucketConfig{});

    std::size_t alignment() const noexcept { return alignment_; }
    std::size_t bucket_count() const noexcept { return upper_bounds_.size() + 1; }

    std::size_t align_size(std::size_t requested_bytes) const noexcept;
    std::size_t bucket_for_size(std::size_t aligned_bytes) const noexcept;
    std::size_t bucket_upper_bound(std::size_t bucket_index) const noexcept;

    const std::vector<std::size_t>& upper_bounds() const noexcept { return upper_bounds_; }

    static std::vector<std::size_t> default_upper_bounds();

private:
    std::size_t alignment_ = 512;
    std::vector<std::size_t> upper_bounds_;
};

} // namespace gpu_aware
