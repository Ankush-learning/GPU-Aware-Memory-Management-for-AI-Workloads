#include "size_buckets.h"

#include <algorithm>
#include <limits>
#include <stdexcept>

namespace gpu_aware {

namespace {

bool is_power_of_two(std::size_t v) noexcept {
    return v != 0 && (v & (v - 1)) == 0;
}

} // namespace

std::vector<std::size_t> SizeBuckets::default_upper_bounds() {
    // 21 classes from 512 B up to 512 MiB (+ implicit overflow bucket > 512 MiB)
    std::vector<std::size_t> bounds;
    bounds.reserve(21);
    std::size_t sz = 512;
    for (int i = 0; i < 21; ++i) {
        bounds.push_back(sz);
        sz <<= 1;
    }
    return bounds;
}

SizeBuckets::SizeBuckets(const SizeBucketConfig& config)
    : alignment_(config.alignment) {
    if (alignment_ < 16 || !is_power_of_two(alignment_)) {
        throw std::invalid_argument("SizeBuckets alignment must be a power of two >= 16 bytes");
    }

    std::vector<std::size_t> raw_bounds =
        config.upper_bounds.empty() ? default_upper_bounds() : config.upper_bounds;

    upper_bounds_.reserve(raw_bounds.size());
    for (std::size_t b : raw_bounds) {
        if (b == 0) {
            throw std::invalid_argument("SizeBuckets upper_bound must be > 0");
        }
        std::size_t aligned = align_size(b);
        if (aligned == 0) {
            throw std::invalid_argument("SizeBuckets upper_bound overflow during alignment");
        }
        upper_bounds_.push_back(aligned);
    }

    std::sort(upper_bounds_.begin(), upper_bounds_.end());
    upper_bounds_.erase(std::unique(upper_bounds_.begin(), upper_bounds_.end()), upper_bounds_.end());
}

std::size_t SizeBuckets::align_size(std::size_t requested_bytes) const noexcept {
    if (requested_bytes == 0) {
        return 0;
    }
    const std::size_t mask = alignment_ - 1;
    if (requested_bytes > (std::numeric_limits<std::size_t>::max)() - mask) {
        return 0;
    }
    return (requested_bytes + mask) & ~mask;
}

std::size_t SizeBuckets::bucket_for_size(std::size_t aligned_bytes) const noexcept {
    auto it = std::lower_bound(upper_bounds_.begin(), upper_bounds_.end(), aligned_bytes);
    return static_cast<std::size_t>(it - upper_bounds_.begin());
}

std::size_t SizeBuckets::bucket_upper_bound(std::size_t bucket_index) const noexcept {
    if (bucket_index < upper_bounds_.size()) {
        return upper_bounds_[bucket_index];
    }
    return 0; // Overflow bucket
}

} // namespace gpu_aware
