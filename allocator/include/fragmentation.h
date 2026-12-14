#pragma once

#include <cstddef>
#include <string>

namespace gpu_aware {

/**
 * Tracks allocator-owned pool memory breakdown and fragmentation metrics.
 *
 * Note: total_reserved_bytes represents device memory slabs currently held by
 * this allocator instance; it is distinct from physical GPU free memory reported
 * by cudaMemGetInfo.
 */
struct FragmentationMetrics {
    std::size_t total_reserved_bytes = 0;
    std::size_t total_allocated_bytes = 0;
    std::size_t total_requested_bytes = 0;
    std::size_t total_free_bytes = 0;
    std::size_t pending_free_bytes = 0;
    std::size_t largest_free_block_bytes = 0;
    std::size_t free_block_count = 0;
    std::size_t allocated_block_count = 0;
    std::size_t pending_free_block_count = 0;
    std::size_t internal_fragmentation_bytes = 0;
    double internal_fragmentation_ratio = 0.0;
    double external_fragmentation_ratio = 0.0;
    double pool_utilization_ratio = 0.0;
};

FragmentationMetrics compute_fragmentation_metrics(
    std::size_t total_reserved_bytes,
    std::size_t total_allocated_bytes,
    std::size_t total_requested_bytes,
    std::size_t total_free_bytes,
    std::size_t pending_free_bytes,
    std::size_t largest_free_block_bytes,
    std::size_t free_block_count,
    std::size_t allocated_block_count,
    std::size_t pending_free_block_count
);

std::string format_fragmentation_summary(const FragmentationMetrics& metrics);

} // namespace gpu_aware
