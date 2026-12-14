#include "fragmentation.h"

#include <algorithm>
#include <sstream>

namespace gpu_aware {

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
) {
    FragmentationMetrics m;
    m.total_reserved_bytes = total_reserved_bytes;
    m.total_allocated_bytes = total_allocated_bytes;
    m.total_requested_bytes = total_requested_bytes;
    m.total_free_bytes = total_free_bytes;
    m.pending_free_bytes = pending_free_bytes;
    m.largest_free_block_bytes = largest_free_block_bytes;
    m.free_block_count = free_block_count;
    m.allocated_block_count = allocated_block_count;
    m.pending_free_block_count = pending_free_block_count;

    m.internal_fragmentation_bytes =
        (total_allocated_bytes >= total_requested_bytes)
            ? (total_allocated_bytes - total_requested_bytes)
            : 0;

    m.internal_fragmentation_ratio =
        (total_allocated_bytes > 0)
            ? static_cast<double>(m.internal_fragmentation_bytes) / static_cast<double>(total_allocated_bytes)
            : 0.0;

    // External Fragmentation = 1 - (Largest Free Block / Total Free Memory)
    // Explicitly guarded against division by zero when no free bytes exist.
    if (total_free_bytes == 0) {
        m.external_fragmentation_ratio = 0.0;
    } else {
        const double ratio = 1.0 - (
            static_cast<double>(largest_free_block_bytes) /
            static_cast<double>(total_free_bytes)
        );
        m.external_fragmentation_ratio = std::max(0.0, std::min(1.0, ratio));
    }

    m.pool_utilization_ratio =
        (total_reserved_bytes > 0)
            ? static_cast<double>(total_allocated_bytes) / static_cast<double>(total_reserved_bytes)
            : 0.0;

    return m;
}

std::string format_fragmentation_summary(const FragmentationMetrics& m) {
    std::ostringstream oss;
    oss << "reserved=" << m.total_reserved_bytes
        << "B allocated=" << m.total_allocated_bytes
        << "B free=" << m.total_free_bytes
        << "B largest_free=" << m.largest_free_block_bytes
        << "B free_blocks=" << m.free_block_count
        << " alloc_blocks=" << m.allocated_block_count
        << " internal_frag=" << (m.internal_fragmentation_ratio * 100.0) << "%"
        << " external_frag=" << (m.external_fragmentation_ratio * 100.0) << "%";
    return oss.str();
}

} // namespace gpu_aware
