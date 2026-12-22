#pragma once

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <string>
#include <vector>

namespace gpu_aware {

struct PredictorWeights {
    bool enabled = false;
    double bias = 0.0;
    double w_alloc_mb = 1.0;
    double w_delta_alloc_mb = 0.5;
    double w_alloc_rate_kops = 0.0;
    double w_mean_req_mb = 0.0;
    double w_free_ratio = 0.0;
    double reclaim_threshold_mb = 256.0;
    double min_free_ratio_to_reclaim = 0.25;
    uint32_t sample_interval_ops = 1;
    uint32_t model_version = 1;
};

struct TraceSample {
    uint64_t op_index = 0;
    uint64_t timestamp_ns = 0;
    uint32_t model_version = 1;
    double alloc_mb = 0.0;
    double reserved_mb = 0.0;
    double free_mb = 0.0;
    double delta_alloc_mb = 0.0;
    double alloc_rate_kops = 0.0;
    double mean_req_mb = 0.0;
    double free_ratio = 0.0;
    double predicted_demand_mb = 0.0;
    double reclaimed_mb = 0.0;
};

class PredictorEngine {
public:
    void set_weights(const PredictorWeights& w) noexcept;
    const PredictorWeights& weights() const noexcept { return weights_; }

    void set_trace_enabled(bool enabled) noexcept { trace_enabled_ = enabled; }
    bool trace_enabled() const noexcept { return trace_enabled_; }

    void reset();

    // Called on allocate/deallocate; returns true if preemptive reclamation should run now.
    bool on_operation(
        uint64_t timestamp_ns,
        std::size_t allocated_bytes,
        std::size_t reserved_bytes,
        std::size_t free_bytes,
        std::size_t requested_bytes
    );

    void record_reclamation(std::size_t reclaimed_bytes, uint64_t latency_ns = 0);

    std::string export_trace_json(int device_id) const;

    uint64_t predictions_made() const noexcept { return predictions_made_; }
    uint64_t preemptive_reclaims() const noexcept { return preemptive_reclaims_; }
    uint64_t bytes_reclaimed() const noexcept { return bytes_reclaimed_; }
    double last_predicted_mb() const noexcept { return last_predicted_mb_; }
    uint32_t model_version() const noexcept { return model_version_.load(std::memory_order_acquire); }
    uint64_t weight_updates() const noexcept { return weight_updates_; }
    double reclaim_latency_ms_total() const noexcept {
        return static_cast<double>(reclaim_latency_ns_total_) / 1e6;
    }

private:
    PredictorWeights weights_{};
    bool trace_enabled_ = false;
    std::atomic<uint32_t> model_version_{1};
    uint64_t weight_updates_ = 0;
    uint64_t reclaim_latency_ns_total_ = 0;

    uint64_t op_count_ = 0;
    uint64_t last_reclaim_op_ = 0;
    uint64_t window_start_ns_ = 0;
    uint64_t window_ops_ = 0;
    double prev_alloc_mb_ = 0.0;
    double ema_alloc_rate_kops_ = 0.0;
    double ema_req_mb_ = 0.0;

    uint64_t predictions_made_ = 0;
    uint64_t preemptive_reclaims_ = 0;
    uint64_t bytes_reclaimed_ = 0;
    double last_predicted_mb_ = 0.0;

    std::deque<TraceSample> trace_;
    static constexpr std::size_t kMaxTraceSamples = 128;
    static constexpr uint64_t kReclaimCooldownOps = 4096;
    static constexpr std::size_t kMinFreeBytesToReclaim = 128ULL * 1024ULL * 1024ULL;
};

} // namespace gpu_aware
