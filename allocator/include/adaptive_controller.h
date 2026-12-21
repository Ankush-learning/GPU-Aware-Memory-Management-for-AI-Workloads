#pragma once

#include <cstddef>
#include <cstdint>
#include <deque>
#include <string>
#include <unordered_set>
#include <vector>

namespace gpu_aware {

enum class WorkloadClass : int {
    kStable = 0,
    kBursty = 1,
    kVariableSize = 2,
    kHighChurn = 3,
    kMultiStream = 4,
    kMemoryPressure = 5,
};

inline const char* workload_class_name(WorkloadClass wc) noexcept {
    switch (wc) {
        case WorkloadClass::kStable: return "Stable";
        case WorkloadClass::kBursty: return "Bursty";
        case WorkloadClass::kVariableSize: return "VariableSize";
        case WorkloadClass::kHighChurn: return "HighChurn";
        case WorkloadClass::kMultiStream: return "MultiStream";
        case WorkloadClass::kMemoryPressure: return "MemoryPressure";
    }
    return "Stable";
}

enum class SearchStrategy : int {
    kBestFit = 0,
    kFirstFit = 1,
};

struct AdaptiveConfig {
    bool enable_adaptive = false;
    bool enable_predictive_reclamation = false;
    bool enable_lifetime_awareness = false;
    std::size_t window_ops = 64;
    std::size_t cooldown_ops = 32;
    double pressure_threshold = 0.75;
    double retention_threshold = 0.65;
};

struct PolicyState {
    std::size_t min_split_bytes = 512;
    std::size_t small_slab_bytes = 2 * 1024 * 1024;
    std::size_t large_slab_bytes = 20 * 1024 * 1024;
    double retention_threshold = 0.65;
    SearchStrategy search_strategy = SearchStrategy::kBestFit;
};

struct PolicyChangeRecord {
    uint64_t timestamp_ns = 0;
    std::string parameter;
    std::string previous_value;
    std::string new_value;
    std::string trigger_metric;
    std::string reason;
    WorkloadClass workload_class = WorkloadClass::kStable;
};

struct ReclamationRecord {
    uint64_t timestamp_ns = 0;
    double predicted_pressure = 0.0;
    double actual_pressure = 0.0;
    std::size_t reclaimed_bytes = 0;
    double latency_us = 0.0;
    std::string reason;
};

struct WorkloadSnapshot {
    WorkloadClass classification = WorkloadClass::kStable;
    std::string classification_reason = "Initial state";
    uint64_t total_ops_observed = 0;
    double alloc_freq_ops_per_sec = 0.0;
    double avg_alloc_bytes = 0.0;
    double size_stddev_ratio = 0.0;
    double avg_lifetime_us = 0.0;
    double cache_hit_rate = 0.0;
    double external_fragmentation = 0.0;
    double internal_fragmentation = 0.0;
    std::size_t active_streams = 0;
    double predicted_pressure = 0.0;
    double actual_pressure = 0.0;
    double prediction_accuracy = 1.0;
    uint64_t small_allocs = 0;
    uint64_t medium_allocs = 0;
    uint64_t large_allocs = 0;
    uint64_t reclamation_count = 0;
    uint64_t reclaimed_bytes_total = 0;
    double last_reclamation_latency_us = 0.0;
};

class AdaptivePolicyController {
public:
    explicit AdaptivePolicyController(const AdaptiveConfig& cfg = AdaptiveConfig{});

    void configure(const AdaptiveConfig& cfg, const PolicyState& initial_policy);
    void reset(const PolicyState& initial_policy);

    void record_alloc(
        std::size_t bytes,
        void* stream,
        bool cache_hit,
        uint64_t timestamp_ns,
        double internal_frag,
        double external_frag,
        std::size_t reserved_bytes,
        std::size_t free_bytes,
        std::size_t phys_free_bytes,
        std::size_t phys_total_bytes,
        uint64_t recent_ooms
    );

    void record_free(uint64_t lifetime_ns, uint64_t timestamp_ns);

    // Evaluates workload classification, updates policy if adaptive mode is enabled (respecting cooldown),
    // and returns true if predictive reclamation should run now.
    bool evaluate_and_adapt(
        uint64_t timestamp_ns,
        std::size_t reserved_bytes,
        std::size_t free_bytes,
        std::size_t phys_free_bytes,
        std::size_t phys_total_bytes,
        uint64_t recent_ooms
    );

    void record_reclamation(
        uint64_t timestamp_ns,
        std::size_t reclaimed_bytes,
        double latency_us,
        const std::string& reason
    );

    const AdaptiveConfig& config() const noexcept { return config_; }
    const PolicyState& policy() const noexcept { return policy_; }
    WorkloadSnapshot snapshot() const;
    std::vector<PolicyChangeRecord> policy_history() const;
    std::vector<ReclamationRecord> reclamation_history() const;

private:
    void log_change(
        uint64_t ts,
        const std::string& param,
        const std::string& prev_val,
        const std::string& new_val,
        const std::string& metric,
        const std::string& reason
    );

    AdaptiveConfig config_{};
    PolicyState policy_{};
    PolicyState default_policy_{};

    WorkloadClass current_class_ = WorkloadClass::kStable;
    std::string class_reason_ = "Default steady-state profile";

    uint64_t total_ops_ = 0;
    uint64_t ops_since_last_change_ = 0;
    uint64_t window_start_ns_ = 0;
    uint64_t window_ops_count_ = 0;
    uint64_t window_hits_ = 0;

    std::deque<std::size_t> recent_sizes_;
    std::unordered_set<void*> recent_streams_;

    double ema_alloc_freq_ = 0.0;
    double peak_alloc_freq_ = 0.0;
    double ema_lifetime_us_ = 0.0;
    double ema_internal_frag_ = 0.0;
    double ema_external_frag_ = 0.0;
    double predicted_pressure_ = 0.0;
    double actual_pressure_ = 0.0;
    double prediction_error_ema_ = 0.0;
    uint64_t prediction_samples_ = 0;

    uint64_t small_allocs_ = 0;
    uint64_t medium_allocs_ = 0;
    uint64_t large_allocs_ = 0;
    uint64_t last_ooms_ = 0;

    uint64_t reclamation_count_ = 0;
    uint64_t reclaimed_bytes_total_ = 0;
    double last_reclamation_latency_us_ = 0.0;

    std::deque<PolicyChangeRecord> policy_history_;
    std::deque<ReclamationRecord> reclamation_history_;
    static constexpr std::size_t kMaxHistory = 128;
};

} // namespace gpu_aware
