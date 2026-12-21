#include "adaptive_controller.h"

#include <algorithm>
#include <cmath>
#include <sstream>

namespace gpu_aware {

AdaptivePolicyController::AdaptivePolicyController(const AdaptiveConfig& cfg)
    : config_(cfg) {}

void AdaptivePolicyController::configure(const AdaptiveConfig& cfg, const PolicyState& initial_policy) {
    config_ = cfg;
    policy_ = initial_policy;
    default_policy_ = initial_policy;
    policy_.retention_threshold = cfg.retention_threshold;
    default_policy_.retention_threshold = cfg.retention_threshold;
}

void AdaptivePolicyController::reset(const PolicyState& initial_policy) {
    policy_ = initial_policy;
    default_policy_ = initial_policy;
    current_class_ = WorkloadClass::kStable;
    class_reason_ = "Reset to baseline";
    total_ops_ = 0;
    ops_since_last_change_ = 0;
    window_start_ns_ = 0;
    window_ops_count_ = 0;
    window_hits_ = 0;
    recent_sizes_.clear();
    recent_streams_.clear();
    ema_alloc_freq_ = 0.0;
    peak_alloc_freq_ = 0.0;
    ema_lifetime_us_ = 0.0;
    ema_internal_frag_ = 0.0;
    ema_external_frag_ = 0.0;
    predicted_pressure_ = 0.0;
    actual_pressure_ = 0.0;
    prediction_error_ema_ = 0.0;
    prediction_samples_ = 0;
    small_allocs_ = 0;
    medium_allocs_ = 0;
    large_allocs_ = 0;
    last_ooms_ = 0;
    reclamation_count_ = 0;
    reclaimed_bytes_total_ = 0;
    last_reclamation_latency_us_ = 0.0;
    policy_history_.clear();
    reclamation_history_.clear();
}

void AdaptivePolicyController::record_alloc(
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
) {
    total_ops_ += 1;
    ops_since_last_change_ += 1;
    window_ops_count_ += 1;
    if (cache_hit) {
        window_hits_ += 1;
    }

    if (bytes <= 64 * 1024) {
        small_allocs_ += 1;
    } else if (bytes <= 1024 * 1024) {
        medium_allocs_ += 1;
    } else {
        large_allocs_ += 1;
    }

    recent_sizes_.push_back(bytes);
    if (recent_sizes_.size() > config_.window_ops) {
        recent_sizes_.pop_front();
    }

    if (stream != nullptr) {
        recent_streams_.insert(stream);
    }

    ema_internal_frag_ = 0.85 * ema_internal_frag_ + 0.15 * internal_frag;
    ema_external_frag_ = 0.85 * ema_external_frag_ + 0.15 * external_frag;

    if (window_start_ns_ == 0) {
        window_start_ns_ = timestamp_ns;
    } else if (window_ops_count_ >= 16 && timestamp_ns > window_start_ns_) {
        const double elapsed_s = static_cast<double>(timestamp_ns - window_start_ns_) / 1e9;
        if (elapsed_s > 1e-6) {
            const double inst_freq = static_cast<double>(window_ops_count_) / elapsed_s;
            ema_alloc_freq_ = (ema_alloc_freq_ == 0.0) ? inst_freq : (0.7 * ema_alloc_freq_ + 0.3 * inst_freq);
            peak_alloc_freq_ = std::max(peak_alloc_freq_, inst_freq);
        }
        window_start_ns_ = timestamp_ns;
        window_ops_count_ = 0;
        window_hits_ = 0;
        if (total_ops_ % (config_.window_ops * 2) == 0) {
            recent_streams_.clear();
        }
    }

    // Update actual pressure & prediction error
    double vram_used_ratio = 0.0;
    if (phys_total_bytes > 0 && phys_total_bytes >= phys_free_bytes) {
        vram_used_ratio = static_cast<double>(phys_total_bytes - phys_free_bytes) / static_cast<double>(phys_total_bytes);
    } else if (reserved_bytes > 0) {
        vram_used_ratio = static_cast<double>(reserved_bytes - free_bytes) / static_cast<double>(reserved_bytes);
    }
    const double oom_boost = (recent_ooms > last_ooms_) ? 0.25 : 0.0;
    actual_pressure_ = std::min(1.0, std::max(0.0, 0.7 * vram_used_ratio + 0.3 * external_frag + oom_boost));

    if (prediction_samples_ > 0) {
        const double err = std::abs(predicted_pressure_ - actual_pressure_);
        prediction_error_ema_ = 0.85 * prediction_error_ema_ + 0.15 * err;
    }
    prediction_samples_ += 1;

    // Forecast upcoming pressure using moving-average trend
    const double freq_factor = std::min(1.0, ema_alloc_freq_ / 10000.0);
    const double pool_used_ratio = (reserved_bytes > 0)
        ? static_cast<double>(reserved_bytes - free_bytes) / static_cast<double>(reserved_bytes)
        : 0.0;
    predicted_pressure_ = std::min(
        1.0,
        std::max(0.0, 0.50 * actual_pressure_ + 0.30 * pool_used_ratio + 0.20 * freq_factor)
    );
}

void AdaptivePolicyController::record_free(uint64_t lifetime_ns, uint64_t /*timestamp_ns*/) {
    const double life_us = static_cast<double>(lifetime_ns) / 1000.0;
    ema_lifetime_us_ = (ema_lifetime_us_ == 0.0) ? life_us : (0.8 * ema_lifetime_us_ + 0.2 * life_us);
}

void AdaptivePolicyController::log_change(
    uint64_t ts,
    const std::string& param,
    const std::string& prev_val,
    const std::string& new_val,
    const std::string& metric,
    const std::string& reason
) {
    if (prev_val == new_val) return;
    PolicyChangeRecord rec;
    rec.timestamp_ns = ts;
    rec.parameter = param;
    rec.previous_value = prev_val;
    rec.new_value = new_val;
    rec.trigger_metric = metric;
    rec.reason = reason;
    rec.workload_class = current_class_;
    policy_history_.push_back(std::move(rec));
    if (policy_history_.size() > kMaxHistory) {
        policy_history_.pop_front();
    }
}

bool AdaptivePolicyController::evaluate_and_adapt(
    uint64_t timestamp_ns,
    std::size_t reserved_bytes,
    std::size_t free_bytes,
    std::size_t /*phys_free_bytes*/,
    std::size_t /*phys_total_bytes*/,
    uint64_t recent_ooms
) {
    // 1. Compute size variance ratio
    double mean_sz = 0.0;
    double stddev_ratio = 0.0;
    if (!recent_sizes_.empty()) {
        for (std::size_t s : recent_sizes_) mean_sz += static_cast<double>(s);
        mean_sz /= static_cast<double>(recent_sizes_.size());
        if (mean_sz > 0.0 && recent_sizes_.size() > 1) {
            double var = 0.0;
            for (std::size_t s : recent_sizes_) {
                const double d = static_cast<double>(s) - mean_sz;
                var += d * d;
            }
            var /= static_cast<double>(recent_sizes_.size());
            stddev_ratio = std::sqrt(var) / mean_sz;
        }
    }

    // 2. Deterministic workload classification
    const bool oom_spike = (recent_ooms > last_ooms_);
    last_ooms_ = recent_ooms;

    if (actual_pressure_ >= 0.80 || oom_spike) {
        current_class_ = WorkloadClass::kMemoryPressure;
        class_reason_ = oom_spike
            ? "OOM recovery triggered under memory pressure"
            : "VRAM/pool pressure >= 0.80";
    } else if (recent_streams_.size() >= 2) {
        current_class_ = WorkloadClass::kMultiStream;
        class_reason_ = "Multiple active CUDA streams (" + std::to_string(recent_streams_.size()) + ")";
    } else if (ema_alloc_freq_ >= 4000.0 && ema_lifetime_us_ > 0.0 && ema_lifetime_us_ <= 2500.0) {
        current_class_ = WorkloadClass::kHighChurn;
        class_reason_ = "High allocation rate with short lifetimes";
    } else if (peak_alloc_freq_ > 0.0 && ema_alloc_freq_ > 0.0 && (peak_alloc_freq_ / ema_alloc_freq_) >= 2.5) {
        current_class_ = WorkloadClass::kBursty;
        class_reason_ = "Peak-to-average allocation rate >= 2.5x";
    } else if (stddev_ratio >= 0.65) {
        current_class_ = WorkloadClass::kVariableSize;
        class_reason_ = "High tensor size variance (CV >= 0.65)";
    } else {
        current_class_ = WorkloadClass::kStable;
        class_reason_ = "Consistent allocation sizes and steady reuse";
    }

    // 3. Adaptive policy updates (bounded & cooldown-guarded)
    if (config_.enable_adaptive && ops_since_last_change_ >= config_.cooldown_ops) {
        ops_since_last_change_ = 0;

        if (current_class_ == WorkloadClass::kVariableSize) {
            if (policy_.min_split_bytes != 512) {
                log_change(timestamp_ns, "min_split_bytes",
                    std::to_string(policy_.min_split_bytes), "512",
                    "size_stddev_ratio=" + std::to_string(stddev_ratio),
                    "Tighten split threshold to 512 B for variable tensor sizes");
                policy_.min_split_bytes = 512;
            }
            if (policy_.search_strategy != SearchStrategy::kBestFit) {
                log_change(timestamp_ns, "search_strategy", "FirstFit", "BestFit",
                    "size_stddev_ratio", "Use BestFit to minimize leftover fragments");
                policy_.search_strategy = SearchStrategy::kBestFit;
            }
        } else if (current_class_ == WorkloadClass::kHighChurn) {
            if (policy_.min_split_bytes != 1024) {
                log_change(timestamp_ns, "min_split_bytes",
                    std::to_string(policy_.min_split_bytes), "1024",
                    "alloc_freq=" + std::to_string(static_cast<uint64_t>(ema_alloc_freq_)),
                    "Increase min_split_bytes to 1024 B to curb tiny fragment churn");
                policy_.min_split_bytes = 1024;
            }
            if (policy_.search_strategy != SearchStrategy::kFirstFit) {
                log_change(timestamp_ns, "search_strategy", "BestFit", "FirstFit",
                    "alloc_freq", "Switch to FirstFit for lower search overhead under high churn");
                policy_.search_strategy = SearchStrategy::kFirstFit;
            }
        } else if (current_class_ == WorkloadClass::kBursty) {
            const std::size_t target_small = 4 * 1024 * 1024;
            if (policy_.small_slab_bytes != target_small) {
                log_change(timestamp_ns, "small_slab_bytes",
                    std::to_string(policy_.small_slab_bytes), std::to_string(target_small),
                    "burst_ratio", "Grow small slab to 4 MiB to absorb allocation bursts");
                policy_.small_slab_bytes = target_small;
            }
        } else if (current_class_ == WorkloadClass::kMemoryPressure) {
            const std::size_t target_small = 2 * 1024 * 1024;
            if (policy_.small_slab_bytes != target_small) {
                log_change(timestamp_ns, "small_slab_bytes",
                    std::to_string(policy_.small_slab_bytes), std::to_string(target_small),
                    "actual_pressure=" + std::to_string(actual_pressure_),
                    "Shrink slab growth to 2 MiB under memory pressure");
                policy_.small_slab_bytes = target_small;
            }
            if (policy_.retention_threshold != 0.40) {
                log_change(timestamp_ns, "retention_threshold",
                    std::to_string(policy_.retention_threshold), "0.40",
                    "actual_pressure", "Lower cache retention threshold to reclaim idle slabs");
                policy_.retention_threshold = 0.40;
            }
        } else if (current_class_ == WorkloadClass::kStable) {
            if (policy_.min_split_bytes != default_policy_.min_split_bytes) {
                log_change(timestamp_ns, "min_split_bytes",
                    std::to_string(policy_.min_split_bytes), std::to_string(default_policy_.min_split_bytes),
                    "stable_workload", "Restore baseline min_split_bytes for stable workload");
                policy_.min_split_bytes = default_policy_.min_split_bytes;
            }
            if (policy_.retention_threshold != config_.retention_threshold) {
                log_change(timestamp_ns, "retention_threshold",
                    std::to_string(policy_.retention_threshold), std::to_string(config_.retention_threshold),
                    "stable_workload", "Restore baseline cache retention for reuse");
                policy_.retention_threshold = config_.retention_threshold;
            }
        }
    }

    // 4. Predictive reclamation trigger
    if (!config_.enable_predictive_reclamation) {
        return false;
    }
    if (reserved_bytes == 0 || free_bytes == 0) {
        return false;
    }
    const double free_ratio = static_cast<double>(free_bytes) / static_cast<double>(reserved_bytes);
    return (predicted_pressure_ >= config_.pressure_threshold) && (free_ratio >= policy_.retention_threshold);
}

void AdaptivePolicyController::record_reclamation(
    uint64_t timestamp_ns,
    std::size_t reclaimed_bytes,
    double latency_us,
    const std::string& reason
) {
    reclamation_count_ += 1;
    reclaimed_bytes_total_ += static_cast<uint64_t>(reclaimed_bytes);
    last_reclamation_latency_us_ = latency_us;

    ReclamationRecord rec;
    rec.timestamp_ns = timestamp_ns;
    rec.predicted_pressure = predicted_pressure_;
    rec.actual_pressure = actual_pressure_;
    rec.reclaimed_bytes = reclaimed_bytes;
    rec.latency_us = latency_us;
    rec.reason = reason;
    reclamation_history_.push_back(std::move(rec));
    if (reclamation_history_.size() > kMaxHistory) {
        reclamation_history_.pop_front();
    }
}

WorkloadSnapshot AdaptivePolicyController::snapshot() const {
    WorkloadSnapshot s;
    s.classification = current_class_;
    s.classification_reason = class_reason_;
    s.total_ops_observed = total_ops_;
    s.alloc_freq_ops_per_sec = ema_alloc_freq_;

    if (!recent_sizes_.empty()) {
        double mean = 0.0;
        for (std::size_t sz : recent_sizes_) mean += static_cast<double>(sz);
        mean /= static_cast<double>(recent_sizes_.size());
        s.avg_alloc_bytes = mean;
        if (mean > 0.0 && recent_sizes_.size() > 1) {
            double var = 0.0;
            for (std::size_t sz : recent_sizes_) {
                const double d = static_cast<double>(sz) - mean;
                var += d * d;
            }
            s.size_stddev_ratio = std::sqrt(var / static_cast<double>(recent_sizes_.size())) / mean;
        }
    }

    s.avg_lifetime_us = ema_lifetime_us_;
    s.cache_hit_rate = (window_ops_count_ > 0)
        ? (static_cast<double>(window_hits_) / static_cast<double>(window_ops_count_))
        : 0.0;
    s.external_fragmentation = ema_external_frag_;
    s.internal_fragmentation = ema_internal_frag_;
    s.active_streams = recent_streams_.size();
    s.predicted_pressure = predicted_pressure_;
    s.actual_pressure = actual_pressure_;
    s.prediction_accuracy = std::max(0.0, 1.0 - prediction_error_ema_);
    s.small_allocs = small_allocs_;
    s.medium_allocs = medium_allocs_;
    s.large_allocs = large_allocs_;
    s.reclamation_count = reclamation_count_;
    s.reclaimed_bytes_total = reclaimed_bytes_total_;
    s.last_reclamation_latency_us = last_reclamation_latency_us_;
    return s;
}

std::vector<PolicyChangeRecord> AdaptivePolicyController::policy_history() const {
    return {policy_history_.begin(), policy_history_.end()};
}

std::vector<ReclamationRecord> AdaptivePolicyController::reclamation_history() const {
    return {reclamation_history_.begin(), reclamation_history_.end()};
}

} // namespace gpu_aware
