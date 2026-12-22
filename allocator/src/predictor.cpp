#include "predictor.h"

#include <algorithm>
#include <cmath>
#include <iomanip>
#include <sstream>

namespace gpu_aware {

void PredictorEngine::set_weights(const PredictorWeights& w) noexcept {
    // Reject non-finite weights to keep allocation fast path numerically safe.
    if (!std::isfinite(w.bias) || !std::isfinite(w.w_alloc_mb) ||
        !std::isfinite(w.w_delta_alloc_mb) || !std::isfinite(w.w_alloc_rate_kops) ||
        !std::isfinite(w.w_mean_req_mb) || !std::isfinite(w.w_free_ratio) ||
        !std::isfinite(w.reclaim_threshold_mb) || !std::isfinite(w.min_free_ratio_to_reclaim)) {
        return;
    }
    weights_ = w;
    if (weights_.sample_interval_ops == 0) {
        weights_.sample_interval_ops = 1;
    }
    if (weights_.model_version == 0) {
        weights_.model_version = 1;
    }
    model_version_.store(weights_.model_version, std::memory_order_release);
    weight_updates_ += 1;
}

void PredictorEngine::reset() {
    op_count_ = 0;
    last_reclaim_op_ = 0;
    window_start_ns_ = 0;
    window_ops_ = 0;
    prev_alloc_mb_ = 0.0;
    ema_alloc_rate_kops_ = 0.0;
    ema_req_mb_ = 0.0;
    predictions_made_ = 0;
    preemptive_reclaims_ = 0;
    bytes_reclaimed_ = 0;
    last_predicted_mb_ = 0.0;
    reclaim_latency_ns_total_ = 0;
    trace_.clear();
}

bool PredictorEngine::on_operation(
    uint64_t timestamp_ns,
    std::size_t allocated_bytes,
    std::size_t reserved_bytes,
    std::size_t free_bytes,
    std::size_t requested_bytes
) {
    op_count_ += 1;
    window_ops_ += 1;

    constexpr double kMiB = 1024.0 * 1024.0;
    const double alloc_mb = static_cast<double>(allocated_bytes) / kMiB;
    const double reserved_mb = static_cast<double>(reserved_bytes) / kMiB;
    const double free_mb = static_cast<double>(free_bytes) / kMiB;
    const double req_mb = static_cast<double>(requested_bytes) / kMiB;
    const double delta_alloc_mb = alloc_mb - prev_alloc_mb_;
    prev_alloc_mb_ = alloc_mb;

    if (req_mb > 0.0) {
        ema_req_mb_ = (ema_req_mb_ == 0.0) ? req_mb : (0.85 * ema_req_mb_ + 0.15 * req_mb);
    }

    if (window_start_ns_ == 0) {
        window_start_ns_ = timestamp_ns;
    } else if (window_ops_ >= 16 && timestamp_ns > window_start_ns_) {
        const double elapsed_s = static_cast<double>(timestamp_ns - window_start_ns_) / 1e9;
        if (elapsed_s > 1e-6) {
            const double inst_kops = (static_cast<double>(window_ops_) / elapsed_s) / 1000.0;
            ema_alloc_rate_kops_ = (ema_alloc_rate_kops_ == 0.0)
                ? inst_kops
                : (0.7 * ema_alloc_rate_kops_ + 0.3 * inst_kops);
        }
        window_start_ns_ = timestamp_ns;
        window_ops_ = 0;
    }

    const double free_ratio = (reserved_mb > 0.0) ? (free_mb / reserved_mb) : 0.0;

    double pred_mb = alloc_mb;
    bool should_reclaim = false;

    if (weights_.enabled && (op_count_ % weights_.sample_interval_ops == 0)) {
        pred_mb = weights_.bias
            + weights_.w_alloc_mb * alloc_mb
            + weights_.w_delta_alloc_mb * delta_alloc_mb
            + weights_.w_alloc_rate_kops * ema_alloc_rate_kops_
            + weights_.w_mean_req_mb * ema_req_mb_
            + weights_.w_free_ratio * free_ratio;
        pred_mb = std::max(0.0, pred_mb);
        last_predicted_mb_ = pred_mb;
        predictions_made_ += 1;

        // Reclaim only when substantial idle memory exists AND predicted future peak
        // demand is below 55% of currently reserved pool memory (avoids thrashing
        // during active training loops while reclaiming after true workload drops).
        const bool excess_idle = (reserved_mb > 0.0) && (pred_mb <= reserved_mb * 0.55);
        if (free_bytes >= kMinFreeBytesToReclaim &&
            (op_count_ - last_reclaim_op_) >= kReclaimCooldownOps &&
            free_ratio >= weights_.min_free_ratio_to_reclaim &&
            excess_idle) {
            should_reclaim = true;
        }
    }

    if (trace_enabled_) {
        TraceSample s;
        s.op_index = op_count_;
        s.timestamp_ns = timestamp_ns;
        s.model_version = model_version_.load(std::memory_order_relaxed);
        s.alloc_mb = alloc_mb;
        s.reserved_mb = reserved_mb;
        s.free_mb = free_mb;
        s.delta_alloc_mb = delta_alloc_mb;
        s.alloc_rate_kops = ema_alloc_rate_kops_;
        s.mean_req_mb = ema_req_mb_;
        s.free_ratio = free_ratio;
        s.predicted_demand_mb = pred_mb;
        s.reclaimed_mb = 0.0;
        trace_.push_back(s);
        if (trace_.size() > kMaxTraceSamples) {
            trace_.pop_front();
        }
    }

    return should_reclaim;
}

void PredictorEngine::record_reclamation(std::size_t reclaimed_bytes, uint64_t latency_ns) {
    reclaim_latency_ns_total_ += latency_ns;
    if (reclaimed_bytes == 0) return;
    last_reclaim_op_ = op_count_;
    preemptive_reclaims_ += 1;
    bytes_reclaimed_ += static_cast<uint64_t>(reclaimed_bytes);
    if (trace_enabled_ && !trace_.empty()) {
        trace_.back().reclaimed_mb += static_cast<double>(reclaimed_bytes) / (1024.0 * 1024.0);
    }
}

std::string PredictorEngine::export_trace_json(int device_id) const {
    std::ostringstream os;
    os << std::fixed << std::setprecision(4);
    os << "{";
    os << "\"device_id\":" << device_id << ",";
    os << "\"predictor_enabled\":" << (weights_.enabled ? "true" : "false") << ",";
    os << "\"model_version\":" << model_version_.load(std::memory_order_relaxed) << ",";
    os << "\"weight_updates\":" << weight_updates_ << ",";
    os << "\"predictions_made\":" << predictions_made_ << ",";
    os << "\"preemptive_reclaims\":" << preemptive_reclaims_ << ",";
    os << "\"bytes_reclaimed\":" << bytes_reclaimed_ << ",";
    os << "\"reclaim_latency_ms_total\":" << (static_cast<double>(reclaim_latency_ns_total_) / 1e6) << ",";
    os << "\"last_predicted_mb\":" << last_predicted_mb_ << ",";
    os << "\"samples\":[";
    for (std::size_t i = 0; i < trace_.size(); ++i) {
        const auto& s = trace_[i];
        if (i > 0) os << ",";
        os << "{\"op_index\":" << s.op_index
           << ",\"timestamp_ns\":" << s.timestamp_ns
           << ",\"model_version\":" << s.model_version
           << ",\"alloc_mb\":" << s.alloc_mb
           << ",\"reserved_mb\":" << s.reserved_mb
           << ",\"free_mb\":" << s.free_mb
           << ",\"delta_alloc_mb\":" << s.delta_alloc_mb
           << ",\"alloc_rate_kops\":" << s.alloc_rate_kops
           << ",\"mean_req_mb\":" << s.mean_req_mb
           << ",\"free_ratio\":" << s.free_ratio
           << ",\"predicted_demand_mb\":" << s.predicted_demand_mb
           << ",\"reclaimed_mb\":" << s.reclaimed_mb << "}";
    }
    os << "]}";
    return os.str();
}

} // namespace gpu_aware
