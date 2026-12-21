# Adaptive, Predictive & Lifetime-Aware Algorithms

## 1. Online Workload Profiler (`WorkloadProfiler`)

Tracks sliding-window (`window_ops = 64`) and exponential moving average (EMA) metrics with low host-side overhead:
- Size distribution: `small (<= 64 KiB)`, `medium (<= 1 MiB)`, `large (> 1 MiB)`, and coefficient of variation (`CV = stddev / mean`).
- Allocation frequency (`ops/s`) and peak-to-average burst ratio.
- Observed allocation lifetime (`free_ts - alloc_ts` EMA in µs).
- Active CUDA streams (`recent_streams_.size()`), cache hit rate, internal/external fragmentation, and OOM events.

## 2. Deterministic Workload Classifier

Evaluated deterministically in priority order:
1. **`MemoryPressure`**: `actual_pressure >= 0.80` or recent OOM spike.
2. **`MultiStream`**: `active_streams >= 2`.
3. **`HighChurn`**: `ema_alloc_freq >= 4000 ops/s` and `ema_lifetime_us <= 2500 µs`.
4. **`Bursty`**: `peak_alloc_freq / ema_alloc_freq >= 2.5`.
5. **`VariableSize`**: `size_stddev_ratio >= 0.65`.
6. **`Stable`**: Default steady-state profile.

## 3. Adaptive Policy Controller (`AdaptivePolicyController`)

Enforces a `cooldown_ops = 32` hysteresis guard to prevent parameter oscillation and logs every change (`timestamp_ns`, `parameter`, `previous_value`, `new_value`, `trigger_metric`, `reason`, `workload_class`):
- **`VariableSize`**: `min_split_bytes = 512 B`, `search_strategy = BestFit`.
- **`HighChurn`**: `min_split_bytes = 1024 B`, `search_strategy = FirstFit` (reduces search overhead).
- **`Bursty`**: `small_slab_bytes = 4 MiB` (absorbs allocation bursts with fewer driver calls).
- **`MemoryPressure`**: `small_slab_bytes = 2 MiB`, `retention_threshold = 0.40`.
- **`Stable`**: Restores baseline `min_split_bytes` and `retention_threshold`.

## 4. Predictive Memory Reclamation

Computes `predicted_pressure = 0.50 * actual_pressure + 0.30 * pool_used_ratio + 0.20 * min(1, freq / 10000)`. When `enable_predictive_reclamation` is active and `predicted_pressure >= pressure_threshold` with `free_ratio >= retention_threshold`, idle segments are reclaimed via `reclaim_free_segments_locked()` and logged with latency and accuracy (`1 - |predicted - actual|`).

## 5. Lifetime-Aware Placement (Optional)

When `enable_lifetime_awareness` is enabled, each size bucket tracks an EMA of observed block lifetimes (`< 2 ms` -> `ShortLived`, `>= 2 ms` -> `LongLived`) and prefers free blocks of matching or neutral lifetime class before falling back to any compatible block.
