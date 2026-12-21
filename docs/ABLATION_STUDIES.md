# Ablation Studies

Each ablation isolates one component of the Workload-Adaptive GPU Memory Allocator on `results/processed/ablation_studies.csv`.

## 1. Static (`gpu_aware`) vs. Adaptive (`gpu_aware_adaptive`)

- **`stable` & `high_churn`:** Switching dynamically to `FirstFit` and tuned `min_split_bytes` reduced P99 allocation latency from `31.24 µs` to `13.27 µs` (`stable`) and from `49.74 µs` to `17.31 µs` (`high_churn`).
- **`bursty`:** Dynamic slab growth reduced external fragmentation from `79.9%` to `73.3%`.
- **`variable_batch_training`:** `gpu_aware_adaptive` reduced P99 step latency from `375.3 ms` to `351.1 ms` while maintaining `552.0 MiB` peak reserved VRAM (vs `594.0 MiB` for `pytorch_native`).

## 2. Adaptive without Prediction vs. with Predictive Reclamation (`gpu_aware_predictive`)

- On `high_churn`, predictive monitoring added minimal overhead (`14.87 µs` P99 vs `17.31 µs` without).
- On `multi_stream`, predictive evaluation increased P50 callback latency (`30.50 µs` vs `7.15 µs`), highlighting the trade-off of online pressure evaluation on rapid multi-stream handoffs.
- Under these sub-600 MiB workloads on a 6,141 MiB GPU, global VRAM pressure stayed below the default `0.75` threshold, so proactive reclamation did not prematurely evict reusable slabs.

## 3. Adaptive without Lifetime Awareness vs. with Lifetime Awareness (`gpu_aware_lifetime`)

- **`variable_size`:** Lifetime-aware placement achieved the lowest P99 latency among all allocators (`152.59 µs` vs `217.05 µs` for `gpu_aware_adaptive` and `338.71 µs` for `pytorch_native`).
- **`variable_batch_training`:** Peak reserved VRAM increased slightly from `552.0 MiB` to `584.0 MiB` because segregating short- and long-lived blocks reduces cross-lifetime coalescing—an expected space/tail-latency trade-off.

## 4. Full System (`gpu_aware_full`) vs. Baselines

- **`variable_batch_training`:** `gpu_aware_full` achieved the lowest P99 step latency (`326.35 ms` vs `396.15 ms` for `pytorch_native` and `384.61 ms` for `cuda_malloc_async`), `32 MiB` lower peak reserved VRAM than `pytorch_native`, and `36.7%` fewer `cudaMalloc` calls (`25.0` vs `39.5`).
