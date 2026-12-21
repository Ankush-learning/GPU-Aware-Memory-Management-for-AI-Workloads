# Research Contribution & Positioning

**Title:** Adaptive and Predictive GPU Memory Management for Dynamic AI Workloads

**Research Question:**  
Can a GPU memory allocator dynamically adapt its allocation, reuse, and reclamation strategies to observed AI workload behavior and improve the memory-efficiency/performance trade-off compared with static allocation policies?

## Comparison with Existing Approaches

| Approach | Mechanism | Strengths | Limitations |
| :--- | :--- | :--- | :--- |
| **PyTorch `CUDACachingAllocator`** | Static small/large slabs, `roundup_power2_divisions`, `cudaEvent` retirement | Fast inline C++ dispatch, mature OOM recovery | Coarser bin rounding increases internal fragmentation on irregular sizes; static policy |
| **CUDA `cudaMallocAsync`** | Driver-level stream-ordered memory pools | Zero host-side block-list management; strong burst tail latency (`88.7 µs` P99) | Minimum `32 MiB` pool reservation on small workloads; no Python block-level introspection |
| **Proposed Static `gpu_aware`** | `512 B` alignment, 21 size classes, segment-bounded coalescing | Near-zero internal fragmentation (`0.01%–0.02%`) | Fixed `BestFit` and static `min_split_bytes` / slab sizes across all workloads |
| **Proposed Adaptive + Predictive + Lifetime** | Online `WorkloadProfiler`, deterministic `WorkloadClassifier`, bounded `AdaptivePolicyController`, moving-average reclamation, optional lifetime-class placement | Adapts `BestFit`/`FirstFit`, split thresholds, and slab sizes per workload; lowers `high_churn` P99 (`14.9–17.3 µs` vs `49.7 µs` static) and `variable_batch_training` P99 (`326.3 ms` vs `396.1 ms` PyTorch) | Host-side profiling adds minor overhead on rapid multi-stream handoffs; lifetime segregation trades `+32 MiB` peak reserved on mixed training for `2.2x` lower `variable_size` P99 (`152.6 µs`) |

## Evidence Summary (RTX 4050, `results/processed/ablation_studies.csv`)

- **Adaptive Policy (`gpu_aware_adaptive` vs. static `gpu_aware`):** Cuts `stable` P99 latency by `2.35x` (`13.27 µs` vs `31.24 µs`), `high_churn` P99 by `2.87x` (`17.31 µs` vs `49.74 µs`), and `bursty` external fragmentation from `79.9%` to `73.3%`.
- **Lifetime-Aware Placement (`gpu_aware_lifetime`):** Cuts `variable_size` P99 latency from `338.71 µs` (`pytorch_native`) and `217.05 µs` (`gpu_aware_adaptive`) down to `152.59 µs`.
- **Full System (`gpu_aware_full`):** Achieves the lowest P99 step latency (`326.35 ms`) on `variable_batch_training` with `32 MiB` lower peak reserved VRAM (`562 MiB` vs `594 MiB`) and `36.7%` fewer `cudaMalloc` calls than `pytorch_native`.
