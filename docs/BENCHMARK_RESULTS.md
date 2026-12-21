# Benchmark Results (`ablation_studies.csv`)

All values below are directly measured on **NVIDIA GeForce RTX 4050 Laptop GPU** (`seed=2026`, `trials=2`) from `benchmarks/ablation_benchmark.py` and stored in `results/processed/ablation_studies.csv` and `results/raw/ablation_studies_raw.json`.

## Summary Across Key Workloads

| Allocator | Workload | P50 (µs) | P99 (µs) | Peak Reserved (MiB) | Ext. Frag (%) | Cache Hit Rate (%) | `cudaMalloc` Calls |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `pytorch_native` | `stable` | 8.30 | 35.83 | 2.0 | 0.0% | 98.5% | 1.0 |
| `cuda_malloc_async` | `stable` | 8.00 | 29.75 | 32.0 | 0.0% | N/A | N/A |
| `gpu_aware` | `stable` | 8.90 | 31.24 | 2.0 | 0.0% | 98.5% | 1.0 |
| `gpu_aware_adaptive` | `stable` | **2.30** | **13.27** | 2.0 | 0.0% | 98.5% | 1.0 |
| `pytorch_native` | `bursty` | 12.10 | 278.80 | 10.0 | 79.9% | 88.8% | 4.5 |
| `cuda_malloc_async` | `bursty` | 4.35 | **88.69** | 32.0 | 0.0% | N/A | N/A |
| `gpu_aware` | `bursty` | **2.60** | 156.69 | 10.0 | 79.9% | 89.9% | 4.5 |
| `gpu_aware_adaptive` | `bursty` | 2.90 | 124.50 | 11.0 | **73.3%** | 89.9% | 4.5 |
| `pytorch_native` | `variable_size` | 3.00 | 338.71 | 94.0 | 77.2% | 90.0% | 6.0 |
| `gpu_aware_lifetime` | `variable_size` | 3.00 | **152.59** | 92.0 | 76.9% | 93.0% | 4.5 |
| `pytorch_native` | `high_churn` | 15.30 | 30.67 | 2.0 | 0.0% | 99.2% | 1.0 |
| `gpu_aware_adaptive` | `high_churn` | **2.30** | 17.31 | 2.0 | 0.0% | 99.2% | 1.0 |
| `gpu_aware_predictive` | `high_churn` | **2.30** | **14.87** | 2.0 | 0.0% | 99.2% | 1.0 |
| `pytorch_native` | `variable_batch_training` | 25,029.00 | 396,146.88 | 594.0 | 92.4% | 97.9% | 39.5 |
| `cuda_malloc_async` | `variable_batch_training` | 27,671.35 | 384,608.42 | **496.0** | N/A | N/A | N/A |
| `gpu_aware_adaptive` | `variable_batch_training` | 23,812.80 | 351,069.91 | 552.0 | 91.8% | **98.7%** | **24.5** |
| `gpu_aware_full` | `variable_batch_training` | 23,510.90 | **326,349.40** | 562.0 | 91.9% | **98.7%** | 25.0 |

> Note: `cuda_malloc_async` does not expose PyTorch block-level snapshot metrics (`memory_snapshot()`), so internal cache hit rate and block-level external fragmentation are marked `N/A`; its minimum pool reservation starts at `32.0 MiB` on small workloads.
