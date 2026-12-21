# Research Methodology

## 1. Testbed Specification

- **GPU Hardware:** NVIDIA GeForce RTX 4050 Laptop GPU (`sm_89`, 20 SMs, 6,141 MiB GDDR6 VRAM, Windows 10 WDDM, Driver `591.74`)
- **Runtime:** Python `3.10.6` (64-bit), PyTorch `2.6.0+cu124` (`cudart64_12.dll`), `torchvision 0.21.0+cu124`
- **Native Toolchain:** CMake `4.2.0`, 64-bit MinGW-w64 `g++ 8.1.0` (`-O3 -std=c++17`)

## 2. Isolation & Bias Mitigation

1. **Process Isolation:** Every allocator baseline executes in its own clean Python subprocess (`benchmarks/_common.py:run_allocator_subprocesses`) so PyTorch's CUDA allocator state and `PYTORCH_CUDA_ALLOC_CONF=backend:cudaMallocAsync` are initialized cleanly before `torch.cuda.init()`.
2. **Randomized Execution Order:** In `benchmarks/ablation_benchmark.py`, allocator execution order is shuffled using a fixed random seed (`--seed 2026`) to eliminate thermal-throttling or clock-boost ordering bias.
3. **Host vs. Kernel Timing Separation:** Micro-allocation benchmarks time `torch.empty(...)` host-side allocation callback latency with `time.perf_counter_ns()`. Training step benchmarks synchronize CUDA boundaries (`torch.cuda.synchronize()`) and use `torch.cuda.Event(enable_timing=True)` so GPU kernel execution is measured separately from host callback overhead.
4. **Statistical Reporting:** All latency distributions report mean, standard deviation, 95% confidence interval (`1.96 * std / sqrt(N)`), P50 (median), P95, and P99 across independent trials after warmup iterations.

## 3. Evaluated Baselines & Ablation Variants

| Identifier | Description |
| :--- | :--- |
| `pytorch_native` | PyTorch `2.6.0+cu124` native `CUDACachingAllocator` |
| `cuda_malloc_async` | CUDA driver stream-ordered allocator (`PYTORCH_CUDA_ALLOC_CONF=backend:cudaMallocAsync`) |
| `gpu_aware` | Proposed static allocator (512 B alignment, 21 buckets, BestFit, 2 MiB/20 MiB slabs) |
| `gpu_aware_adaptive` | `gpu_aware` + online `WorkloadProfiler`, `WorkloadClassifier`, and `AdaptivePolicyController` |
| `gpu_aware_predictive` | `gpu_aware_adaptive` + moving-average predictive idle-segment reclamation |
| `gpu_aware_lifetime` | `gpu_aware_adaptive` + per-bucket EMA lifetime-class placement preference |
| `gpu_aware_full` | Full system: adaptive + predictive reclamation + lifetime-aware placement |

## 4. Workload Suite

- **Synthetic Micro-Workloads:** `stable` (steady 1 MiB reuse), `bursty` (16-step 512 KiB burst amid 32 KiB baseline), `variable_size` (random 4 KiB–6 MiB with random frees), `high_churn` (120 rapid short-lived 4–64 KiB ops), `multi_stream` (2 concurrent CUDA streams with cross-stream handoff via `record_stream`).
- **Real AI Workload:** `variable_batch_training` — ResNet-18 FP32 AdamW training across varying batch sizes (`[8, 16, 32, 16, 8]`).
