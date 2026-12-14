# GPU-Aware: Custom GPU Memory Management Framework for AI Workloads

A production-oriented C++17/CUDA GPU memory allocator that integrates directly with PyTorch via `torch.cuda.memory.CUDAPluggableAllocator` and `torch.cuda.MemPool`, featuring size-bucketed pooling, block splitting and segment-bounded coalescing, stream-safe event-guarded retirement, multi-stage OOM recovery, and live fragmentation analytics.

```python
from gpu_aware import use_gpu_aware_allocator

use_gpu_aware_allocator()
```

---

## 1. Problem Statement & Motivation

Deep learning training and inference repeatedly allocate and free thousands of intermediate activation, gradient, and optimizer buffers every step. Issuing raw `cudaMalloc` / `cudaFree` calls on every tensor allocation triggers OS/driver synchronization and page-table management overhead—often slowing training by **2×–5×** on consumer WDDM and PCIe GPUs—while naive reuse without size bucketing, splitting, coalescing, or stream lifetime tracking causes either memory corruption across asynchronous CUDA streams or severe VRAM fragmentation.

This project designs, implements, tests, packages, and benchmarks a custom C++ GPU memory allocator (**Proposed C: `gpu_aware`**) and compares it directly on real NVIDIA GPU hardware against:
- **Baseline A (`naive_cuda`)**: Direct `cudaMalloc` / `cudaFree` via `CUDAPluggableAllocator` with zero caching or pooling.
- **Baseline B (`pytorch_native`)**: PyTorch `2.6.0+cu124`'s native `CUDACachingAllocator`.

---

## 2. Related Work

- **PyTorch `CUDACachingAllocator`**: Segregates allocations into small (`<= 1 MiB` in `2 MiB` slabs) and large (`20 MiB` slabs) pools with `roundup_power2_divisions` size rounding, block splitting/coalescing, and `cudaEvent`-guarded `record_stream` retirement.
- **TensorFlow BFC (Best-Fit with Coalescing) Allocator**: Uses power-of-two size bins with best-fit search, splitting, and coalescing across contiguous chunks.
- **CUDA Stream-Ordered Memory Allocator (`cudaMallocAsync`)**: Driver-level stream-ordered memory pools introduced in CUDA 11.2, relying on CUDA stream graphs/dependencies rather than host-side block metadata.

Our `gpu_aware` framework follows the BFC + PyTorch `CUDACachingAllocator` design paradigm while keeping `512 B` alignment granularity (eliminating multi-percent internal bin rounding waste on irregular tensor sizes) and exposing live internal/external fragmentation metrics directly to Python.

---

## 3. System Architecture & Implementation Details

```text
+------------------------------------------------------------------------+
|                        Python Package: gpu_aware                       |
|  use_gpu_aware_allocator(config) | GpuAwareMemPool | get_stats()       |
+------------------------------------+-----------------------------------+
                                     |  ctypes + PyTorch CUDAPluggableAllocator ABI
                                     v  void* alloc(size_t, int, cudaStream_t) / void free(void*, size_t, int, cudaStream_t)
+------------------------------------------------------------------------+
|                  C-ABI & Per-Device Dispatch (allocator.cpp)           |
|  - Lazy per-device DeviceMemoryPool map                                |
|  - Baseline A naive callbacks + Proposed C pooled callbacks            |
+------------------------------------+-----------------------------------+
                                     |
          +--------------------------+--------------------------+
          v                                                     v
+-----------------------------+               +-----------------------------+
|  DeviceMemoryPool           |               |  Stream-Safe Retirement     |
|  (memory_pool.cpp)          |               |  (cudaEventDisableTiming)   |
|  - Per-device std::mutex    |               |  - Same-stream fast reuse   |
|  - Slab sizing (2M / 20M)   |               |  - Cross-stream event queue |
|  - Multi-stage OOM recovery |               |  - Sync only on OOM/empty   |
+-------------+---------------+               +-----------------------------+
              |
              v
+------------------------------------------------------------------------+
|       BlockManager, SizeBuckets & FragmentationTracker                 |
|  (block_manager.cpp, size_buckets.cpp, fragmentation.cpp)              |
|  - 512 B alignment + 21 size classes (512 B .. 512 MiB + overflow)     |
|  - Best-fit std::set per bucket; split remainder >= min_split_bytes    |
|  - Segment-bounded left/right coalescing + post-coalesce double-free   |
|    detection via previously_freed_ptrs_                                |
|  - External Fragmentation = 1 - (LargestFreeBlock / TotalFreeMemory)   |
+------------------------------------+-----------------------------------+
                                     |
                                     v
+------------------------------------------------------------------------+
|         Dynamic CUDA Runtime Loader (cuda_runtime_loader.cpp)          |
|  - Attaches to PyTorch's loaded cudart64_12.dll via GetModuleHandleA   |
|  - Non-owning RAII handle lifecycle + explicit CUDA error checking     |
+------------------------------------------------------------------------+
```

### Key Design Decisions & Trade-offs

1. **Dynamic CUDA Runtime Binding (`CudaRuntime`)**: Because this workstation has NVIDIA driver `591.74` and PyTorch's bundled `cudart64_12.dll` without a standalone CUDA Toolkit (`nvcc`), [cuda_runtime_loader.cpp](allocator/src/cuda_runtime_loader.cpp) binds dynamically to PyTorch's in-process runtime (`GetModuleHandleA` / `dlopen`), avoiding context mismatches and external toolkit requirements at ~1–2 ns call-indirection cost.
2. **Segment-Bounded Coalescing & Post-Coalesce Double-Free Detection**: [BlockManager](allocator/src/block_manager.cpp) tracks physical adjacency doubly-linked lists per `cudaMalloc` segment (`segment_id`) so independent `cudaMalloc` slabs never merge even if virtually adjacent, while `previously_freed_ptrs_` catches double-frees even after a freed node is absorbed into a neighbor.
3. **Stream-Neutral Sentinel vs. Default Stream `nullptr`**: Uses `stream_neutral_sentinel()` (`uintptr_t(-1)`) so CUDA's default stream (`0`) is never confused with a guaranteed-idle block. Cross-stream or `record_stream()`-tagged frees defer coalescing behind pooled `cudaEventDisableTiming` events queried non-blockingly on subsequent pool operations.
4. **PyTorch Integration Routes (`use_gpu_aware_allocator()` vs. `torch.cuda.MemPool`)**:
   - `use_gpu_aware_allocator()` (`change_current_allocator`) is the primary path for full-model training; it must run before CUDA initialization.
   - `GpuAwareMemPool` (`torch.cuda.memory.MemPool`) supports selective post-init scoping, **but empirical testing on PyTorch `2.6.0+cu124` revealed an upstream `TORCH_CHECK` abort in `CUDAPluggableAllocator::raw_delete` during `~MemPool()` when a private pool allocates multiple segments** (reproduced even with a minimal `cudaMalloc`/`cudaFree` stub). Therefore, `GpuAwareMemPool` is documented for lightweight single-segment scopes while `use_gpu_aware_allocator()` handles multi-layer workloads.

---

## 4. Testbed & Experimental Methodology

Full hardware/software validation details are recorded in [docs/ENVIRONMENT_REPORT.md](docs/ENVIRONMENT_REPORT.md) and [results/processed/environment_report.json](results/processed/environment_report.json):
- **GPU:** NVIDIA GeForce RTX 4050 Laptop GPU (`sm_89`, 20 SMs, 6,141 MiB GDDR6 VRAM, Windows 10 WDDM, Driver `591.74`)
- **Runtime:** Python `3.10.6` (64-bit), PyTorch `2.6.0+cu124` (`cudart64_12.dll`, cuDNN `90100`), `torchvision 0.21.0+cu124`
- **C++ Toolchain:** CMake `4.2.0` + 64-bit MinGW-w64 `x86_64-w64-mingw32-g++` `8.1.0` (statically linked `-static -static-libgcc -static-libstdc++`)
- **Isolation & Timing:** Every allocator (`naive_cuda`, `pytorch_native`, `gpu_aware`) runs in a clean subprocess per benchmark. Micro-allocation latency uses `time.perf_counter_ns()` with Python GC disabled during timed loops; end-to-end training steps use `torch.cuda.Event(enable_timing=True)` across 30 timed steps (3 trials × 10 steps after 3 warm-up steps).

---

## 5. Experimental Results

### Experiment 1: Allocation & Deallocation Overhead ([exp1_allocation_overhead.csv](results/processed/exp1_allocation_overhead.csv))

| Tensor Size | Naive CUDA Alloc Mean / P50 / P95 (µs) | PyTorch Native Alloc Mean / P50 / P95 (µs) | GPU-Aware Alloc Mean / P50 / P95 (µs) | Naive Free Mean (µs) | PyTorch Native Free Mean (µs) | GPU-Aware Free Mean (µs) |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **4 KiB** | 58.50 / 51.15 / 89.33 | **2.08** / 1.90 / 2.60 | 2.25 / 2.20 / 2.40 | 185.96 | **0.47** | 0.76 |
| **64 KiB** | 68.30 / 53.75 / 120.57 | **2.01** / 1.90 / 2.20 | 2.20 / 2.20 / 2.30 | 184.56 | **0.46** | 0.74 |
| **1 MiB** | 62.65 / 51.65 / 116.95 | **2.18** / 2.00 / 2.70 | 2.24 / 2.10 / 2.81 | 182.82 | **0.50** | 0.92 |
| **8 MiB** | 86.18 / 58.45 / 140.48 | **1.98** / 1.90 / 2.10 | 2.15 / 2.10 / 2.20 | 360.50 | **0.47** | 0.63 |
| **32 MiB** | 136.00 / 91.75 / 249.03 | 2.32 / 1.80 / 3.60 | **1.87** / 1.80 / 2.00 | 1,092.87 | **0.48** | 0.49 |

![Allocation and Deallocation Latency](results/graphs/01_allocation_latency.png)

### Experiment 2: Memory Fragmentation ([exp2_fragmentation.csv](results/processed/exp2_fragmentation.csv))

| Pattern | PyTorch Native Reserved / Free (MiB) | GPU-Aware Reserved / Free (MiB) | PyTorch Native Int. / Ext. Frag | GPU-Aware Int. / Ext. Frag |
| :--- | :---: | :---: | :---: | :---: |
| **`repeated_small`** | 4.00 / 2.24 | 4.00 / 2.24 | 0.81% / 77.92% | 0.81% / 77.92% |
| **`mixed_small_large`** | 162.00 / 140.52 | 162.00 / 140.52 | 0.00% / 85.77% | 0.00% / 85.77% |
| **`random_sizes`** | **310.00** / 113.46 | 322.00 / 133.16 | 3.93% / 85.82% | **0.01%** / **84.98%** |
| **`alternating_alloc_free`** | 140.00 / 76.00 | 140.00 / 76.00 | 0.00% / 81.58% | 0.00% / 81.58% |
| **`long_running_sequence`** | 114.00 / 72.49 | **102.00** / 61.66 | 2.85% / 72.41% | **0.02%** / **67.57%** |

![Internal Fragmentation](results/graphs/04_internal_fragmentation.png)

![External Fragmentation and Pool Footprint](results/graphs/05_external_fragmentation.png)

### Experiment 3: Memory Reuse ([exp3_memory_reuse.csv](results/processed/exp3_memory_reuse.csv))

Both `gpu_aware` (**98.13%–99.03%** hit rate) and `pytorch_native` (**98.10%–99.02%** hit rate) reduce `cudaMalloc` calls over 100 steps from `102–105` (`naive_cuda`, `0.0%` hit rate) down to **1–2 driver allocations**.

![CUDA Allocation Frequency](results/graphs/06_cuda_allocation_frequency.png)

### Experiment 4: Concurrent Multi-Stream Workloads ([exp4_concurrent_workloads.csv](results/processed/exp4_concurrent_workloads.csv))

All allocators passed numerical verification (`max_abs_err = 0.0`, `oom_count = 0`, `correctness_and_stream_safe = True`):
- **4 Concurrent Streams (128 variable-sized ops):**
  - `naive_cuda`: `69.33 ± 0.71 ms` (`1,846.5 ops/s`, `528.0` `cudaMalloc`s)
  - `pytorch_native`: `21.59 ± 7.13 ms` (`6,343.0 ops/s`, `37.0` `cudaMalloc`s)
  - `gpu_aware`: **`17.80 ± 0.80 ms`** (**`7,200.1 ops/s`**, `14.0` `cudaMalloc`s, `16.0` deferred stream events, `0` cross-stream syncs)

### Experiment 5: Real AI Model Training ([exp5_training_benchmark.csv](results/processed/exp5_training_benchmark.csv))

| Model & Config | Allocator | Step Time (ms) | Est. 100-Step Epoch (s) | Throughput (samples/s) | Peak Alloc / Reserved (MiB) | Phys VRAM Peak (MiB) | `cudaMalloc` Calls | Cache Hit Rate |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **ResNet-18** (`BS=32`, FP32, AdamW) | `naive_cuda` | 201.24 ± 7.47 | 20.12 ± 0.37 | 159.05 ± 2.96 | 863.55 / 863.55 | 1,362.5 | 4,499.7 | 0.00% |
| **ResNet-18** (`BS=32`, FP32, AdamW) | `pytorch_native` | **75.61 ± 0.35** | **7.56 ± 0.01** | **423.22 ± 0.46** | 866.96 / 1,307.33 | 2,411.8 | 48.7 | 98.92% |
| **ResNet-18** (`BS=32`, FP32, AdamW) | `gpu_aware` | 75.72 ± 0.28 | 7.57 ± 0.02 | 422.64 ± 0.95 | 863.58 / **1,304.00** | **2,408.5** | **37.7** | **99.17%** |
| **Transformer** (`BS=16`, `seq=128`, FP32) | `naive_cuda` | 103.57 ± 5.42 | 10.36 ± 0.08 | 154.49 ± 1.22 | 509.58 / 509.58 | 1,302.5 | 5,205.0 | 0.00% |
| **Transformer** (`BS=16`, `seq=128`, FP32) | `pytorch_native` | **22.38 ± 0.34** | **2.24 ± 0.02** | **715.12 ± 5.94** | 509.58 / 580.00 | 1,684.5 | 45.0 | 99.14% |
| **Transformer** (`BS=16`, `seq=128`, FP32) | `gpu_aware` | 22.43 ± 0.27 | 2.24 ± 0.01 | 713.35 ± 1.72 | 509.58 / **540.00** | **1,644.5** | **14.0** | **99.73%** |

![Training Step Time](results/graphs/02_training_step_time.png)

![Peak Memory Consumption](results/graphs/03_peak_memory_consumption.png)

![Throughput Comparison](results/graphs/07_throughput_comparison.png)

---

## 6. Comparative Analysis, Limitations & Future Work

- **Where `gpu_aware` Performs Better:**
  - **vs. `naive_cuda`:** **26×–73× faster allocation**, **200×–2200× faster deallocation**, **2.66× faster ResNet-18 training**, and **4.62× faster Transformer training**, cutting driver allocations by `>99%`.
  - **vs. `pytorch_native`:** Lower internal fragmentation on unaligned/random tensor sizes (**0.01%–0.02%** vs. **2.85%–3.93%**), lower reserved memory and external fragmentation on sustained `long_running_sequence` churn (**102 MiB** vs. **114 MiB**), **22.6%–68.9% fewer `cudaMalloc` calls** and **40 MiB lower peak reserved VRAM** on SmallTransformerLM, and **13.5% higher 4-stream throughput** (`7,200` vs. `6,343 ops/s`) with tighter variance (`±0.80 ms` vs. `±7.13 ms`).
- **Where `pytorch_native` Performs Better:**
  - Slightly faster single-threaded deallocation (`0.46–0.50 µs` vs. `0.63–0.92 µs` on `4 KiB–8 MiB`) because `CUDAPluggableAllocator` adds an extra C++ wrapper mutex + `std::unordered_map` lookup above our pool, whereas PyTorch's native allocator runs inline without wrapper indirection.
  - Slightly tighter reserved pool footprint on `random_sizes` (`310 MiB` vs. `322 MiB`).
- **Remaining Limitations & Future Improvements:**
  1. `CUDAPluggableAllocator` in PyTorch `2.6.0` does not forward `recordStream()` from Python, requiring explicit `gpu_aware.record_stream(tensor, stream)` calls for cross-stream tensors without synchronization.
  2. `torch.cuda.MemPool` multi-segment teardown hits an upstream `CUDAPluggableAllocator::raw_delete` check in PyTorch `2.6.0`.
  3. Future work: CUDA Virtual Memory Management (`cuMemCreate` / `cuMemMap` expandable segments) to eliminate cross-segment external fragmentation entirely, and a native pybind11 `CUDACachingAllocator` subclass to eliminate `CUDAPluggableAllocator` wrapper indirection.

---

## 7. Build, Install & Reproduce

See [docs/PACKAGING_AND_USAGE.md](docs/PACKAGING_AND_USAGE.md) for full build, installation, configuration, and troubleshooting details.

```powershell
# 1. Build native allocator DLL + C++ test suites and install Python package
python scripts/build_native.py --all-targets
python setup.py develop --no-deps

# 2. Run C++ unit & GPU tests + PyTorch integration tests + example
& "C:\Program Files\CMake\bin\ctest.exe" --test-dir build --output-on-failure
python -m unittest -v tests/test_pytorch_integration.py
python examples/basic_usage.py

# 3. Reproduce all 5 benchmarks and regenerate all 7 graphs
python benchmarks/run_all_benchmarks.py
python scripts/generate_graphs.py
```
