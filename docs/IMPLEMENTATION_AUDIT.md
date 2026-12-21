# Implementation Audit & Baseline Report

**Repository:** `Ankush-learning/GPU-Aware-Memory-Management-for-AI-Workloads`  
**Audit Date:** 2026-12-21  
**Target Hardware:** NVIDIA GeForce RTX 4050 Laptop GPU (`sm_89`, 6,141 MiB GDDR6, Windows 10 WDDM, Driver `591.74`, PyTorch `2.6.0+cu124`, `cudart64_12.dll`)

---

## 1. Existing Architecture & Component Responsibilities

| Component | Location | Responsibility |
| :--- | :--- | :--- |
| **Dynamic CUDA Loader** | `allocator/src/cuda_runtime_loader.cpp` | Dynamically binds to PyTorch's in-process `cudart64_12.dll` / `libcudart.so` via `GetModuleHandleA` / `dlopen` with RAII handle tracking. |
| **Size Buckets** | `allocator/src/size_buckets.cpp` | 512 B alignment and 21 logarithmic size classes (`512 B` .. `512 MiB+`). |
| **Block Manager** | `allocator/src/block_manager.cpp` | Per-segment doubly-linked block lists, best-fit `std::set` free lists per bucket, splitting (`rem >= min_split_bytes`), segment-bounded coalescing, and `previously_freed_ptrs_` double-free detection. |
| **Fragmentation Tracker** | `allocator/src/fragmentation.cpp` | Computes internal fragmentation (`allocated - requested`), external fragmentation (`1 - largest_free / total_free`), and pool utilization. |
| **Device Memory Pool** | `allocator/src/memory_pool.cpp` | Per-device `std::mutex` pool, slab sizing (2 MiB small / 20 MiB large), stream-safe deferred free event queue (`cudaEventDisableTiming`), and 4-stage OOM recovery. |
| **C-ABI & Dispatcher** | `allocator/src/allocator.cpp` | Exports `gpu_aware_alloc`/`free`, `gpu_aware_naive_alloc`/`free`, `gpu_aware_get_stats`, `gpu_aware_record_stream`, and manages per-device `DeviceMemoryPool` instances. |
| **Python Package** | `python/gpu_aware/` | `ctypes` bindings (`integration.py`, `config.py`, `stats.py`) registering `CUDAPluggableAllocator` and `GpuAwareMemPool`. |
| **Benchmarks** | `benchmarks/*.py` | 5 isolated subprocess benchmarks: allocation overhead, fragmentation, reuse, concurrent multi-stream, and ResNet-18/Transformer training. |
| **Web Platform** | `backend/`, `frontend/` | FastAPI + WebSocket backend (`backend/main.py`) and React + Vite + Recharts 6-page dashboard (`frontend/src/`). |

---

## 2. Existing Algorithms

- **Allocation (`BlockManager::allocate`)**: Aligns request to 512 B, maps to target size bucket, scans `free_lists_[b]` from `target_bucket` upward using `lower_bound` for best-fit stream-compatible block (`cand->stream == stream || cand->stream == stream_neutral_sentinel()`). Splits remainder if `chosen->size >= aligned + min_split_bytes_`.
- **Deallocation (`DeviceMemoryPool::deallocate`)**: Same-stream frees coalesce immediately. Cross-stream or `record_stream`-tagged frees defer coalescing (`pending_free = true`), record `cudaEventDisableTiming` events on involved streams, and complete when `cudaEventQuery` returns `kCudaSuccess`.
- **OOM Recovery (`DeviceMemoryPool::allocate`)**: (a) drain pending events, (b) `device_synchronize()` + mark all free blocks stream-neutral, (c) reclaim idle segments via `cudaFree`, (d) exact-fit slab fallback.

---

## 3. Confirmed Bugs & CUDA Memory-Safety Issues

1. **Unsafe Fallback on Event Creation/Record Failure (`DeviceMemoryPool::deallocate`, `memory_pool.cpp:431`)**:  
   When cross-stream deallocation fails to acquire or record a `cudaEvent_t` for every involved stream, `entry.events` can end up empty. The existing code checks `if (entry.events.empty())` and **immediately calls `complete_deferred_free(ptr, true)`**, making the block stream-neutral and reusable while GPU kernels on the involved stream(s) may still be reading/writing it.
2. **Event Query Error Treated as Completion (`DeviceMemoryPool::process_events_locked`, `memory_pool.cpp:237`)**:  
   When `rt.event_query(ev)` returns an unexpected error (neither `kCudaSuccess` nor `kCudaErrorNotReady`), the code erases `ev` from `entry.events` without marking the entry failed. If no other events remain, `all_ready && entry.events.empty()` evaluates to `true`, recycling the block without proof of completion.
3. **Event Sync Error Ignored (`DeviceMemoryPool::drain_all_pending_events_locked`, `memory_pool.cpp:265`)**:  
   If `rt.event_synchronize(ev)` returns an error, `cuda_errors_` is incremented, but `complete_deferred_free(entry.ptr, true)` is still called unconditionally.
4. **Silent Continuation on `DeviceGuard` Failure (`memory_pool.cpp:22`, `allocator.cpp:29`)**:  
   `DeviceGuard` and `NaiveDeviceGuard` ignore `get_device()` and `set_device()` failures and allow allocation/deallocation to proceed on the wrong CUDA device.
5. **Raw Pool Pointer Lifetime Hazard (`GpuAwareAllocator::get_or_create_pool` / `find_pool`, `allocator.cpp:93,105`)**:  
   `pools_` stores `std::unique_ptr<DeviceMemoryPool>` and returns raw `DeviceMemoryPool*` after releasing `mutex_`. Concurrent `shutdown()` or `configure()` calls `pools_.clear()`, causing a use-after-free on in-flight operations.

---

## 4. Performance & Research Limitations

- **Static Policy Only**: Slab sizes (2 MiB / 20 MiB), `min_split_bytes` (512 B), and cache retention are fixed regardless of workload churn, burstiness, or memory pressure.
- **No Workload Profiling or Classification**: Allocator does not track size distribution, allocation frequency, reuse rate, or lifetime classes online.
- **Reactive-Only Reclamation**: Idle segments are only freed to CUDA on explicit `empty_cache()` or Stage 3c OOM recovery, not proactively ahead of predicted memory pressure.
- **No `cudaMallocAsync` Baseline**: Benchmarks compare `naive_cuda`, `pytorch_native`, and `gpu_aware`, without comparing CUDA's built-in stream-ordered `cudaMallocAsync` backend (`PYTORCH_CUDA_ALLOC_CONF=backend:cudaMallocAsync`).
- **Conceptual-Only Memory Explorer**: The frontend Memory Visualizer currently renders representative blocks from aggregate CSV ratios rather than inspecting actual C++ segment/block/event metadata and decision logs.

---

## 5. Implementation Plan (Execution Order)

1. **Phase 2 (Memory Safety)**: Fix all 5 C++ CUDA safety bugs, add fault-injection test hooks for deterministic failure testing, and add C++ regression tests.
2. **Phase 3 (Workload-Adaptive Engine)**: Implement C++ `WorkloadProfiler`, deterministic `WorkloadClassifier` (6 workload classes), and `AdaptivePolicyController` with bounded hysteresis, decision logging, and static fallback.
3. **Phase 4 (Predictive Reclamation)**: Implement moving-average memory pressure forecaster and safe idle-segment reclamation with prediction accuracy tracking.
4. **Phase 5 (Lifetime-Aware Placement)**: Implement optional, switchable lifetime-class tagging and compatible-block placement preference for ablation evaluation.
5. **Phase 6 (Benchmarks & Ablation)**: Add `cudaMallocAsync` baseline, new workload patterns (bursty, high-churn, variable-batch), P99/confidence-interval reporting, and ablation suite (`docs/RESEARCH_METHODOLOGY.md`, `docs/BENCHMARK_RESULTS.md`, `docs/ABLATION_STUDIES.md`).
6. **Phase 7–8 (Backend & Frontend Upgrade)**: Expose block-level snapshots, timeline events, decision explainer logs, workload profile/classification, and adaptive policy controls via FastAPI; upgrade React frontend to dark-mode GPU observability UI with interactive **Memory Explorer**, **Workload Intelligence**, **Adaptive Policy Lab**, **Decision Explainer**, and upgraded **Comparison / Experiment Lab / Reports**.
7. **Phase 9–10 (QA & Docs)**: Run full C++, Python, frontend, and end-to-end integration tests; finalize research & architecture documentation.
