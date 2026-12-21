# System Architecture

## 1. End-to-End Architecture

```text
+-------------------------------------------------------------------------+
|               React + TypeScript Dark-Mode Frontend (Vite)              |
|  GPU Overview | Memory Explorer | Workload Intel | Adaptive Policy Lab  |
|  Allocator Comparison | Experiment Lab | Historical Reports             |
+------------------------------------+------------------------------------+
                                     | REST (/api/*) + WebSockets (/ws/*)
                                     v
+-------------------------------------------------------------------------+
|                  FastAPI Backend (backend/main.py)                      |
|  gpu_monitor | experiment_manager | benchmark_runner | results_parser   |
|  telemetry (/api/telemetry/*) | analytics (/api/analytics/ablation)     |
+------------------------------------+------------------------------------+
                                     | Isolated Subprocesses + ctypes ABI
                                     v
+-------------------------------------------------------------------------+
|                C++17 / CUDA Allocator Core (allocator/)                 |
|  GpuAwareAllocator (shared_ptr pools) -> DeviceMemoryPool               |
|   ├── AdaptivePolicyController (Profiler, Classifier, Policy, Reclaim)  |
|   ├── BlockManager (512B align, 21 buckets, BestFit/FirstFit, Lifetime) |
|   ├── Stream-Safe Event Retirement (safe sync fallback on event error)  |
|   └── CudaRuntime (dynamic cudart64_12.dll / libcudart.so binding)      |
+-------------------------------------------------------------------------+
```

## 2. Memory & Stream Lifecycle

1. **Allocation:** Request aligned to `512 B` -> mapped to one of 21 size classes -> `BlockManager::allocate` scans free lists (`BestFit` or `FirstFit`, optionally preferring matching `lifetime_class`) -> splits remainder if `>= min_split_bytes` -> records telemetry & updates `AdaptivePolicyController`.
2. **Cross-Stream Deallocation:** If freed on a different stream or tagged via `record_stream()`, block enters `pending_free` and records `cudaEventDisableTiming` events. If event creation or recording fails, explicit stream/device synchronization is performed—blocks are never recycled without proof of GPU completion.
3. **Predictive Reclamation:** When `predicted_pressure >= pressure_threshold` and `free_ratio >= retention_threshold`, completely idle segments (`find_reclaimable_segments()`) are freed back to CUDA without unnecessary global stream syncs.
