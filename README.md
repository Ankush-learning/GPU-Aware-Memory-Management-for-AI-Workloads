# GPU-Aware: Adaptive Online-Learning GPU Memory Management Platform

A C++17/CUDA GPU memory allocator and full-stack research platform integrating directly with PyTorch via `torch.cuda.memory.CUDAPluggableAllocator`, comparing three allocator modes:
1. **`pytorch_native`** — PyTorch's native `CUDACachingAllocator` (reactive OOM-only reclamation).
2. **`gpu_aware_static`** — Custom C++17/CUDA pooled allocator (`512 B` alignment, 21 size buckets, segment-bounded coalescing, stream-safe `cudaEventDisableTiming` retirement) using fixed offline-trained Ridge Regression weights (`PredictorEngine`).
3. **`gpu_aware_adaptive`** — **Online Ridge Regression (`OnlineRidgePredictor` + `AdaptivePredictorMonitor`)** that observes live C++ allocation traces, pairs predictions with horizon-delayed future peak outcomes (zero data leakage), performs batched online weight updates with exponential forgetting ($\gamma = 0.992$) and automatic MAE rollback safeguards, and atomically pushes updated weights (`model_version`) to the C++ `PredictorEngine` without blocking the CUDA allocation fast path.

```python
from gpu_aware import use_gpu_aware_allocator, OnlineRidgePredictor, AdaptivePredictorMonitor

use_gpu_aware_allocator()
predictor = OnlineRidgePredictor(horizon_ops=12, update_interval_samples=24)
monitor = AdaptivePredictorMonitor(predictor, device=0, poll_interval_s=0.05)
monitor.start()
# ... run PyTorch training or dynamic workloads ...
summary = monitor.stop(flush=True)
```

---

## 1. Allocator Workflows: Standard vs. Adaptive

### Standard Allocator Workflow (`pytorch_native` & `gpu_aware_static`)

```text
PyTorch Tensor Op (torch.empty / del tensor)
   │
   ▼
C++ DeviceMemoryPool::allocate / deallocate (mutex_ + DeviceGuard)
   ├─► Process completed CUDA events (cudaEventQuery == cudaSuccess)
   ├─► BlockManager best-fit search (21 size buckets, 512 B alignment)
   │      ├─ Hit  ──► Split excess if >= min_split_bytes -> return ptr
   │      └─ Miss ──► cudaMalloc new slab (2 MiB / 20 MiB+) -> retry
   ├─► Deallocate: same-stream -> immediate coalesce; cross-stream -> cudaEventRecord -> pending_frees_
   └─► Static Predictor (gpu_aware_static only):
          Evaluate fixed offline weights θ_v1 in O(1)
          If free_ratio >= 0.25 AND pred_mb >= reclaim_threshold_mb:
              reclaim completely idle segments via cudaFree()
          (pytorch_native skips proactive prediction & frees only on OOM / empty_cache)
```

### New Adaptive Allocator Workflow (`gpu_aware_adaptive`)

```text
+-------------------------------------------------------------------------+
|  C++ Fast Path (allocator/src/memory_pool.cpp + predictor.cpp)          |
|  1. allocate() / deallocate() -> PredictorEngine::on_operation()        |
|  2. Evaluates current snapshot weights θ_vN in O(1) (no Python/training)|
|  3. Appends TraceSample (op_index, alloc_mb, delta, rate, req, free_r)  |
|  4. If pred_mb >= reclaim_threshold_mb: reclaims idle segments safely   |
+-----------------------------------+-------------------------------------+
                                    │ Non-blocking trace export (50 ms poll)
                                    ▼
+-------------------------------------------------------------------------+
|  Python Async Online Learner (python/gpu_aware/adaptive_predictor.py)   |
|  5. AdaptivePredictorMonitor polls gpu_aware.get_trace(0)               |
|  6. Horizon-Delayed Pairing: holds sample t until t + 12 ops arrives    |
|     y_actual = max(alloc_mb[t+1 : t+13])   <-- zero data leakage        |
|  7. Batched Update (every 24 completed samples):                        |
|     - Z-score normalize features (Welford running mean/std)             |
|     - Exponential-forgetting Ridge update: A = γA + XᵀX, b = γb + Xᵀy   |
|     - Safeguard: if candidate MAE > 1.35 * stable_MAE + 2 MiB -> ROLLBACK|
|     - Otherwise accept, increment model_version (vN -> vN+1)            |
|  8. Convert θ_norm back to raw feature weights & push via               |
|     gpu_aware.set_predictor_weights() (thread-safe C++ snapshot swap)   |
+-------------------------------------------------------------------------+
```

---

## 2. System Architecture

```text
+------------------------------------------------------------------------+
|                React + Vite + TypeScript Dashboard (frontend/)         |
|  GPU Overview | Experiment Lab | Real-Time Memory Visualizer           |
|  Adaptive Prediction (/adaptive) | Comparison | Training | History     |
+------------------------------------+-----------------------------------+
                                     | REST (/api/*, /api/adaptive/*) + WS
                                     v
+------------------------------------------------------------------------+
|                    FastAPI Backend (backend/main.py)                   |
|  gpu_monitor | experiment_manager | adaptive (/api/adaptive/*)         |
|  telemetry (/api/telemetry/blocks) | analytics | reports               |
+------------------------------------+-----------------------------------+
                                     | ctypes + PyTorch CUDAPluggableAllocator ABI
                                     v
+------------------------------------------------------------------------+
|              C++17 / CUDA Allocator Core (allocator/)                  |
|  DeviceMemoryPool -> BlockManager (512B align, 21 buckets, coalescing) |
|                   -> PredictorEngine (trace + atomic versioned weights)|
|                   -> CudaRuntime (dynamic cudart64_12.dll binding)     |
+------------------------------------------------------------------------+
```

---

## 3. Testbed & Experimental Methodology

- **GPU:** NVIDIA GeForce RTX 4050 Laptop GPU (`sm_89`, 20 SMs, 6,141 MiB GDDR6 VRAM, Windows 10 WDDM, Driver `591.74`)
- **Runtime:** Python `3.10.6` (64-bit), PyTorch `2.6.0+cu124` (`cudart64_12.dll`), `torchvision 0.21.0+cu124`
- **C++ Toolchain:** CMake `4.2.0` + 64-bit MinGW-w64 `g++ 8.1.0` (`-static -static-libgcc -static-libstdc++`)
- **Isolation:** Every allocator runs in an isolated Python subprocess per benchmark (`benchmarks/_common.py`), with `time.perf_counter_ns()` for micro-allocations and `torch.cuda.Event(enable_timing=True)` for training steps.

---

## 4. Measured Experimental Results

### Dynamic Phase-Shifting Benchmark (`benchmarks/adaptive_benchmark.py`, 2 trials)

Workload shifts across 3 distinct regimes: **Phase 1** (Bursty `8 MiB` + ResNet-18) → **Phase 2** (`SmallTransformerLM`) → **Phase 3** (Irregular random-size churn).

| Allocator Mode | Wall Time (ms) | Peak Reserved (MiB) | Preemptive Reclaims | Reclaimed (MiB) | Online Updates / Ver | Rolling MAE |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `pytorch_native` | **`795.19 ± 83.92`** | `950.0` | `0` | `0.0` | `0` (`v1`) | — |
| `gpu_aware_static` | `810.96 ± 22.20` | `1,002.0` | `9` | `2,516.0` | `0` (`v1`) | — |
| **`gpu_aware_adaptive`** | `1,528.04 ± 5.03` | **`823.0`** (**−13.4%** vs PyTorch, **−17.9%** vs Static) | **`132`** | **`9,030.0`** | **`30`** (`v31`) | **`8.84 MiB`** |

> **Honest Trade-Off Analysis:** `gpu_aware_adaptive` continuously adapts to changing workload phases (`30` online updates, `v1 → v31`, `8.84 MiB` MAE) and achieves the **lowest peak reserved VRAM (`823.0 MiB`)** by aggressively reclaiming `9,030.0 MiB` of idle slabs. That proactive reclamation + trace-polling loop incurs additional host/driver overhead (`1,528.04 ms` vs `795.19 ms`), illustrating the classic memory-footprint vs. throughput trade-off.

### Experiment 1–4 Highlights (`results/processed/exp1`–`exp4`)

- **Allocation & Deallocation (`exp1_allocation_overhead.csv`)**: `pytorch_native` (`1.94–2.06 µs` alloc, `0.40–0.72 µs` free) and `gpu_aware_adaptive` (`2.10–2.45 µs` alloc, `0.62–1.00 µs` free) both achieve sub-3 µs allocation/free latency with `0` steady-loop `cudaMalloc` calls (`gpu_aware_static`: `7.49–8.40 µs` alloc, `2.38–2.50 µs` free).
- **Fragmentation (`exp2_fragmentation.csv`)**: `gpu_aware_static` and `gpu_aware_adaptive` both achieve **`0.010%`** internal fragmentation on `random_sizes` (vs. `3.926%` `pytorch_native`) and **`0.023%`** on `long_running_sequence` (vs. `2.846%` `pytorch_native`), with lower reserved VRAM (`102.0 MiB` vs. `114.0 MiB`).
- **Memory Reuse (`exp3_memory_reuse.csv`)**: `98.13%–99.03%` cache hit rate across `64 KiB`–`16 MiB` and `mixed_cycle` (`1–2` `cudaMalloc`s).
- **Concurrent Multi-Stream (`exp4_concurrent_workloads.csv`, 1/2/4 streams)**:
  - `pytorch_native`: `4,981.9 ops/s` at 4 streams (`37.0` `cudaMalloc`s)
  - `gpu_aware_static`: `4,724.7 ops/s` (2 streams), `4,644.1 ops/s` (4 streams) with **`14.0` `cudaMalloc`s**, `16` deferred events, `0` cross-stream syncs (`safe=True`)
  - `gpu_aware_adaptive`: **`14.0` `cudaMalloc`s**, `16` deferred events, `0` cross-stream syncs (`safe=True`), `2,674.9 ops/s` (background trace-polling overhead during short micro-bursts)

### Experiment 5: AI Model Training (`benchmarks/training_benchmark.py`)

Benchmarked across all 5 models (`resnet18`, `transformer`, `resnet50`, `transformer_large`, `vit_b_16`, FP32, AdamW):

| Model & Config | Allocator | Step Time (ms) | Throughput (samples/s) | Peak Reserved (MiB) | `cudaMalloc` Calls |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **ResNet-18** (`BS=32`) | `pytorch_native` | **`81.14`** | **`394.4`** | `1,310.0` | **`50`** |
| **ResNet-18** (`BS=32`) | `gpu_aware_static` | `118.13` | `270.9` | **`1,028.0`** | `237` |
| **ResNet-18** (`BS=32`) | `gpu_aware_adaptive` | `170.16` | `188.1` | `1,418.0` | `131` |
| **SmallTransformerLM** (`BS=16`) | `pytorch_native` | **`24.82`** | **`644.6`** | `580.0` | `45` |
| **SmallTransformerLM** (`BS=16`) | `gpu_aware_static` | `27.86` | `574.3` | **`540.0`** | **`14`** |
| **SmallTransformerLM** (`BS=16`) | `gpu_aware_adaptive` | `90.00` | `177.8` | **`540.0`** | `27` |
| **ResNet-50** (`BS=32`) | `pytorch_native` | **`235.15`** | **`136.1`** | `3,372.0` | **`127`** |
| **ResNet-50** (`BS=32`) | `gpu_aware_static` | `341.57` | `93.7` | **`3,268.0`** | `553` |
| **ResNet-50** (`BS=32`) | `gpu_aware_adaptive` | `424.40` | `75.4` | `3,480.0` | `303` |
| **Transformer-Large** (`BS=16`, `seq=256`) | `pytorch_native` | **`234.72`** | **`68.2`** | `2,976.0` | **`79`** |
| **Transformer-Large** (`BS=16`, `seq=256`) | `gpu_aware_static` | `253.85` | `63.0` | **`2,752.0`** | `270` |
| **Transformer-Large** (`BS=16`, `seq=256`) | `gpu_aware_adaptive` | `332.25` | `48.2` | `2,872.0` | `125` |
| **ViT-B/16** (`86.6M` params, `BS=24`) | `pytorch_native` | **`622.28`** | **`38.6`** | **`4,242.0`** | **`140`** |
| **ViT-B/16** (`86.6M` params, `BS=24`) | `gpu_aware_static` | `661.46` | `36.3` | `4,406.0` | `621` |
| **ViT-B/16** (`86.6M` params, `BS=24`) | `gpu_aware_adaptive` | `694.63` | `34.5` | `4,538.0` | `283` |

Notice that on heavy training (`ResNet-50`, `Transformer-Large`, `ViT-B/16`), **`gpu_aware_adaptive` cuts `cudaMalloc` driver calls by ~45%–54% compared to `gpu_aware_static`** (`303` vs `553`, `125` vs `270`, `283` vs `621`) because online Ridge updates adapt `reclaim_threshold_mb` upward to match the larger model's working set.

### Benchmark Graphs (`results/graphs/`)

Regenerated via `python scripts/generate_graphs.py` across all three allocator modes (`pytorch_native`, `gpu_aware_static`, `gpu_aware_adaptive`):

![Exp 1: Allocation & Deallocation Latency](results/graphs/01_allocation_latency.png)
![Exp 5: Training Step Time](results/graphs/02_training_step_time.png)
![Exp 5: Peak Memory Consumption](results/graphs/03_peak_memory_consumption.png)
![Exp 2: Internal Fragmentation](results/graphs/04_internal_fragmentation.png)
![Exp 2: External Fragmentation & Pool Footprint](results/graphs/05_external_fragmentation.png)
![Exp 3 & 5: CUDA Driver Allocation Frequency](results/graphs/06_cuda_allocation_frequency.png)
![Exp 4 & 5: Throughput Comparison](results/graphs/07_throughput_comparison.png)
![Adaptive Online Ridge Regression Tracking](results/graphs/08_adaptive_prediction.png)

---

## 5. Build, Test & Run All Three Modes

### 1. Build Native Allocator & Run Tests
```powershell
python scripts/build_native.py --all-targets
python setup.py develop --no-deps

# C++ & Python unit/integration tests
& "C:\Program Files\CMake\bin\ctest.exe" --test-dir build --output-on-failure
python -m unittest -v tests/test_adaptive_predictor.py tests/test_pytorch_integration.py
```

### 2. Run Benchmarks & Generate Graphs
```powershell
python benchmarks/adaptive_benchmark.py --trials 2
python benchmarks/run_all_benchmarks.py
python scripts/generate_graphs.py
```

### 3. Start Backend & Frontend Dashboard
```powershell
# Terminal 1: FastAPI Backend (http://localhost:8000, Docs: http://localhost:8000/docs)
python -m uvicorn backend.main:app --host 127.0.0.1 --port 8000 --reload

# Terminal 2: React Frontend (http://localhost:5173, Adaptive UI: http://localhost:5173/adaptive)
cd frontend
npm install
npm run dev
```
