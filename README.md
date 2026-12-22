# GPU-Aware: Custom & Predictive GPU Memory Management Platform for AI Workloads

A C++17/CUDA GPU memory allocator and full-stack research platform integrating directly with PyTorch via `torch.cuda.memory.CUDAPluggableAllocator`, featuring:
- **Size-Bucketed Pooling (`gpu_aware`)**: `512 B` alignment, 21 size classes (`512 B` – `512 MiB+`), best-fit splitting, segment-bounded coalescing, and stream-safe `cudaEventDisableTiming` retirement.
- **Trace-Trained Predictive Reclamation (`gpu_aware_predictive`)**: Multi-run C++ trace collection (`gpu_aware.enable_trace`), offline ridge-regression peak-demand forecasting (`python/gpu_aware/predictive_trainer.py`, Val $R^2 = 0.9855$, MAE $= 13.173\text{ MiB}$), and $O(1)$ C++ online inference that proactively frees idle segments ahead of predicted spikes.
- **Research Experiment & Observability Web Platform (`backend/` + `frontend/`)**: FastAPI + WebSockets backend and React + TypeScript + Recharts dashboard with live `nvidia-smi` telemetry, **Real-Time CUDA Segment & Physical Block Visualizer**, **Experiment Lab**, **4-Allocator Comparison**, **Training Benchmarks** (up to ResNet-50, Transformer-Large, and ViT-B/16), and **History & Reports**.

```python
from gpu_aware import use_gpu_aware_allocator, set_predictor_weights

use_gpu_aware_allocator()
# Optional: load trained predictive reclamation weights
# set_predictor_weights(weights)
```

---

## 1. Problem Statement & Compared Allocators

Deep learning training and dynamic workloads repeatedly allocate and free thousands of intermediate activation, gradient, and optimizer buffers. Raw `cudaMalloc` / `cudaFree` calls trigger OS/driver synchronization overhead, while static caching allocators (like PyTorch's `CUDACachingAllocator`) use coarser bin rounding and **only free cached segments reactively on OOM** or manual `empty_cache()`.

This platform benchmarks four allocator implementations on real NVIDIA GPU hardware:
- **Baseline A (`naive_cuda`)**: Direct `cudaMalloc` / `cudaFree` via `CUDAPluggableAllocator` with zero caching.
- **Baseline B (`pytorch_native`)**: PyTorch `2.6.0+cu124`'s native `CUDACachingAllocator`.
- **Proposed C (`gpu_aware`)**: Custom C++17/CUDA pooled allocator (`512 B` alignment, 21 size classes, segment-bounded coalescing, stream-safe retirement).
- **Proposed D (`gpu_aware_predictive`)**: `gpu_aware` augmented with a trace-trained peak-demand forecaster (`PredictorEngine`) that preemptively reclaims idle cached segments before workload spikes.

---

## 2. System Architecture

```text
+------------------------------------------------------------------------+
|                React + Vite + TypeScript Dashboard (frontend/)         |
|  GPU Overview | Experiment Lab | Real-Time Memory Visualizer           |
|  Allocator Comparison | Training Benchmarks | History & Reports        |
+------------------------------------+-----------------------------------+
                                     | REST (/api/*) + WebSockets (/ws/*)
                                     v
+------------------------------------------------------------------------+
|                    FastAPI Backend (backend/main.py)                   |
|  gpu_monitor | experiment_manager (isolated subprocesses)              |
|  telemetry (/api/telemetry/blocks) | analytics | reports               |
+------------------------------------+-----------------------------------+
                                     | ctypes + PyTorch CUDAPluggableAllocator ABI
                                     v
+------------------------------------------------------------------------+
|              C++17 / CUDA Allocator Core (allocator/)                  |
|  DeviceMemoryPool -> BlockManager (512B align, 21 buckets, coalescing) |
|                   -> PredictorEngine (trace + O(1) demand forecast)    |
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

### Predictive Bursty + ResNet-18 Workload (`benchmarks/predictive_benchmark.py`)

Trained on 3 multi-run C++ traces (`6,144` op samples, `horizon = 12 ops`): **Val $R^2 = 0.9855$**, **Val $\text{MAE} = 13.173\text{ MiB}$**, **Reclaim Threshold $= 486.325\text{ MiB}$**.

| Allocator | Wall Time (ms) | Preemptive Reclaims | Reclaimed Memory | Online Predictions |
| :--- | :---: | :---: | :---: | :---: |
| `pytorch_native` | `930.57` | `0` | `0.0 MiB` | `0` |
| `gpu_aware` (static) | `860.68` | `0` | `0.0 MiB` | `0` |
| **`gpu_aware_predictive` (trained)** | **`653.30`** (**29.8% faster** vs. PyTorch) | **`3`** | **`812.0 MiB`** | **`3,158`** |

### Experiment 1–4 Highlights (`results/processed/exp1`–`exp4`)

- **Allocation & Deallocation (`exp1_allocation_overhead.csv`)**: Both `gpu_aware` (`2.38–3.73 µs` alloc, `0.73–1.07 µs` free) and `pytorch_native` (`2.04–4.73 µs` alloc, `0.44–1.52 µs` free) eliminate `cudaMalloc` calls during steady loops (`0` vs. `240` in `naive_cuda`, `64.4–446.7 µs` alloc, `297–2,469 µs` free).
- **Fragmentation (`exp2_fragmentation.csv`)**: `gpu_aware` and `gpu_aware_predictive` achieve **`0.010%`** internal fragmentation on `random_sizes` (vs. `3.926%` `pytorch_native`) and **`0.023%`** on `long_running_sequence` (vs. `2.846%` `pytorch_native`), with lower reserved VRAM (`102.0 MiB` vs. `114.0 MiB`).
- **Memory Reuse (`exp3_memory_reuse.csv`)**: `98.13%–99.03%` cache hit rate across `64 KiB`–`16 MiB` and `mixed_cycle` (`1–2` `cudaMalloc`s vs. `102–105` for `naive_cuda`).
- **Concurrent Multi-Stream (`exp4_concurrent_workloads.csv`, 4 streams, 128 ops)**:
  - `naive_cuda`: `977.0 ops/s` (`528` `cudaMalloc`s)
  - `pytorch_native`: `4,306.7 ops/s` (`37` `cudaMalloc`s)
  - `gpu_aware`: `5,111.6 ops/s` (`14.7` `cudaMalloc`s, `16` deferred events, `0` cross-stream syncs)
  - **`gpu_aware_predictive`**: **`6,157.0 ops/s`** (`20.82 ± 0.91 ms`, `14.0` `cudaMalloc`s, `16` deferred events, `0` cross-stream syncs)

### Experiment 5: Heavy AI Model Training (`benchmarks/training_benchmark.py`)

Supports `resnet18`, `transformer`, **`resnet50`** (`BS=32`), **`transformer_large`** (`8L, d=512, seq=256, BS=16`), and **`vit_b_16`** (`86.6M` params, `BS=24`).

| Model & Config | Allocator | Step Time (ms) | Throughput (samples/s) | Peak Reserved (MiB) | `cudaMalloc` Calls |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **ResNet-50** (`BS=32`, FP32, AdamW) | `naive_cuda` | `584.09` | `54.8` | `2,968.3` | `5,386` |
| **ResNet-50** (`BS=32`, FP32, AdamW) | **`pytorch_native`** | **`229.20`** | **`139.6`** | `3,338.0` | `128` |
| **ResNet-50** (`BS=32`, FP32, AdamW) | `gpu_aware` | `229.78` | `139.3` | `3,268.0` | **`85`** |
| **ResNet-50** (`BS=32`, FP32, AdamW) | `gpu_aware_predictive` | `349.68` | `91.5` | `3,268.0` | `565` |
| **Transformer-Large** (`BS=16`, `seq=256`) | `naive_cuda` | `505.44` | `31.7` | `2,725.5` | `4,937` |
| **Transformer-Large** (`BS=16`, `seq=256`) | `pytorch_native` | `218.14` | `73.3` | `2,980.0` | `80` |
| **Transformer-Large** (`BS=16`, `seq=256`) | **`gpu_aware`** | **`215.16`** | **`74.4`** | `2,932.0` | **`56`** |
| **Transformer-Large** (`BS=16`, `seq=256`) | `gpu_aware_predictive` | `261.86` | `61.1` | **`2,752.0`** | `271` |
| **ViT-B/16** (`86.6M` params, `BS=24`, FP32) | `naive_cuda` | `1,057.65` | `22.7` | **`3,946.6`** | `6,740` |
| **ViT-B/16** (`86.6M` params, `BS=24`, FP32) | `pytorch_native` | `607.04` | `39.5` | `4,232.0` | `140` |
| **ViT-B/16** (`86.6M` params, `BS=24`, FP32) | **`gpu_aware`** | **`585.16`** | **`41.0`** | `4,330.0` | **`127`** |
| **ViT-B/16** (`86.6M` params, `BS=24`, FP32) | `gpu_aware_predictive` | `649.37` | `37.0` | `4,370.0` | `625` |

### Related Work Comparison

| System | Reclamation Mechanism | Overhead / Limitation | Comparison with `gpu_aware_predictive` |
| :--- | :--- | :--- | :--- |
| **vDNN** (Rhu et al., *MICRO 2016*) | Layer-wise CPU↔GPU activation offloading | PCIe bandwidth & sync overhead (~18% reported penalty) | `gpu_aware_predictive` stays 100% in-VRAM with zero PCIe swapping |
| **Capuchin** (Peng et al., *ASPLOS 2020*) | Tensor eviction + activation recomputation | Extra forward FLOPs & PCIe traffic under pressure | Zero activation recomputation; reclaims only idle cached slabs |
| **PyTorch `CUDACachingAllocator`** (Paszke et al., *NeurIPS 2019*) | Static slabs + reactive OOM-only free | `2.85%–3.93%` irregular internal frag; `930.57 ms` on bursty+ResNet-18 | `512 B` alignment (`0.01%–0.02%`) + proactive `653.30 ms` (`812 MiB` reclaimed) |

### Benchmark Graphs (`results/graphs/`)

Regenerated via `python scripts/generate_graphs.py` across all four allocators (`naive_cuda`, `pytorch_native`, `gpu_aware`, `gpu_aware_predictive`) and all three training models (`ResNet-50`, `Transformer-Large`, `ViT-B/16`):

![Exp 1: Allocation & Deallocation Latency](results/graphs/01_allocation_latency.png)
![Exp 5: Training Step Time](results/graphs/02_training_step_time.png)
![Exp 5: Peak Memory Consumption](results/graphs/03_peak_memory_consumption.png)
![Exp 2: Internal Fragmentation](results/graphs/04_internal_fragmentation.png)
![Exp 2: External Fragmentation & Pool Footprint](results/graphs/05_external_fragmentation.png)
![Exp 3 & 5: CUDA Driver Allocation Frequency](results/graphs/06_cuda_allocation_frequency.png)
![Exp 4 & 5: Throughput Comparison](results/graphs/07_throughput_comparison.png)

---

## 5. Build, Test & Run the Web Platform

### 1. Build Native Allocator & Run Tests
```powershell
python scripts/build_native.py --all-targets
python setup.py develop --no-deps

# C++ & PyTorch integration tests
& "C:\Program Files\CMake\bin\ctest.exe" --test-dir build --output-on-failure
python -m unittest -v tests/test_pytorch_integration.py
```

### 2. Run Benchmarks & Train Predictive Allocator
```powershell
python benchmarks/predictive_benchmark.py
python benchmarks/run_all_benchmarks.py
```

### 3. Start Backend & Frontend Dashboard
```powershell
# Terminal 1: FastAPI Backend (http://localhost:8000, Docs: http://localhost:8000/docs)
python -m uvicorn backend.main:app --host 127.0.0.1 --port 8000 --reload

# Terminal 2: React Frontend (http://localhost:5173)
cd frontend
npm install
npm run dev
```
