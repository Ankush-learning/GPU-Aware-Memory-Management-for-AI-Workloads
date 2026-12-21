# Experiment & Demonstration Guide

## 1. Build Native Allocator & Run All Tests
```powershell
cd C:\Users\acer\.gemini\antigravity\scratch\GPU-Aware-Memory-Management-for-AI-Workloads
python scripts/build_native.py --all-targets
& "C:\Program Files\CMake\bin\ctest.exe" --test-dir build --output-on-failure
python -m unittest -v tests/test_pytorch_integration.py
python -m pytest -v tests/test_backend_api.py tests/test_gpu_integration_e2e.py
```

## 2. Run Research Benchmarks & Ablation Suite
```powershell
# Original 5-benchmark suite
python benchmarks/run_all_benchmarks.py

# Phase 6 ablation suite (pytorch_native, cuda_malloc_async, gpu_aware variants)
python benchmarks/ablation_benchmark.py
```

## 3. Launch the Web Observability Platform
```powershell
# Terminal 1: FastAPI Backend (http://localhost:8000)
python -m uvicorn backend.main:app --host 127.0.0.1 --port 8000 --reload

# Terminal 2: React Frontend (http://localhost:5173)
cd frontend
npm run dev
```

## 4. Demonstration Walkthrough
1. **GPU Overview (`/`)**: Verify RTX 4050 readiness, live `nvidia-smi` telemetry, and the project-defined pressure heuristic.
2. **Memory Explorer (`/explorer`)**: Click **Capture Live GPU Snapshot** to run a real GPU workload, inspect actual C++ segments/blocks, click individual blocks, and review the **Allocator Decision Explainer**.
3. **Workload Intelligence (`/workload`)**: View the detected workload class, classification reason, size distribution, and pressure forecast.
4. **Adaptive Policy Lab (`/policy`)**: Toggle Static vs. Adaptive, Predictive Reclamation, and Lifetime-Aware Placement, and run live GPU probes to observe policy-change logs.
5. **Allocator Comparison (`/comparison`)**: Compare `pytorch_native`, `cuda_malloc_async`, `gpu_aware`, `gpu_aware_adaptive`, and `gpu_aware_full` across P99 latency and peak reserved VRAM.
