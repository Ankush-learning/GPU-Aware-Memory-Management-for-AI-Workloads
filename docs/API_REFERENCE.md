# Backend API Reference

Interactive OpenAPI documentation is available at `http://localhost:8000/docs`.

## System & GPU
- `GET /api/health` — Service health check.
- `GET /api/system/environment` — Hardware, CUDA runtime, PyTorch, CMake, DLL, and readiness status.
- `GET /api/system/validation` — Executes `scripts/validate_environment.py`.
- `GET /api/gpu/info` — Static GPU hardware properties (`nvidia-smi` + PyTorch).
- `GET /api/gpu/metrics` — Live `nvidia-smi` utilization, VRAM, temperature, power (`null` if unavailable).
- `GET /api/gpu/memory` — System-wide VRAM vs. backend PyTorch memory.
- `WS /ws/gpu` — Streams live `GpuMetricsResponse` every 1.5s.

## Allocators & Telemetry
- `GET /api/allocators` — Lists `naive_cuda`, `pytorch_native`, `gpu_aware` availability.
- `GET /api/allocators/{name}/status` & `/statistics` — Allocator status and stats.
- `GET /api/telemetry/blocks` — Real C++ `segments`, `blocks`, and `timeline` events.
- `GET /api/telemetry/workload` — Online `WorkloadProfiler` metrics and classification.
- `GET /api/telemetry/policy` — Current adaptive policy, parameters, and change/reclamation history.
- `POST /api/telemetry/policy` — Updates adaptive/predictive/lifetime config and optionally runs a live GPU probe (`stable`, `bursty`, `variable_size`, `high_churn`, `multi_stream`).
- `GET /api/telemetry/decisions` — Real C++ `AllocationDecisionRecord` logs for the Decision Explainer.

## Experiments, Analytics & Reports
- `GET /api/experiments/catalog` — Supported parameters for all 5 benchmark suites.
- `GET /api/experiments` / `POST /api/experiments/run` / `POST /api/experiments/{id}/cancel`
- `GET /api/experiments/{id}` / `/logs` / `/results`
- `WS /ws/experiments/{experiment_id}` — Streams subprocess stdout/stderr and status transitions.
- `GET /api/analytics/{category}` (`allocation`, `fragmentation`, `reuse`, `concurrent`, `training`)
- `GET /api/analytics/comparison` — Cross-allocator comparison + calculated findings.
- `GET /api/analytics/ablation` — Parsed `results/processed/ablation_studies.csv`.
- `GET /api/reports/{experiment_id}` & `/export?format=json|csv|markdown`
