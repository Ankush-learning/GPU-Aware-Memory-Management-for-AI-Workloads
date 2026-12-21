# GPU-Aware Memory Management — Web Research Platform

## Native Windows Execution (Primary Workflow)

Because this project uses Windows-specific CUDA runtime loading (`cudart64_12.dll` bundled with PyTorch) and `gpu_aware_allocator.dll`, native Windows execution is the first-class supported workflow.

### Prerequisites
- Python 3.10+ with PyTorch CUDA (`torch`, `torchvision`, `numpy`)
- Node.js 20+ and npm
- Compiled `build/gpu_aware_allocator.dll` (built via `python scripts/build_native.py --all-targets`)
- Editable `gpu_aware` package (`python setup.py develop --no-deps`)

### 1. Install Backend & Frontend Dependencies
```powershell
python -m pip install -r backend/requirements.txt
cd frontend
npm install
cd ..
```

### 2. Start Backend (FastAPI + WebSockets)
```powershell
python -m uvicorn backend.main:app --host 127.0.0.1 --port 8000 --reload
```
- API Docs: `http://localhost:8000/docs`
- Health Check: `http://localhost:8000/api/health`

### 3. Start Frontend (React + Vite)
```powershell
cd frontend
npm run dev
```
- Dashboard URL: `http://localhost:5173`

## Docker Deployment (Linux Hosts with NVIDIA Container Toolkit)

Docker Compose is provided in `docker-compose.yml`, `backend/Dockerfile`, and `frontend/Dockerfile` for Linux hosts with verified NVIDIA GPU passthrough (`nvidia-container-toolkit`).

> Note: Docker Desktop on Windows does not automatically expose the Windows `gpu_aware_allocator.dll` or host WDDM CUDA runtime without WSL2 GPU passthrough and a Linux `.so` build. Use native Windows execution on Windows workstations.

```bash
docker compose up --build
```

## Automated Tests

```powershell
# C++ unit & GPU tests
ctest --test-dir build --output-on-failure

# Existing PyTorch integration tests
python -m unittest -v tests/test_pytorch_integration.py

# Backend unit & API tests (mocked GPU for CI)
python -m pytest -v tests/test_backend_api.py

# Real GPU integration tests (all 5 benchmark categories via ExperimentManager)
python -m pytest -v tests/test_gpu_integration_e2e.py
```
