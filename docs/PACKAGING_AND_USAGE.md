# Packaging, Build, Installation, Usage & Troubleshooting Guide

## 1. Dependencies

### System & Native Build Requirements
- **OS:** Windows 10/11 (64-bit) or Linux (64-bit)
- **GPU & Driver:** NVIDIA GPU with CUDA driver (`nvcuda.dll` / `libcuda.so`)
- **CUDA Runtime:** Either a standalone CUDA Toolkit **or** PyTorch's bundled CUDA Runtime (`torch/lib/cudart64_12.dll` / `libcudart.so*`)
- **C++17 Compiler:**
  - Windows: 64-bit MinGW-w64 (`x86_64-w64-mingw32-g++`, tested with GCC 8.1.0) or MSVC (`cl.exe`)
  - Linux: GCC >= 8 or Clang >= 10
- **CMake:** >= 3.18

### Python Dependencies
- **Required:** Python >= 3.9 (64-bit), `torch >= 2.1` (CUDA build), `numpy >= 1.22`
- **Optional (`[benchmarks]` extra):** `torchvision >= 0.16`, `matplotlib >= 3.6`

---

## 2. Build & Installation Instructions

### Option A: Automated Native Build + Editable Install (Recommended)

```powershell
# 1. Build the C++ shared library and copy into python/gpu_aware/_lib/
python scripts/build_native.py

# 2. Install gpu-aware into your active Python environment
# With setuptools >= 64 and wheel installed:
python -m pip install --no-build-isolation --no-deps -e .

# On older setuptools (e.g., 63.2.0 without PEP 660 / wheel):
python setup.py develop --no-deps
```

To build **all** C++ unit and GPU test binaries as well:

```powershell
python scripts/build_native.py --all-targets
& "C:\Program Files\CMake\bin\ctest.exe" --test-dir build --output-on-failure
```

### Option B: Standard Non-Editable Install

```powershell
python -m pip install --no-build-isolation --no-deps .
```

### Overriding the Shared Library Location
Set `GPU_AWARE_LIB_PATH` if you want to load a custom build outside `_lib/` or `build/`:

```powershell
$env:GPU_AWARE_LIB_PATH = "C:\path\to\gpu_aware_allocator.dll"
```

---

## 3. Usage Examples

### Global PyTorch Allocator Replacement
Call `use_gpu_aware_allocator()` **before** any CUDA tensors or models are moved to GPU:

```python
from gpu_aware import use_gpu_aware_allocator, get_stats, empty_cache

use_gpu_aware_allocator()
```

Run the included standalone example:

```powershell
python examples/basic_usage.py
python examples/basic_usage.py --custom-config
```

### Selective Scoping with `GpuAwareMemPool`
For lightweight single-segment scopes after PyTorch CUDA has already initialized:

```python
import torch
from gpu_aware import GpuAwareMemPool

base = torch.ones((64, 64), device="cuda")
pool = GpuAwareMemPool()
with pool:
    x = torch.randn((256, 256), device="cuda")
    y = x * 2.0
del x, y
pool.close()
```

### Cross-Stream Tensor Safety
If a tensor allocated on `stream_a` is consumed on `stream_b` and freed before `stream_b` finishes, register `stream_b`:

```python
from gpu_aware import record_stream

stream_b.wait_stream(stream_a)
record_stream(tensor, stream_b)
```

---

## 4. `AllocatorConfig` Reference

| Option | Default | Constraint | Effect |
| :--- | :--- | :--- | :--- |
| `alignment` | `512` | Power of two `>= 16` | Rounds allocation sizes up to this byte boundary |
| `min_split_bytes` | `512` | `> 0` (aligned up) | Minimum remainder size required to split a free block |
| `max_split_size` | `0` | `>= 0` (`0` = unlimited) | Blocks strictly larger than this cap are not split |
| `small_alloc_threshold` | `1 MiB` | `> 0` | Requests `<= threshold` allocate from `small_slab_bytes` slabs |
| `small_slab_bytes` | `2 MiB` | `> 0` | `cudaMalloc` slab size for small allocations |
| `large_slab_bytes` | `20 MiB` | `> 0` | `cudaMalloc` slab size for medium/large allocations |
| `large_alloc_granularity` | `2 MiB` | `> 0` | Alignment granularity for requests exceeding `large_slab_bytes` |
| `memory_fraction` | `1.0` | `(0.0, 1.0]` | Caps allocator reserved memory as a fraction of physical VRAM |
| `enable_stream_safety` | `True` | `bool` | Enables stream affinity matching & event-deferred cross-stream frees |

---

## 5. Troubleshooting Guide

1. **`RuntimeError: Cannot call use_gpu_aware_allocator() after PyTorch CUDA has already been initialized`**
   - PyTorch allows `change_current_allocator()` only before the first CUDA allocation or `torch.cuda.init()`. Move `use_gpu_aware_allocator()` to the top of your script, or use `GpuAwareMemPool` for lightweight post-init scopes.
2. **`OSError: [WinError 193] %1 is not a valid Win32 application`**
   - The DLL was compiled with 32-bit `C:\MinGW\bin\g++.exe` instead of 64-bit `x86_64-w64-mingw32-g++.exe`. Rebuild using `python scripts/build_native.py`.
3. **`FileNotFoundError: Could not find gpu_aware_allocator.dll` or `cudart64_12.dll` missing**
   - Run `python scripts/build_native.py` and confirm PyTorch CUDA is installed (`python -c "import torch; print(torch.cuda.is_available())"`).
4. **`torch.cuda.memory_stats()` / `reset_peak_memory_stats()` raises `CUDAPluggableAllocator does not yet support ...`**
   - PyTorch's `CUDAPluggableAllocator` wrapper leaves several internal `CUDACachingAllocator` metric hooks unimplemented. Use `gpu_aware.get_stats(device)` and `gpu_aware.reset_stats(device)` instead.
5. **`GpuAwareMemPool` aborts in `~MemPool()` after multi-segment allocations (PyTorch 2.6.0)**
   - Upstream PyTorch 2.6.0 `CUDAPluggableAllocator::raw_delete` triggers a `TORCH_CHECK` failure when `MemPool` tears down multi-segment private pools. Use `use_gpu_aware_allocator()` for full model training workloads.
