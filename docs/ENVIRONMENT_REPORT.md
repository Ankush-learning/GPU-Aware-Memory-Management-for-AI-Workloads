# Milestone 1: Environment Validation, ABI Verification & Architecture Proposal

**Machine-Readable Report:** [results/processed/environment_report.json](../results/processed/environment_report.json)  
**Validation Script:** [scripts/validate_environment.py](../scripts/validate_environment.py)

---

## 1. Environment Inspection Summary

All values below were collected directly from the local workstation by [validate_environment.py](../scripts/validate_environment.py):

| Component | Verified Value | Status / Notes |
| :--- | :--- | :--- |
| **Operating System** | Windows 10 (`10.0.26300`, 64-bit AMD64) | 64-bit Python & OS |
| **GPU Hardware** | NVIDIA GeForce RTX 4050 Laptop GPU | Ada Lovelace (`sm_89`, Compute Capability 8.9) |
| **Streaming Multiprocessors** | 20 SMs | Reported by `torch.cuda.get_device_properties(0)` |
| **L2 Cache Size** | 24 MB (driver/PyTorch property) | Note: desktop/driver property reports 24 MiB (`25165824` bytes) |
| **Total GPU VRAM** | 6,141.0 MiB (`6,438,780,928` bytes reported by PyTorch) | WDDM Driver Model (`WDDM`) |
| **NVIDIA Driver** | `591.74` (Driver max CUDA `13.1`) | `nvcuda.dll` present in `System32` |
| **Standalone CUDA Toolkit (`nvcc`)** | **Not installed** (`nvcc` not found, `CUDA_PATH` unset) | No `cuda_runtime.h` or static `cudart.lib` on disk |
| **PyTorch Bundled CUDA Runtime** | `torch/lib/cudart64_12.dll` (CUDA `12.4`) | All 17 required `cudaMalloc`/`cudaFree`/`cudaEvent*`/`cudaStream*` symbols verified present |
| **Default `g++` on `PATH`** | `C:\MinGW\bin\g++.exe` (GCC 6.3.0, target `mingw32`) | **32-bit compiler — incompatible with 64-bit Python** |
| **64-bit C++ Compiler** | `C:\Program Files\CodeBlocks\MinGW\bin\x86_64-w64-mingw32-g++.exe` | GCC 8.1.0 (`x86_64-posix-seh-rev0`, C++17 supported, static `libwinpthread.a` present) |
| **CMake** | `cmake version 4.2.0` (`C:\Program Files\CMake\bin\cmake.exe`) | Uses `MinGW Makefiles` with `mingw32-make.exe` |
| **Python Runtime** | Python `3.10.6` (64-bit AMD64) | `C:\Users\acer\AppData\Local\Programs\Python\Python310\python.exe` |
| **PyTorch & cuDNN** | PyTorch `2.6.0+cu124`, `torchvision 0.21.0+cu124`, cuDNN `90100` | `torch.cuda.is_available() == True` |
| **Supporting Python Packages** | `numpy 2.2.6`, `matplotlib 3.10.9`, `setuptools 63.2.0` | `pytest`, `pandas`, `scipy`, `wheel`, `pybind11` not installed (use stdlib `unittest`/`csv`/`json`) |

---

## 2. PyTorch `CUDAPluggableAllocator` & `MemPool` ABI Findings

Inspecting the installed PyTorch 2.6.0 header at `torch/include/torch/csrc/cuda/CUDAPluggableAllocator.h` revealed an important **docstring-vs-header discrepancy**:

- **Python docstring in `torch.cuda.memory.CUDAPluggableAllocator.__init__` states:**
  - `void* alloc_fn_name(ssize_t size, int device, cudaStream_t stream);`
  - `void free_fn_name(void* ptr, size_t size, cudaStream_t stream);` *(missing `int device`)*
  - Also warns: *"This is currently supported only in unix OSs"* (outdated; Windows `ctypes.CDLL` works once compiled as 64-bit DLL).
- **Actual C++ ABI in `CUDAPluggableAllocator.h` (lines 14–15) & `torch._C._cuda_customAllocator`:**
  ```cpp
  using MallocFuncType = void*(size_t, int, cudaStream_t);
  using FreeFuncType   = void(void*, size_t, int, cudaStream_t);
  ```
  Our C++ shared library **must** match the exact 4-argument `FreeFuncType(void*, size_t, int, cudaStream_t)` header signature.

### Global Replacement vs. `torch.cuda.MemPool` Comparison

We verified both PyTorch 2.6 integration routes on the live RTX 4050 GPU:

| Mechanism | Initialization Timing | Scope | Trade-offs / Limitations |
| :--- | :--- | :--- | :--- |
| **`change_current_allocator(CUDAPluggableAllocator)`** | **Must be called before any CUDA tensor allocation** (errors if default allocator is already initialized) | Process-wide replacement of `CUDACachingAllocator` | Exposes `use_gpu_aware_allocator()` globally; `CUDAPluggableAllocator.h` does not forward `getDeviceStats()` or `recordStream()` from the Python constructor (`set_record_stream_fn` exists in C++, not bound in Python `CUDAPluggableAllocator`), so custom stats and stream safety must be exposed via our own C API (`gpu_aware.stats`) and stream-aware pool tracking |
| **`torch.cuda.MemPool(allocator=...)` + `torch.cuda.use_mem_pool(pool)`** | Can be constructed **after** CUDA is already initialized | Selective/scoped routing for specific model forward/backward blocks or tensors | Allows side-by-side comparison with PyTorch's native allocator in the same process and selective pooling, while retaining `CUDACachingAllocator` outside the context manager |

Both routes are supported cleanly by our C-ABI shared library (`use_gpu_aware_allocator()` and `GpuAwareMemPool`), and both will be documented and benchmarked.

---

## 3. Implementation Risk Register & Mitigations

| Risk | Impact | Concrete Mitigation |
| :--- | :--- | :--- |
| **1. No standalone CUDA Toolkit (`nvcc` / `cuda_runtime.h`)** | Standard `#include <cuda_runtime.h>` and `-lcudart` fail at compile/link time | Built [cuda_runtime_loader.h](../allocator/include/cuda_runtime_loader.h) / [cuda_runtime_loader.cpp](../allocator/src/cuda_runtime_loader.cpp) using portable CUDA ABI typedefs and `GetModuleHandleA("cudart64_12.dll")` to bind directly to PyTorch's loaded `cudart64_12.dll` (falling back to `LoadLibraryA` / `dlopen` for standalone C++ tests) without freeing borrowed handles |
| **2. 32-bit `mingw32` `g++` on default `PATH`** | 32-bit DLLs fail to load in 64-bit Python (`OSError: [WinError 193] %1 is not a valid Win32 application`) | Explicitly target `C:/Program Files/CodeBlocks/MinGW/bin/x86_64-w64-mingw32-g++.exe` (64-bit SEH) in CMake build configuration |
| **3. MinGW runtime DLL dependencies (`libstdc++-6.dll`, `libwinpthread-1.dll`)** | `ctypes.CDLL` fails with `FileNotFoundError` when CodeBlocks MinGW `bin/` is not on `PATH` | Link the shared DLL with `-static -static-libgcc -static-libstdc++` (verified via `objdump -p`: imports only `KERNEL32.dll` and `msvcrt.dll`) |
| **4. Missing `record_stream` forwarding in Python `CUDAPluggableAllocator`** | PyTorch tensors passed to another CUDA stream call `CUDAPluggableAllocator::recordStream`, which does not invoke a Python-supplied callback | Track stream ownership per allocated block and retire blocks freed on a stream via CUDA event guards (`cudaEventRecord` + `cudaEventQuery` / `cudaStreamWaitEvent`), plus optional explicit `gpu_aware.record_stream(tensor, stream)` hook |
| **5. `CUDAPluggableAllocator` bypasses PyTorch `memory_stats()` internal counters** | `torch.cuda.memory_allocated()` / `memory_reserved()` remain valid for `CUDAPluggableAllocator`'s outer map or report custom-only subsets depending on PyTorch internals | Maintain exact, thread-safe internal counters inside C++ (`AllocatorStats` + `FragmentationMetrics`) and expose them directly to Python via `gpu_aware.get_stats()` |
| **6. Windows WDDM driver latency & `cuCtx` synchronization costs** | Under WDDM, kernel launches and `cudaMalloc`/`cudaFree` incur OS kernel thunk latency | Avoid unnecessary `cudaDeviceSynchronize`; use `cudaEventCreateWithFlags(cudaEventDisableTiming)` + non-blocking `cudaEventQuery` polling in the free queue, only synchronizing when memory pressure requires reclaiming pending cross-stream blocks |

---

## 4. Proposed System Architecture

```text
+-------------------------------------------------------------------------+
|                          Python Package: gpu_aware                      |
|  use_gpu_aware_allocator(config) | GpuAwareMemPool | get_stats()        |
+------------------------------------+------------------------------------+
                                     |  ctypes / PyTorch CUDAPluggableAllocator ABI
                                     v  alloc(size_t, int, cudaStream_t) / free(void*, size_t, int, cudaStream_t)
+-------------------------------------------------------------------------+
|                 C API & Allocator Facade (allocator.cpp)                |
|  - Device dispatch (per-device DeviceMemoryPool)                        |
|  - Alignment (512 B minimum / power-of-2 / configurable granularity)    |
|  - Double-free & invalid-free detection via active-allocation registry  |
+------------------------------------+------------------------------------+
                                     |
          +--------------------------+--------------------------+
          v                                                     v
+-----------------------------+               +-----------------------------+
|  DeviceMemoryPool           |               |  StreamSafetyManager        |
|  (memory_pool.cpp)          |               |  (cudaEventRecord / Query)  |
|  - Per-device std::mutex    |               |  - Same-stream fast reuse   |
|  - Deferred stream-free     |               |  - Cross-stream wait event  |
|    event queue              |               |  - Sync only on OOM reclaim |
|  - OOM reclaim & fallback   |               +-----------------------------+
+-------------+---------------+
              |
              v
+-------------------------------------------------------------------------+
|              BlockManager & SizeBuckets                                 |
|  (block_manager.cpp, size_buckets.cpp, fragmentation.cpp)               |
|  - Size-bucketed free lists (small: 512B..1MB, large: >1MB..pool slabs) |
|  - Address-ordered block map (prev/next physical adjacency)             |
|  - Split excess remainder above min_split_bytes into free list          |
|  - Coalesce adjacent free blocks within the same cudaMalloc segment     |
|  - Live metrics: reserved, allocated, free, largest_free,               |
|    internal_frag, external_frag = 1 - (largest_free / total_free)       |
+------------------------------------+------------------------------------+
                                     |
                                     v
+-------------------------------------------------------------------------+
|           CudaRuntime Dynamic Loader (cuda_runtime_loader.cpp)          |
|  - Binds to PyTorch's cudart64_12.dll (or standalone cudart in tests)   |
|  - Explicit CUDA error checking & RAII handle management                |
+-------------------------------------------------------------------------+
```

### Core Design Choices & Trade-offs

1. **Dynamic CUDA Runtime Loader vs. Requiring CUDA Toolkit Installation**
   - *Selected:* Dynamic binding via `GetModuleHandleA("cudart64_12.dll")` / `LoadLibraryA` / `dlopen`.
   - *Alternative:* Installing full CUDA Toolkit (~3+ GB) and linking `cudart.lib`.
   - *Trade-off:* Zero external toolkit prerequisite and guaranteed runtime/context parity with PyTorch's bundled `cudart64_12.dll`; slight pointer-indirection overhead (~1–2 ns, negligible vs. microsecond CUDA driver calls).
2. **Backend-Agnostic `BlockManager` (Pure C++ Metadata + Virtual/Device Slab Interface)**
   - *Selected:* Separating `BlockManager` and `SizeBuckets` from raw `CudaRuntime::malloc`/`free`.
   - *Trade-off:* Enables deterministic, microsecond-fast C++ unit tests on CPU memory invariants (splitting, coalescing, double-free, external fragmentation formula) in Milestone 2 while executing identical allocator logic on real GPU device pointers in Milestone 3.
3. **Coalescing Bounded Strictly Within Parent `cudaMalloc` Segments**
   - *Selected:* Each block records its `segment_id` / `segment_base` and physical neighbors (`prev`, `next`). Adjacent blocks are coalesced **only** if both are free, share the same `segment_id`, and are contiguous (`left.ptr + left.size == right.ptr`).
   - *Why:* Independent `cudaMalloc` calls may return adjacent virtual addresses belonging to different driver allocations; merging across segment boundaries would corrupt `cudaFree` during pool destruction.

---

## 5. Seven-Milestone Implementation Plan

| Milestone | Scope & Deliverables | Exit / Verification Criteria |
| :--- | :--- | :--- |
| **Milestone 1 (Complete)** | Repo reset, [validate_environment.py](../scripts/validate_environment.py), [ENVIRONMENT_REPORT.md](ENVIRONMENT_REPORT.md), dynamic CUDA loader, CMake build, PyTorch `CUDAPluggableAllocator` C-ABI smoke test | `environment_report.json` generated; `gpu_aware_abi_smoke.dll` builds cleanly; PyTorch tensor matmul + ReLU runs on RTX 4050 through custom C++ callbacks |
| **Milestone 2** | `SizeBuckets`, `BlockManager` (splitting, bounded coalescing, double/invalid-free guards), `FragmentationTracker` (`1 - largest_free / total_free`, zero-free guard), C++ unit tests (`test_block_manager.cpp`, `test_size_buckets.cpp`, `test_fragmentation.cpp`) | All C++ unit tests compile and pass 100% of assertions on block invariants, coalescing, and fragmentation |
| **Milestone 3** | `DeviceMemoryPool`, `Allocator` C-ABI facade, stream-aware event retirement, OOM reclaim path, real-GPU C++ integration tests (`test_allocator.cpp`, `test_memory_pool.cpp`) | Real `cudaMalloc` reuse, multi-stream event safety, double-free rejection, and OOM handling pass on RTX 4050 |
| **Milestone 4** | Python `gpu_aware` package (`__init__.py`, `integration.py`, `config.py`, `stats.py`), `use_gpu_aware_allocator()`, `GpuAwareMemPool`, `tests/test_pytorch_integration.py` + ResNet-18 / Transformer training validation | Real PyTorch training step + backward pass + optimizer update succeeds using `gpu_aware` without numerical mismatch or leaks |
| **Milestone 5** | Naive `cudaMalloc`/`cudaFree` baseline, Native PyTorch baseline, 4 benchmark suites (`allocation`, `fragmentation`, `reuse`, `concurrent`) + ResNet & Transformer training benchmarks | Multi-trial CSV/JSON outputs in `results/raw/` and `results/processed/` with mean ± std, P50/P95 latencies |
| **Milestone 6** | `setup.py` + `pyproject.toml`, `examples/basic_usage.py`, CMake auto-build or prebuilt extension integration, installable package check | Clean `pip install -e .` (or `setup.py` build) and working `examples/basic_usage.py` |
| **Milestone 7** | Generate all 7 comparison charts in `results/graphs/` and write final technical report in `README.md` | Every chart generated from actual measured CSVs; honest analysis of strengths, weaknesses, and trade-offs |

---

## 6. Milestone 1 Verification Outputs

1. **Environment Validation (`python scripts/validate_environment.py`)**:
   - Exited with code `0`; wrote [environment_report.json](../results/processed/environment_report.json).
2. **CMake + 64-bit MinGW-w64 Build (`gpu_aware_abi_smoke.dll`)**:
   - Exited with code `0` with zero compiler warnings.
   - `objdump -p build/gpu_aware_abi_smoke.dll` verified static linking: only `KERNEL32.dll` and `msvcrt.dll` are imported.
3. **PyTorch `CUDAPluggableAllocator` GPU Smoke Test (`python -m unittest -v tests/test_pluggable_abi_smoke.py`)**:
   - `test_pytorch_pluggable_allocator_c_abi ... ok` (Ran 1 test in 0.654s, exit code `0`).
   - Verified binding to `cudart64_12.dll`, `allocs=5`, `frees=4`, `bytes=9568256`, `errors=0`, and GPU-vs-CPU matmul+ReLU `max_diff=4.58e-05`.
