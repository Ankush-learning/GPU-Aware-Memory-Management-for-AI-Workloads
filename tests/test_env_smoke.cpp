#include "cuda_runtime_loader.h"

#include <atomic>
#include <cstddef>
#include <cstdint>

namespace {

std::atomic<uint64_t> g_alloc_count{0};
std::atomic<uint64_t> g_free_count{0};
std::atomic<uint64_t> g_bytes_allocated{0};
std::atomic<uint64_t> g_cuda_errors{0};

} // namespace

extern "C" {

GPU_AWARE_API int gpu_aware_smoke_init(const char* cudart_path) {
    return gpu_aware::CudaRuntime::instance().initialize(cudart_path) ? 0 : -1;
}

GPU_AWARE_API const char* gpu_aware_smoke_loaded_lib() {
    return gpu_aware::CudaRuntime::instance().loaded_library_path().c_str();
}

GPU_AWARE_API const char* gpu_aware_smoke_last_error() {
    return gpu_aware::CudaRuntime::instance().last_error().c_str();
}

// Matches PyTorch 2.6 CUDAPluggableAllocator.h:
//   using MallocFuncType = void*(size_t, int, cudaStream_t);
GPU_AWARE_API void* gpu_aware_smoke_alloc(std::size_t size, int device, void* stream) {
    (void)stream;
    auto& rt = gpu_aware::CudaRuntime::instance();
    if (!rt.is_available() && !rt.initialize(nullptr)) {
        g_cuda_errors.fetch_add(1, std::memory_order_relaxed);
        return nullptr;
    }

    if (size == 0) {
        return nullptr;
    }

    int prev_dev = 0;
    bool dev_switched = false;
    if (rt.get_device(&prev_dev) == gpu_aware::kCudaSuccess && prev_dev != device) {
        if (rt.set_device(device) == gpu_aware::kCudaSuccess) {
            dev_switched = true;
        }
    }

    void* ptr = nullptr;
    gpu_aware::cudaError_t rc = rt.malloc(&ptr, size);
    if (dev_switched) {
        rt.set_device(prev_dev);
    }

    if (rc != gpu_aware::kCudaSuccess) {
        g_cuda_errors.fetch_add(1, std::memory_order_relaxed);
        return nullptr;
    }

    g_alloc_count.fetch_add(1, std::memory_order_relaxed);
    g_bytes_allocated.fetch_add(static_cast<uint64_t>(size), std::memory_order_relaxed);
    return ptr;
}

// Matches PyTorch 2.6 CUDAPluggableAllocator.h:
//   using FreeFuncType = void(void*, size_t, int, cudaStream_t);
GPU_AWARE_API void gpu_aware_smoke_free(void* ptr, std::size_t size, int device, void* stream) {
    (void)size;
    (void)stream;
    if (ptr == nullptr) {
        return;
    }

    auto& rt = gpu_aware::CudaRuntime::instance();
    if (!rt.is_available()) {
        g_cuda_errors.fetch_add(1, std::memory_order_relaxed);
        return;
    }

    int prev_dev = 0;
    bool dev_switched = false;
    if (rt.get_device(&prev_dev) == gpu_aware::kCudaSuccess && prev_dev != device) {
        if (rt.set_device(device) == gpu_aware::kCudaSuccess) {
            dev_switched = true;
        }
    }

    gpu_aware::cudaError_t rc = rt.free(ptr);
    if (dev_switched) {
        rt.set_device(prev_dev);
    }

    if (rc != gpu_aware::kCudaSuccess) {
        g_cuda_errors.fetch_add(1, std::memory_order_relaxed);
        return;
    }

    g_free_count.fetch_add(1, std::memory_order_relaxed);
}

GPU_AWARE_API void gpu_aware_smoke_get_counts(
    uint64_t* allocs,
    uint64_t* frees,
    uint64_t* bytes_allocd,
    uint64_t* cuda_errors
) {
    if (allocs) *allocs = g_alloc_count.load(std::memory_order_relaxed);
    if (frees) *frees = g_free_count.load(std::memory_order_relaxed);
    if (bytes_allocd) *bytes_allocd = g_bytes_allocated.load(std::memory_order_relaxed);
    if (cuda_errors) *cuda_errors = g_cuda_errors.load(std::memory_order_relaxed);
}

} // extern "C"
