#pragma once

#include <atomic>
#include <cstddef>
#include <mutex>
#include <string>

#if defined(_WIN32)
  #if defined(GPU_AWARE_EXPORTS)
    #define GPU_AWARE_API __declspec(dllexport)
  #else
    #define GPU_AWARE_API
  #endif
#else
  #define GPU_AWARE_API __attribute__((visibility("default")))
#endif

namespace gpu_aware {

// Portable CUDA Runtime types (matching cudart ABI without requiring cuda_runtime.h)
using cudaError_t = int;
using cudaStream_t = void*;
using cudaEvent_t = void*;

constexpr cudaError_t kCudaSuccess = 0;
constexpr cudaError_t kCudaErrorMemoryAllocation = 2;
constexpr cudaError_t kCudaErrorInvalidValue = 1;
constexpr cudaError_t kCudaErrorUnknown = 999;
constexpr cudaError_t kCudaErrorNotReady = 600;

struct CudaFaultHooks {
    cudaError_t (*get_device)(int*) = nullptr;
    cudaError_t (*set_device)(int) = nullptr;
    cudaError_t (*event_create_disable_timing)(cudaEvent_t*) = nullptr;
    cudaError_t (*event_record)(cudaEvent_t, cudaStream_t) = nullptr;
    cudaError_t (*event_query)(cudaEvent_t) = nullptr;
    cudaError_t (*event_synchronize)(cudaEvent_t) = nullptr;
    cudaError_t (*stream_synchronize)(cudaStream_t) = nullptr;
    cudaError_t (*device_synchronize)() = nullptr;
};

constexpr unsigned int kCudaEventDefault = 0x00;
constexpr unsigned int kCudaEventDisableTiming = 0x02;
constexpr unsigned int kCudaStreamNonBlocking = 0x01;

constexpr int kCudaMemcpyHostToDevice = 1;
constexpr int kCudaMemcpyDeviceToHost = 2;
constexpr int kCudaMemcpyDeviceToDevice = 3;

/**
 * Thread-safe singleton wrapper that dynamically binds to the CUDA Runtime
 * library (preferring the instance already loaded in-process by PyTorch).
 *
 * Uses RAII ownership tracking: borrowed module handles (e.g., via GetModuleHandleA)
 * are never freed on destruction, whereas explicitly loaded handles are released.
 */
class CudaRuntime {
public:
    static CudaRuntime& instance();

    CudaRuntime(const CudaRuntime&) = delete;
    CudaRuntime& operator=(const CudaRuntime&) = delete;

    bool initialize(const char* explicit_lib_path = nullptr);

    bool is_available() const noexcept {
        return initialized_.load(std::memory_order_acquire);
    }

    const std::string& loaded_library_path() const noexcept { return lib_path_; }
    const std::string& last_error() const noexcept { return last_error_; }

    // CUDA Runtime API wrappers
    cudaError_t malloc(void** dev_ptr, std::size_t size) const;
    cudaError_t free(void* dev_ptr) const;
    cudaError_t mem_get_info(std::size_t* free_bytes, std::size_t* total_bytes) const;
    cudaError_t get_device(int* device) const;
    cudaError_t set_device(int device) const;
    cudaError_t get_device_count(int* count) const;

    const char* error_name(cudaError_t err) const;
    const char* error_string(cudaError_t err) const;

    cudaError_t event_create_disable_timing(cudaEvent_t* event) const;
    cudaError_t event_destroy(cudaEvent_t event) const;
    cudaError_t event_record(cudaEvent_t event, cudaStream_t stream) const;
    cudaError_t event_query(cudaEvent_t event) const;
    cudaError_t event_synchronize(cudaEvent_t event) const;

    cudaError_t stream_synchronize(cudaStream_t stream) const;
    cudaError_t stream_wait_event(cudaStream_t stream, cudaEvent_t event, unsigned int flags = 0) const;
    cudaError_t stream_create_non_blocking(cudaStream_t* stream) const;
    cudaError_t stream_destroy(cudaStream_t stream) const;
    cudaError_t device_synchronize() const;
    cudaError_t memset_async(void* dev_ptr, int value, std::size_t count, cudaStream_t stream) const;
    cudaError_t memcpy(void* dst, const void* src, std::size_t count, int kind) const;
    cudaError_t memcpy_async(void* dst, const void* src, std::size_t count, int kind, cudaStream_t stream) const;
    cudaError_t get_last_error() const;

    // Deterministic fault-injection hooks for C++ safety regression tests
    void set_fault_hooks(const CudaFaultHooks& hooks) noexcept { fault_hooks_ = hooks; }
    void clear_fault_hooks() noexcept { fault_hooks_ = CudaFaultHooks{}; }

private:
    CudaRuntime() = default;
    ~CudaRuntime();

    bool try_bind_symbols(void* module_handle, const std::string& path_label, bool owns_handle);
    void release_handle_locked();

    mutable std::mutex mutex_;
    std::atomic<bool> initialized_{false};
    void* handle_ = nullptr;
    bool owns_handle_ = false;
    std::string lib_path_;
    std::string last_error_;
    CudaFaultHooks fault_hooks_{};

    // Resolved CUDA Runtime function pointers
    using FnCudaMalloc = cudaError_t (*)(void**, std::size_t);
    using FnCudaFree = cudaError_t (*)(void*);
    using FnCudaMemGetInfo = cudaError_t (*)(std::size_t*, std::size_t*);
    using FnCudaGetDevice = cudaError_t (*)(int*);
    using FnCudaSetDevice = cudaError_t (*)(int);
    using FnCudaGetDeviceCount = cudaError_t (*)(int*);
    using FnCudaGetErrorName = const char* (*)(cudaError_t);
    using FnCudaGetErrorString = const char* (*)(cudaError_t);
    using FnCudaEventCreateWithFlags = cudaError_t (*)(cudaEvent_t*, unsigned int);
    using FnCudaEventDestroy = cudaError_t (*)(cudaEvent_t);
    using FnCudaEventRecord = cudaError_t (*)(cudaEvent_t, cudaStream_t);
    using FnCudaEventQuery = cudaError_t (*)(cudaEvent_t);
    using FnCudaEventSynchronize = cudaError_t (*)(cudaEvent_t);
    using FnCudaStreamSynchronize = cudaError_t (*)(cudaStream_t);
    using FnCudaStreamWaitEvent = cudaError_t (*)(cudaStream_t, cudaEvent_t, unsigned int);
    using FnCudaStreamCreateWithFlags = cudaError_t (*)(cudaStream_t*, unsigned int);
    using FnCudaStreamDestroy = cudaError_t (*)(cudaStream_t);
    using FnCudaDeviceSynchronize = cudaError_t (*)();
    using FnCudaMemsetAsync = cudaError_t (*)(void*, int, std::size_t, cudaStream_t);
    using FnCudaMemcpy = cudaError_t (*)(void*, const void*, std::size_t, int);
    using FnCudaMemcpyAsync = cudaError_t (*)(void*, const void*, std::size_t, int, cudaStream_t);
    using FnCudaGetLastError = cudaError_t (*)();

    FnCudaMalloc fn_malloc_ = nullptr;
    FnCudaFree fn_free_ = nullptr;
    FnCudaMemGetInfo fn_mem_get_info_ = nullptr;
    FnCudaGetDevice fn_get_device_ = nullptr;
    FnCudaSetDevice fn_set_device_ = nullptr;
    FnCudaGetDeviceCount fn_get_device_count_ = nullptr;
    FnCudaGetErrorName fn_get_error_name_ = nullptr;
    FnCudaGetErrorString fn_get_error_string_ = nullptr;
    FnCudaEventCreateWithFlags fn_event_create_with_flags_ = nullptr;
    FnCudaEventDestroy fn_event_destroy_ = nullptr;
    FnCudaEventRecord fn_event_record_ = nullptr;
    FnCudaEventQuery fn_event_query_ = nullptr;
    FnCudaEventSynchronize fn_event_synchronize_ = nullptr;
    FnCudaStreamSynchronize fn_stream_synchronize_ = nullptr;
    FnCudaStreamWaitEvent fn_stream_wait_event_ = nullptr;
    FnCudaStreamCreateWithFlags fn_stream_create_with_flags_ = nullptr;
    FnCudaStreamDestroy fn_stream_destroy_ = nullptr;
    FnCudaDeviceSynchronize fn_device_synchronize_ = nullptr;
    FnCudaMemsetAsync fn_memset_async_ = nullptr;
    FnCudaMemcpy fn_memcpy_ = nullptr;
    FnCudaMemcpyAsync fn_memcpy_async_ = nullptr;
    FnCudaGetLastError fn_get_last_error_ = nullptr;
};

} // namespace gpu_aware
