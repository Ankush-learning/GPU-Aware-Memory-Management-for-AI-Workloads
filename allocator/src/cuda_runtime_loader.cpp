#include "cuda_runtime_loader.h"

#include <vector>

#if defined(_WIN32)
  #ifndef WIN32_LEAN_AND_MEAN
    #define WIN32_LEAN_AND_MEAN
  #endif
  #include <windows.h>
#else
  #include <dlfcn.h>
#endif

namespace gpu_aware {

namespace {

template <typename FnPtr>
bool load_symbol(void* handle, const char* name, FnPtr& out) {
#if defined(_WIN32)
    FARPROC proc = GetProcAddress(reinterpret_cast<HMODULE>(handle), name);
    out = reinterpret_cast<FnPtr>(reinterpret_cast<void*>(proc));
    return out != nullptr;
#else
    void* sym = dlsym(handle ? handle : RTLD_DEFAULT, name);
    out = reinterpret_cast<FnPtr>(sym);
    return out != nullptr;
#endif
}

#if defined(_WIN32)
std::string get_module_path(HMODULE mod) {
    char buf[MAX_PATH] = {0};
    DWORD len = GetModuleFileNameA(mod, buf, MAX_PATH);
    if (len > 0 && len < MAX_PATH) {
        return std::string(buf, len);
    }
    return {};
}
#endif

} // namespace

CudaRuntime& CudaRuntime::instance() {
    static CudaRuntime inst;
    return inst;
}

CudaRuntime::~CudaRuntime() {
    std::lock_guard<std::mutex> lock(mutex_);
    release_handle_locked();
}

void CudaRuntime::release_handle_locked() {
    if (handle_ != nullptr && owns_handle_) {
#if defined(_WIN32)
        FreeLibrary(reinterpret_cast<HMODULE>(handle_));
#else
        dlclose(handle_);
#endif
    }
    handle_ = nullptr;
    owns_handle_ = false;
    initialized_.store(false, std::memory_order_release);
}

bool CudaRuntime::try_bind_symbols(void* module_handle, const std::string& path_label, bool owns_handle) {
    FnCudaMalloc malloc_fn = nullptr;
    FnCudaFree free_fn = nullptr;
    FnCudaMemGetInfo mem_get_info_fn = nullptr;
    FnCudaGetDevice get_device_fn = nullptr;
    FnCudaSetDevice set_device_fn = nullptr;
    FnCudaGetDeviceCount get_device_count_fn = nullptr;
    FnCudaGetErrorName get_error_name_fn = nullptr;
    FnCudaGetErrorString get_error_string_fn = nullptr;
    FnCudaEventCreateWithFlags event_create_fn = nullptr;
    FnCudaEventDestroy event_destroy_fn = nullptr;
    FnCudaEventRecord event_record_fn = nullptr;
    FnCudaEventQuery event_query_fn = nullptr;
    FnCudaEventSynchronize event_sync_fn = nullptr;
    FnCudaStreamSynchronize stream_sync_fn = nullptr;
    FnCudaStreamWaitEvent stream_wait_fn = nullptr;
    FnCudaStreamCreateWithFlags stream_create_fn = nullptr;
    FnCudaStreamDestroy stream_destroy_fn = nullptr;
    FnCudaDeviceSynchronize dev_sync_fn = nullptr;
    FnCudaMemsetAsync memset_async_fn = nullptr;
    FnCudaMemcpy memcpy_fn = nullptr;
    FnCudaMemcpyAsync memcpy_async_fn = nullptr;
    FnCudaGetLastError get_last_error_fn = nullptr;

    const bool ok =
        load_symbol(module_handle, "cudaMalloc", malloc_fn) &&
        load_symbol(module_handle, "cudaFree", free_fn) &&
        load_symbol(module_handle, "cudaMemGetInfo", mem_get_info_fn) &&
        load_symbol(module_handle, "cudaGetDevice", get_device_fn) &&
        load_symbol(module_handle, "cudaSetDevice", set_device_fn) &&
        load_symbol(module_handle, "cudaGetDeviceCount", get_device_count_fn) &&
        load_symbol(module_handle, "cudaGetErrorName", get_error_name_fn) &&
        load_symbol(module_handle, "cudaGetErrorString", get_error_string_fn) &&
        load_symbol(module_handle, "cudaEventCreateWithFlags", event_create_fn) &&
        load_symbol(module_handle, "cudaEventDestroy", event_destroy_fn) &&
        load_symbol(module_handle, "cudaEventRecord", event_record_fn) &&
        load_symbol(module_handle, "cudaEventQuery", event_query_fn) &&
        load_symbol(module_handle, "cudaEventSynchronize", event_sync_fn) &&
        load_symbol(module_handle, "cudaStreamSynchronize", stream_sync_fn) &&
        load_symbol(module_handle, "cudaStreamWaitEvent", stream_wait_fn) &&
        load_symbol(module_handle, "cudaStreamCreateWithFlags", stream_create_fn) &&
        load_symbol(module_handle, "cudaStreamDestroy", stream_destroy_fn) &&
        load_symbol(module_handle, "cudaDeviceSynchronize", dev_sync_fn) &&
        load_symbol(module_handle, "cudaMemsetAsync", memset_async_fn) &&
        load_symbol(module_handle, "cudaMemcpy", memcpy_fn) &&
        load_symbol(module_handle, "cudaMemcpyAsync", memcpy_async_fn) &&
        load_symbol(module_handle, "cudaGetLastError", get_last_error_fn);

    if (!ok) {
        last_error_ = "Missing one or more required CUDA Runtime symbols in " + path_label;
        return false;
    }

    fn_malloc_ = malloc_fn;
    fn_free_ = free_fn;
    fn_mem_get_info_ = mem_get_info_fn;
    fn_get_device_ = get_device_fn;
    fn_set_device_ = set_device_fn;
    fn_get_device_count_ = get_device_count_fn;
    fn_get_error_name_ = get_error_name_fn;
    fn_get_error_string_ = get_error_string_fn;
    fn_event_create_with_flags_ = event_create_fn;
    fn_event_destroy_ = event_destroy_fn;
    fn_event_record_ = event_record_fn;
    fn_event_query_ = event_query_fn;
    fn_event_synchronize_ = event_sync_fn;
    fn_stream_synchronize_ = stream_sync_fn;
    fn_stream_wait_event_ = stream_wait_fn;
    fn_stream_create_with_flags_ = stream_create_fn;
    fn_stream_destroy_ = stream_destroy_fn;
    fn_device_synchronize_ = dev_sync_fn;
    fn_memset_async_ = memset_async_fn;
    fn_memcpy_ = memcpy_fn;
    fn_memcpy_async_ = memcpy_async_fn;
    fn_get_last_error_ = get_last_error_fn;

    handle_ = module_handle;
    owns_handle_ = owns_handle;
    lib_path_ = path_label;
    last_error_.clear();
    initialized_.store(true, std::memory_order_release);
    return true;
}

bool CudaRuntime::initialize(const char* explicit_lib_path) {
    std::lock_guard<std::mutex> lock(mutex_);
    if (initialized_.load(std::memory_order_acquire)) {
        return true;
    }

#if defined(_WIN32)
    // 1. Prefer an already-loaded cudart module in the process (e.g., PyTorch's cudart64_12.dll)
    const char* already_loaded_candidates[] = {"cudart64_12.dll", "cudart64_110.dll"};
    for (const char* name : already_loaded_candidates) {
        HMODULE mod = GetModuleHandleA(name);
        if (mod != nullptr) {
            std::string path = get_module_path(mod);
            if (try_bind_symbols(mod, path.empty() ? std::string(name) : path, /*owns_handle=*/false)) {
                return true;
            }
        }
    }

    // 2. Try explicit path if provided, then standard names via LoadLibraryA
    std::vector<const char*> load_candidates;
    if (explicit_lib_path != nullptr && explicit_lib_path[0] != '\0') {
        load_candidates.push_back(explicit_lib_path);
    }
    load_candidates.push_back("cudart64_12.dll");
    load_candidates.push_back("cudart64_110.dll");

    for (const char* candidate : load_candidates) {
        HMODULE mod = LoadLibraryA(candidate);
        if (mod != nullptr) {
            std::string path = get_module_path(mod);
            if (try_bind_symbols(mod, path.empty() ? std::string(candidate) : path, /*owns_handle=*/true)) {
                return true;
            }
            FreeLibrary(mod);
        }
    }

    last_error_ = "Unable to locate or bind cudart64_12.dll / cudart64_110.dll";
    return false;
#else
    // 1. Try process-global symbol table first (already loaded by PyTorch)
    if (try_bind_symbols(nullptr, "<RTLD_DEFAULT>", /*owns_handle=*/false)) {
        return true;
    }

    std::vector<const char*> load_candidates;
    if (explicit_lib_path != nullptr && explicit_lib_path[0] != '\0') {
        load_candidates.push_back(explicit_lib_path);
    }
    load_candidates.push_back("libcudart.so");
    load_candidates.push_back("libcudart.so.12");
    load_candidates.push_back("libcudart.so.11.0");

    for (const char* candidate : load_candidates) {
        void* mod = dlopen(candidate, RTLD_NOW | RTLD_LOCAL);
        if (mod != nullptr) {
            if (try_bind_symbols(mod, candidate, /*owns_handle=*/true)) {
                return true;
            }
            dlclose(mod);
        }
    }

    last_error_ = "Unable to locate or bind libcudart.so";
    return false;
#endif
}

cudaError_t CudaRuntime::malloc(void** dev_ptr, std::size_t size) const {
    if (!is_available() || !fn_malloc_) return -1;
    return fn_malloc_(dev_ptr, size);
}

cudaError_t CudaRuntime::free(void* dev_ptr) const {
    if (!is_available() || !fn_free_) return -1;
    return fn_free_(dev_ptr);
}

cudaError_t CudaRuntime::mem_get_info(std::size_t* free_bytes, std::size_t* total_bytes) const {
    if (!is_available() || !fn_mem_get_info_) return -1;
    return fn_mem_get_info_(free_bytes, total_bytes);
}

cudaError_t CudaRuntime::get_device(int* device) const {
    if (fault_hooks_.get_device) return fault_hooks_.get_device(device);
    if (!is_available() || !fn_get_device_) return -1;
    return fn_get_device_(device);
}

cudaError_t CudaRuntime::set_device(int device) const {
    if (fault_hooks_.set_device) return fault_hooks_.set_device(device);
    if (!is_available() || !fn_set_device_) return -1;
    return fn_set_device_(device);
}

cudaError_t CudaRuntime::get_device_count(int* count) const {
    if (!is_available() || !fn_get_device_count_) return -1;
    return fn_get_device_count_(count);
}

const char* CudaRuntime::error_name(cudaError_t err) const {
    if (!is_available() || !fn_get_error_name_) return "CUDA_UNAVAILABLE";
    return fn_get_error_name_(err);
}

const char* CudaRuntime::error_string(cudaError_t err) const {
    if (!is_available() || !fn_get_error_string_) return "CUDA runtime not initialized";
    return fn_get_error_string_(err);
}

cudaError_t CudaRuntime::event_create_disable_timing(cudaEvent_t* event) const {
    if (fault_hooks_.event_create_disable_timing) return fault_hooks_.event_create_disable_timing(event);
    if (!is_available() || !fn_event_create_with_flags_) return -1;
    return fn_event_create_with_flags_(event, kCudaEventDisableTiming);
}

cudaError_t CudaRuntime::event_destroy(cudaEvent_t event) const {
    if (!is_available() || !fn_event_destroy_) return -1;
    return fn_event_destroy_(event);
}

cudaError_t CudaRuntime::event_record(cudaEvent_t event, cudaStream_t stream) const {
    if (fault_hooks_.event_record) return fault_hooks_.event_record(event, stream);
    if (!is_available() || !fn_event_record_) return -1;
    return fn_event_record_(event, stream);
}

cudaError_t CudaRuntime::event_query(cudaEvent_t event) const {
    if (fault_hooks_.event_query) return fault_hooks_.event_query(event);
    if (!is_available() || !fn_event_query_) return -1;
    return fn_event_query_(event);
}

cudaError_t CudaRuntime::event_synchronize(cudaEvent_t event) const {
    if (fault_hooks_.event_synchronize) return fault_hooks_.event_synchronize(event);
    if (!is_available() || !fn_event_synchronize_) return -1;
    return fn_event_synchronize_(event);
}

cudaError_t CudaRuntime::stream_synchronize(cudaStream_t stream) const {
    if (fault_hooks_.stream_synchronize) return fault_hooks_.stream_synchronize(stream);
    if (!is_available() || !fn_stream_synchronize_) return -1;
    return fn_stream_synchronize_(stream);
}

cudaError_t CudaRuntime::stream_wait_event(cudaStream_t stream, cudaEvent_t event, unsigned int flags) const {
    if (!is_available() || !fn_stream_wait_event_) return -1;
    return fn_stream_wait_event_(stream, event, flags);
}

cudaError_t CudaRuntime::stream_create_non_blocking(cudaStream_t* stream) const {
    if (!is_available() || !fn_stream_create_with_flags_) return -1;
    return fn_stream_create_with_flags_(stream, kCudaStreamNonBlocking);
}

cudaError_t CudaRuntime::stream_destroy(cudaStream_t stream) const {
    if (!is_available() || !fn_stream_destroy_) return -1;
    return fn_stream_destroy_(stream);
}

cudaError_t CudaRuntime::device_synchronize() const {
    if (fault_hooks_.device_synchronize) return fault_hooks_.device_synchronize();
    if (!is_available() || !fn_device_synchronize_) return -1;
    return fn_device_synchronize_();
}

cudaError_t CudaRuntime::memset_async(void* dev_ptr, int value, std::size_t count, cudaStream_t stream) const {
    if (!is_available() || !fn_memset_async_) return -1;
    return fn_memset_async_(dev_ptr, value, count, stream);
}

cudaError_t CudaRuntime::memcpy(void* dst, const void* src, std::size_t count, int kind) const {
    if (!is_available() || !fn_memcpy_) return -1;
    return fn_memcpy_(dst, src, count, kind);
}

cudaError_t CudaRuntime::memcpy_async(void* dst, const void* src, std::size_t count, int kind, cudaStream_t stream) const {
    if (!is_available() || !fn_memcpy_async_) return -1;
    return fn_memcpy_async_(dst, src, count, kind, stream);
}

cudaError_t CudaRuntime::get_last_error() const {
    if (!is_available() || !fn_get_last_error_) return -1;
    return fn_get_last_error_();
}

} // namespace gpu_aware
