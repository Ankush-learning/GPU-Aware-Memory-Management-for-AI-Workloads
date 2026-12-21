#include "allocator.h"
#include "cuda_runtime_loader.h"

#include <cassert>
#include <cstdlib>
#include <iostream>
#include <thread>
#include <vector>

using namespace gpu_aware;

namespace {

int g_fail_event_create = 0;
int g_fail_event_record = 0;
int g_fail_event_query = 0;
int g_fail_event_sync = 0;
int g_fail_stream_sync = 0;
int g_fail_device_sync = 0;
int g_fail_set_device = 0;
int g_current_device = 0;

cudaError_t hook_get_device(int* dev) {
    if (dev) *dev = g_current_device;
    return kCudaSuccess;
}

cudaError_t hook_set_device(int dev) {
    if (g_fail_set_device) return kCudaErrorInvalidValue;
    g_current_device = dev;
    return kCudaSuccess;
}

cudaError_t hook_event_create(cudaEvent_t* ev) {
    if (g_fail_event_create) {
        if (ev) *ev = nullptr;
        return kCudaErrorUnknown;
    }
    static uintptr_t counter = 0x1000;
    if (ev) *ev = reinterpret_cast<cudaEvent_t>(counter++);
    return kCudaSuccess;
}

cudaError_t hook_event_record(cudaEvent_t, cudaStream_t) {
    if (g_fail_event_record) return kCudaErrorUnknown;
    return kCudaSuccess;
}

cudaError_t hook_event_query(cudaEvent_t) {
    if (g_fail_event_query == 1) return kCudaErrorUnknown;
    if (g_fail_event_query == 2) return kCudaErrorNotReady;
    return kCudaSuccess;
}

cudaError_t hook_event_sync(cudaEvent_t) {
    if (g_fail_event_sync) return kCudaErrorUnknown;
    return kCudaSuccess;
}

cudaError_t hook_stream_sync(cudaStream_t) {
    if (g_fail_stream_sync) return kCudaErrorUnknown;
    return kCudaSuccess;
}

cudaError_t hook_device_sync() {
    if (g_fail_device_sync) return kCudaErrorUnknown;
    return kCudaSuccess;
}

void reset_hooks() {
    g_fail_event_create = 0;
    g_fail_event_record = 0;
    g_fail_event_query = 0;
    g_fail_event_sync = 0;
    g_fail_stream_sync = 0;
    g_fail_device_sync = 0;
    g_fail_set_device = 0;
    g_current_device = 0;
}

void test_event_creation_and_record_failures() {
    reset_hooks();
    auto& rt = CudaRuntime::instance();
    CudaFaultHooks hooks{};
    hooks.event_create_disable_timing = hook_event_create;
    hooks.event_record = hook_event_record;
    hooks.event_query = hook_event_query;
    hooks.event_synchronize = hook_event_sync;
    hooks.stream_synchronize = hook_stream_sync;
    hooks.device_synchronize = hook_device_sync;
    rt.set_fault_hooks(hooks);

    DeviceMemoryPool pool(0);
    cudaStream_t s1 = reinterpret_cast<cudaStream_t>(0x1);
    cudaStream_t s2 = reinterpret_cast<cudaStream_t>(0x2);

    // 1. Event creation fails + stream/device sync also fail -> block MUST stay pending_free (non-reusable)
    void* p1 = pool.allocate(4096, s1);
    assert(p1 != nullptr);
    g_fail_event_create = 1;
    g_fail_stream_sync = 1;
    g_fail_device_sync = 1;
    assert(pool.deallocate(p1, 4096, s2) == FreeStatus::kOk);

    DevicePoolStats st = pool.get_stats(false);
    assert(st.core.fragmentation.pending_free_block_count == 1);
    assert(st.core.fragmentation.free_block_count == 0);
    assert(st.cuda_errors > 0);

    // Re-enable device_sync and process events -> block safely completes
    g_fail_device_sync = 0;
    pool.process_pending_events();
    st = pool.get_stats(false);
    assert(st.core.fragmentation.pending_free_block_count == 0);
    assert(st.core.fragmentation.free_block_count >= 1);

    // 2. Event record fails + stream_sync succeeds -> cross_stream_syncs increments and block completes safely
    g_fail_event_create = 0;
    g_fail_event_record = 1;
    g_fail_stream_sync = 0;
    void* p2 = pool.allocate(4096, s1);
    assert(p2 != nullptr);
    assert(pool.deallocate(p2, 4096, s2) == FreeStatus::kOk);
    st = pool.get_stats(false);
    assert(st.cross_stream_syncs >= 1);
    assert(st.core.fragmentation.pending_free_block_count == 0);

    rt.clear_fault_hooks();
    std::cout << "[PASS] test_event_creation_and_record_failures\n";
}

void test_event_query_and_sync_failures() {
    reset_hooks();
    auto& rt = CudaRuntime::instance();
    CudaFaultHooks hooks{};
    hooks.event_create_disable_timing = hook_event_create;
    hooks.event_record = hook_event_record;
    hooks.event_query = hook_event_query;
    hooks.event_synchronize = hook_event_sync;
    hooks.device_synchronize = hook_device_sync;
    rt.set_fault_hooks(hooks);

    DeviceMemoryPool pool(0);
    cudaStream_t s1 = reinterpret_cast<cudaStream_t>(0x1);
    cudaStream_t s2 = reinterpret_cast<cudaStream_t>(0x2);

    void* p = pool.allocate(4096, s1);
    assert(p != nullptr);
    assert(pool.deallocate(p, 4096, s2) == FreeStatus::kOk);

    // Event query fails AND event_sync/device_sync fail -> block MUST remain pending_free
    g_fail_event_query = 1;
    g_fail_event_sync = 1;
    g_fail_device_sync = 1;
    pool.process_pending_events();
    DevicePoolStats st = pool.get_stats(false);
    assert(st.core.fragmentation.pending_free_block_count == 1);
    assert(st.cuda_errors > 0);

    // empty_cache while sync still fails -> drain_all_pending_events_locked must NOT recycle it
    pool.empty_cache();
    st = pool.get_stats(false);
    assert(st.core.fragmentation.pending_free_block_count == 1);

    // Restore sync -> empty_cache completes and reclaims cleanly
    g_fail_event_sync = 0;
    g_fail_device_sync = 0;
    pool.empty_cache();
    st = pool.get_stats(false);
    assert(st.core.fragmentation.pending_free_block_count == 0);

    rt.clear_fault_hooks();
    std::cout << "[PASS] test_event_query_and_sync_failures\n";
}

void test_device_guard_failure() {
    reset_hooks();
    auto& rt = CudaRuntime::instance();
    CudaFaultHooks hooks{};
    hooks.get_device = hook_get_device;
    hooks.set_device = hook_set_device;
    rt.set_fault_hooks(hooks);

    g_current_device = 0;
    g_fail_set_device = 1;

    DeviceMemoryPool pool(1); // target device 1 != current device 0
    void* p = pool.allocate(4096, nullptr);
    assert(p == nullptr);
    DevicePoolStats st = pool.get_stats(false);
    assert(st.cuda_errors > 0);

    rt.clear_fault_hooks();
    std::cout << "[PASS] test_device_guard_failure\n";
}

void test_concurrent_alloc_and_shutdown() {
    auto& alloc = GpuAwareAllocator::instance();
    std::vector<std::thread> workers;
    for (int t = 0; t < 4; ++t) {
        workers.emplace_back([&]() {
            for (int i = 0; i < 25; ++i) {
                void* p = alloc.allocate(4096, 0, nullptr);
                if (p != nullptr) {
                    alloc.deallocate(p, 4096, 0, nullptr);
                }
            }
        });
    }
    alloc.shutdown();
    for (auto& w : workers) {
        w.join();
    }
    assert(alloc.validate_invariants(0));
    alloc.shutdown();
    std::cout << "[PASS] test_concurrent_alloc_and_shutdown\n";
}

} // namespace

int main() {
    const char* env_path = std::getenv("GPU_AWARE_CUDART_PATH");
    if (!GpuAwareAllocator::instance().initialize(env_path)) {
        std::cout << "[SKIP] CUDA runtime unavailable in this environment: "
                  << gpu_aware_last_error() << "\n";
        return 0;
    }

    test_event_creation_and_record_failures();
    test_event_query_and_sync_failures();
    test_device_guard_failure();
    test_concurrent_alloc_and_shutdown();
    std::cout << "All safety regression tests passed.\n";
    return 0;
}
