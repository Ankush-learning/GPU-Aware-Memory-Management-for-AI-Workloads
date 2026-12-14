#include "cuda_runtime_loader.h"
#include "memory_pool.h"

#include <algorithm>
#include <atomic>
#include <cstdlib>
#include <cstdint>
#include <iostream>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

using namespace gpu_aware;

namespace {

int g_tests_passed = 0;

void fail_test(const char* expr, const char* file, int line, const std::string& detail = "") {
    std::ostringstream oss;
    oss << "Assertion failed: (" << expr << ") at " << file << ":" << line;
    if (!detail.empty()) {
        oss << " [" << detail << "]";
    }
    throw std::runtime_error(oss.str());
}

#define CHECK_TRUE(cond) \
    do { if (!(cond)) { fail_test(#cond, __FILE__, __LINE__); } } while (false)

#define CHECK_EQ(a, b) \
    do { \
        if (!((a) == (b))) { \
            std::ostringstream _s; \
            _s << (a) << " != " << (b); \
            fail_test(#a " == " #b, __FILE__, __LINE__, _s.str()); \
        } \
    } while (false)

void test_real_gpu_alloc_readback_and_reuse() {
    auto& rt = CudaRuntime::instance();
    DeviceMemoryPool pool(0);

    const std::size_t nbytes = 256 * 1024;
    void* ptr0 = pool.allocate(nbytes, nullptr);
    CHECK_TRUE(ptr0 != nullptr);

    // Fill on GPU and copy back to CPU to prove real device memory works
    CHECK_EQ(rt.memset_async(ptr0, 0x3C, nbytes, nullptr), kCudaSuccess);
    CHECK_EQ(rt.device_synchronize(), kCudaSuccess);

    std::vector<uint8_t> host_buf(nbytes, 0);
    CHECK_EQ(rt.memcpy(host_buf.data(), ptr0, nbytes, kCudaMemcpyDeviceToHost), kCudaSuccess);
    for (std::size_t i = 0; i < nbytes; ++i) {
        CHECK_EQ(static_cast<int>(host_buf[i]), 0x3C);
    }

    CHECK_EQ(static_cast<int>(pool.deallocate(ptr0, nbytes, nullptr)), static_cast<int>(FreeStatus::kOk));

    // Reuse 49 more times: must trigger zero additional cudaMalloc calls
    for (int i = 0; i < 49; ++i) {
        void* p = pool.allocate(nbytes, nullptr);
        CHECK_TRUE(p != nullptr);
        CHECK_EQ(static_cast<int>(pool.deallocate(p, nbytes, nullptr)), static_cast<int>(FreeStatus::kOk));
    }

    auto st = pool.get_stats();
    CHECK_EQ(st.cuda_malloc_calls, 1u);
    CHECK_TRUE(st.core.cache_hits >= 49u);
    CHECK_EQ(st.cuda_errors, 0u);
    CHECK_TRUE(st.physical_vram_total_bytes > 0u);
    CHECK_TRUE(pool.validate_invariants());

    pool.empty_cache();
    st = pool.get_stats();
    CHECK_EQ(st.core.fragmentation.total_reserved_bytes, 0u);
    CHECK_EQ(st.cuda_free_calls, 1u);
}

void test_multi_stream_deferred_retirement_and_safety() {
    auto& rt = CudaRuntime::instance();
    DeviceMemoryPool pool(0);

    cudaStream_t s1 = nullptr;
    cudaStream_t s2 = nullptr;
    CHECK_EQ(rt.stream_create_non_blocking(&s1), kCudaSuccess);
    CHECK_EQ(rt.stream_create_non_blocking(&s2), kCudaSuccess);

    const std::size_t bytes = 8 * 1024 * 1024;
    void* buf_a = pool.allocate(bytes, s1);
    CHECK_TRUE(buf_a != nullptr);

    // Enqueue work on s1, share with s2, and free on s1 while s2 is recorded
    CHECK_EQ(rt.memset_async(buf_a, 0xAA, bytes, s1), kCudaSuccess);
    pool.record_stream(buf_a, s2);
    CHECK_EQ(static_cast<int>(pool.deallocate(buf_a, bytes, s1)), static_cast<int>(FreeStatus::kOk));

    // Must be queued as deferred until events complete
    auto st_mid = pool.get_stats(false);
    CHECK_EQ(st_mid.deferred_free_events, 1u);

    // Allocate buf_b on s2 and write distinct pattern 0x55 without corrupting anything
    void* buf_b = pool.allocate(bytes, s2);
    CHECK_TRUE(buf_b != nullptr);
    CHECK_EQ(rt.memset_async(buf_b, 0x55, bytes, s2), kCudaSuccess);

    CHECK_EQ(rt.stream_synchronize(s1), kCudaSuccess);
    CHECK_EQ(rt.stream_synchronize(s2), kCudaSuccess);

    std::vector<uint8_t> verify(bytes, 0);
    CHECK_EQ(rt.memcpy(verify.data(), buf_b, bytes, kCudaMemcpyDeviceToHost), kCudaSuccess);
    for (std::size_t i = 0; i < bytes; i += 4096) {
        CHECK_EQ(static_cast<int>(verify[i]), 0x55);
    }

    pool.process_pending_events();
    CHECK_EQ(static_cast<int>(pool.deallocate(buf_b, bytes, s2)), static_cast<int>(FreeStatus::kOk));
    CHECK_EQ(rt.stream_synchronize(s2), kCudaSuccess);

    pool.empty_cache();
    auto st_end = pool.get_stats(false);
    CHECK_EQ(st_end.completed_free_events, 1u);
    CHECK_EQ(st_end.core.fragmentation.pending_free_block_count, 0u);
    CHECK_EQ(st_end.core.fragmentation.total_reserved_bytes, 0u);
    CHECK_TRUE(pool.validate_invariants());

    CHECK_EQ(rt.stream_destroy(s1), kCudaSuccess);
    CHECK_EQ(rt.stream_destroy(s2), kCudaSuccess);
}

void test_multithreaded_concurrent_streams() {
    auto& rt = CudaRuntime::instance();
    DeviceMemoryPool pool(0);

    constexpr int kNumThreads = 4;
    constexpr int kItersPerThread = 80;
    std::atomic<int> failures{0};

    std::vector<std::thread> workers;
    workers.reserve(kNumThreads);

    for (int tid = 0; tid < kNumThreads; ++tid) {
        workers.emplace_back([&, tid]() {
            cudaStream_t st = nullptr;
            if (rt.stream_create_non_blocking(&st) != kCudaSuccess) {
                failures.fetch_add(1);
                return;
            }

            std::mt19937 rng(1000u + static_cast<unsigned>(tid));
            std::uniform_int_distribution<std::size_t> size_dist(1024, 512 * 1024);

            for (int iter = 0; iter < kItersPerThread; ++iter) {
                const std::size_t sz = size_dist(rng);
                void* p = pool.allocate(sz, st);
                if (p == nullptr) {
                    failures.fetch_add(1);
                    break;
                }
                const uint8_t pat = static_cast<uint8_t>((tid * 37 + iter) & 0xFF);
                if (rt.memset_async(p, pat, std::min<std::size_t>(sz, 4096), st) != kCudaSuccess) {
                    failures.fetch_add(1);
                    pool.deallocate(p, sz, st);
                    break;
                }
                if (pool.deallocate(p, sz, st) != FreeStatus::kOk) {
                    failures.fetch_add(1);
                    break;
                }
            }

            rt.stream_synchronize(st);
            rt.stream_destroy(st);
        });
    }

    for (auto& w : workers) {
        w.join();
    }

    CHECK_EQ(failures.load(), 0);
    CHECK_TRUE(pool.validate_invariants());
    auto st = pool.get_stats();
    CHECK_EQ(st.core.fragmentation.allocated_block_count, 0u);
    CHECK_EQ(st.cuda_errors, 0u);
    CHECK_TRUE(st.core.cache_hits > 0u);

    pool.empty_cache();
    CHECK_EQ(pool.get_stats(false).core.fragmentation.total_reserved_bytes, 0u);
}

void test_oom_handling_and_recovery() {
    auto& rt = CudaRuntime::instance();
    DeviceMemoryPool pool(0);

    // 1. Impossible allocation (64 GiB) must return nullptr cleanly and not poison CUDA context
    const std::size_t impossible = 64ULL * 1024ULL * 1024ULL * 1024ULL;
    void* fail_ptr = pool.allocate(impossible, nullptr);
    CHECK_TRUE(fail_ptr == nullptr);

    auto st1 = pool.get_stats(false);
    CHECK_TRUE(st1.oom_events >= 1u);

    // Subsequent valid GPU allocation & copy must succeed
    void* ok_ptr = pool.allocate(4096, nullptr);
    CHECK_TRUE(ok_ptr != nullptr);
    CHECK_EQ(rt.memset_async(ok_ptr, 0x7F, 4096, nullptr), kCudaSuccess);
    CHECK_EQ(rt.device_synchronize(), kCudaSuccess);
    CHECK_EQ(static_cast<int>(pool.deallocate(ok_ptr, 4096, nullptr)), static_cast<int>(FreeStatus::kOk));
    CHECK_TRUE(pool.validate_invariants());

    pool.empty_cache();
}

void test_error_handling_and_zero_size() {
    DeviceMemoryPool pool(0);

    CHECK_TRUE(pool.allocate(0, nullptr) == nullptr);
    CHECK_EQ(static_cast<int>(pool.deallocate(nullptr, 0, nullptr)), static_cast<int>(FreeStatus::kNullPointer));
    CHECK_EQ(static_cast<int>(pool.deallocate(reinterpret_cast<void*>(0x12345678ULL), 512, nullptr)),
             static_cast<int>(FreeStatus::kInvalidPointer));

    void* p = pool.allocate(4096, nullptr);
    CHECK_TRUE(p != nullptr);
    CHECK_EQ(static_cast<int>(pool.deallocate(p, 4096, nullptr)), static_cast<int>(FreeStatus::kOk));
    CHECK_EQ(static_cast<int>(pool.deallocate(p, 4096, nullptr)), static_cast<int>(FreeStatus::kDoubleFree));

    auto st = pool.get_stats(false);
    CHECK_EQ(st.core.double_free_errors, 1u);
    CHECK_EQ(st.core.invalid_free_errors, 1u);
    CHECK_TRUE(pool.validate_invariants());
}

template <typename Fn>
void run_test(const char* name, Fn fn) {
    fn();
    ++g_tests_passed;
    std::cout << "  [PASS] " << name << "\n";
}

} // namespace

int main(int argc, char** argv) {
    const char* cudart_path = (argc > 1) ? argv[1] : std::getenv("GPU_AWARE_CUDART_PATH");
    if (!CudaRuntime::instance().initialize(cudart_path)) {
        std::cerr << "Failed to initialize CudaRuntime: " << CudaRuntime::instance().last_error() << "\n";
        return 1;
    }

    int dev_count = 0;
    if (CudaRuntime::instance().get_device_count(&dev_count) != kCudaSuccess || dev_count <= 0) {
        std::cerr << "No CUDA devices available.\n";
        return 1;
    }

    std::cout << "=== Milestone 3: Real-GPU DeviceMemoryPool Integration Tests ===\n";
    std::cout << "  cudart: " << CudaRuntime::instance().loaded_library_path() << "\n";

    try {
        run_test("test_real_gpu_alloc_readback_and_reuse", test_real_gpu_alloc_readback_and_reuse);
        run_test("test_multi_stream_deferred_retirement_and_safety", test_multi_stream_deferred_retirement_and_safety);
        run_test("test_multithreaded_concurrent_streams", test_multithreaded_concurrent_streams);
        run_test("test_oom_handling_and_recovery", test_oom_handling_and_recovery);
        run_test("test_error_handling_and_zero_size", test_error_handling_and_zero_size);
    } catch (const std::exception& ex) {
        std::cerr << "  [FAIL] " << ex.what() << "\n";
        return 1;
    }

    std::cout << "All " << g_tests_passed << " real-GPU memory pool tests passed.\n";
    return 0;
}
