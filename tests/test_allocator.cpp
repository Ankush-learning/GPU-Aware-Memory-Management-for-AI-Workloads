#include "allocator.h"
#include "cuda_runtime_loader.h"

#include <cstdlib>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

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

void test_c_abi_configure_alloc_stats_and_verify() {
    GpuAwareConfigC cfg{};
    cfg.alignment = 512;
    cfg.min_split_bytes = 512;
    cfg.max_split_size = 0;
    cfg.small_alloc_threshold = 1024 * 1024;
    cfg.small_slab_bytes = 2 * 1024 * 1024;
    cfg.large_slab_bytes = 16 * 1024 * 1024;
    cfg.large_alloc_granularity = 2 * 1024 * 1024;
    cfg.memory_fraction = 0.85;
    cfg.enable_stream_safety = 1;
    CHECK_EQ(gpu_aware_configure(&cfg), 0);

    const std::size_t nbytes = 60000;
    void* p1 = gpu_aware_alloc(nbytes, 0, nullptr);
    CHECK_TRUE(p1 != nullptr);

    auto& rt = gpu_aware::CudaRuntime::instance();
    std::vector<uint8_t> h_in(nbytes, 0x2B);
    std::vector<uint8_t> h_out(nbytes, 0);
    CHECK_EQ(rt.memcpy(p1, h_in.data(), nbytes, gpu_aware::kCudaMemcpyHostToDevice), gpu_aware::kCudaSuccess);
    CHECK_EQ(rt.memcpy(h_out.data(), p1, nbytes, gpu_aware::kCudaMemcpyDeviceToHost), gpu_aware::kCudaSuccess);
    CHECK_TRUE(std::memcmp(h_in.data(), h_out.data(), nbytes) == 0);

    GpuAwareStatsC st{};
    CHECK_EQ(gpu_aware_get_stats(0, &st), 0);
    CHECK_EQ(st.allocated_block_count, 1u);
    CHECK_TRUE(st.allocated_bytes >= nbytes);
    CHECK_TRUE(st.internal_fragmentation_bytes > 0u);
    CHECK_EQ(gpu_aware_validate_invariants(0), 1);

    gpu_aware_free(p1, nbytes, 0, nullptr);
    gpu_aware_empty_cache(0);
    CHECK_EQ(gpu_aware_get_stats(0, &st), 0);
    CHECK_EQ(st.reserved_bytes, 0u);
    CHECK_EQ(st.allocated_block_count, 0u);
    CHECK_EQ(gpu_aware_validate_invariants(0), 1);
}

void test_baseline_a_naive_cuda_alloc() {
    gpu_aware_naive_reset_counts();

    std::vector<void*> ptrs;
    for (int i = 0; i < 8; ++i) {
        void* p = gpu_aware_naive_alloc(128 * 1024, 0, nullptr);
        CHECK_TRUE(p != nullptr);
        ptrs.push_back(p);
    }
    for (void* p : ptrs) {
        gpu_aware_naive_free(p, 128 * 1024, 0, nullptr);
    }

    uint64_t allocs = 0, frees = 0, bytes = 0, ooms = 0;
    gpu_aware_naive_get_counts(&allocs, &frees, &bytes, &ooms);
    CHECK_EQ(allocs, 8u);
    CHECK_EQ(frees, 8u);
    CHECK_EQ(bytes, 8u * 128u * 1024u);
    CHECK_EQ(ooms, 0u);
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
    if (gpu_aware_init(cudart_path) != 0) {
        std::cerr << "gpu_aware_init failed: " << gpu_aware_last_error() << "\n";
        return 1;
    }

    std::cout << "=== Milestone 3: GpuAwareAllocator C-ABI & Baseline A GPU Tests ===\n";
    try {
        run_test("test_c_abi_configure_alloc_stats_and_verify", test_c_abi_configure_alloc_stats_and_verify);
        run_test("test_baseline_a_naive_cuda_alloc", test_baseline_a_naive_cuda_alloc);
    } catch (const std::exception& ex) {
        std::cerr << "  [FAIL] " << ex.what() << "\n";
        gpu_aware_shutdown();
        return 1;
    }

    gpu_aware_shutdown();
    std::cout << "All " << g_tests_passed << " allocator C-ABI tests passed.\n";
    return 0;
}
