#include "block_manager.h"
#include "fragmentation.h"
#include "size_buckets.h"

#include <cmath>
#include <cstdint>
#include <iostream>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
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

#define CHECK_NEAR(a, b, eps) \
    do { \
        if (std::fabs((a) - (b)) > (eps)) { \
            std::ostringstream _s; \
            _s << (a) << " !~= " << (b); \
            fail_test(#a " ~= " #b, __FILE__, __LINE__, _s.str()); \
        } \
    } while (false)

void check_invariants(const BlockManager& mgr) {
    std::string err;
    if (!mgr.validate_invariants(&err)) {
        throw std::runtime_error("BlockManager invariant failure: " + err);
    }
}

void test_size_buckets() {
    SizeBuckets sb;
    CHECK_EQ(sb.alignment(), 512u);
    CHECK_EQ(sb.bucket_count(), 22u);  // 21 classes (512B..512MiB) + overflow
    CHECK_EQ(sb.align_size(0), 0u);
    CHECK_EQ(sb.align_size(1), 512u);
    CHECK_EQ(sb.align_size(512), 512u);
    CHECK_EQ(sb.align_size(513), 1024u);
    CHECK_EQ(sb.bucket_for_size(512), 0u);
    CHECK_EQ(sb.bucket_for_size(1024), 1u);
    CHECK_EQ(sb.bucket_for_size(512ull * 1024 * 1024), 20u);
    CHECK_EQ(sb.bucket_for_size(1024ull * 1024 * 1024), 21u);  // overflow
    CHECK_EQ(sb.bucket_upper_bound(21), 0u);

    // Custom buckets & invalid alignment rejection
    SizeBucketConfig custom_cfg;
    custom_cfg.alignment = 256;
    custom_cfg.upper_bounds = {4096, 1000, 16384};  // unsorted & unaligned
    SizeBuckets custom(custom_cfg);
    CHECK_EQ(custom.align_size(1000), 1024u);
    CHECK_EQ(custom.bucket_upper_bound(0), 1024u);
    CHECK_EQ(custom.bucket_upper_bound(1), 4096u);
    CHECK_EQ(custom.bucket_for_size(2048), 1u);

    bool threw = false;
    try {
        SizeBucketConfig bad;
        bad.alignment = 300;  // non-power-of-two
        SizeBuckets bad_sb(bad);
    } catch (const std::invalid_argument&) {
        threw = true;
    }
    CHECK_TRUE(threw);
}

void test_basic_allocation_and_reuse() {
    BlockManager mgr;
    void* base = reinterpret_cast<void*>(0x10000000ull);
    const std::size_t seg_size = 64 * 1024;
    uint64_t seg_id = mgr.register_segment(base, seg_size, 0, nullptr);
    CHECK_TRUE(seg_id != 0);
    check_invariants(mgr);

    auto r1 = mgr.allocate(4000);
    CHECK_TRUE(r1.success);
    CHECK_EQ(r1.ptr, base);
    CHECK_EQ(r1.allocated_size, 4096u);
    CHECK_TRUE(r1.was_split);
    check_invariants(mgr);

    CHECK_EQ(static_cast<int>(mgr.free_block(r1.ptr)), static_cast<int>(FreeStatus::kOk));
    check_invariants(mgr);

    // Reallocating the exact same size should reuse the coalesced block
    auto r2 = mgr.allocate(4000);
    CHECK_TRUE(r2.success);
    CHECK_TRUE(r2.cache_hit);
    CHECK_EQ(r2.ptr, base);
    CHECK_EQ(r2.allocated_size, 4096u);
    check_invariants(mgr);

    CHECK_EQ(static_cast<int>(mgr.free_block(r2.ptr)), static_cast<int>(FreeStatus::kOk));
    check_invariants(mgr);

    void* reclaimed = nullptr;
    std::size_t reclaimed_size = 0;
    CHECK_TRUE(mgr.unregister_segment(seg_id, &reclaimed, &reclaimed_size));
    CHECK_EQ(reclaimed, base);
    CHECK_EQ(reclaimed_size, seg_size);
    check_invariants(mgr);
}

void test_splitting_bounds() {
    // 1. min_split_bytes prevents tiny slivers
    BlockManagerConfig cfg;
    cfg.bucket_config.alignment = 512;
    cfg.min_split_bytes = 2048;
    BlockManager mgr(cfg);

    void* base = reinterpret_cast<void*>(0x20000000ull);
    uint64_t seg_id = mgr.register_segment(base, 4096, 0, nullptr);
    CHECK_TRUE(seg_id != 0);

    // Request 3072 -> remainder 1024 < min_split_bytes (2048) -> should NOT split
    auto r = mgr.allocate(3072);
    CHECK_TRUE(r.success);
    CHECK_TRUE(!r.was_split);
    CHECK_EQ(r.allocated_size, 4096u);
    CHECK_EQ(mgr.stats().split_count, 0u);
    check_invariants(mgr);
    CHECK_EQ(static_cast<int>(mgr.free_block(r.ptr)), static_cast<int>(FreeStatus::kOk));

    // 2. max_split_size suppresses splitting oversized slabs
    BlockManagerConfig cap_cfg;
    cap_cfg.max_split_size = 32 * 1024;
    BlockManager cap_mgr(cap_cfg);
    cap_mgr.register_segment(base, 64 * 1024, 0, nullptr);
    auto big = cap_mgr.allocate(1024);
    CHECK_TRUE(big.success);
    CHECK_TRUE(!big.was_split);
    CHECK_EQ(big.allocated_size, 64 * 1024);
    check_invariants(cap_mgr);
}

void test_coalescing_left_right_and_three_way() {
    BlockManager mgr;
    void* base = reinterpret_cast<void*>(0x30000000ull);
    const std::size_t seg_size = 16 * 1024;
    uint64_t seg_id = mgr.register_segment(base, seg_size, 0, nullptr);
    CHECK_TRUE(seg_id != 0);

    // Split into [A: 4K] [B: 4K] [C: 4K] [D: 4K]
    auto a = mgr.allocate(4096);
    auto b = mgr.allocate(4096);
    auto c = mgr.allocate(4096);
    auto d = mgr.allocate(4096);
    CHECK_TRUE(a.success && b.success && c.success && d.success);
    CHECK_EQ(mgr.fragmentation_metrics().free_block_count, 0u);
    check_invariants(mgr);

    // Free A and C (non-adjacent -> no coalescing yet)
    CHECK_EQ(static_cast<int>(mgr.free_block(a.ptr)), static_cast<int>(FreeStatus::kOk));
    CHECK_EQ(static_cast<int>(mgr.free_block(c.ptr)), static_cast<int>(FreeStatus::kOk));
    CHECK_EQ(mgr.stats().coalesce_count, 0u);
    CHECK_EQ(mgr.fragmentation_metrics().free_block_count, 2u);
    check_invariants(mgr);

    // Free B -> 3-way coalesce [A + B + C] into 12K
    CHECK_EQ(static_cast<int>(mgr.free_block(b.ptr)), static_cast<int>(FreeStatus::kOk));
    CHECK_EQ(mgr.stats().coalesce_count, 2u);
    CHECK_EQ(mgr.fragmentation_metrics().free_block_count, 1u);
    CHECK_EQ(mgr.fragmentation_metrics().largest_free_block_bytes, 12 * 1024);
    check_invariants(mgr);

    // Free D -> left-coalesce [ABC + D] into full 16K segment
    CHECK_EQ(static_cast<int>(mgr.free_block(d.ptr)), static_cast<int>(FreeStatus::kOk));
    CHECK_EQ(mgr.stats().coalesce_count, 3u);
    CHECK_EQ(mgr.fragmentation_metrics().largest_free_block_bytes, seg_size);
    CHECK_EQ(mgr.find_reclaimable_segments().size(), 1u);
    check_invariants(mgr);
}

void test_segment_boundary_isolation_and_overlap_guard() {
    BlockManager mgr;
    void* seg1_base = reinterpret_cast<void*>(0x40000000ull);
    void* seg2_base = reinterpret_cast<void*>(0x40010000ull);  // Physically adjacent to seg1 end!
    const std::size_t seg_size = 64 * 1024;

    uint64_t s1 = mgr.register_segment(seg1_base, seg_size, 0, nullptr);
    uint64_t s2 = mgr.register_segment(seg2_base, seg_size, 0, nullptr);
    CHECK_TRUE(s1 != 0 && s2 != 0 && s1 != s2);

    // Overlapping segment registration must be rejected
    void* overlap = reinterpret_cast<void*>(0x40008000ull);
    CHECK_EQ(mgr.register_segment(overlap, 64 * 1024, 0, nullptr), 0u);

    auto p1 = mgr.allocate(seg_size);
    auto p2 = mgr.allocate(seg_size);
    CHECK_TRUE(p1.success && p2.success);

    CHECK_EQ(static_cast<int>(mgr.free_block(p1.ptr)), static_cast<int>(FreeStatus::kOk));
    CHECK_EQ(static_cast<int>(mgr.free_block(p2.ptr)), static_cast<int>(FreeStatus::kOk));

    // Must NOT coalesce across segment boundary!
    CHECK_EQ(mgr.stats().coalesce_count, 0u);
    CHECK_EQ(mgr.fragmentation_metrics().free_block_count, 2u);
    CHECK_EQ(mgr.fragmentation_metrics().largest_free_block_bytes, seg_size);
    CHECK_EQ(mgr.find_reclaimable_segments().size(), 2u);
    CHECK_TRUE(mgr.unregister_segment(s1));
    CHECK_TRUE(mgr.unregister_segment(s2));
    check_invariants(mgr);
}

void test_error_detection_double_and_invalid_frees() {
    BlockManager mgr;
    void* base = reinterpret_cast<void*>(0x50000000ull);
    mgr.register_segment(base, 16 * 1024, 0, nullptr);

    // Null pointer
    CHECK_EQ(static_cast<int>(mgr.free_block(nullptr)), static_cast<int>(FreeStatus::kNullPointer));

    // Bogus & interior pointers
    CHECK_EQ(static_cast<int>(mgr.free_block(reinterpret_cast<void*>(0xDEADBEEFull))),
             static_cast<int>(FreeStatus::kInvalidPointer));

    auto a = mgr.allocate(4096);
    auto b = mgr.allocate(4096);
    CHECK_TRUE(a.success && b.success);

    void* interior = reinterpret_cast<void*>(reinterpret_cast<std::uintptr_t>(a.ptr) + 512);
    CHECK_EQ(static_cast<int>(mgr.free_block(interior)), static_cast<int>(FreeStatus::kInvalidPointer));

    // Device mismatch
    CHECK_EQ(static_cast<int>(mgr.free_block(a.ptr, 1)), static_cast<int>(FreeStatus::kDeviceMismatch));

    // Valid free of A, followed by immediate double free of A
    CHECK_EQ(static_cast<int>(mgr.free_block(a.ptr, 0)), static_cast<int>(FreeStatus::kOk));
    CHECK_EQ(static_cast<int>(mgr.free_block(a.ptr, 0)), static_cast<int>(FreeStatus::kDoubleFree));

    // Free B (which coalesces into A, erasing B's block node), then attempt double-free of B!
    CHECK_EQ(static_cast<int>(mgr.free_block(b.ptr, 0)), static_cast<int>(FreeStatus::kOk));
    CHECK_EQ(static_cast<int>(mgr.free_block(b.ptr, 0)), static_cast<int>(FreeStatus::kDoubleFree));

    CHECK_EQ(mgr.stats().double_free_errors, 2u);
    CHECK_EQ(mgr.stats().invalid_free_errors, 3u);
    check_invariants(mgr);
}

void test_deferred_stream_free_and_stream_affinity() {
    BlockManager mgr;
    void* base = reinterpret_cast<void*>(0x60000000ull);
    mgr.register_segment(base, 16 * 1024, 0, stream_neutral_sentinel());

    void* stream1 = reinterpret_cast<void*>(0x1);
    void* stream2 = reinterpret_cast<void*>(0x2);

    auto a = mgr.allocate(4096, stream1);
    auto b = mgr.allocate(4096, stream1);
    CHECK_TRUE(a.success && b.success);

    // Defer free of A while stream1 GPU work is still pending
    void* freed_stream = nullptr;
    std::size_t freed_size = 0;
    CHECK_EQ(static_cast<int>(mgr.free_block(a.ptr, 0, /*defer_coalesce=*/true, &freed_stream, &freed_size)),
             static_cast<int>(FreeStatus::kOk));
    CHECK_EQ(freed_stream, stream1);
    CHECK_EQ(freed_size, 4096u);
    CHECK_EQ(mgr.fragmentation_metrics().pending_free_block_count, 1u);
    CHECK_EQ(mgr.fragmentation_metrics().pending_free_bytes, 4096u);
    check_invariants(mgr);

    // Another allocation for 4096 must NOT steal pending block A; it must come from remainder >= 0x60002000
    auto c = mgr.allocate(4096, stream2);
    CHECK_TRUE(c.success);
    CHECK_TRUE(c.ptr != a.ptr);
    check_invariants(mgr);

    // Complete deferred free -> A becomes free and reusable; test stream affinity on A
    CHECK_EQ(static_cast<int>(mgr.complete_deferred_free(a.ptr)), static_cast<int>(FreeStatus::kOk));
    CHECK_EQ(mgr.fragmentation_metrics().pending_free_block_count, 0u);
    check_invariants(mgr);

    // Calling complete_deferred_free twice must return kNotDeferred
    CHECK_EQ(static_cast<int>(mgr.complete_deferred_free(a.ptr)), static_cast<int>(FreeStatus::kNotDeferred));

    // Allocate with require_same_stream=true for stream2 when A has stream1 -> must pick neutral remainder
    auto d = mgr.allocate(4096, stream2, /*require_same_stream=*/true);
    CHECK_TRUE(d.success);
    CHECK_TRUE(d.ptr != a.ptr);
    check_invariants(mgr);
}

void test_cross_stream_coalesce_isolation() {
    BlockManager mgr;
    void* base = reinterpret_cast<void*>(0x65000000ull);
    mgr.register_segment(base, 16 * 1024, 0, stream_neutral_sentinel());

    void* stream1 = reinterpret_cast<void*>(0x11);
    void* stream2 = reinterpret_cast<void*>(0x22);

    auto a = mgr.allocate(8192, stream1);
    auto b = mgr.allocate(8192, stream2);
    CHECK_TRUE(a.success && b.success);

    CHECK_EQ(static_cast<int>(mgr.free_block(a.ptr)), static_cast<int>(FreeStatus::kOk));
    CHECK_EQ(static_cast<int>(mgr.free_block(b.ptr)), static_cast<int>(FreeStatus::kOk));

    // Adjacent free blocks owned by distinct streams must NOT coalesce until synchronized/neutralized
    CHECK_EQ(mgr.stats().coalesce_count, 0u);
    CHECK_EQ(mgr.fragmentation_metrics().free_block_count, 2u);
    check_invariants(mgr);

    mgr.mark_all_free_blocks_stream_neutral();
    CHECK_EQ(mgr.stats().coalesce_count, 1u);
    CHECK_EQ(mgr.fragmentation_metrics().free_block_count, 1u);
    CHECK_EQ(mgr.fragmentation_metrics().largest_free_block_bytes, 16 * 1024);
    check_invariants(mgr);
}

void test_fragmentation_metrics() {
    BlockManager mgr;
    void* base = reinterpret_cast<void*>(0x70000000ull);
    mgr.register_segment(base, 4096, 0, nullptr);

    // 1. Fully free single block -> external frag = 0.0
    auto f0 = mgr.fragmentation_metrics();
    CHECK_NEAR(f0.external_fragmentation_ratio, 0.0, 1e-9);

    // 2. Allocate 4 equal 1024-byte blocks with unaligned requested sizes (600 bytes each)
    std::vector<AllocateResult> blocks;
    for (int i = 0; i < 4; ++i) {
        auto r = mgr.allocate(600);
        CHECK_TRUE(r.success);
        CHECK_EQ(r.allocated_size, 1024u);
        blocks.push_back(r);
    }

    // Zero-free-memory case -> external frag must be 0.0, internal frag = 4 * 424 / 4096
    auto f_full = mgr.fragmentation_metrics();
    CHECK_EQ(f_full.total_free_bytes, 0u);
    CHECK_NEAR(f_full.external_fragmentation_ratio, 0.0, 1e-9);
    CHECK_EQ(f_full.internal_fragmentation_bytes, 4u * 424u);
    CHECK_NEAR(f_full.internal_fragmentation_ratio, 424.0 / 1024.0, 1e-9);
    CHECK_NEAR(f_full.pool_utilization_ratio, 1.0, 1e-9);

    // 3. Checkerboard free (blocks 0 and 2): 2 x 1024B non-adjacent free blocks -> ext_frag = 1 - 1024/2048 = 0.5
    CHECK_EQ(static_cast<int>(mgr.free_block(blocks[0].ptr)), static_cast<int>(FreeStatus::kOk));
    CHECK_EQ(static_cast<int>(mgr.free_block(blocks[2].ptr)), static_cast<int>(FreeStatus::kOk));
    auto f_frag = mgr.fragmentation_metrics();
    CHECK_EQ(f_frag.total_free_bytes, 2048u);
    CHECK_EQ(f_frag.largest_free_block_bytes, 1024u);
    CHECK_NEAR(f_frag.external_fragmentation_ratio, 0.5, 1e-9);
    check_invariants(mgr);
}

void test_randomized_stress() {
    BlockManager mgr;
    const std::size_t seg_size = 1024 * 1024;  // 1 MiB per segment
    std::vector<uint64_t> seg_ids;
    for (int s = 0; s < 4; ++s) {
        void* base = reinterpret_cast<void*>(0x80000000ull + static_cast<std::uintptr_t>(s) * (2 * 1024 * 1024));
        uint64_t sid = mgr.register_segment(base, seg_size, 0, nullptr);
        CHECK_TRUE(sid != 0);
        seg_ids.push_back(sid);
    }

    std::mt19937_64 rng(424242);
    std::uniform_int_distribution<std::size_t> size_dist(64, 128 * 1024);
    std::uniform_int_distribution<int> op_dist(0, 99);

    struct LiveAlloc {
        void* ptr;
        std::size_t size;
    };
    std::vector<LiveAlloc> live;

    for (int step = 0; step < 2500; ++step) {
        const int op = op_dist(rng);
        if (op < 60 || live.empty()) {
            const std::size_t req = size_dist(rng);
            auto res = mgr.allocate(req);
            if (res.success) {
                live.push_back({res.ptr, res.allocated_size});
            }
        } else {
            std::uniform_int_distribution<std::size_t> idx_dist(0, live.size() - 1);
            const std::size_t idx = idx_dist(rng);
            void* ptr = live[idx].ptr;
            live[idx] = live.back();
            live.pop_back();
            CHECK_EQ(static_cast<int>(mgr.free_block(ptr)), static_cast<int>(FreeStatus::kOk));
        }

        if (step % 100 == 0) {
            check_invariants(mgr);
        }
    }

    // Drain all remaining allocations and verify every segment coalesces 100%
    for (const auto& a : live) {
        CHECK_EQ(static_cast<int>(mgr.free_block(a.ptr)), static_cast<int>(FreeStatus::kOk));
    }
    check_invariants(mgr);

    auto metrics = mgr.fragmentation_metrics();
    CHECK_EQ(metrics.allocated_block_count, 0u);
    CHECK_EQ(metrics.total_allocated_bytes, 0u);
    CHECK_EQ(metrics.free_block_count, seg_ids.size());
    CHECK_EQ(metrics.total_free_bytes, seg_ids.size() * seg_size);
    CHECK_EQ(metrics.largest_free_block_bytes, seg_size);

    for (uint64_t sid : seg_ids) {
        CHECK_TRUE(mgr.unregister_segment(sid));
    }
    check_invariants(mgr);
}

template <typename Fn>
void run_test(const char* name, Fn fn) {
    fn();
    ++g_tests_passed;
    std::cout << "  [PASS] " << name << "\n";
}

} // namespace

int main() {
    std::cout << "=== Milestone 2: Core Allocator Unit Tests ===\n";
    try {
        run_test("test_size_buckets", test_size_buckets);
        run_test("test_basic_allocation_and_reuse", test_basic_allocation_and_reuse);
        run_test("test_splitting_bounds", test_splitting_bounds);
        run_test("test_coalescing_left_right_and_three_way", test_coalescing_left_right_and_three_way);
        run_test("test_segment_boundary_isolation_and_overlap_guard", test_segment_boundary_isolation_and_overlap_guard);
        run_test("test_error_detection_double_and_invalid_frees", test_error_detection_double_and_invalid_frees);
        run_test("test_deferred_stream_free_and_stream_affinity", test_deferred_stream_free_and_stream_affinity);
        run_test("test_cross_stream_coalesce_isolation", test_cross_stream_coalesce_isolation);
        run_test("test_fragmentation_metrics", test_fragmentation_metrics);
        run_test("test_randomized_stress", test_randomized_stress);
    } catch (const std::exception& ex) {
        std::cerr << "  [FAIL] " << ex.what() << "\n";
        return 1;
    }

    std::cout << "All " << g_tests_passed << " unit tests passed.\n";
    return 0;
}
