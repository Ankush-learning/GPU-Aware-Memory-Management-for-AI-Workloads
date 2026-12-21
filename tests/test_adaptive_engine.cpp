#include "adaptive_controller.h"
#include "block_manager.h"

#include <cassert>
#include <iostream>

using namespace gpu_aware;

void test_workload_classification_and_adaptive_policy() {
    AdaptiveConfig cfg;
    cfg.enable_adaptive = true;
    cfg.enable_predictive_reclamation = true;
    cfg.window_ops = 32;
    cfg.cooldown_ops = 16;
    cfg.pressure_threshold = 0.70;
    cfg.retention_threshold = 0.50;

    AdaptivePolicyController ctrl(cfg);
    PolicyState init_pol;
    ctrl.configure(cfg, init_pol);

    // Simulate variable-size workload (alternating 4 KiB and 8 MiB)
    uint64_t ts = 1000000;
    for (int i = 0; i < 32; ++i) {
        std::size_t sz = (i % 2 == 0) ? 4096 : (8 * 1024 * 1024);
        ctrl.record_alloc(sz, nullptr, true, ts, 0.01, 0.30, 100 * 1024 * 1024, 20 * 1024 * 1024, 4000ULL * 1024 * 1024, 6000ULL * 1024 * 1024, 0);
        ts += 100000;
    }

    ctrl.evaluate_and_adapt(ts, 100 * 1024 * 1024, 20 * 1024 * 1024, 4000ULL * 1024 * 1024, 6000ULL * 1024 * 1024, 0);
    WorkloadSnapshot snap = ctrl.snapshot();
    assert(snap.classification == WorkloadClass::kVariableSize);
    assert(snap.size_stddev_ratio >= 0.65);

    // Simulate memory pressure -> should classify as MemoryPressure and trigger predictive reclamation when free_ratio >= retention_threshold
    for (int i = 0; i < 20; ++i) {
        ctrl.record_alloc(1024 * 1024, nullptr, false, ts, 0.02, 0.85, 100 * 1024 * 1024, 60 * 1024 * 1024, 500ULL * 1024 * 1024, 6000ULL * 1024 * 1024, 1);
        ts += 50000;
    }
    bool should_reclaim = ctrl.evaluate_and_adapt(ts, 100 * 1024 * 1024, 60 * 1024 * 1024, 500ULL * 1024 * 1024, 6000ULL * 1024 * 1024, 1);
    snap = ctrl.snapshot();
    assert(snap.classification == WorkloadClass::kMemoryPressure);
    assert(should_reclaim);
    assert(!ctrl.policy_history().empty());

    ctrl.record_reclamation(ts, 20 * 1024 * 1024, 12.5, "Unit test reclamation");
    assert(ctrl.snapshot().reclamation_count == 1);
    assert(ctrl.snapshot().reclaimed_bytes_total == 20 * 1024 * 1024);

    std::cout << "[PASS] test_workload_classification_and_adaptive_policy\n";
}

void test_lifetime_aware_placement_and_telemetry() {
    BlockManager bm;
    alignas(512) char fake_buf[64 * 1024];
    uint64_t seg = bm.register_segment(fake_buf, sizeof(fake_buf), 0, stream_neutral_sentinel());
    assert(seg > 0);

    // Allocate & free with lifetime telemetry enabled
    auto r1 = bm.allocate(4096, nullptr, false, false, true, 1000, true);
    assert(r1.success);
    assert(bm.free_block(r1.ptr, 0, false, nullptr, nullptr, nullptr, 500000, true) == FreeStatus::kOk);

    auto r2 = bm.allocate(4096, nullptr, false, false, true, 600000, true);
    assert(r2.success);

    std::vector<SegmentSnapshot> segs;
    std::vector<BlockSnapshot> blks;
    bm.snapshot_blocks(segs, blks);
    assert(segs.size() == 1);
    assert(blks.size() >= 2);
    assert(!bm.timeline_events().empty());
    assert(!bm.decision_logs().empty());
    assert(bm.validate_invariants());

    std::cout << "[PASS] test_lifetime_aware_placement_and_telemetry\n";
}

int main() {
    test_workload_classification_and_adaptive_policy();
    test_lifetime_aware_placement_and_telemetry();
    std::cout << "All adaptive engine unit tests passed.\n";
    return 0;
}
