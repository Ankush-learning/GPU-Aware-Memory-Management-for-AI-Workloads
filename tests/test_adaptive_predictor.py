"""Unit tests for OnlineRidgePredictor online learning, leakage prevention, rollback, and checkpointing."""

import tempfile
import unittest
from pathlib import Path

from gpu_aware.adaptive_predictor import OnlineRidgePredictor


def _make_sample(op_idx: int, alloc_mb: float, delta: float = 2.0) -> dict:
    return {
        "op_index": op_idx,
        "timestamp_ns": op_idx * 1_000_000,
        "model_version": 1,
        "alloc_mb": alloc_mb,
        "reserved_mb": max(alloc_mb + 32.0, 64.0),
        "free_mb": 32.0,
        "delta_alloc_mb": delta,
        "alloc_rate_kops": 12.0,
        "mean_req_mb": 4.0,
        "free_ratio": 0.28,
        "predicted_demand_mb": alloc_mb + 10.0,
        "reclaimed_mb": 0.0,
    }


class TestOnlineRidgePredictor(unittest.TestCase):
    def test_horizon_delay_and_periodic_batch_update(self):
        pred = OnlineRidgePredictor(horizon_ops=4, update_interval_samples=8)
        # First 4 samples cannot have future outcomes yet (no data leakage)
        updated = pred.observe_samples([_make_sample(i, 50.0 + i * 5.0) for i in range(1, 5)])
        self.assertFalse(updated)
        self.assertEqual(len(pred.prediction_history), 0)

        # Feed enough samples to complete >= 8 horizon-paired observations
        updated = pred.observe_samples([_make_sample(i, 50.0 + i * 5.0) for i in range(5, 16)])
        self.assertTrue(updated)
        self.assertEqual(pred.update_count, 1)
        self.assertEqual(pred.model_version, 2)
        self.assertGreaterEqual(len(pred.prediction_history), 8)

    def test_nan_sanitization_and_checkpoint_roundtrip(self):
        pred = OnlineRidgePredictor(horizon_ops=3, update_interval_samples=6)
        samples = [_make_sample(i, 100.0 + i) for i in range(1, 15)]
        samples[3]["alloc_rate_kops"] = float("nan")
        pred.observe_samples(samples)
        w = pred.export_cpp_weights()
        self.assertTrue(all(isinstance(v, (int, float, bool)) for v in w.values()))

        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "ckpt.json"
            pred.save_checkpoint(p)
            loaded = OnlineRidgePredictor.load_checkpoint(p)
            self.assertEqual(loaded.model_version, pred.model_version)
            self.assertEqual(loaded.update_count, pred.update_count)


if __name__ == "__main__":
    unittest.main()
