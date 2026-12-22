"""Online Ridge Regression adaptive predictor and async monitor for GPU-Aware memory management."""

from __future__ import annotations

import json
import threading
import time
from collections import deque
from pathlib import Path
from typing import Any, Optional

import numpy as np

FEATURE_NAMES = (
    "alloc_mb",
    "delta_alloc_mb",
    "alloc_rate_kops",
    "mean_req_mb",
    "free_ratio",
)


def _extract_raw_features(sample: dict[str, Any]) -> np.ndarray:
    """Extract 5 raw numeric features from a C++ TraceSample dict, sanitizing non-finite values."""
    vals = [
        float(sample.get("alloc_mb", 0.0)),
        float(sample.get("delta_alloc_mb", 0.0)),
        float(sample.get("alloc_rate_kops", 0.0)),
        float(sample.get("mean_req_mb", 0.0)),
        float(sample.get("free_ratio", 0.0)),
    ]
    arr = np.asarray(vals, dtype=np.float64)
    arr = np.nan_to_num(arr, nan=0.0, posinf=1e6, neginf=-1e6)
    return arr


class OnlineRidgePredictor:
    """
    Incremental Ridge Regression with exponential forgetting, Z-score feature normalization,
    horizon-delayed outcome pairing (zero data leakage), and catastrophic-update rollback.
    """

    def __init__(
        self,
        initial_weights: Optional[dict[str, Any]] = None,
        horizon_ops: int = 12,
        l2_reg: float = 0.05,
        forgetting_factor: float = 0.992,
        update_interval_samples: int = 16,
        max_buffer_size: int = 512,
        reclaim_quantile: float = 0.90,
        min_free_ratio_to_reclaim: float = 0.45,
        max_weight_norm: float = 5000.0,
        rollback_mae_ratio: float = 1.35,
    ) -> None:
        self.horizon_ops = max(1, int(horizon_ops))
        self.l2_reg = float(l2_reg)
        self.forgetting_factor = float(forgetting_factor)
        self.update_interval_samples = max(4, int(update_interval_samples))
        self.max_buffer_size = max(32, int(max_buffer_size))
        self.reclaim_quantile = float(reclaim_quantile)
        self.min_free_ratio_to_reclaim = float(min_free_ratio_to_reclaim)
        self.max_weight_norm = float(max_weight_norm)
        self.rollback_mae_ratio = float(rollback_mae_ratio)

        # Normalization stats (features 1..5; bias is unnormalized)
        self.feat_mean = np.zeros(5, dtype=np.float64)
        self.feat_std = np.ones(5, dtype=np.float64)
        self._norm_count = 0
        self._norm_m2 = np.zeros(5, dtype=np.float64)

        # Normal equation state in normalized space: [1, z_1..z_5]
        self.A = np.eye(6, dtype=np.float64) * self.l2_reg
        self.A[0, 0] = 1e-4
        self.b = np.zeros(6, dtype=np.float64)

        # Current & stable weights in normalized space
        self.theta = np.array([0.0, 1.0, 0.5, 0.0, 0.0, 0.0], dtype=np.float64)
        self.stable_theta = self.theta.copy()
        self.reclaim_threshold_mb = 256.0
        self.stable_reclaim_threshold_mb = 256.0

        self.model_version = 1
        self.update_count = 0
        self.rollback_count = 0
        self.last_update_latency_ms = 0.0

        # Trace & pending future observation queues
        self._last_seen_op_index = 0
        self._pending_samples: deque[dict[str, Any]] = deque()
        self._new_completed: list[tuple[np.ndarray, float]] = []
        self._obs_buffer: deque[tuple[np.ndarray, float]] = deque(maxlen=self.max_buffer_size)

        # Monitoring histories
        self.prediction_history: deque[dict[str, Any]] = deque(maxlen=600)
        self.update_history: deque[dict[str, Any]] = deque(maxlen=100)
        self._residual_var = 25.0

        if initial_weights:
            self.load_initial_weights(initial_weights)

    def load_initial_weights(self, weights: dict[str, Any]) -> None:
        raw_theta = np.array(
            [
                float(weights.get("bias", 0.0)),
                float(weights.get("w_alloc_mb", 1.0)),
                float(weights.get("w_delta_alloc_mb", 0.5)),
                float(weights.get("w_alloc_rate_kops", 0.0)),
                float(weights.get("w_mean_req_mb", 0.0)),
                float(weights.get("w_free_ratio", 0.0)),
            ],
            dtype=np.float64,
        )
        raw_theta = np.nan_to_num(raw_theta, nan=0.0, posinf=1e4, neginf=-1e4)
        self.theta = raw_theta.copy()
        self.stable_theta = raw_theta.copy()
        self.reclaim_threshold_mb = float(weights.get("reclaim_threshold_mb", 256.0))
        self.stable_reclaim_threshold_mb = self.reclaim_threshold_mb
        self.min_free_ratio_to_reclaim = float(
            weights.get("min_free_ratio_to_reclaim", self.min_free_ratio_to_reclaim)
        )
        # Anchor initial normal equations gently to offline solution
        self.A = np.eye(6, dtype=np.float64) * max(self.l2_reg, 1.0)
        self.A[0, 0] = 0.1
        self.b = self.A @ self.theta

    def _update_normalizer(self, x_raw: np.ndarray) -> None:
        self._norm_count += 1
        delta = x_raw - self.feat_mean
        self.feat_mean += delta / self._norm_count
        delta2 = x_raw - self.feat_mean
        self._norm_m2 += delta * delta2
        if self._norm_count >= 8:
            var = np.maximum(self._norm_m2 / (self._norm_count - 1), 1e-6)
            self.feat_std = np.maximum(np.sqrt(var), 1e-2)

    def _normalize(self, x_raw: np.ndarray) -> np.ndarray:
        z = (x_raw - self.feat_mean) / self.feat_std
        z = np.clip(z, -25.0, 25.0)
        return np.concatenate(([1.0], z))

    def _raw_weights_from_theta(self, theta: np.ndarray, threshold_mb: float, version: int) -> dict[str, Any]:
        # Convert normalized weights theta back to raw feature weights so C++ stays division-free:
        # y = theta_0 + sum(theta_j * (x_j - mu_j) / std_j)
        scaled = theta[1:] / self.feat_std
        bias_raw = float(theta[0] - np.sum(scaled * self.feat_mean))
        return {
            "enabled": True,
            "bias": round(bias_raw, 6),
            "w_alloc_mb": round(float(scaled[0]), 6),
            "w_delta_alloc_mb": round(float(scaled[1]), 6),
            "w_alloc_rate_kops": round(float(scaled[2]), 6),
            "w_mean_req_mb": round(float(scaled[3]), 6),
            "w_free_ratio": round(float(scaled[4]), 6),
            "reclaim_threshold_mb": round(float(threshold_mb), 3),
            "min_free_ratio_to_reclaim": float(self.min_free_ratio_to_reclaim),
            "sample_interval_ops": 16,
            "model_version": int(version),
        }

    def export_cpp_weights(self) -> dict[str, Any]:
        return self._raw_weights_from_theta(self.theta, self.reclaim_threshold_mb, self.model_version)

    def predict_mb(self, x_raw: np.ndarray) -> tuple[float, float]:
        """Return (predicted_demand_mb, confidence_0_to_1)."""
        x_norm = self._normalize(x_raw)
        pred = float(max(0.0, np.dot(self.theta, x_norm)))
        try:
            inv_a_x = np.linalg.solve(self.A, x_norm)
            leverage = float(max(0.0, np.dot(x_norm, inv_a_x)))
        except np.linalg.LinAlgError:
            leverage = 1.0
        confidence = float(1.0 / (1.0 + leverage * (1.0 + np.sqrt(max(self._residual_var, 0.0)) / 100.0)))
        return pred, round(min(0.999, max(0.05, confidence)), 4)

    def observe_samples(self, samples: list[dict[str, Any]]) -> bool:
        """
        Ingest new C++ trace samples, pair completed horizons (no data leakage),
        and trigger a batched online ridge update every `update_interval_samples`.
        Returns True if model weights were updated.
        """
        for s in samples:
            op_idx = int(s.get("op_index", 0))
            if op_idx <= self._last_seen_op_index:
                continue
            self._last_seen_op_index = op_idx
            self._pending_samples.append(s)

        while len(self._pending_samples) > self.horizon_ops:
            s_t = self._pending_samples.popleft()
            future_allocs = [
                float(self._pending_samples[k].get("alloc_mb", 0.0))
                for k in range(self.horizon_ops)
            ]
            y_actual = float(max(future_allocs))
            if not np.isfinite(y_actual) or y_actual < 0.0:
                continue

            x_raw = _extract_raw_features(s_t)
            pred_cpp = float(s_t.get("predicted_demand_mb", 0.0))
            pred_py, conf = self.predict_mb(x_raw)
            pred_val = pred_cpp if pred_cpp > 0.0 else pred_py
            err = abs(pred_val - y_actual)
            self._residual_var = 0.9 * self._residual_var + 0.1 * (err ** 2)

            self.prediction_history.append(
                {
                    "op_index": int(s_t.get("op_index", 0)),
                    "timestamp_ns": int(s_t.get("timestamp_ns", 0)),
                    "model_version": int(s_t.get("model_version", self.model_version)),
                    "alloc_mb": round(float(s_t.get("alloc_mb", 0.0)), 3),
                    "predicted_mb": round(pred_val, 3),
                    "actual_mb": round(y_actual, 3),
                    "abs_error_mb": round(err, 3),
                    "confidence": conf,
                    "reclaimed_mb": round(float(s_t.get("reclaimed_mb", 0.0)), 3),
                }
            )
            self._new_completed.append((x_raw, y_actual))
            self._obs_buffer.append((x_raw, y_actual))

        if len(self._new_completed) >= self.update_interval_samples:
            return self._perform_batched_update()
        return False

    def flush_updates(self) -> bool:
        """Run an update if at least 4 completed observations are waiting."""
        if len(self._new_completed) >= 4:
            return self._perform_batched_update()
        return False

    def _eval_mae(self, theta: np.ndarray, obs: list[tuple[np.ndarray, float]]) -> float:
        if not obs:
            return 0.0
        errs = []
        for x_raw, y in obs:
            pred = float(max(0.0, np.dot(theta, self._normalize(x_raw))))
            errs.append(abs(pred - y))
        return float(np.mean(errs))

    def _perform_batched_update(self) -> bool:
        t0 = time.perf_counter()
        batch = self._new_completed
        self._new_completed = []

        # Save previous normal-equation state in case of rollback
        prev_A = self.A.copy()
        prev_b = self.b.copy()

        for x_raw, _ in batch:
            self._update_normalizer(x_raw)

        X_norm = np.vstack([self._normalize(x_raw) for x_raw, _ in batch])
        y_vec = np.asarray([y for _, y in batch], dtype=np.float64)

        # Clip extreme target outliers using robust IQR/median guard
        if len(self._obs_buffer) >= 16:
            hist_y = np.asarray([y for _, y in self._obs_buffer], dtype=np.float64)
            hi = max(float(np.quantile(hist_y, 0.98)) * 2.5, 64.0)
            y_vec = np.clip(y_vec, 0.0, hi)

        reg = np.eye(6, dtype=np.float64) * self.l2_reg
        reg[0, 0] = 1e-4
        self.A = self.forgetting_factor * self.A + (X_norm.T @ X_norm) + (1.0 - self.forgetting_factor) * reg
        self.b = self.forgetting_factor * self.b + (X_norm.T @ y_vec)

        try:
            theta_cand = np.linalg.solve(self.A + reg * 0.1, self.b)
        except np.linalg.LinAlgError:
            self.A, self.b = prev_A, prev_b
            self.rollback_count += 1
            return False

        if not np.all(np.isfinite(theta_cand)) or float(np.linalg.norm(theta_cand)) > self.max_weight_norm:
            self.A, self.b = prev_A, prev_b
            self.rollback_count += 1
            self.update_history.append(
                {
                    "update_index": self.update_count + 1,
                    "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                    "status": "rolled_back",
                    "reason": "non_finite_or_norm_exceeded",
                    "model_version": self.model_version,
                    "samples_used": len(batch),
                    "update_latency_ms": round((time.perf_counter() - t0) * 1000.0, 3),
                }
            )
            return False

        eval_slice = list(self._obs_buffer)[-min(len(self._obs_buffer), 48) :]
        mae_before = self._eval_mae(self.theta, eval_slice)
        mae_after = self._eval_mae(theta_cand, eval_slice)

        if len(eval_slice) >= 12 and mae_after > (mae_before * self.rollback_mae_ratio + 2.0):
            # Catastrophic update safeguard: restore previous stable model
            self.A, self.b = prev_A, prev_b
            self.theta = self.stable_theta.copy()
            self.reclaim_threshold_mb = self.stable_reclaim_threshold_mb
            self.rollback_count += 1
            self.update_history.append(
                {
                    "update_index": self.update_count + 1,
                    "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                    "status": "rolled_back",
                    "reason": f"mae_regression ({mae_before:.2f} -> {mae_after:.2f} MiB)",
                    "model_version": self.model_version,
                    "mae_before_mb": round(mae_before, 3),
                    "mae_after_mb": round(mae_after, 3),
                    "samples_used": len(batch),
                    "update_latency_ms": round((time.perf_counter() - t0) * 1000.0, 3),
                }
            )
            return False

        self.stable_theta = self.theta.copy()
        self.stable_reclaim_threshold_mb = self.reclaim_threshold_mb
        self.theta = theta_cand

        recent_targets = [y for _, y in self._obs_buffer]
        if len(recent_targets) >= 8:
            target_thresh = max(256.0, float(np.quantile(recent_targets, self.reclaim_quantile)))
            self.reclaim_threshold_mb = round(0.6 * self.reclaim_threshold_mb + 0.4 * target_thresh, 3)

        self.update_count += 1
        self.model_version += 1
        self.last_update_latency_ms = round((time.perf_counter() - t0) * 1000.0, 3)

        self.update_history.append(
            {
                "update_index": self.update_count,
                "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                "status": "updated",
                "reason": "periodic_online_ridge_batch",
                "model_version": self.model_version,
                "mae_before_mb": round(mae_before, 3),
                "mae_after_mb": round(mae_after, 3),
                "reclaim_threshold_mb": self.reclaim_threshold_mb,
                "samples_used": len(batch),
                "update_latency_ms": self.last_update_latency_ms,
                "op_index": self.prediction_history[-1]["op_index"] if self.prediction_history else 0,
            }
        )
        return True

    def summary(self) -> dict[str, Any]:
        hist = list(self.prediction_history)
        mae = float(np.mean([h["abs_error_mb"] for h in hist])) if hist else 0.0
        latest = hist[-1] if hist else None
        return {
            "model_version": self.model_version,
            "update_count": self.update_count,
            "rollback_count": self.rollback_count,
            "completed_observations": len(self._obs_buffer),
            "pending_observations": len(self._pending_samples),
            "rolling_mae_mb": round(mae, 3),
            "last_update_latency_ms": self.last_update_latency_ms,
            "latest_prediction": latest,
            "weights": self.export_cpp_weights(),
            "prediction_history": hist,
            "update_history": list(self.update_history),
        }

    def save_checkpoint(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "model_version": self.model_version,
            "update_count": self.update_count,
            "rollback_count": self.rollback_count,
            "horizon_ops": self.horizon_ops,
            "l2_reg": self.l2_reg,
            "forgetting_factor": self.forgetting_factor,
            "update_interval_samples": self.update_interval_samples,
            "reclaim_threshold_mb": self.reclaim_threshold_mb,
            "stable_reclaim_threshold_mb": self.stable_reclaim_threshold_mb,
            "feat_mean": self.feat_mean.tolist(),
            "feat_std": self.feat_std.tolist(),
            "norm_count": self._norm_count,
            "norm_m2": self._norm_m2.tolist(),
            "theta": self.theta.tolist(),
            "stable_theta": self.stable_theta.tolist(),
            "A": self.A.tolist(),
            "b": self.b.tolist(),
            "cpp_weights": self.export_cpp_weights(),
            "summary": self.summary(),
        }
        path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    @classmethod
    def load_checkpoint(cls, path: Path) -> "OnlineRidgePredictor":
        data = json.loads(path.read_text(encoding="utf-8"))
        obj = cls(
            horizon_ops=data.get("horizon_ops", 12),
            l2_reg=data.get("l2_reg", 0.05),
            forgetting_factor=data.get("forgetting_factor", 0.992),
            update_interval_samples=data.get("update_interval_samples", 24),
        )
        obj.model_version = int(data.get("model_version", 1))
        obj.update_count = int(data.get("update_count", 0))
        obj.rollback_count = int(data.get("rollback_count", 0))
        obj.reclaim_threshold_mb = float(data.get("reclaim_threshold_mb", 256.0))
        obj.stable_reclaim_threshold_mb = float(data.get("stable_reclaim_threshold_mb", 256.0))
        obj.feat_mean = np.asarray(data["feat_mean"], dtype=np.float64)
        obj.feat_std = np.asarray(data["feat_std"], dtype=np.float64)
        obj._norm_count = int(data.get("norm_count", 0))
        obj._norm_m2 = np.asarray(data["norm_m2"], dtype=np.float64)
        obj.theta = np.asarray(data["theta"], dtype=np.float64)
        obj.stable_theta = np.asarray(data["stable_theta"], dtype=np.float64)
        obj.A = np.asarray(data["A"], dtype=np.float64)
        obj.b = np.asarray(data["b"], dtype=np.float64)
        return obj


class AdaptivePredictorMonitor:
    """
    Asynchronous Python monitor that polls C++ allocation traces on a background thread
    and pushes updated OnlineRidgePredictor weights safely to C++ via set_predictor_weights().
    """

    def __init__(
        self,
        predictor: OnlineRidgePredictor,
        device: int = 0,
        poll_interval_s: float = 0.25,
    ) -> None:
        self.predictor = predictor
        self.device = int(device)
        self.poll_interval_s = float(poll_interval_s)
        self._stop_event = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._lock = threading.Lock()

    def step(self) -> bool:
        """Poll C++ trace once, update online model if batch ready, and push weights to C++."""
        import gpu_aware

        with self._lock:
            tr = gpu_aware.get_trace(self.device)
            samples = tr.get("samples", [])
            updated = self.predictor.observe_samples(samples)
            if updated:
                gpu_aware.set_predictor_weights(self.predictor.export_cpp_weights())
            return updated

    def start(self) -> None:
        import gpu_aware

        gpu_aware.enable_trace(True)
        gpu_aware.set_predictor_weights(self.predictor.export_cpp_weights())
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop_event.clear()

        def _loop() -> None:
            while not self._stop_event.wait(self.poll_interval_s):
                try:
                    self.step()
                except Exception:
                    pass

        self._thread = threading.Thread(target=_loop, name="AdaptivePredictorMonitor", daemon=True)
        self._thread.start()

    def stop(self, flush: bool = True) -> dict[str, Any]:
        self._stop_event.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None
        try:
            self.step()
            if flush and self.predictor.flush_updates():
                import gpu_aware

                gpu_aware.set_predictor_weights(self.predictor.export_cpp_weights())
        except Exception:
            pass
        return self.predictor.summary()
