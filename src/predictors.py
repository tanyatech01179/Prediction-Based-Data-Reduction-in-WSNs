"""Causal dual-prediction WSN simulators for always-send, fixed-threshold, and adaptive-threshold."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Literal

import numpy as np
import pandas as pd

PredictorKind = Literal["persistence", "ewma", "linear", "gm11"]
PolicyKind = Literal["always_send", "fixed_threshold", "adaptive_threshold"]


class SharedPredictor:
    """Deterministic causal predictor run identically on both sensor and sink.

    Crucially, `update(reconstructed_value)` MUST be called with the sink's reconstructed
    value (true reading when transmitted, predicted value when suppressed) so that sensor
    and sink states remain strictly synchronized.
    """

    def __init__(
        self,
        kind: PredictorKind = "persistence",
        ewma_alpha: float = 0.7,
        linear_window: int = 5,
        gm_window: int = 4,
    ) -> None:
        if kind not in {"persistence", "ewma", "linear", "gm11"}:
            raise ValueError(f"Unknown predictor kind: {kind}")
        if not (0.0 < ewma_alpha <= 1.0):
            raise ValueError("ewma_alpha must be in (0, 1]")
        if linear_window < 2:
            raise ValueError("linear_window must be >= 2")
        if gm_window < 4:
            raise ValueError("gm_window must be >= 4 for GM(1,1)")

        self.kind = kind
        self.ewma_alpha = ewma_alpha
        self.linear_window = linear_window
        self.gm_window = gm_window
        hist_len = max(linear_window, gm_window)
        self._history: deque[float] = deque(maxlen=hist_len)
        self._ewma: float | None = None

    def _predict_gm11(self) -> float:
        """Standard rolling GM(1,1) 1-step-ahead grey forecast (Deng 1982).

        Uses the last `gm_window` strictly positive reconstructed values and closed-form
        2x2 ordinary least squares for fast per-sample simulation. Falls back to
        persistence if fewer than `gm_window` points are available, values are constant,
        or the grey matrix is ill-conditioned.
        """
        n = self.gm_window
        if len(self._history) < n:
            return self._history[-1]
        x0 = list(self._history)[-n:]
        x_min = min(x0)
        x_max = max(x0)
        if x_max - x_min < 1e-9:
            return x0[-1]

        # Shift upward if any value <= 0 so 1-AGO remains strictly positive.
        shift = (1.0 - x_min) if x_min <= 0.0 else 0.0

        # Build 1-AGO and solve 2x2 normal equations for [a, b] in x0(k) + a*z1(k) = b.
        m = n - 1
        s_zz = 0.0
        s_z = 0.0
        s_zy = 0.0
        s_y = 0.0
        prev_x1 = x0[0] + shift
        x0_first = prev_x1

        for k in range(1, n):
            yk = x0[k] + shift
            cur_x1 = prev_x1 + yk
            zk = -0.5 * (cur_x1 + prev_x1)
            prev_x1 = cur_x1
            s_zz += zk * zk
            s_z += zk
            s_zy += zk * yk
            s_y += yk

        det = s_zz * m - s_z * s_z
        if abs(det) < 1e-12:
            return x0[-1]

        a = (s_zy * m - s_z * s_y) / det
        b = (s_zz * s_y - s_z * s_zy) / det

        if not np.isfinite(a) or not np.isfinite(b) or abs(a) < 1e-8 or abs(a) > 0.5:
            return x0[-1]

        pred_pos = (x0_first - b / a) * (1.0 - np.exp(a)) * np.exp(-a * n)
        pred = float(pred_pos - shift)
        if not np.isfinite(pred):
            return x0[-1]
        return pred

    def predict(self) -> float | None:
        """Predict next reading using only past synchronized reconstructed values."""
        if not self._history:
            return None
        if self.kind == "persistence":
            return self._history[-1]
        if self.kind == "ewma":
            return self._ewma
        if self.kind == "gm11":
            return self._predict_gm11()
        # Linear trend over recent reconstructed points (index-based OLS).
        recent = list(self._history)[-self.linear_window :]
        n = len(recent)
        if n < 2:
            return recent[-1]
        y = np.asarray(recent, dtype=float)
        x = np.arange(n, dtype=float)
        x_mean = 0.5 * (n - 1)
        dx = x - x_mean
        denom = float(np.dot(dx, dx))
        if denom == 0.0:
            return float(y[-1])
        slope = float(np.dot(dx, y - y.mean()) / denom)
        intercept = float(y.mean() - slope * x_mean)
        return intercept + slope * float(n)

    def update(self, reconstructed_value: float) -> None:
        """Advance state using the synchronized reconstructed reading."""
        val = float(reconstructed_value)
        self._history.append(val)
        if self._ewma is None:
            self._ewma = val
        else:
            self._ewma = self.ewma_alpha * val + (1.0 - self.ewma_alpha) * self._ewma

    def state_snapshot(self) -> tuple[tuple[float, ...], float | None]:
        """Return immutable state snapshot for synchronization checks."""
        return (tuple(self._history), self._ewma)


@dataclass
class SimulationConfig:
    """Configuration for a prediction-triggered WSN transmission policy."""

    policy: PolicyKind
    predictor: PredictorKind = "persistence"
    threshold: float = 0.25  # Used for fixed_threshold
    tau_min: float = 0.10  # Used for adaptive_threshold
    tau_max: float = 0.50  # Used for adaptive_threshold
    vol_alpha: float = 0.20  # EMA weight on |x_{t-1} - x_{t-2}|
    vol_scale: float = 0.10  # Variability scale s in exp(-v_t / s)
    ewma_alpha: float = 0.70
    linear_window: int = 5
    gm_window: int = 4


class SensorNode:
    """Simulated wireless sensor node with local predictor and threshold logic."""

    def __init__(self, config: SimulationConfig) -> None:
        self.config = config
        self.predictor = SharedPredictor(
            kind=config.predictor,
            ewma_alpha=config.ewma_alpha,
            linear_window=config.linear_window,
            gm_window=config.gm_window,
        )
        self._last_actual: float | None = None
        self._volatility: float = 0.0

    def current_threshold(self) -> float:
        """Compute causal error threshold tau_t using only prior measurements."""
        if self.config.policy == "always_send":
            return -1.0
        if self.config.policy == "fixed_threshold":
            return self.config.threshold
        span = self.config.tau_max - self.config.tau_min
        return self.config.tau_min + span * float(np.exp(-self._volatility / max(self.config.vol_scale, 1e-9)))

    def step(self, actual_value: float) -> tuple[bool, float, float, float]:
        """Process one reading.

        Returns (transmitted, predicted_value, threshold_used, reconstructed_value).
        """
        actual = float(actual_value)
        pred = self.predictor.predict()
        tau = self.current_threshold()

        if pred is None or self.config.policy == "always_send":
            transmitted = True
            pred_out = actual if pred is None else pred
            reconstructed = actual
        else:
            err = abs(actual - pred)
            transmitted = err > tau
            pred_out = pred
            reconstructed = actual if transmitted else pred

        # Sensor updates its synchronized predictor using the sink-known value.
        self.predictor.update(reconstructed)

        # Update causal volatility AFTER deciding transmission for step t.
        if self._last_actual is not None:
            delta = abs(actual - self._last_actual)
            a = self.config.vol_alpha
            self._volatility = a * delta + (1.0 - a) * self._volatility
        self._last_actual = actual

        return transmitted, pred_out, tau, reconstructed


class SinkNode:
    """Simulated central sink node reconstructing sensor stream without true values when suppressed."""

    def __init__(self, config: SimulationConfig) -> None:
        self.predictor = SharedPredictor(
            kind=config.predictor,
            ewma_alpha=config.ewma_alpha,
            linear_window=config.linear_window,
            gm_window=config.gm_window,
        )

    def step(self, packet_value: float | None) -> float:
        """Reconstruct current reading from received packet (or prediction if None)."""
        pred = self.predictor.predict()
        if packet_value is not None:
            reconstructed = float(packet_value)
        else:
            if pred is None:
                raise RuntimeError("Sink cannot reconstruct initial step without a transmitted packet.")
            reconstructed = pred
        self.predictor.update(reconstructed)
        return reconstructed


def simulate_series(
    values: np.ndarray | pd.Series,
    config: SimulationConfig,
    verify_sync: bool = False,
) -> dict[str, np.ndarray]:
    """Run causal sensor-sink simulation over a chronologically ordered 1D reading array."""
    arr = np.asarray(values, dtype=float)
    n = len(arr)
    sensor = SensorNode(config)
    sink = SinkNode(config)

    transmitted = np.zeros(n, dtype=bool)
    predicted = np.zeros(n, dtype=float)
    reconstructed = np.zeros(n, dtype=float)
    thresholds = np.zeros(n, dtype=float)

    for i in range(n):
        tx, pred, tau, sensor_recon = sensor.step(arr[i])
        pkt = arr[i] if tx else None
        sink_recon = sink.step(pkt)

        if verify_sync:
            if abs(sensor_recon - sink_recon) > 1e-12:
                raise AssertionError(f"Reconstruction desync at step {i}: {sensor_recon} vs {sink_recon}")
            if sensor.predictor.state_snapshot() != sink.predictor.state_snapshot():
                raise AssertionError(f"Predictor state desync at step {i}")

        transmitted[i] = tx
        predicted[i] = pred
        reconstructed[i] = sink_recon
        thresholds[i] = tau

    return {
        "actual": arr,
        "predicted": predicted,
        "reconstructed": reconstructed,
        "transmitted": transmitted,
        "threshold": thresholds,
        "abs_error": np.abs(arr - reconstructed),
    }


def simulate_dataframe(
    df: pd.DataFrame,
    config: SimulationConfig,
    value_col: str = "temperature",
    verify_sync: bool = False,
) -> pd.DataFrame:
    """Run simulation independently per moteid on chronologically sorted dataframe."""
    parts: list[pd.DataFrame] = []
    for moteid, group in df.groupby("moteid", sort=True):
        g = group.sort_values(["timestamp", "epoch"], kind="mergesort").copy()
        res = simulate_series(g[value_col].to_numpy(), config=config, verify_sync=verify_sync)
        g["actual"] = res["actual"]
        g["predicted"] = res["predicted"]
        g["reconstructed"] = res["reconstructed"]
        g["transmitted"] = res["transmitted"]
        g["threshold"] = res["threshold"]
        g["abs_error"] = res["abs_error"]
        parts.append(g)
    return pd.concat(parts, ignore_index=True)
