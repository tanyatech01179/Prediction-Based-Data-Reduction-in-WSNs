"""Evaluation metrics and transparent analytical energy model for WSN prediction."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class EnergyModelParams:
    """Analytical energy assumptions for a Mica2Dot/CC1000-class wireless sensor node.

    All values are explicitly stated model assumptions for dataset-based estimation—NOT
    hardware power measurements.

    Default assumptions:
    - Radio TX energy per 32-byte (256-bit) data packet:
      CC1000 / Mica2Dot active TX ~ 45 mW (15 mA @ 3 V) for ~13.3 ms @ 19.2 kbps -> ~600 uJ/packet.
    - Sensing energy per sample (Sensirion SHT11 temperature read): ~10 uJ/sample.
    - Local MCU computation energy (ATmega128L @ ~12 mW, 4 MHz -> ~3 nJ/cycle):
      - always_send: ~0 uJ (no prediction)
      - persistence (fixed_threshold): ~15 cycles -> 0.045 uJ/reading (~0.05 uJ)
      - ewma: ~60 cycles -> 0.18 uJ/reading
      - linear (5-pt OLS): ~400 cycles -> 1.20 uJ/reading
      - gm11 (4-pt rolling GM(1,1) AGO + OLS + exp): ~670 cycles -> 2.00 uJ/reading
      - adaptive_threshold extra volatility + exp overhead: +150 cycles -> +0.45 uJ/reading
    """

    tx_packet_uj: float = 600.0
    sense_sample_uj: float = 10.0
    comp_uj_by_predictor: dict[str, float] | None = None
    adaptive_overhead_uj: float = 0.45

    def predictor_cost_uj(self, policy: str, predictor: str) -> float:
        if policy == "always_send":
            return 0.0
        base_map = self.comp_uj_by_predictor or {
            "persistence": 0.05,
            "ewma": 0.18,
            "linear": 1.20,
            "gm11": 2.00,
        }
        cost = base_map.get(predictor, 0.20)
        if policy == "adaptive_threshold":
            cost += self.adaptive_overhead_uj
        return cost


def compute_metrics(
    actual: np.ndarray,
    reconstructed: np.ndarray,
    transmitted: np.ndarray,
    policy: str,
    predictor: str,
    tolerances: tuple[float, ...] = (0.5, 1.0),
    energy_params: EnergyModelParams | None = None,
) -> dict[str, float]:
    """Compute reconstruction error, transmission reduction, tolerance compliance, and estimated energy."""
    actual = np.asarray(actual, dtype=float)
    reconstructed = np.asarray(reconstructed, dtype=float)
    transmitted = np.asarray(transmitted, dtype=bool)
    n = len(actual)
    if n == 0:
        raise ValueError("Cannot compute metrics on empty array.")

    err = actual - reconstructed
    abs_err = np.abs(err)
    tx_count = int(transmitted.sum())
    tx_rate = tx_count / n
    tx_reduction = 1.0 - tx_rate

    mae = float(np.mean(abs_err))
    rmse = float(np.sqrt(np.mean(err ** 2)))
    max_err = float(np.max(abs_err))
    p95_err = float(np.quantile(abs_err, 0.95))
    p99_err = float(np.quantile(abs_err, 0.99))

    metrics: dict[str, float] = {
        "n_readings": float(n),
        "n_transmitted": float(tx_count),
        "tx_rate_pct": 100.0 * tx_rate,
        "tx_reduction_pct": 100.0 * tx_reduction,
        "mae": mae,
        "rmse": rmse,
        "p95_abs_error": p95_err,
        "p99_abs_error": p99_err,
        "max_abs_error": max_err,
    }
    for tol in tolerances:
        label = f"within_{str(tol).replace('.', '_')}c_pct"
        metrics[label] = 100.0 * float(np.mean(abs_err <= tol + 1e-12))

    params = energy_params or EnergyModelParams()
    tx_uj = tx_count * params.tx_packet_uj
    comp_uj = n * params.predictor_cost_uj(policy, predictor)
    sense_uj = n * params.sense_sample_uj
    total_tx_comp_uj = tx_uj + comp_uj
    baseline_tx_uj = n * params.tx_packet_uj

    metrics["est_tx_energy_mj"] = tx_uj / 1000.0
    metrics["est_comp_energy_mj"] = comp_uj / 1000.0
    metrics["est_sense_energy_mj"] = sense_uj / 1000.0
    metrics["est_tx_plus_comp_mj"] = total_tx_comp_uj / 1000.0
    metrics["est_tx_comp_savings_pct"] = 100.0 * (1.0 - total_tx_comp_uj / baseline_tx_uj)
    return metrics


def summarize_by_mote(
    sim_df: pd.DataFrame,
    policy: str,
    predictor: str,
    tolerances: tuple[float, ...] = (0.5, 1.0),
    energy_params: EnergyModelParams | None = None,
) -> pd.DataFrame:
    """Compute evaluation metrics individually for each moteid."""
    rows = []
    for moteid, g in sim_df.groupby("moteid", sort=True):
        m = compute_metrics(
            actual=g["actual"].to_numpy(),
            reconstructed=g["reconstructed"].to_numpy(),
            transmitted=g["transmitted"].to_numpy(),
            policy=policy,
            predictor=predictor,
            tolerances=tolerances,
            energy_params=energy_params,
        )
        m["moteid"] = int(moteid)
        rows.append(m)
    return pd.DataFrame(rows)
