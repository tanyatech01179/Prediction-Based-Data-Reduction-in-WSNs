"""Unit tests for causal WSN dual-prediction, GM(1,1), spatial clustering, and metrics."""

from __future__ import annotations

import unittest

import numpy as np
import pandas as pd

from src.cluster_predictor import ClusterSimConfig, simulate_clustered_dataframe
from src.metrics import EnergyModelParams, compute_metrics
from src.predictors import SimulationConfig, simulate_series
from src.spatial_analysis import ClusterAssignment


class TestPredictorsAndMetrics(unittest.TestCase):
    def test_always_send_baseline(self) -> None:
        temps = np.array([20.0, 20.1, 21.5, 19.8, 22.0])
        res = simulate_series(temps, SimulationConfig(policy="always_send"), verify_sync=True)
        self.assertTrue(res["transmitted"].all())
        np.testing.assert_allclose(res["reconstructed"], temps)
        metrics = compute_metrics(temps, res["reconstructed"], res["transmitted"], "always_send", "persistence")
        self.assertAlmostEqual(metrics["tx_reduction_pct"], 0.0)
        self.assertAlmostEqual(metrics["mae"], 0.0)
        self.assertAlmostEqual(metrics["rmse"], 0.0)
        self.assertAlmostEqual(metrics["within_0_5c_pct"], 100.0)

    def test_sensor_sink_strict_synchronization(self) -> None:
        rng = np.random.default_rng(42)
        temps = 22.0 + np.cumsum(rng.normal(0.0, 0.15, size=300))
        for predictor in ("persistence", "ewma", "linear", "gm11"):
            for policy in ("fixed_threshold", "adaptive_threshold"):
                cfg = SimulationConfig(
                    policy=policy,  # type: ignore[arg-type]
                    predictor=predictor,  # type: ignore[arg-type]
                    threshold=0.30,
                    tau_min=0.10,
                    tau_max=0.50,
                    gm_window=6,
                )
                res = simulate_series(temps, cfg, verify_sync=True)
                self.assertTrue(res["transmitted"][0])
                max_allowed = cfg.threshold if policy == "fixed_threshold" else cfg.tau_max
                self.assertTrue(np.all(res["abs_error"] <= max_allowed + 1e-12))

    def test_gm11_handles_constant_and_nonpositive_inputs(self) -> None:
        series = np.array([-2.0, -2.0, -2.0, -2.0, -1.5, -1.0, -0.5, 0.0, 0.5, 1.0])
        cfg = SimulationConfig(policy="fixed_threshold", predictor="gm11", threshold=0.25, gm_window=4)
        res = simulate_series(series, cfg, verify_sync=True)
        self.assertTrue(np.all(np.isfinite(res["reconstructed"])))
        self.assertTrue(np.all(res["abs_error"] <= 0.25 + 1e-12))

    def test_strict_causality_no_future_leakage(self) -> None:
        rng = np.random.default_rng(7)
        base = 21.0 + np.sin(np.linspace(0, 6, 120)) + rng.normal(0, 0.05, size=120)
        perturbed = base.copy()
        perturbed[60:] += 12.0

        for predictor in ("ewma", "gm11"):
            for policy in ("fixed_threshold", "adaptive_threshold"):
                cfg = SimulationConfig(
                    policy=policy,  # type: ignore[arg-type]
                    predictor=predictor,  # type: ignore[arg-type]
                    threshold=0.25,
                    tau_min=0.10,
                    tau_max=0.50,
                    gm_window=5,
                )
                r1 = simulate_series(base, cfg, verify_sync=True)
                r2 = simulate_series(perturbed, cfg, verify_sync=True)

                np.testing.assert_array_equal(r1["transmitted"][:60], r2["transmitted"][:60])
                np.testing.assert_allclose(r1["reconstructed"][:60], r2["reconstructed"][:60])
                np.testing.assert_allclose(r1["threshold"][:60], r2["threshold"][:60])

    def test_clustered_prediction_sync_and_causality(self) -> None:
        ts = pd.date_range("2004-03-01", periods=60, freq="1min")
        ch_vals = 21.0 + np.sin(np.linspace(0, 3, 60))
        mem_vals = ch_vals + 0.4
        df = pd.concat(
            [
                pd.DataFrame({"timestamp": ts, "epoch": np.arange(60), "moteid": 48, "temperature": ch_vals}),
                pd.DataFrame({"timestamp": ts + pd.Timedelta("5s"), "epoch": np.arange(60), "moteid": 47, "temperature": mem_vals}),
            ],
            ignore_index=True,
        )
        assignments = [
            ClusterAssignment(48, 0, 48, True, 35.5, 10.0, 0.0, 1.0, 0.0),
            ClusterAssignment(47, 0, 48, False, 39.5, 14.0, 5.66, 0.98, 0.4),
        ]
        for mode in ("cluster_representative", "cluster_hybrid"):
            cfg = ClusterSimConfig(mode=mode, ch_predictor="gm11", threshold=0.25, temporal_weight=0.5, gm_window=4)  # type: ignore[arg-type]
            sim = simulate_clustered_dataframe(df, assignments, cfg, verify_sync=True)
            self.assertTrue(np.all(sim["abs_error"] <= 0.25 + 1e-12))

            # Causality: perturb future half of cluster and verify prefix is unchanged
            df_pert = df.copy()
            df_pert.loc[df_pert["timestamp"] >= ts[30], "temperature"] += 8.0
            sim2 = simulate_clustered_dataframe(df_pert, assignments, cfg, verify_sync=True)
            prefix = sim["timestamp"] < ts[30]
            np.testing.assert_array_equal(sim.loc[prefix, "transmitted"], sim2.loc[prefix, "transmitted"])
            np.testing.assert_allclose(sim.loc[prefix, "reconstructed"], sim2.loc[prefix, "reconstructed"])

    def test_adaptive_threshold_responds_to_volatility(self) -> None:
        stable = np.full(40, 22.0)
        volatile = 22.0 + np.array([(-1) ** i * 0.8 for i in range(40)])
        series = np.concatenate([stable, volatile])

        cfg = SimulationConfig(
            policy="adaptive_threshold",
            predictor="persistence",
            tau_min=0.10,
            tau_max=0.60,
            vol_alpha=0.30,
            vol_scale=0.15,
        )
        res = simulate_series(series, cfg, verify_sync=True)
        taus = res["threshold"]

        self.assertTrue(np.all((taus >= cfg.tau_min - 1e-12) & (taus <= cfg.tau_max + 1e-12)))
        self.assertGreater(taus[35], 0.55)
        self.assertLess(taus[75], 0.20)

    def test_energy_model_arithmetic(self) -> None:
        actual = np.array([20.0, 20.0, 20.0, 20.0])
        recon = np.array([20.0, 20.0, 20.0, 20.0])
        tx = np.array([True, False, False, False])
        params = EnergyModelParams(tx_packet_uj=500.0, sense_sample_uj=10.0, comp_uj_by_predictor={"persistence": 1.0})
        m = compute_metrics(actual, recon, tx, policy="fixed_threshold", predictor="persistence", energy_params=params)
        self.assertAlmostEqual(m["tx_reduction_pct"], 75.0)
        self.assertAlmostEqual(m["est_tx_energy_mj"], 0.5)
        self.assertAlmostEqual(m["est_comp_energy_mj"], 0.004)
        self.assertAlmostEqual(m["est_tx_comp_savings_pct"], 74.8)


if __name__ == "__main__":
    unittest.main()
