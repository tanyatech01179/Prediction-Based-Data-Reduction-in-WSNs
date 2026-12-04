"""End-to-end experiment runner: data prep, tuning, spatial/cluster/grey extensions, and plotting."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.cluster_predictor import (
    ClusterSimConfig,
    compute_clustered_metrics,
    simulate_clustered_dataframe,
)
from src.data_loader import (
    DEFAULT_EVAL_END,
    DEFAULT_MOTES,
    DEFAULT_SPLIT_DATE,
    DEFAULT_TUNE_START,
    prepare_dataset,
    split_chronological,
)
from src.metrics import EnergyModelParams, compute_metrics, summarize_by_mote
from src.plotting import (
    plot_apsct_staged_comparison,
    plot_energy_breakdown,
    plot_per_mote_comparison,
    plot_predictor_ablation,
    plot_spatial_analysis,
    plot_timeseries_example,
    plot_tradeoff_curves,
)
from src.predictors import PredictorKind, SimulationConfig, simulate_dataframe
from src.spatial_analysis import (
    build_spatial_clusters,
    compute_spatial_statistics,
    save_spatial_artifacts,
)

FIXED_THRESHOLDS = [0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.40, 0.50, 0.75, 1.00]
ABLATION_THRESHOLDS = [0.10, 0.25, 0.50, 0.75, 1.00]
ADAPTIVE_BANDS = [
    (0.05, 0.25),
    (0.10, 0.35),
    (0.10, 0.50),
    (0.15, 0.65),
    (0.20, 0.80),
    (0.25, 1.00),
]
VOL_SCALE_CANDIDATES = [0.03, 0.06, 0.12]
GM_WINDOW_CANDIDATES = [4, 5, 6]
CLUSTER_WEIGHT_CANDIDATES = [0.3, 0.5, 0.7]


def _eval_config(
    df: pd.DataFrame,
    config: SimulationConfig,
    param_label: str,
    value_col: str,
    energy_params: EnergyModelParams,
    verify_sync: bool = False,
) -> tuple[dict, pd.DataFrame]:
    sim_df = simulate_dataframe(df, config=config, value_col=value_col, verify_sync=verify_sync)
    metrics = compute_metrics(
        actual=sim_df["actual"].to_numpy(),
        reconstructed=sim_df["reconstructed"].to_numpy(),
        transmitted=sim_df["transmitted"].to_numpy(),
        policy=config.policy,
        predictor=config.predictor,
        energy_params=energy_params,
    )
    row = {
        "policy": config.policy,
        "predictor": config.predictor,
        "param_label": param_label,
        "threshold": config.threshold if config.policy == "fixed_threshold" else None,
        "tau_min": config.tau_min if config.policy == "adaptive_threshold" else None,
        "tau_max": config.tau_max if config.policy == "adaptive_threshold" else None,
        "vol_scale": config.vol_scale if config.policy == "adaptive_threshold" else None,
        **metrics,
    }
    return row, sim_df


def _direct_leach_radio_mj(
    sim_df: pd.DataFrame,
    clusters_df: pd.DataFrame,
    sink_xy: tuple[float, float] = (20.5, 15.5),
) -> float:
    """Analytical direct-to-sink LEACH radio energy estimate for independent-per-mote baseline."""
    loc_map = clusters_df.set_index("moteid")[["x", "y"]].to_dict(orient="index")
    k_bits = 256.0
    e_elec = 50e-9
    eps_fs = 10e-12
    total_j = 0.0
    tx_rows = sim_df[sim_df["transmitted"]]
    for moteid, cnt in tx_rows["moteid"].value_counts().items():
        xy = loc_map[int(moteid)]
        d = float(np.hypot(xy["x"] - sink_xy[0], xy["y"] - sink_xy[1]))
        total_j += int(cnt) * ((e_elec * k_bits) + (eps_fs * k_bits * (d ** 2)))
    return total_j * 1000.0


def run_all(
    data_path: str | Path = "data/raw/data.zip",
    variable: str = "temperature",
    results_dir: str | Path = "results",
    use_cache: bool = True,
) -> dict:
    results_path = Path(results_dir)
    figures_path = results_path / "figures"
    results_path.mkdir(parents=True, exist_ok=True)
    figures_path.mkdir(parents=True, exist_ok=True)

    cache_file = Path("data/processed") / f"clean_{variable}_8motes.csv"
    report_file = results_path / "data_quality_report.json"

    if use_cache and cache_file.exists() and report_file.exists():
        clean_df = pd.read_csv(cache_file, parse_dates=["timestamp"])
        with open(report_file, "r", encoding="utf-8") as fh:
            quality_dict = json.load(fh)
    else:
        clean_df, report = prepare_dataset(
            data_path=data_path,
            motes=DEFAULT_MOTES,
            variable=variable,
            start_date=DEFAULT_TUNE_START,
            end_date=DEFAULT_EVAL_END,
            split_date=DEFAULT_SPLIT_DATE,
        )
        cache_file.parent.mkdir(parents=True, exist_ok=True)
        clean_df.to_csv(cache_file, index=False)
        quality_dict = report.to_dict()
        with open(report_file, "w", encoding="utf-8") as fh:
            json.dump(quality_dict, fh, indent=2)

    tune_df, eval_df = split_chronological(clean_df)
    energy_params = EnergyModelParams()

    # Stage 1 (Tuning Split Only): Spatial Correlation Analysis & Clustering
    spatial_stats = compute_spatial_statistics(tune_df, value_col=variable)
    cluster_assignments = build_spatial_clusters(spatial_stats, n_clusters=3)
    clusters_df = save_spatial_artifacts(spatial_stats, cluster_assignments, results_dir=results_path)

    # 1. Tuning split: Adaptive vol_scale, GM(1,1) window, and Cluster Hybrid weight
    tune_scale_rows = []
    for scale in VOL_SCALE_CANDIDATES:
        cfg = SimulationConfig(
            policy="adaptive_threshold",
            predictor="persistence",
            tau_min=0.10,
            tau_max=0.50,
            vol_alpha=0.20,
            vol_scale=scale,
        )
        row, _ = _eval_config(tune_df, cfg, f"0.10-0.50 (s={scale:.2f})", variable, energy_params)
        tune_scale_rows.append(row)
    tune_scale_df = pd.DataFrame(tune_scale_rows)
    tune_scale_df["score"] = tune_scale_df["tx_reduction_pct"] * (tune_scale_df["within_0_5c_pct"] / 100.0)
    best_vol_scale = float(tune_scale_df.sort_values("score", ascending=False).iloc[0]["vol_scale"])

    gm_tune_rows = []
    for gw in GM_WINDOW_CANDIDATES:
        cfg = SimulationConfig(policy="fixed_threshold", predictor="gm11", threshold=0.50, gm_window=gw)
        r, _ = _eval_config(tune_df, cfg, f"gm11_w{gw}", variable, energy_params)
        r["gm_window"] = gw
        gm_tune_rows.append(r)
    gm_tune_df = pd.DataFrame(gm_tune_rows)
    best_gm_window = int(gm_tune_df.sort_values("tx_reduction_pct", ascending=False).iloc[0]["gm_window"])

    cluster_tune_rows = []
    for w in CLUSTER_WEIGHT_CANDIDATES:
        ccfg = ClusterSimConfig(mode="cluster_hybrid", ch_predictor="persistence", threshold=0.50, temporal_weight=w)
        csim = simulate_clustered_dataframe(tune_df, cluster_assignments, ccfg, value_col=variable)
        cm = compute_clustered_metrics(csim, cluster_assignments, f"cluster_hybrid_w{w}", "persistence", energy_params)
        cm["temporal_weight"] = w
        cluster_tune_rows.append(cm)
    cluster_tune_df = pd.DataFrame(cluster_tune_rows)
    best_cluster_weight = float(cluster_tune_df.sort_values("tx_reduction_pct", ascending=False).iloc[0]["temporal_weight"])

    # Full tuning sweep table
    tune_rows = []
    row_always_tune, _ = _eval_config(tune_df, SimulationConfig(policy="always_send"), "always", variable, energy_params)
    tune_rows.append(row_always_tune)
    for tau in FIXED_THRESHOLDS:
        cfg = SimulationConfig(policy="fixed_threshold", predictor="persistence", threshold=tau)
        r, _ = _eval_config(tune_df, cfg, f"{tau:.2f}", variable, energy_params)
        tune_rows.append(r)
    for tmin, tmax in ADAPTIVE_BANDS:
        cfg = SimulationConfig(
            policy="adaptive_threshold",
            predictor="persistence",
            tau_min=tmin,
            tau_max=tmax,
            vol_alpha=0.20,
            vol_scale=best_vol_scale,
        )
        r, _ = _eval_config(tune_df, cfg, f"{tmin:.2f}-{tmax:.2f}", variable, energy_params)
        tune_rows.append(r)
    pd.DataFrame(tune_rows).to_csv(results_path / "tuning_sweep.csv", index=False)

    # 2. Held-out Evaluation split (unseen later period: Mar 11 - Mar 21)
    eval_rows = []
    row_always_eval, sim_always_eval = _eval_config(
        eval_df, SimulationConfig(policy="always_send"), "always", variable, energy_params
    )
    row_always_eval["est_spatial_leach_radio_mj"] = _direct_leach_radio_mj(sim_always_eval, clusters_df)
    eval_rows.append(row_always_eval)

    sim_fixed_mid = None
    fixed_eval_sims: dict[float, dict] = {}
    for tau in FIXED_THRESHOLDS:
        cfg = SimulationConfig(policy="fixed_threshold", predictor="persistence", threshold=tau)
        r, sim_df = _eval_config(
            eval_df, cfg, f"{tau:.2f}", variable, energy_params, verify_sync=(abs(tau - 0.50) < 1e-9)
        )
        r["est_spatial_leach_radio_mj"] = _direct_leach_radio_mj(sim_df, clusters_df)
        eval_rows.append(r)
        if tau in ABLATION_THRESHOLDS:
            fixed_eval_sims[tau] = {**r, "scheme": "independent_persistence"}
        if abs(tau - 0.50) < 1e-9:
            sim_fixed_mid = sim_df

    sim_adapt_mid = None
    for tmin, tmax in ADAPTIVE_BANDS:
        cfg = SimulationConfig(
            policy="adaptive_threshold",
            predictor="persistence",
            tau_min=tmin,
            tau_max=tmax,
            vol_alpha=0.20,
            vol_scale=best_vol_scale,
        )
        is_mid = abs(tmin - 0.10) < 1e-9 and abs(tmax - 0.50) < 1e-9
        r, sim_df = _eval_config(
            eval_df, cfg, f"{tmin:.2f}-{tmax:.2f}", variable, energy_params, verify_sync=is_mid
        )
        eval_rows.append(r)
        if is_mid:
            sim_adapt_mid = sim_df

    eval_sweep_df = pd.DataFrame(eval_rows)
    eval_sweep_df.to_csv(results_path / "eval_sweep.csv", index=False)

    # 3. Predictor Complexity Ablation on Held-Out Eval (Persistence, EWMA, Linear, Rolling GM(1,1))
    ablation_rows = []
    predictors: list[PredictorKind] = ["persistence", "ewma", "linear", "gm11"]
    for pred_kind in predictors:
        for tau in ABLATION_THRESHOLDS:
            cfg = SimulationConfig(
                policy="fixed_threshold",
                predictor=pred_kind,
                threshold=tau,
                gm_window=best_gm_window,
            )
            r, sim_df = _eval_config(
                eval_df, cfg, f"{tau:.2f}", variable, energy_params, verify_sync=(pred_kind == "gm11" and abs(tau - 0.50) < 1e-9)
            )
            r["est_spatial_leach_radio_mj"] = _direct_leach_radio_mj(sim_df, clusters_df)
            r["scheme"] = f"independent_{pred_kind}"
            ablation_rows.append(r)
    ablation_df = pd.DataFrame(ablation_rows)
    ablation_df.to_csv(results_path / "predictor_ablation.csv", index=False)

    # 4. Stage 2 & 4: Fair Held-Out Clustered Comparison (Same 151,933 eval readings)
    fair_rows = [
        {**row_always_eval, "scheme": "always_send", "ch_transmitted": 0.0, "member_transmitted": 0.0},
        *ablation_rows,
    ]
    cluster_specs = [
        ("cluster_hybrid_persistence", "cluster_hybrid", "persistence"),
        ("cluster_hybrid_gm11", "cluster_hybrid", "gm11"),
        ("cluster_representative_persistence", "cluster_representative", "persistence"),
    ]
    for scheme_name, mode, ch_pred in cluster_specs:
        for tau in ABLATION_THRESHOLDS:
            ccfg = ClusterSimConfig(
                mode=mode,  # type: ignore[arg-type]
                ch_predictor=ch_pred,  # type: ignore[arg-type]
                threshold=tau,
                temporal_weight=best_cluster_weight,
                gm_window=best_gm_window,
            )
            verify = abs(tau - 0.50) < 1e-9
            csim = simulate_clustered_dataframe(
                eval_df, cluster_assignments, ccfg, value_col=variable, verify_sync=verify
            )
            cm = compute_clustered_metrics(csim, cluster_assignments, scheme_name, ch_pred, energy_params)
            cm["threshold"] = tau
            cm["param_label"] = f"{tau:.2f}"
            cm["policy"] = mode
            cm["predictor"] = ch_pred
            fair_rows.append(cm)

    fair_df = pd.DataFrame(fair_rows)
    fair_df.to_csv(results_path / "fair_apsct_comparison.csv", index=False)

    # 5. Per-mote breakdown for representative operating points (Fixed tau=0.50 vs Adaptive 0.10-0.50)
    assert sim_fixed_mid is not None and sim_adapt_mid is not None
    per_mote_fixed = summarize_by_mote(sim_fixed_mid, "fixed_threshold", "persistence", energy_params=energy_params)
    per_mote_fixed["policy"] = "fixed_threshold"
    per_mote_adapt = summarize_by_mote(sim_adapt_mid, "adaptive_threshold", "persistence", energy_params=energy_params)
    per_mote_adapt["policy"] = "adaptive_threshold"
    per_mote_df = pd.concat([per_mote_fixed, per_mote_adapt], ignore_index=True)
    per_mote_df.to_csv(results_path / "per_mote_eval.csv", index=False)

    # 6. Generate Figures
    plot_tradeoff_curves(eval_sweep_df, figures_path / "tradeoff_curves.png")
    plot_timeseries_example(
        sim_fixed_mid,
        sim_adapt_mid,
        moteid=22,
        start_ts="2004-03-14 00:00:00",
        end_ts="2004-03-16 00:00:00",
        out_path=figures_path / "timeseries_mote22.png",
    )
    plot_per_mote_comparison(per_mote_df, figures_path / "per_mote_comparison.png")
    plot_predictor_ablation(ablation_df, figures_path / "predictor_ablation.png")
    plot_energy_breakdown(eval_sweep_df, figures_path / "energy_breakdown.png")
    plot_spatial_analysis(
        clusters_df=clusters_df,
        pairs_df=spatial_stats["pairs_df"],
        dist_vs_corr=spatial_stats["distance_vs_temp_corr_pearson"],
        out_path=figures_path / "spatial_analysis.png",
    )
    plot_apsct_staged_comparison(fair_df, figures_path / "apsct_staged_comparison.png")

    summary = {
        "variable": variable,
        "best_vol_scale_from_tuning": best_vol_scale,
        "best_gm_window_from_tuning": best_gm_window,
        "best_cluster_weight_from_tuning": best_cluster_weight,
        "tune_scale_selection": tune_scale_df.to_dict(orient="records"),
        "tune_gm_selection": gm_tune_df.to_dict(orient="records"),
        "tune_cluster_weight_selection": cluster_tune_df.to_dict(orient="records"),
        "quality_report": quality_dict,
    }
    with open(results_path / "summary.json", "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2)

    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Run WSN Energy-Aware Prediction Experiments")
    parser.add_argument("--data-path", default="data/raw/data.zip")
    parser.add_argument("--variable", default="temperature", choices=["temperature", "humidity"])
    parser.add_argument("--results-dir", default="results")
    parser.add_argument("--no-cache", action="store_true")
    args = parser.parse_args()

    summary = run_all(
        data_path=args.data_path,
        variable=args.variable,
        results_dir=args.results_dir,
        use_cache=not args.no_cache,
    )
    print(
        "Completed experiments.",
        "vol_scale=", summary["best_vol_scale_from_tuning"],
        "gm_window=", summary["best_gm_window_from_tuning"],
        "cluster_w=", summary["best_cluster_weight_from_tuning"],
    )
    fair_df = pd.read_csv(Path(args.results_dir) / "fair_apsct_comparison.csv")
    at_050 = fair_df[(fair_df["threshold"] == 0.50) | (fair_df["scheme"] == "always_send")]
    cols = [
        "scheme",
        "n_transmitted",
        "tx_reduction_pct",
        "mae",
        "rmse",
        "within_0_5c_pct",
        "est_tx_comp_savings_pct",
        "est_spatial_leach_radio_mj",
    ]
    print("\nFair Held-Out Comparison at tau=0.50 C (151,933 readings):")
    print(at_050[cols].to_string(index=False, float_format=lambda x: f"{x:.3f}"))


if __name__ == "__main__":
    main()
