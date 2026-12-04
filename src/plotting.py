"""Publication-style Matplotlib plots for WSN prediction experiments."""

from __future__ import annotations

from pathlib import Path

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

plt.rcParams.update(
    {
        "figure.dpi": 150,
        "savefig.dpi": 200,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.28,
        "font.size": 10,
    }
)


def plot_tradeoff_curves(
    eval_sweep_df: pd.DataFrame,
    out_path: str | Path,
    tolerance_col: str = "within_0_5c_pct",
) -> None:
    """Plot zoomed (80%-100% savings) tradeoff curves for RMSE and ±0.5 °C compliance."""
    fig, axes = plt.subplots(1, 2, figsize=(12.6, 5.0))

    fixed = eval_sweep_df[eval_sweep_df["policy"] == "fixed_threshold"].sort_values("threshold")
    adapt = eval_sweep_df[eval_sweep_df["policy"] == "adaptive_threshold"].sort_values("tau_max")

    # Panel A: Transmission Reduction vs RMSE
    ax = axes[0]
    ax.plot(
        fixed["tx_reduction_pct"],
        fixed["rmse"],
        marker="o",
        linewidth=2.1,
        color="#1f77b4",
        label="Fixed-Threshold (Persistence)",
    )
    fixed_offsets = {
        "0.05": (6, 2),
        "0.10": (6, -3),
        "0.25": (7, -6),
        "0.50": (7, -4),
        "0.75": (6, -3),
        "1.00": (-38, 6),
    }
    for _, row in fixed.iterrows():
        lbl = str(row["param_label"])
        if lbl in fixed_offsets:
            dx, dy = fixed_offsets[lbl]
            ax.annotate(
                f"τ={lbl}",
                (row["tx_reduction_pct"], row["rmse"]),
                textcoords="offset points",
                xytext=(dx, dy),
                fontsize=8,
                color="#1f77b4",
            )

    ax.plot(
        adapt["tx_reduction_pct"],
        adapt["rmse"],
        marker="s",
        linewidth=2.0,
        linestyle="--",
        color="#d95f02",
        label="Adaptive-Threshold (Persistence)",
    )
    adapt_offsets = {
        "0.05-0.25": (-55, 6),
        "0.10-0.35": (-58, 4),
        "0.10-0.50": (-58, 4),
        "0.15-0.65": (-58, 4),
        "0.20-0.80": (-58, 4),
        "0.25-1.00": (-58, -10),
    }
    for _, row in adapt.iterrows():
        lbl = str(row["param_label"])
        dx, dy = adapt_offsets.get(lbl, (-52, 5))
        ax.annotate(
            lbl,
            (row["tx_reduction_pct"], row["rmse"]),
            textcoords="offset points",
            xytext=(dx, dy),
            fontsize=7.8,
            color="#b24700",
        )

    ax.set_xlim(80.0, 100.3)
    ax.set_ylim(0.0, 0.57)
    ax.set_xlabel("Transmission Reduction (%)")
    ax.set_ylabel("Reconstruction RMSE (°C)")
    ax.set_title("Communication vs. Error Tradeoff (Held-Out Eval)\n[Baseline Send-All: 0% reduction, RMSE = 0.000 °C]")
    ax.legend(loc="upper left", frameon=True, fontsize=8.5)

    # Panel B: Transmission Reduction vs % within 0.5 C
    ax2 = axes[1]
    ax2.plot(
        fixed["tx_reduction_pct"],
        fixed[tolerance_col],
        marker="o",
        linewidth=2.1,
        color="#1f77b4",
        label="Fixed-Threshold",
    )
    ax2.plot(
        adapt["tx_reduction_pct"],
        adapt[tolerance_col],
        marker="s",
        linewidth=2.0,
        linestyle="--",
        color="#d95f02",
        label="Adaptive-Threshold",
    )
    ax2.axhline(95.0, color="#666666", linestyle=":", linewidth=1.0, label="95% Compliance Reference")

    ax2.set_xlim(80.0, 100.3)
    ax2.set_ylim(55.0, 102.0)
    ax2.set_xlabel("Transmission Reduction (%)")
    ax2.set_ylabel("Readings Within ±0.5 °C (%)")
    ax2.set_title("Error-Limit Compliance vs. Savings (Held-Out Eval)\n[Baseline Send-All: 0% reduction, 100% within ±0.5 °C]")
    ax2.legend(loc="lower left", frameon=True, fontsize=8.5)

    fig.tight_layout()
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_timeseries_example(
    sim_fixed: pd.DataFrame,
    sim_adapt: pd.DataFrame,
    moteid: int,
    start_ts: str,
    end_ts: str,
    out_path: str | Path,
) -> None:
    """Plot actual vs. sink-reconstructed temperature, transmission ticks, and adaptive threshold."""
    f = sim_fixed[
        (sim_fixed["moteid"] == moteid)
        & (sim_fixed["timestamp"] >= pd.Timestamp(start_ts))
        & (sim_fixed["timestamp"] < pd.Timestamp(end_ts))
    ].copy()
    a = sim_adapt[
        (sim_adapt["moteid"] == moteid)
        & (sim_adapt["timestamp"] >= pd.Timestamp(start_ts))
        & (sim_adapt["timestamp"] < pd.Timestamp(end_ts))
    ].copy()

    fig, axes = plt.subplots(3, 1, figsize=(12, 8.2), sharex=True, gridspec_kw={"height_ratios": [2.2, 1.3, 1.1]})

    ax = axes[0]
    ax.plot(f["timestamp"], f["actual"], color="#222222", linewidth=1.4, label="Actual Sensor Temp")
    ax.plot(f["timestamp"], f["reconstructed"], color="#1f77b4", linewidth=1.1, alpha=0.9, label="Sink Recon (Fixed τ=0.50 °C)")
    ax.plot(a["timestamp"], a["reconstructed"], color="#d95f02", linewidth=1.1, linestyle="--", alpha=0.9, label="Sink Recon (Adaptive 0.10–0.50 °C)")
    tx_a = a[a["transmitted"]]
    ax.scatter(tx_a["timestamp"], tx_a["actual"], color="#d95f02", s=18, zorder=5, label=f"Adaptive TX ({len(tx_a)}/{len(a)})")
    ax.set_ylabel("Temperature (°C)")
    ax.set_title(f"Mote {moteid} Held-Out Window ({start_ts} to {end_ts}): Reconstruction & Transmissions")
    ax.legend(ncol=2, fontsize=8.5, frameon=True)

    ax2 = axes[1]
    ax2.plot(f["timestamp"], f["abs_error"], color="#1f77b4", linewidth=1.0, alpha=0.85, label="Fixed |Error|")
    ax2.plot(a["timestamp"], a["abs_error"], color="#d95f02", linewidth=1.0, alpha=0.85, label="Adaptive |Error|")
    ax2.axhline(0.5, color="#666666", linestyle=":", linewidth=1.0, label="±0.5 °C Target Limit")
    ax2.set_ylabel("Abs Error (°C)")
    ax2.legend(ncol=3, fontsize=8.5, frameon=True)

    ax3 = axes[2]
    ax3.plot(a["timestamp"], a["threshold"], color="#7570b3", linewidth=1.3, label="Adaptive Threshold τ_t")
    ax3.plot(f["timestamp"], f["threshold"], color="#1f77b4", linestyle=":", linewidth=1.2, label="Fixed Threshold τ=0.50 °C")
    ax3.set_ylabel("Threshold (°C)")
    ax3.set_xlabel("Timestamp")
    ax3.legend(ncol=2, fontsize=8.5, frameon=True)
    ax3.xaxis.set_major_formatter(mdates.DateFormatter("%m-%d %H:%M"))

    fig.autofmt_xdate(rotation=20)
    fig.tight_layout()
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_per_mote_comparison(
    per_mote_df: pd.DataFrame,
    out_path: str | Path,
) -> None:
    """Bar chart comparing per-mote transmission reduction and RMSE for Fixed vs Adaptive."""
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.7))
    motes = sorted(per_mote_df["moteid"].unique())
    x = np.arange(len(motes))
    width = 0.36

    fixed = per_mote_df[per_mote_df["policy"] == "fixed_threshold"].set_index("moteid").loc[motes]
    adapt = per_mote_df[per_mote_df["policy"] == "adaptive_threshold"].set_index("moteid").loc[motes]

    axes[0].bar(x - width / 2, fixed["tx_reduction_pct"], width, color="#1f77b4", label="Fixed (τ=0.50 °C)")
    axes[0].bar(x + width / 2, adapt["tx_reduction_pct"], width, color="#d95f02", label="Adaptive (0.10–0.50 °C)")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels([f"M{m}" for m in motes])
    axes[0].set_ylim(90.0, 100.5)
    axes[0].set_ylabel("Transmission Reduction (%)")
    axes[0].set_title("Per-Mote Transmission Reduction (Held-Out Eval)")
    axes[0].legend(loc="lower left", frameon=True, fontsize=8.5)

    axes[1].bar(x - width / 2, fixed["rmse"], width, color="#1f77b4", label="Fixed (τ=0.50 °C)")
    axes[1].bar(x + width / 2, adapt["rmse"], width, color="#d95f02", label="Adaptive (0.10–0.50 °C)")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels([f"M{m}" for m in motes])
    axes[1].set_ylim(0.0, 0.31)
    axes[1].set_ylabel("Reconstruction RMSE (°C)")
    axes[1].set_title("Per-Mote Reconstruction RMSE (Held-Out Eval)")
    axes[1].legend(loc="lower left", frameon=True, fontsize=8.5)

    fig.tight_layout()
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_predictor_ablation(ablation_df: pd.DataFrame, out_path: str | Path) -> None:
    """Plot base predictor comparison (Persistence vs EWMA vs Linear) sorted by threshold."""
    fig, ax = plt.subplots(figsize=(7.8, 4.7))
    styles = {
        "persistence": ("#1f77b4", "o", "-"),
        "ewma": ("#2ca02c", "^", "--"),
        "linear": ("#9467bd", "D", "-."),
        "gm11": ("#e377c2", "P", ":"),
    }
    for pred_name, grp in ablation_df.groupby("predictor"):
        g = grp.sort_values("threshold")
        color, marker, ls = styles.get(pred_name, ("#333333", "o", "-"))
        ax.plot(
            g["tx_reduction_pct"],
            g["rmse"],
            color=color,
            marker=marker,
            linestyle=ls,
            linewidth=1.9,
            label=f"Fixed-Threshold ({pred_name})",
        )
        # Annotate end points tau=0.10 and tau=1.00
        first = g.iloc[0]
        last = g.iloc[-1]
        ax.annotate(f"τ={first['param_label']}", (first["tx_reduction_pct"], first["rmse"]), textcoords="offset points", xytext=(4, -10), fontsize=7.5, color=color)
        ax.annotate(f"τ={last['param_label']}", (last["tx_reduction_pct"], last["rmse"]), textcoords="offset points", xytext=(-32, 6), fontsize=7.5, color=color)

    ax.set_xlim(65.0, 100.3)
    ax.set_ylim(0.0, 0.64)
    ax.set_xlabel("Transmission Reduction (%)")
    ax.set_ylabel("Reconstruction RMSE (°C)")
    ax.set_title("Predictor Complexity Ablation on Held-Out Eval (τ ∈ [0.10, 1.00] °C)")
    ax.legend(loc="upper left", frameon=True)
    fig.tight_layout()
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_energy_breakdown(eval_sweep_df: pd.DataFrame, out_path: str | Path) -> None:
    """Plot estimated communication vs computation energy across policies."""
    always = eval_sweep_df[eval_sweep_df["policy"] == "always_send"].iloc[0]
    fixed_mid = eval_sweep_df[
        (eval_sweep_df["policy"] == "fixed_threshold") & (eval_sweep_df["param_label"] == "0.50")
    ].iloc[0]
    adapt_mid = eval_sweep_df[
        (eval_sweep_df["policy"] == "adaptive_threshold") & (eval_sweep_df["param_label"] == "0.10-0.50")
    ].iloc[0]

    rows = [
        ("Always Send\n(Baseline)", always),
        ("Fixed\n(τ=0.50 °C)", fixed_mid),
        ("Adaptive\n(0.10–0.50 °C)", adapt_mid),
    ]
    labels = [r[0] for r in rows]
    tx_j = [r[1]["est_tx_energy_mj"] / 1000.0 for r in rows]
    comp_j = [r[1]["est_comp_energy_mj"] / 1000.0 for r in rows]

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.5))
    x = np.arange(len(labels))

    # Left: Full scale vs Always Send
    axes[0].bar(x, tx_j, width=0.48, color="#1f77b4", label="Radio TX Energy (J)")
    axes[0].bar(x, comp_j, width=0.48, bottom=tx_j, color="#ff7f0e", label="Predictor Compute Energy (J)")
    for idx, (t_val, c_val, (_, row)) in enumerate(zip(tx_j, comp_j, rows)):
        tot = t_val + c_val
        note = "Baseline" if idx == 0 else f"-{row['est_tx_comp_savings_pct']:.1f}%"
        axes[0].text(idx, tot + 1.8, f"{tot:.2f} J\n({note})", ha="center", va="bottom", fontsize=8.5)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(labels)
    axes[0].set_ylabel("Estimated Total TX + Compute Energy (J)")
    axes[0].set_title("Total Energy vs. Always-Send Baseline")
    axes[0].set_ylim(0, max(tx_j) * 1.18)
    axes[0].legend(frameon=True, fontsize=8.5)

    # Right: Zoomed comparison of Fixed vs Adaptive showing compute overhead
    x2 = np.arange(2)
    axes[1].bar(x2, tx_j[1:], width=0.42, color="#1f77b4", label="Radio TX Energy (J)")
    axes[1].bar(x2, comp_j[1:], width=0.42, bottom=tx_j[1:], color="#ff7f0e", label="Predictor Compute Energy (J)")
    for idx, (t_val, c_val) in enumerate(zip(tx_j[1:], comp_j[1:])):
        tot = t_val + c_val
        axes[1].text(idx, tot + 0.08, f"TX: {t_val:.2f} J\nComp: {c_val:.3f} J", ha="center", va="bottom", fontsize=8.5)
    axes[1].set_xticks(x2)
    axes[1].set_xticklabels(labels[1:])
    axes[1].set_ylabel("Estimated Energy (J)")
    axes[1].set_title("Zoomed: Fixed vs. Adaptive (TX + Compute Overhead)")
    axes[1].set_ylim(0, max(tx_j[1:]) * 1.28)
    axes[1].legend(loc="upper left", frameon=True, fontsize=8.5)

    fig.suptitle("Model-Based Energy Estimate Across 8 Motes (Held-Out Eval: 151,933 Readings)", y=1.02)
    fig.tight_layout()
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_spatial_analysis(
    clusters_df: pd.DataFrame,
    pairs_df: pd.DataFrame,
    dist_vs_corr: float,
    out_path: str | Path,
) -> None:
    """Plot (A) 2D lab floorplan with discovered clusters and CHs, and (B) Distance vs. Correlation."""
    fig, axes = plt.subplots(1, 2, figsize=(12.6, 4.9))
    palette = {0: "#1f77b4", 1: "#2ca02c", 2: "#d95f02"}

    # Panel A: Spatial layout and cluster links
    ax = axes[0]
    chs = clusters_df[clusters_df["is_cluster_head"]].set_index("cluster_id")
    for cid, grp in clusters_df.groupby("cluster_id"):
        color = palette.get(int(cid), "#555555")
        ch_row = chs.loc[cid]
        for _, row in grp.iterrows():
            if not row["is_cluster_head"]:
                ax.plot(
                    [row["x"], ch_row["x"]],
                    [row["y"], ch_row["y"]],
                    linestyle="--",
                    linewidth=1.2,
                    color=color,
                    alpha=0.65,
                )
        members = grp[~grp["is_cluster_head"]]
        if not members.empty:
            ax.scatter(
                members["x"],
                members["y"],
                color=color,
                s=85,
                edgecolors="white",
                linewidth=0.8,
                zorder=4,
                label=f"Cluster {cid} Members",
            )
        ax.scatter(
            [ch_row["x"]],
            [ch_row["y"]],
            color=color,
            marker="*",
            s=230,
            edgecolors="#111111",
            linewidth=0.8,
            zorder=5,
            label=f"Cluster {cid} Head (M{int(ch_row['moteid'])})",
        )

    for _, row in clusters_df.iterrows():
        ax.annotate(
            f"M{int(row['moteid'])}",
            (row["x"], row["y"]),
            textcoords="offset points",
            xytext=(6, 5),
            fontsize=8.5,
            fontweight="bold" if row["is_cluster_head"] else "normal",
        )

    ax.set_xlim(-2.0, 44.0)
    ax.set_ylim(0.0, 34.0)
    ax.set_xlabel("Lab X Coordinate (m)")
    ax.set_ylabel("Lab Y Coordinate (m)")
    ax.set_title("Tuning-Split Spatial Clusters & Cluster Heads\n(Intel Berkeley Lab Floorplan)")
    ax.legend(loc="lower left", fontsize=7.8, frameon=True, ncol=2)

    # Panel B: Pairwise Distance vs Temperature Correlation
    ax2 = axes[1]
    ax2.scatter(pairs_df["distance_m"], pairs_df["temp_corr"], color="#1f77b4", s=55, alpha=0.85, label="Temp Level Corr (r)")
    ax2.scatter(
        pairs_df["distance_m"],
        pairs_df["delta_temp_corr"],
        color="#d95f02",
        marker="^",
        s=55,
        alpha=0.85,
        label="Temp Change Corr (ΔT r)",
    )
    # Linear fit line on temp_corr
    z = np.polyfit(pairs_df["distance_m"], pairs_df["temp_corr"], 1)
    xs = np.linspace(pairs_df["distance_m"].min(), pairs_df["distance_m"].max(), 50)
    ax2.plot(xs, np.polyval(z, xs), color="#1f77b4", linestyle=":", linewidth=1.4)

    ax2.set_xlabel("Euclidean Distance Between Motes (m)")
    ax2.set_ylabel("Pearson Correlation (Tuning Split)")
    ax2.set_title(f"Spatial Correlation Decay vs. Distance\n(Pearson r = {dist_vs_corr:.3f} across 28 mote pairs)")
    ax2.set_ylim(0.35, 1.03)
    ax2.legend(loc="lower left", frameon=True, fontsize=8.5)

    fig.tight_layout()
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_apsct_staged_comparison(
    fair_df: pd.DataFrame,
    out_path: str | Path,
) -> None:
    """Plot fair held-out comparison of Independent (Persistence/EWMA/Linear/GM11) vs Clustered schemes."""
    fig, axes = plt.subplots(1, 2, figsize=(13.2, 5.2))

    # Panel A: Pareto curve (TX Reduction vs RMSE) across thresholds
    ax = axes[0]
    styles = {
        "independent_persistence": ("#1f77b4", "o", "-", "Independent (Persistence)"),
        "independent_ewma": ("#2ca02c", "^", "--", "Independent (EWMA)"),
        "independent_linear": ("#9467bd", "D", "-.", "Independent (Linear 5-pt)"),
        "independent_gm11": ("#e377c2", "P", ":", "Independent (GM(1,1) w=6)"),
        "cluster_hybrid_persistence": ("#d95f02", "s", "-", "Cluster Hybrid (Persistence CH)"),
        "cluster_hybrid_gm11": ("#8c564b", "X", "--", "Cluster Hybrid (GM(1,1) CH)"),
        "cluster_representative_persistence": ("#7f7f7f", "v", ":", "Cluster Representative Only"),
    }
    for scheme, grp in fair_df.groupby("scheme"):
        if scheme == "always_send":
            continue
        g = grp.sort_values("threshold")
        color, marker, ls, label = styles.get(scheme, ("#333333", "o", "-", scheme))
        ax.plot(
            g["tx_reduction_pct"],
            g["rmse"],
            color=color,
            marker=marker,
            linestyle=ls,
            linewidth=1.9,
            markersize=6,
            label=label,
        )

    ax.set_xlim(50.0, 100.3)
    ax.set_ylim(0.0, 0.62)
    ax.set_xlabel("Transmission Reduction (%)")
    ax.set_ylabel("Reconstruction RMSE (°C)")
    ax.set_title("Fair Held-Out Comparison Across Thresholds (τ ∈ [0.10, 1.00] °C)\n[Same 151,933 Readings, 8 Motes, Mar 11–21]")
    ax.legend(loc="upper left", fontsize=8.0, frameon=True)

    # Panel B: Direct comparison at fixed threshold tau = 0.50 C (TX sent vs RMSE)
    ax2 = axes[1]
    at_050 = fair_df[(fair_df["threshold"] == 0.50)].copy()
    order = [
        "independent_persistence",
        "cluster_hybrid_persistence",
        "independent_ewma",
        "independent_gm11",
        "cluster_hybrid_gm11",
        "independent_linear",
        "cluster_representative_persistence",
    ]
    short_names = {
        "independent_persistence": "Indep.\nPersist.",
        "cluster_hybrid_persistence": "Cluster\nHybrid (P)",
        "independent_ewma": "Indep.\nEWMA",
        "independent_gm11": "Indep.\nGM(1,1)",
        "cluster_hybrid_gm11": "Cluster\nHybrid (GM)",
        "independent_linear": "Indep.\nLinear",
        "cluster_representative_persistence": "Cluster\nRep. Only",
    }
    at_050 = at_050.set_index("scheme").loc[[s for s in order if s in at_050["scheme"].values]].reset_index()
    x = np.arange(len(at_050))
    tx_k = at_050["n_transmitted"] / 1000.0
    bars = ax2.bar(x, tx_k, width=0.55, color=[styles[s][0] for s in at_050["scheme"]], alpha=0.88)

    for idx, row in at_050.iterrows():
        ax2.text(
            idx,
            row["n_transmitted"] / 1000.0 + 1.1,
            f"{int(row['n_transmitted']):,}\n({row['rmse']:.3f}°C)",
            ha="center",
            va="bottom",
            fontsize=7.6,
        )

    ax2.set_xticks(x)
    ax2.set_xticklabels([short_names[s] for s in at_050["scheme"]], fontsize=8.3)
    ax2.set_ylabel("Total Transmissions Sent (thousands)")
    ax2.set_ylim(0, max(tx_k) * 1.22)
    ax2.set_title("Head-to-Head at τ = 0.50 °C (Packets Sent & RMSE)\n[Always-Send Baseline = 151,933 packets]")

    fig.tight_layout()
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)

