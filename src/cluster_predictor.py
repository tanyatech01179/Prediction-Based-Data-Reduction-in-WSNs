"""Stage 2: Causal cluster-based spatial-temporal prediction and aggregation simulator."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
import pandas as pd

from src.metrics import EnergyModelParams, compute_metrics
from src.predictors import PredictorKind, SharedPredictor
from src.spatial_analysis import ClusterAssignment

ClusterMode = Literal["cluster_representative", "cluster_hybrid"]


@dataclass
class ClusterSimConfig:
    """Configuration for cluster-based WSN prediction."""

    mode: ClusterMode = "cluster_hybrid"
    ch_predictor: PredictorKind = "persistence"
    threshold: float = 0.50
    temporal_weight: float = 0.50  # Used by cluster_hybrid when CH updated since member's last step
    gm_window: int = 4
    ewma_alpha: float = 0.70
    linear_window: int = 5


def simulate_clustered_dataframe(
    df: pd.DataFrame,
    assignments: list[ClusterAssignment],
    config: ClusterSimConfig,
    value_col: str = "temperature",
    verify_sync: bool = False,
) -> pd.DataFrame:
    """Run strictly chronological, causal cluster-based prediction across all motes.

    Both cluster heads (CHs), member nodes, and the sink stay strictly synchronized using
    only transmitted packets and reconstructed predictions.
    """
    assign_map = {a.moteid: a for a in assignments}
    motes_in_df = set(int(m) for m in df["moteid"].unique())
    missing = motes_in_df - set(assign_map.keys())
    if missing:
        raise ValueError(f"Motes missing from cluster assignments: {sorted(missing)}")

    # Sort all readings globally in strict chronological order so CH->member information is causal.
    ordered = df.sort_values(["timestamp", "moteid", "epoch"], kind="mergesort").reset_index(drop=True)
    n = len(ordered)

    # Per-cluster-head predictor (shared identically by CH and Sink)
    ch_ids = sorted({a.cluster_head for a in assignments})
    ch_sensor_pred: dict[int, SharedPredictor] = {}
    ch_sink_pred: dict[int, SharedPredictor] = {}
    ch_latest_recon: dict[int, float | None] = {ch: None for ch in ch_ids}
    ch_update_seq: dict[int, int] = {ch: 0 for ch in ch_ids}

    for ch in ch_ids:
        ch_sensor_pred[ch] = SharedPredictor(
            kind=config.ch_predictor,
            ewma_alpha=config.ewma_alpha,
            linear_window=config.linear_window,
            gm_window=config.gm_window,
        )
        ch_sink_pred[ch] = SharedPredictor(
            kind=config.ch_predictor,
            ewma_alpha=config.ewma_alpha,
            linear_window=config.linear_window,
            gm_window=config.gm_window,
        )

    # Per-member synchronized state (last reconstructed value and last CH update seq seen)
    member_sensor_last: dict[int, float | None] = {m: None for m in assign_map}
    member_sink_last: dict[int, float | None] = {m: None for m in assign_map}
    member_last_ch_seq: dict[int, int] = {m: 0 for m in assign_map}

    mote_arr = ordered["moteid"].to_numpy(dtype=int)
    val_arr = ordered[value_col].to_numpy(dtype=float)

    predicted = np.zeros(n, dtype=float)
    reconstructed = np.zeros(n, dtype=float)
    transmitted = np.zeros(n, dtype=bool)
    is_ch_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        m = int(mote_arr[i])
        actual = float(val_arr[i])
        info = assign_map[m]
        ch = info.cluster_head

        if info.is_cluster_head:
            is_ch_arr[i] = True
            pred = ch_sensor_pred[ch].predict()
            if pred is None:
                tx = True
                pred_out = actual
                recon = actual
            else:
                tx = abs(actual - pred) > config.threshold
                pred_out = pred
                recon = actual if tx else pred

            ch_sensor_pred[ch].update(recon)

            # Sink side for CH
            sink_pred = ch_sink_pred[ch].predict()
            sink_recon = actual if tx else float(sink_pred)  # type: ignore[arg-type]
            ch_sink_pred[ch].update(sink_recon)

            if verify_sync:
                if abs(recon - sink_recon) > 1e-12:
                    raise AssertionError(f"CH {ch} desync at step {i}")
                if ch_sensor_pred[ch].state_snapshot() != ch_sink_pred[ch].state_snapshot():
                    raise AssertionError(f"CH {ch} state desync at step {i}")

            ch_latest_recon[ch] = sink_recon
            if tx:
                ch_update_seq[ch] += 1

            predicted[i] = pred_out
            reconstructed[i] = sink_recon
            transmitted[i] = tx
        else:
            is_ch_arr[i] = False
            ch_val = ch_latest_recon[ch]
            last_m_sensor = member_sensor_last[m]
            last_m_sink = member_sink_last[m]

            if verify_sync and last_m_sensor != last_m_sink:
                raise AssertionError(f"Member {m} desync at step {i}: {last_m_sensor} vs {last_m_sink}")

            if ch_val is None:
                # Cluster head hasn't reported yet; fall back to member temporal persistence
                pred = last_m_sensor
            else:
                spatial_est = ch_val + info.mean_offset_from_ch
                if config.mode == "cluster_representative" or last_m_sensor is None:
                    pred = spatial_est
                else:
                    # Hybrid: blend member's own reconstructed state with fresh CH spatial estimate
                    if ch_update_seq[ch] > member_last_ch_seq[m]:
                        w = config.temporal_weight
                        pred = w * last_m_sensor + (1.0 - w) * spatial_est
                    else:
                        pred = last_m_sensor

            if pred is None:
                tx = True
                pred_out = actual
                recon = actual
            else:
                tx = abs(actual - pred) > config.threshold
                pred_out = pred
                recon = actual if tx else pred

            # Sink reconstructs identically
            if pred is None:
                sink_recon = actual
            else:
                sink_recon = actual if tx else pred

            member_sensor_last[m] = recon
            member_sink_last[m] = sink_recon
            member_last_ch_seq[m] = ch_update_seq[ch]

            predicted[i] = pred_out
            reconstructed[i] = sink_recon
            transmitted[i] = tx

    out = ordered.copy()
    out["actual"] = val_arr
    out["predicted"] = predicted
    out["reconstructed"] = reconstructed
    out["transmitted"] = transmitted
    out["abs_error"] = np.abs(val_arr - reconstructed)
    out["is_cluster_head"] = is_ch_arr
    return out


def compute_clustered_metrics(
    sim_df: pd.DataFrame,
    assignments: list[ClusterAssignment],
    policy_label: str,
    ch_predictor: str,
    energy_params: EnergyModelParams | None = None,
    sink_xy: tuple[float, float] = (20.5, 15.5),
) -> dict[str, float]:
    """Compute fair comparison metrics plus cluster breakdown and distance-aware radio estimate."""
    base = compute_metrics(
        actual=sim_df["actual"].to_numpy(),
        reconstructed=sim_df["reconstructed"].to_numpy(),
        transmitted=sim_df["transmitted"].to_numpy(),
        policy="fixed_threshold",
        predictor=ch_predictor,
        energy_params=energy_params,
    )
    ch_mask = sim_df["is_cluster_head"].to_numpy(dtype=bool)
    tx_mask = sim_df["transmitted"].to_numpy(dtype=bool)
    ch_tx = int((ch_mask & tx_mask).sum())
    member_tx = int((~ch_mask & tx_mask).sum())

    # Optional distance-aware first-order radio energy estimate (Heinzelman LEACH parameters):
    # E_tx(k, d) = E_elec * k + eps_fs * k * d^2, with k=256 bits, E_elec=50 nJ/bit, eps_fs=10 pJ/bit/m^2
    k_bits = 256.0
    e_elec = 50e-9
    eps_fs = 10e-12
    assign_map = {a.moteid: a for a in assignments}

    tx_rows = sim_df[sim_df["transmitted"]]
    spatial_radio_j = 0.0
    for moteid, cnt in tx_rows["moteid"].value_counts().items():
        info = assign_map[int(moteid)]
        if info.is_cluster_head:
            d = float(np.hypot(info.x - sink_xy[0], info.y - sink_xy[1]))
        else:
            d = info.dist_to_ch_m
        pkt_j = (e_elec * k_bits) + (eps_fs * k_bits * (d ** 2))
        spatial_radio_j += int(cnt) * pkt_j

    base["ch_transmitted"] = float(ch_tx)
    base["member_transmitted"] = float(member_tx)
    base["est_spatial_leach_radio_mj"] = spatial_radio_j * 1000.0
    base["scheme"] = policy_label
    return base
