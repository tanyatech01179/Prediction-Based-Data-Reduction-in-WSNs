"""Stage 1: Spatial correlation analysis and tuning-split clustering for Intel Lab motes."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.cluster import AgglomerativeClustering

from src.data_loader import load_mote_locations


@dataclass
class ClusterAssignment:
    """Cluster assignment and tuning-split spatial calibration relative to cluster head."""

    moteid: int
    cluster_id: int
    cluster_head: int
    is_cluster_head: bool
    x: float
    y: float
    dist_to_ch_m: float
    corr_with_ch: float
    mean_offset_from_ch: float  # mean(T_mote - T_ch) on tuning split


def compute_spatial_statistics(
    tune_df: pd.DataFrame,
    locs_path: str | Path = "data/raw/mote_locs.txt",
    resample_rule: str = "5min",
    value_col: str = "temperature",
) -> dict:
    """Analyze spatial distances and temporal co-movement strictly on the tuning split."""
    motes = sorted(int(m) for m in tune_df["moteid"].unique())
    locs = load_mote_locations(locs_path).set_index("moteid").loc[motes]

    work = tune_df.copy()
    work["time_bin"] = work["timestamp"].dt.floor(resample_rule)
    piv = work.pivot_table(index="time_bin", columns="moteid", values=value_col, aggfunc="mean")
    piv = piv[motes]

    corr_mat = piv.corr()
    diff_corr_mat = piv.diff().corr()

    coords = locs[["x", "y"]].to_numpy(dtype=float)
    diff_coords = coords[:, None, :] - coords[None, :, :]
    dist_mat = pd.DataFrame(
        np.sqrt(np.sum(diff_coords ** 2, axis=-1)),
        index=motes,
        columns=motes,
    )

    # Compute mean offset (T_i - T_j) on overlapping bins
    n = len(motes)
    offset_mat = pd.DataFrame(np.zeros((n, n)), index=motes, columns=motes)
    pair_rows = []
    for i, m1 in enumerate(motes):
        for j, m2 in enumerate(motes):
            if i == j:
                continue
            both = piv[[m1, m2]].dropna()
            off = float((both[m1] - both[m2]).mean()) if len(both) else 0.0
            offset_mat.loc[m1, m2] = off
            if j > i:
                pair_rows.append(
                    {
                        "mote_a": m1,
                        "mote_b": m2,
                        "distance_m": float(dist_mat.loc[m1, m2]),
                        "temp_corr": float(corr_mat.loc[m1, m2]),
                        "delta_temp_corr": float(diff_corr_mat.loc[m1, m2]),
                        "mean_abs_offset_c": abs(off),
                    }
                )

    pairs_df = pd.DataFrame(pair_rows)
    dist_vs_corr = float(pairs_df["distance_m"].corr(pairs_df["temp_corr"]))
    dist_vs_dcorr = float(pairs_df["distance_m"].corr(pairs_df["delta_temp_corr"]))

    return {
        "motes": motes,
        "locations": locs,
        "pivoted_tune": piv,
        "corr_matrix": corr_mat,
        "diff_corr_matrix": diff_corr_mat,
        "distance_matrix": dist_mat,
        "offset_matrix": offset_mat,
        "pairs_df": pairs_df,
        "distance_vs_temp_corr_pearson": dist_vs_corr,
        "distance_vs_dtemp_corr_pearson": dist_vs_dcorr,
    }


def build_spatial_clusters(
    spatial_stats: dict,
    n_clusters: int = 3,
    distance_weight: float = 0.35,
) -> list[ClusterAssignment]:
    """Group motes on the tuning split using combined spatial distance + correlation dissimilarity.

    Dissimilarity between motes i and j:
        D_ij = distance_weight * (dist_ij / max_dist) + (1 - distance_weight) * (1 - corr_ij)
    Cluster head is the medoid mote minimizing average dissimilarity to its cluster members.
    """
    motes: list[int] = spatial_stats["motes"]
    dist_mat: pd.DataFrame = spatial_stats["distance_matrix"]
    corr_mat: pd.DataFrame = spatial_stats["corr_matrix"]
    offset_mat: pd.DataFrame = spatial_stats["offset_matrix"]
    locs: pd.DataFrame = spatial_stats["locations"]

    max_dist = float(dist_mat.to_numpy().max()) or 1.0
    norm_dist = dist_mat.to_numpy() / max_dist
    corr_dissim = np.clip(1.0 - corr_mat.to_numpy(), 0.0, 2.0)
    dissim = distance_weight * norm_dist + (1.0 - distance_weight) * corr_dissim
    np.fill_diagonal(dissim, 0.0)

    clustering = AgglomerativeClustering(
        n_clusters=n_clusters,
        metric="precomputed",
        linkage="average",
    )
    raw_labels = clustering.fit_predict(dissim)

    # Remap labels deterministically by smallest moteid in each cluster
    label_order = sorted(
        set(int(x) for x in raw_labels),
        key=lambda lbl: min(motes[idx] for idx, v in enumerate(raw_labels) if v == lbl),
    )
    remap = {old: new for new, old in enumerate(label_order)}
    labels = [remap[int(x)] for x in raw_labels]

    assignments: list[ClusterAssignment] = []
    for cid in sorted(set(labels)):
        member_indices = [idx for idx, v in enumerate(labels) if v == cid]
        member_motes = [motes[idx] for idx in member_indices]
        if len(member_indices) == 1:
            ch_idx = member_indices[0]
        else:
            # Medoid: lowest mean dissimilarity to all other cluster members
            ch_idx = min(
                member_indices,
                key=lambda i: sum(dissim[i, j] for j in member_indices if j != i),
            )
        ch_mote = motes[ch_idx]

        for m in member_motes:
            assignments.append(
                ClusterAssignment(
                    moteid=m,
                    cluster_id=cid,
                    cluster_head=ch_mote,
                    is_cluster_head=(m == ch_mote),
                    x=float(locs.loc[m, "x"]),
                    y=float(locs.loc[m, "y"]),
                    dist_to_ch_m=float(dist_mat.loc[m, ch_mote]),
                    corr_with_ch=float(corr_mat.loc[m, ch_mote]),
                    mean_offset_from_ch=float(offset_mat.loc[m, ch_mote]),
                )
            )

    assignments.sort(key=lambda a: (a.cluster_id, not a.is_cluster_head, a.moteid))
    return assignments


def save_spatial_artifacts(
    spatial_stats: dict,
    assignments: list[ClusterAssignment],
    results_dir: str | Path = "results",
) -> pd.DataFrame:
    """Persist spatial pair metrics, correlation matrix, and cluster assignments."""
    out = Path(results_dir)
    out.mkdir(parents=True, exist_ok=True)

    spatial_stats["pairs_df"].to_csv(out / "spatial_pairs_tune.csv", index=False)
    spatial_stats["corr_matrix"].to_csv(out / "spatial_corr_matrix_tune.csv")
    spatial_stats["distance_matrix"].to_csv(out / "spatial_distance_matrix_tune.csv")

    assign_df = pd.DataFrame([asdict(a) for a in assignments])
    assign_df.to_csv(out / "spatial_clusters.csv", index=False)

    summary = {
        "distance_vs_temp_corr_pearson": spatial_stats["distance_vs_temp_corr_pearson"],
        "distance_vs_dtemp_corr_pearson": spatial_stats["distance_vs_dtemp_corr_pearson"],
        "n_clusters": int(assign_df["cluster_id"].nunique()),
        "clusters": assign_df.to_dict(orient="records"),
    }
    with open(out / "spatial_summary.json", "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2)
    return assign_df
