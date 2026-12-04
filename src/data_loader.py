"""Data loading, quality auditing, cleaning, and chronological splitting for Intel Lab data."""

from __future__ import annotations

import zipfile
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd

RAW_COLUMNS = [
    "date",
    "time",
    "epoch",
    "moteid",
    "temperature",
    "humidity",
    "light",
    "voltage",
]

# Eight spatially distributed motes with dense, continuous coverage from Feb 28 to Mar 21, 2004.
DEFAULT_MOTES: list[int] = [3, 22, 41, 44, 47, 48, 49, 51]

DEFAULT_TUNE_START = "2004-02-28"
DEFAULT_SPLIT_DATE = "2004-03-11"
DEFAULT_EVAL_END = "2004-03-22"

PHYSICAL_BOUNDS: dict[str, tuple[float, float]] = {
    "temperature": (10.0, 45.0),  # Indoor lab deg C; removes -38.4C / 122.15C thermistor faults
    "humidity": (0.0, 100.0),
    "light": (0.0, 200000.0),
}


@dataclass
class DataQualityReport:
    """Summary of raw data audit and cleaning decisions."""

    raw_rows_total: int
    raw_null_moteid: int
    raw_null_target: int
    raw_invalid_moteid_rows: int
    selected_motes: list[int]
    window_start: str
    window_end: str
    selected_rows_before_cleaning: int
    dropped_bad_timestamp: int
    dropped_missing_target: int
    dropped_out_of_range: int
    dropped_duplicate_timestamp: int
    clean_rows_total: int
    tune_rows: int
    eval_rows: int
    median_sampling_interval_sec: float
    p95_sampling_interval_sec: float
    max_sampling_gap_sec: float

    def to_dict(self) -> dict:
        return asdict(self)


def load_mote_locations(path: str | Path = "data/raw/mote_locs.txt") -> pd.DataFrame:
    """Load 2D lab coordinates (meters) for motes 1..54."""
    return pd.read_csv(path, sep=r"\s+", names=["moteid", "x", "y"])


def load_raw_dataframe(data_path: str | Path = "data/raw/data.zip") -> pd.DataFrame:
    """Load raw Intel Berkeley Lab readings from .zip, .gz, or .txt."""
    path = Path(data_path)
    if not path.exists():
        raise FileNotFoundError(f"Dataset not found at {path}")

    if path.suffix == ".zip":
        with zipfile.ZipFile(path) as zf:
            names = [n for n in zf.namelist() if n.endswith(".txt")]
            if not names:
                raise ValueError(f"No .txt file found inside {path}")
            with zf.open(names[0]) as fh:
                return pd.read_csv(fh, sep=r"\s+", names=RAW_COLUMNS, on_bad_lines="skip")

    return pd.read_csv(path, sep=r"\s+", names=RAW_COLUMNS, on_bad_lines="skip")


def prepare_dataset(
    data_path: str | Path = "data/raw/data.zip",
    motes: Iterable[int] = DEFAULT_MOTES,
    variable: str = "temperature",
    start_date: str = DEFAULT_TUNE_START,
    end_date: str = DEFAULT_EVAL_END,
    split_date: str = DEFAULT_SPLIT_DATE,
    valid_range: tuple[float, float] | None = None,
) -> tuple[pd.DataFrame, DataQualityReport]:
    """Load, audit, filter, clean, and chronologically sort readings for selected motes.

    Note: Missing timestamps / dropped epochs are intentionally NOT interpolated or forward-filled,
    because synthetic constant readings would artificially inflate transmission reduction.
    """
    if variable not in {"temperature", "humidity", "light", "voltage"}:
        raise ValueError(f"Unsupported variable: {variable}")

    bounds = valid_range if valid_range is not None else PHYSICAL_BOUNDS.get(variable)
    selected_motes = sorted(int(m) for m in motes)

    raw_df = load_raw_dataframe(data_path)
    raw_rows_total = len(raw_df)
    raw_null_moteid = int(raw_df["moteid"].isna().sum())
    raw_null_target = int(raw_df[variable].isna().sum())
    valid_mote_mask = raw_df["moteid"].notna() & raw_df["moteid"].between(1, 54)
    raw_invalid_moteid_rows = int((~valid_mote_mask).sum())

    sub = raw_df[raw_df["moteid"].isin(selected_motes)].copy()
    sub["moteid"] = sub["moteid"].astype(int)
    sub["timestamp"] = pd.to_datetime(
        sub["date"].astype(str) + " " + sub["time"].astype(str),
        format="mixed",
        errors="coerce",
    )

    bad_ts_mask = sub["timestamp"].isna()
    sub = sub[~bad_ts_mask].copy()

    # Restrict to the study window before counting cleaning drops inside the window.
    start_ts = pd.Timestamp(start_date)
    end_ts = pd.Timestamp(end_date)
    sub = sub[(sub["timestamp"] >= start_ts) & (sub["timestamp"] < end_ts)].copy()
    selected_before_cleaning = len(sub)

    missing_target_mask = sub[variable].isna()
    dropped_missing_target = int(missing_target_mask.sum())
    sub = sub[~missing_target_mask].copy()

    if bounds is not None:
        lo, hi = bounds
        in_range_mask = sub[variable].between(lo, hi)
        dropped_out_of_range = int((~in_range_mask).sum())
        sub = sub[in_range_mask].copy()
    else:
        dropped_out_of_range = 0

    # Strict chronological ordering per mote; deduplicate identical (moteid, timestamp).
    sub = sub.sort_values(["moteid", "timestamp", "epoch"], kind="mergesort").reset_index(drop=True)
    before_dedup = len(sub)
    sub = sub.drop_duplicates(subset=["moteid", "timestamp"], keep="first").reset_index(drop=True)
    dropped_duplicate_timestamp = before_dedup - len(sub)

    sub["dt_sec"] = sub.groupby("moteid")["timestamp"].diff().dt.total_seconds()
    split_ts = pd.Timestamp(split_date)
    sub["split"] = np.where(sub["timestamp"] < split_ts, "tune", "eval")

    dt_valid = sub["dt_sec"].dropna()
    report = DataQualityReport(
        raw_rows_total=raw_rows_total,
        raw_null_moteid=raw_null_moteid,
        raw_null_target=raw_null_target,
        raw_invalid_moteid_rows=raw_invalid_moteid_rows,
        selected_motes=selected_motes,
        window_start=start_date,
        window_end=end_date,
        selected_rows_before_cleaning=selected_before_cleaning,
        dropped_bad_timestamp=int(bad_ts_mask.sum()),
        dropped_missing_target=dropped_missing_target,
        dropped_out_of_range=dropped_out_of_range,
        dropped_duplicate_timestamp=dropped_duplicate_timestamp,
        clean_rows_total=len(sub),
        tune_rows=int((sub["split"] == "tune").sum()),
        eval_rows=int((sub["split"] == "eval").sum()),
        median_sampling_interval_sec=float(dt_valid.median()) if len(dt_valid) else 0.0,
        p95_sampling_interval_sec=float(dt_valid.quantile(0.95)) if len(dt_valid) else 0.0,
        max_sampling_gap_sec=float(dt_valid.max()) if len(dt_valid) else 0.0,
    )
    return sub, report


def split_chronological(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return (tune_df, eval_df) copies sorted by moteid and timestamp."""
    tune_df = df[df["split"] == "tune"].copy().reset_index(drop=True)
    eval_df = df[df["split"] == "eval"].copy().reset_index(drop=True)
    return tune_df, eval_df
