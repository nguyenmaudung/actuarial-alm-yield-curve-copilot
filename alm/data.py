"""Load and merge the official U.S. Treasury Daily Par Yield Curve CSV files."""

from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pandas as pd

from alm.config import ALL_TENOR_LABELS, CURVE_LABELS, PROCESSED_CSV, RAW_COLUMN_MAP


def read_raw_year(path: Path) -> pd.DataFrame:
    """Read one yearly Treasury CSV; return a date column plus yields in percent."""
    raw = pd.read_csv(path)
    unknown = [c for c in raw.columns if c != "Date" and c not in RAW_COLUMN_MAP]
    if unknown:
        raise ValueError(f"{path.name}: unexpected columns {unknown}")
    frame = raw.rename(columns=RAW_COLUMN_MAP)
    frame["date"] = pd.to_datetime(frame["Date"], format="%m/%d/%Y")
    frame = frame.drop(columns=["Date"])
    return frame.reindex(columns=["date", *ALL_TENOR_LABELS])


def summarize_par_dataset(frame: pd.DataFrame) -> dict:
    """Source, coverage and blank tenors of a merged table of decimal yields."""
    curve_missing = frame[list(CURVE_LABELS)].isna().any(axis=1)
    return {
        "source": "U.S. Department of the Treasury, Daily Treasury Par Yield Curve Rates",
        "rows_merged": int(len(frame)),
        "first_date": frame["date"].min().strftime("%Y-%m-%d"),
        "last_date": frame["date"].max().strftime("%Y-%m-%d"),
        "missing_values_by_column": {
            col: int(frame[col].isna().sum()) for col in ALL_TENOR_LABELS
        },
        "dates_missing_curve_tenors": frame.loc[curve_missing, "date"]
        .dt.strftime("%Y-%m-%d")
        .tolist(),
        "min_yield_curve_tenors": float(np.nanmin(frame[list(CURVE_LABELS)].to_numpy())),
        "max_yield_curve_tenors": float(np.nanmax(frame[list(CURVE_LABELS)].to_numpy())),
    }


def build_par_dataset(raw_dir: Path, years: Sequence[int]) -> tuple[pd.DataFrame, dict]:
    """Merge yearly files into one ascending table of decimal yields plus a quality report."""
    frames: list[pd.DataFrame] = []
    rows_per_file: dict[str, int] = {}
    for year in years:
        path = raw_dir / f"par_yield_{year}.csv"
        frame = read_raw_year(path)
        rows_per_file[path.name] = int(len(frame))
        frames.append(frame)
    merged = pd.concat(frames, ignore_index=True)
    duplicate_dates = int(merged.duplicated("date").sum())
    merged = merged.drop_duplicates("date").sort_values("date").reset_index(drop=True)
    yields = merged[list(ALL_TENOR_LABELS)].astype(float)
    merged[list(ALL_TENOR_LABELS)] = (yields / 100.0).round(6)

    summary = summarize_par_dataset(merged)
    # Row counts per download and duplicates can only be seen in the raw files.
    report = {
        "source": summary.pop("source"),
        "rows_per_file": rows_per_file,
        "rows_merged": summary.pop("rows_merged"),
        "duplicate_dates_removed": duplicate_dates,
        **summary,
    }
    return merged, report


def write_par_dataset(frame: pd.DataFrame, path: Path = PROCESSED_CSV) -> None:
    """Write the merged dataset with ISO dates (deterministic formatting)."""
    out = frame.copy()
    out["date"] = out["date"].dt.strftime("%Y-%m-%d")
    path.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(path, index=False, lineterminator="\n")


def load_par_dataset(path: Path = PROCESSED_CSV) -> pd.DataFrame:
    """Load the processed dataset (ascending dates, decimal yields)."""
    frame = pd.read_csv(path)
    frame["date"] = pd.to_datetime(frame["date"], format="%Y-%m-%d")
    return frame


def curve_rows(frame: pd.DataFrame) -> pd.DataFrame:
    """Rows that have every par tenor needed for bootstrapping."""
    return frame.dropna(subset=list(CURVE_LABELS)).reset_index(drop=True)


def par_vector(frame: pd.DataFrame, date: str | pd.Timestamp) -> np.ndarray:
    """Par yields at the bootstrapping tenors for one date."""
    stamp = pd.Timestamp(date)
    match = frame.loc[frame["date"] == stamp, list(CURVE_LABELS)]
    if match.empty:
        raise KeyError(f"date {stamp.date()} not in dataset")
    values = match.iloc[0].to_numpy(dtype=float)
    if np.isnan(values).any():
        raise ValueError(f"date {stamp.date()} is missing curve tenors")
    return values
