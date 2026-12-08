"""Gym Crowdedness data access (Phase 6, Question 3).

* The raw CSV is read-only and verified against the SHA-256 recorded when it was added to the project.
* ``row_id`` = 0-based row position in the original CSV (file order). It is metadata, never a predictor.
* Observation time: the ``date`` column holds a local wall-clock time with a UTC offset (verified in the
  audit: America/Los_Angeles, PST/PDT). ``local_date`` (YYYY-MM-DD of the wall clock) is used for the
  day-aligned chronological split; ``obs_time_utc`` orders rows within a day.
* After the split is frozen, ``get_xy`` returns only the predictor columns of one partition, in chronological
  order. The test partition requires an explicit ``allow_test=True`` (never used in Phase 6).
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd

from src.data.load_arff import sha256_file
from src.data.paths import PROJECT_ROOT, RESULTS_DIR

GYM_DIR = PROJECT_ROOT / "data" / "raw" / "gym_crowdedness"
GYM_CSV = GYM_DIR / "data.csv"
# Recorded on 2026-12-03 when the file was copied into the project (byte-identical to both local source copies).
GYM_SHA256 = "490412204d0d90c58036788adaaba1a16968dfab525fad3fefe78a18bc998ff4"
GYM_ORIGIN = {
    "project_path": "data/raw/gym_crowdedness/data.csv",
    "copied_on": "2026-12-03",
    "copied_from": "~/Desktop/MachineLearningNotebooks-main/15-gym_crowdedness.csv",
    "identical_local_copy": "~/Desktop/ml projects/gym_crowdedness/data/15-gym_crowdedness.csv",
    "note": ("The prompt expected the file at data/raw/gym_crowdedness/data.csv; it was not there. Two byte-identical "
             "local copies with the expected columns were found and one was copied (cp -p, made read-only). The "
             "upstream publisher, licence and collection method are NOT documented in the project and were not "
             "verified (student to confirm and cite)."),
}

TARGET = "number_people"
RAW_COLUMNS = ["number_people", "date", "timestamp", "day_of_week", "is_weekend", "is_holiday", "temperature",
               "is_start_of_semester", "is_during_semester", "month", "hour"]
# All raw columns except the target and the absolute datetime string (D-029).
PREDICTORS = ["timestamp", "hour", "day_of_week", "is_weekend", "is_holiday", "temperature",
              "is_start_of_semester", "is_during_semester", "month"]
BINARY_PREDICTORS = ["is_weekend", "is_holiday", "is_start_of_semester", "is_during_semester"]
LOCAL_TZ = "America/Los_Angeles"

OUT = RESULTS_DIR / "06_gym_regression"
SPLIT_DIR = OUT / "splits"
MANIFEST_CSV = SPLIT_DIR / "regression_split_manifest.csv"
SPLIT_CONFIG_JSON = SPLIT_DIR / "regression_split_config.json"
SPLIT_PROVENANCE_JSON = SPLIT_DIR / "regression_split_provenance.json"
PARTITIONS = ("train", "validation", "test")


class GymTestAccessError(PermissionError):
    """Raised when the regression test partition is requested without explicit permission."""

    __test__ = False


def verify_raw() -> str:
    h = sha256_file(GYM_CSV)
    if h != GYM_SHA256:
        raise RuntimeError(f"Gym CSV changed: {h} != {GYM_SHA256}")
    return h


def load_raw(verify: bool = True) -> pd.DataFrame:
    """Original rows, original values and order; index = row_id."""
    if verify:
        verify_raw()
    df = pd.read_csv(GYM_CSV)
    if list(df.columns) != RAW_COLUMNS:
        raise RuntimeError(f"unexpected columns: {list(df.columns)}")
    df.index = pd.RangeIndex(len(df), name="row_id")
    return df


def time_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Parsed observation times (no value of the raw data is changed)."""
    utc = pd.to_datetime(df["date"], utc=True)
    return pd.DataFrame({
        "obs_time_utc": utc,
        "local_wallclock": pd.to_datetime(df["date"].str[:19]),
        "local_date": df["date"].str[:10],
        "utc_offset": df["date"].str[-6:],
    }, index=df.index)


# ----------------------------------------------------------------------------- frozen split access
def load_manifest(verify: bool = True) -> pd.DataFrame:
    m = pd.read_csv(MANIFEST_CSV, dtype={"cv_block": "Int64"})
    if verify:
        prov = json.loads(SPLIT_PROVENANCE_JSON.read_text(encoding="utf-8"))
        if prov["source_csv"]["sha256"] != verify_raw():
            raise RuntimeError("Gym CSV differs from the one the split was frozen on")
        if sha256_file(MANIFEST_CSV) != prov["manifest_sha256"]:
            raise RuntimeError("regression split manifest changed since it was frozen")
    return m


def _partition_rows(partition: str, allow_test: bool) -> pd.DataFrame:
    if partition not in PARTITIONS:
        raise ValueError(f"partition must be one of {PARTITIONS}")
    if partition == "test" and not allow_test:
        raise GymTestAccessError("regression test partition is reserved for the final evaluation (allow_test=True)")
    m = load_manifest()
    return m[m.partition == partition].sort_values("chron_order")


def get_xy(partition: str, allow_test: bool = False):
    """(X, y) of one partition in chronological order. X = the 9 predictors only (index = row_id)."""
    rows = _partition_rows(partition, allow_test)
    df = load_raw()
    part = df.loc[rows.row_id.to_numpy()]
    X = part[PREDICTORS].copy()
    if list(X.columns) != PREDICTORS or TARGET in X:
        raise RuntimeError("feature matrix must contain exactly the predictors")
    return X, part[TARGET].copy()


def get_meta(partition: str, allow_test: bool = False) -> pd.DataFrame:
    """Row metadata (row_id, date string, local date, chronological order) aligned with get_xy."""
    rows = _partition_rows(partition, allow_test)
    return rows[["row_id", "date", "local_date", "chron_order", "cv_block"]].reset_index(drop=True)


def cv_folds() -> list[tuple[np.ndarray, np.ndarray]]:
    """Expanding-window folds as positional indices into get_xy('train') (fit = blocks <= k, held-out = block k+1)."""
    rows = _partition_rows("train", allow_test=False)
    blocks = rows.cv_block.to_numpy(dtype=int)
    n_blocks = int(blocks.max()) + 1
    return [(np.flatnonzero(blocks <= k), np.flatnonzero(blocks == k + 1)) for k in range(n_blocks - 1)]
