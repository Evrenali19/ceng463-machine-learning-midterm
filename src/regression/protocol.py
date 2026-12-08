"""Phase 6 temporal protocol (D-030): chronological, day-aligned Train / Validation / Test split and
expanding-window CV inside Train.

Rules (deterministic, no randomness):
* Rows are ordered by local calendar date (wall clock of ``date``), then UTC instant, then row_id.
* Whole local dates are assigned to partitions: a date goes to Train while the number of rows BEFORE it is
  < 70 % of all rows, to Validation while it is < 85 %, otherwise to Test. A date is never split.
* CV: the Train dates are cut the same way into 6 contiguous blocks of about equal row count; fold k
  (k = 0..4) fits on blocks 0..k and evaluates on block k + 1 (expanding window, like TimeSeriesSplit, but
  day-aligned). No embargo gap (evidence and reasoning: D-030).
* Once written, the manifest is frozen: later runs recompute it and require byte-identical content.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone

import numpy as np
import pandas as pd

from src.data.load_arff import sha256_file
from src.data.paths import relpath
from src.regression.data import (GYM_CSV, GYM_SHA256, MANIFEST_CSV, PREDICTORS, SPLIT_CONFIG_JSON, SPLIT_DIR,
                                 SPLIT_PROVENANCE_JSON, TARGET, time_columns)

TRAIN_FRAC, VAL_FRAC = 0.70, 0.15
N_CV_BLOCKS = 6  # -> 5 expanding-window folds
EMBARGO_DAYS = 0


def _assign_dates(day_rows: pd.Series, cuts: list[float]) -> np.ndarray:
    """day_rows: rows per date in chronological order. Returns the segment index of each date."""
    before = day_rows.cumsum().to_numpy() - day_rows.to_numpy()
    total = day_rows.sum()
    seg = np.zeros(len(day_rows), dtype=int)
    for c in cuts:
        seg += (before >= c * total).astype(int)
    return seg


def build_manifest(df: pd.DataFrame) -> pd.DataFrame:
    t = time_columns(df)
    m = pd.DataFrame({"row_id": df.index.to_numpy(), "date": df["date"].to_numpy(),
                      "local_date": t.local_date.to_numpy(),
                      "obs_time_utc": t.obs_time_utc.dt.strftime("%Y-%m-%dT%H:%M:%SZ").to_numpy()})
    m = m.sort_values(["local_date", "obs_time_utc", "row_id"], kind="mergesort").reset_index(drop=True)
    m["chron_order"] = np.arange(len(m))
    days = m.groupby("local_date", sort=True).size()
    part_idx = _assign_dates(days, [TRAIN_FRAC, TRAIN_FRAC + VAL_FRAC])
    day_part = pd.Series(np.array(["train", "validation", "test"])[part_idx], index=days.index)
    m["partition"] = m.local_date.map(day_part)
    train_days = days[day_part == "train"]
    blocks = _assign_dates(train_days, [k / N_CV_BLOCKS for k in range(1, N_CV_BLOCKS)])
    day_block = pd.Series(blocks, index=train_days.index)
    m["cv_block"] = m.local_date.map(day_block).astype("Int64")
    for k in range(N_CV_BLOCKS - 1):
        b = m.cv_block.fillna(-1).astype(int).to_numpy()
        role = np.where(b <= k, "fit", np.where(b == k + 1, "heldout", "unused"))
        m[f"fold{k}_role"] = np.where(m.partition == "train", role, "not_train")
    return m


def split_summary(m: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for p in ("train", "validation", "test"):
        g = m[m.partition == p]
        rows.append({"partition": p, "n_rows": len(g), "pct_rows": len(g) / len(m) * 100,
                     "n_local_dates": g.local_date.nunique(), "first_local_date": g.local_date.min(),
                     "last_local_date": g.local_date.max(), "first_obs": g.date.iloc[0], "last_obs": g.date.iloc[-1],
                     "first_row_id": int(g.row_id.iloc[0]), "last_row_id": int(g.row_id.iloc[-1])})
    return pd.DataFrame(rows)


def boundary_gaps(m: pd.DataFrame) -> pd.DataFrame:
    rows = []
    t = pd.to_datetime(m.obs_time_utc)
    for a, b in (("train", "validation"), ("validation", "test")):
        last_a = t[m.partition == a].max()
        first_b = t[m.partition == b].min()
        rows.append({"boundary": f"{a} -> {b}", "last_obs_before_utc": last_a.strftime("%Y-%m-%dT%H:%M:%SZ"),
                     "first_obs_after_utc": first_b.strftime("%Y-%m-%dT%H:%M:%SZ"),
                     "gap_hours": (first_b - last_a).total_seconds() / 3600, "embargo_days_applied": EMBARGO_DAYS})
    return pd.DataFrame(rows)


def cv_fold_summary(m: pd.DataFrame, y: pd.Series | None = None) -> pd.DataFrame:
    """Per fold: dates and sizes of fit / held-out rows. Target statistics only for Train rows (if given)."""
    rows = []
    tr = m[m.partition == "train"]
    for k in range(N_CV_BLOCKS - 1):
        fit, held = tr[tr[f"fold{k}_role"] == "fit"], tr[tr[f"fold{k}_role"] == "heldout"]
        rec = {"fold": k, "fit_blocks": f"0-{k}", "heldout_block": k + 1, "n_fit": len(fit), "n_heldout": len(held),
               "fit_first_date": fit.local_date.min(), "fit_last_date": fit.local_date.max(),
               "heldout_first_date": held.local_date.min(), "heldout_last_date": held.local_date.max(),
               "fit_ends_before_heldout_starts": bool(fit.chron_order.max() < held.chron_order.min()),
               "heldout_months": " ".join(sorted(held.local_date.str[5:7].unique())),
               "fit_months": " ".join(sorted(fit.local_date.str[5:7].unique()))}
        if y is not None:
            rec.update(fit_target_mean=float(y.loc[fit.row_id].mean()), heldout_target_mean=float(y.loc[held.row_id].mean()))
        rows.append(rec)
    return pd.DataFrame(rows)


def block_summary(m: pd.DataFrame) -> pd.DataFrame:
    tr = m[m.partition == "train"]
    g = tr.groupby("cv_block")
    return pd.DataFrame({"n_rows": g.size(), "first_local_date": g.local_date.min(), "last_local_date": g.local_date.max(),
                         "n_local_dates": g.local_date.nunique()}).reset_index()


def split_config() -> dict:
    return {
        "dataset": relpath(GYM_CSV), "dataset_sha256": GYM_SHA256, "target": TARGET, "predictors": PREDICTORS,
        "ordering": "local calendar date of `date` (wall clock), then UTC instant, then row_id",
        "split": {"method": "chronological, whole local dates", "train_fraction_rule": TRAIN_FRAC,
                  "validation_fraction_rule": VAL_FRAC,
                  "rule": "date -> train if rows before it < 70% of all rows; validation if < 85%; else test",
                  "embargo_days": EMBARGO_DAYS},
        "cv": {"method": "expanding window, day-aligned", "n_blocks": N_CV_BLOCKS, "n_folds": N_CV_BLOCKS - 1,
               "fold_k": "fit = Train blocks 0..k, held-out = block k+1", "embargo_days": EMBARGO_DAYS},
        "randomness": "none (deterministic rules)", "decisions": "D-030",
    }


def freeze_or_verify(df: pd.DataFrame) -> dict:
    """Write the manifest once; afterwards require the recomputation to be identical."""
    SPLIT_DIR.mkdir(parents=True, exist_ok=True)
    m = build_manifest(df)
    text = m.to_csv(index=False)
    if MANIFEST_CSV.exists():
        if MANIFEST_CSV.read_text(encoding="utf-8") != text:
            raise RuntimeError("recomputed regression split differs from the frozen manifest")
        prov = json.loads(SPLIT_PROVENANCE_JSON.read_text(encoding="utf-8"))
        if prov["manifest_sha256"] != sha256_file(MANIFEST_CSV):
            raise RuntimeError("frozen manifest hash mismatch")
        return {"status": "verified (unchanged)", "provenance": prov}
    MANIFEST_CSV.write_text(text, encoding="utf-8")
    SPLIT_CONFIG_JSON.write_text(json.dumps(split_config(), indent=2) + "\n", encoding="utf-8")
    prov = {"frozen_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "source_csv": {"path": relpath(GYM_CSV), "sha256": sha256_file(GYM_CSV)},
            "manifest": relpath(MANIFEST_CSV), "manifest_sha256": sha256_file(MANIFEST_CSV),
            "config_sha256": sha256_file(SPLIT_CONFIG_JSON)}
    SPLIT_PROVENANCE_JSON.write_text(json.dumps(prov, indent=2) + "\n", encoding="utf-8")
    return {"status": "frozen (new)", "provenance": prov}
