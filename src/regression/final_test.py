"""Phase 8 (Q3 final test) helpers that never touch the regression test partition.

* ``load_train_val`` parses the raw CSV with the TEST rows skipped at parse time (their values are never read), and
  returns Train / Validation in the same chronological order as ``get_xy`` (sort by ``chron_order``).
* ``final_metrics`` extends the Phase 6 metrics with the Phase 8 supplementary measures. residual = actual - predicted.

No function here requests the test partition; the only test access is ``src/run_phase8.py`` (one-time evaluation).
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd

from src.data.load_arff import sha256_file
from src.data.paths import PROJECT_ROOT, relpath
from src.regression.data import (GYM_CSV, MANIFEST_CSV, OUT, PREDICTORS, RAW_COLUMNS, TARGET, load_manifest,
                                 verify_raw)
from src.regression.metrics import regression_metrics, residuals
from src.regression.models import FAMILIES, FAMILY_NAMES

FINAL = OUT / "final_test"
PRETEST = FINAL / "pretest_freeze"
EVAL = FINAL / "evaluation"
ANALYSIS = FINAL / "analysis"
STARTED = FINAL / "EXECUTION_STARTED.json"
FAILED = FINAL / "EXECUTION_FAILED.json"
RECORD = FINAL / "phase8_execution_record.json"
MANIFEST = PRETEST / "final_regression_selection_manifest.json"
MANIFEST_SHA = PRETEST / "manifest_sha256.txt"
PRETEST_CHECKS = PRETEST / "phase8_pretest_checks.json"
MODEL_DIR = OUT / "models"
EXPECTED_SIZES = {"train": 43555, "validation": 9325, "test": 9304}
EXPECTED_DATES = {"train": ("2015-08-14", "2016-09-10"), "validation": ("2016-09-11", "2016-11-17"),
                  "test": ("2016-11-18", "2017-03-18")}
EXPECTED_SELECTED = "random_forest"
TOLERANCES = (5, 10)


def evaluation_started() -> bool:
    """True once the one-time evaluation has begun (marker or evaluation folder exists)."""
    return STARTED.exists() or EVAL.exists() or RECORD.exists() or FAILED.exists()


def load_train_val() -> dict:
    """Train and Validation rows only; TEST rows are skipped while the CSV is parsed."""
    verify_raw()
    man = load_manifest(verify=True)
    test_ids = set(man.loc[man.partition == "test", "row_id"].astype(int))
    raw = pd.read_csv(GYM_CSV, skiprows=lambda i: i > 0 and (i - 1) in test_ids)
    if list(raw.columns) != RAW_COLUMNS:
        raise RuntimeError("unexpected columns")
    keep = man[man.partition != "test"].sort_values("row_id")
    if len(raw) != len(keep):
        raise RuntimeError("row count after skipping test rows does not match the manifest")
    raw.index = pd.Index(keep.row_id.to_numpy(), name="row_id")
    out = {}
    for part in ("train", "validation"):
        rows = man[man.partition == part].sort_values("chron_order")
        df = raw.loc[rows.row_id.to_numpy()]
        out[part] = {"X": df[PREDICTORS].copy(), "y": df[TARGET].astype(float), "raw": df.copy(),
                     "meta": rows.set_index("row_id")[["date", "local_date", "chron_order", "cv_block"]].copy()}
    out["manifest"] = man
    return out


def final_metrics(y_true, y_pred) -> dict:
    y = np.asarray(y_true, dtype=float)
    p = np.asarray(y_pred, dtype=float)
    r = residuals(y, p)
    m = regression_metrics(y, p)
    sse = float(np.sum(r ** 2))
    sst = float(np.sum((y - y.mean()) ** 2))
    mse = sse / y.size
    m.update({
        "mean_error_actual_minus_predicted": float(r.mean()),
        "median_absolute_error": float(np.median(np.abs(r))),
        **{f"pct_within_{t}_people": float(100 * np.mean(np.abs(r) <= t)) for t in TOLERANCES},
        "pct_overpredicted": float(100 * np.mean(r < 0)), "pct_underpredicted": float(100 * np.mean(r > 0)),
        "sse": sse, "sst": sst, "r2_from_sse_sst": 1 - sse / sst,
        "mse": mse, "bias_squared": float(r.mean() ** 2), "bias_share_of_mse": float(r.mean() ** 2 / mse),
        "residual_variance": float(r.var()), "mean_actual": float(y.mean()), "mean_predicted": float(p.mean()),
        "max_prediction": float(p.max()),
    })
    return m


def phase6_selection_table() -> pd.DataFrame:
    comp = pd.read_csv(OUT / "regression_model_comparison.csv")
    return comp.set_index("family").loc[FAMILIES].reset_index()


def file_hashes(paths) -> dict:
    return {relpath(p): sha256_file(p) for p in paths}


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


__all__ = ["FINAL", "PRETEST", "EVAL", "ANALYSIS", "STARTED", "FAILED", "RECORD", "MANIFEST", "MANIFEST_SHA",
           "PRETEST_CHECKS", "MODEL_DIR", "EXPECTED_SIZES", "EXPECTED_DATES", "EXPECTED_SELECTED", "TOLERANCES",
           "evaluation_started", "load_train_val", "final_metrics", "phase6_selection_table", "file_hashes",
           "read_json", "FAMILIES", "FAMILY_NAMES", "PROJECT_ROOT", "MANIFEST_CSV"]
