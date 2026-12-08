"""Q2(b): evaluate every configuration on the frozen 5 CV folds of the training partition, and select
one configuration per family by the pre-registered rule (D-017).

Each fold: clone of the full Pipeline fitted on the fit rows only; metrics on the held-out rows.
Warnings are recorded (not suppressed); failures are recorded with their error, never dropped.
"""

from __future__ import annotations

import json
import time
import warnings

import numpy as np
import pandas as pd

from src.classification.models import make_pipeline
from src.evaluation.metrics import full_metrics, positive_class_proba

TIE_TOL = 1e-9
SUMMARY_METRICS = ["macro_f1", "accuracy", "phishing_precision", "phishing_recall", "phishing_f1",
                   "legitimate_precision", "legitimate_recall", "legitimate_f1", "roc_auc", "average_precision",
                   "pr_auc_trapezoid"]


def _warning_text(ws) -> str:
    msgs = sorted({f"{w.category.__name__}: {str(w.message).splitlines()[0][:160]}" for w in ws})
    return " || ".join(msgs)


def evaluate_config(cfg: dict, X: pd.DataFrame, y: pd.Series, folds) -> tuple[list[dict], pd.DataFrame]:
    """Fold records + out-of-fold predictions for one configuration."""
    yv = y.to_numpy()
    records, oof = [], []
    for k, (fit, held) in enumerate(folds):
        rec = {"family": cfg["family"], "config_id": cfg["config_id"], "grid_order": cfg["grid_order"],
               "estimator": cfg["estimator"], "representation": cfg["representation"],
               "params": json.dumps(cfg["params"], sort_keys=True), "fold": k,
               "n_fit_rows": len(fit), "n_heldout_rows": len(held)}
        try:
            with warnings.catch_warnings(record=True) as ws:
                warnings.simplefilter("always")
                pipe = make_pipeline(cfg)
                t0 = time.perf_counter()
                pipe.fit(X.iloc[fit], yv[fit])
                t1 = time.perf_counter()
                y_pred = pipe.predict(X.iloc[held])
                t2 = time.perf_counter()
                p = positive_class_proba(pipe, X.iloc[held])
                t3 = time.perf_counter()
            rec.update(status="ok", error="", fit_time_s=t1 - t0, predict_time_s=t2 - t1,
                       predict_proba_time_s=t3 - t2, n_warnings=len(ws), warnings=_warning_text(ws))
            rec.update(full_metrics(yv[held], y_pred, p))
            oof.append(pd.DataFrame({"row_id": X.index[held], "cv_fold": k, "y_true": yv[held],
                                     "y_pred": y_pred, "p_phishing": p}))
        except Exception as exc:  # recorded, not hidden
            rec.update(status="failed", error=f"{type(exc).__name__}: {exc}", n_warnings=0, warnings="")
        records.append(rec)
    oof_df = pd.concat(oof, ignore_index=True) if oof else pd.DataFrame()
    return records, oof_df


def run_search(configs: list[dict], X, y, folds, progress=None):
    """Returns (fold-level DataFrame, {config_id: out-of-fold predictions})."""
    rows, oofs = [], {}
    for i, cfg in enumerate(configs):
        recs, oof = evaluate_config(cfg, X, y, folds)
        rows.extend(recs)
        oofs[cfg["config_id"]] = oof
        if progress:
            progress(i + 1, len(configs), cfg["config_id"])
    return pd.DataFrame(rows), oofs


def summarize(fold_df: pd.DataFrame) -> pd.DataFrame:
    keys = ["family", "config_id", "grid_order", "estimator", "representation", "params"]
    out = []
    for key, g in fold_df.groupby(keys, sort=False):
        rec = dict(zip(keys, key))
        ok = g[g.status == "ok"]
        rec.update(n_folds=len(g), n_failed_folds=int((g.status != "ok").sum()),
                   n_warnings_total=int(g.n_warnings.sum()),
                   warnings=" || ".join(sorted({w for w in g.warnings if w})))
        for m in SUMMARY_METRICS:
            rec[f"{m}_mean"] = ok[m].mean() if len(ok) else np.nan
            rec[f"{m}_sd"] = ok[m].std(ddof=1) if len(ok) > 1 else np.nan
        rec["fit_time_s_mean"] = ok.fit_time_s.mean() if len(ok) else np.nan
        rec["predict_time_s_mean"] = ok.predict_time_s.mean() if len(ok) else np.nan
        out.append(rec)
    return pd.DataFrame(out)


def _rank_key(row) -> tuple:
    return (-row["macro_f1_mean"], row["macro_f1_sd"], row["grid_order"])


def select_best(summary: pd.DataFrame) -> pd.DataFrame:
    """Highest mean Macro-F1; ties (< TIE_TOL) -> lower SD -> earlier grid order. Configs with failed
    folds are not eligible. Returns one row per family with a 'selection_note'."""
    chosen = []
    for fam, g in summary.groupby("family", sort=False):
        elig = g[g.n_failed_folds == 0].copy()
        best_mean = elig.macro_f1_mean.max()
        tied = elig[(best_mean - elig.macro_f1_mean) < TIE_TOL]
        tied = tied.sort_values(["macro_f1_sd", "grid_order"])
        row = tied.iloc[0].copy()
        row["n_tied_on_mean"] = len(tied)
        row["selection_note"] = ("unique maximum of mean CV Macro-F1" if len(tied) == 1 else
                                 f"{len(tied)} configs tied on mean Macro-F1; tie broken by lower SD, then grid order")
        chosen.append(row)
    return pd.DataFrame(chosen).reset_index(drop=True)


def best_overall(selected: pd.DataFrame, exclude_families=()) -> pd.Series:
    s = selected[~selected.family.isin(exclude_families)]
    return min((r for _, r in s.iterrows()), key=_rank_key)
