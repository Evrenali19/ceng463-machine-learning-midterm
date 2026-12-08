"""Q3 cross-validation on the frozen expanding-window folds of the training partition (D-030, D-032).

Per fold: a fresh pipeline is fitted on the fit rows only; metrics are computed on the held-out rows and on the
fit rows (training error, for the train-CV gap). Warnings (e.g. Lasso ConvergenceWarning) and Lasso ``n_iter_``
are recorded; failures are recorded, never hidden.
"""

from __future__ import annotations

import json
import time
import warnings

import numpy as np
import pandas as pd

from src.regression.metrics import METRICS, regression_metrics
from src.regression.models import make_pipeline

TIE_TOL = 1e-9


def _warning_text(ws) -> str:
    return " || ".join(sorted({f"{w.category.__name__}: {str(w.message).splitlines()[0][:160]}" for w in ws}))


def evaluate_config(cfg: dict, X: pd.DataFrame, y: pd.Series, folds, n_jobs: int = 1, make=make_pipeline):
    yv = y.to_numpy(dtype=float)
    records, preds = [], []
    for k, (fit, held) in enumerate(folds):
        rec = {"family": cfg["family"], "config_id": cfg["config_id"], "grid_order": cfg.get("grid_order", 0),
               "estimator": cfg.get("estimator", ""), "representation": cfg["representation"],
               "params": json.dumps(cfg["params"], sort_keys=True, default=str), "fold": k,
               "n_fit_rows": len(fit), "n_heldout_rows": len(held)}
        try:
            with warnings.catch_warnings(record=True) as ws:
                warnings.simplefilter("always")
                pipe = make(cfg, n_jobs=n_jobs)  # make(cfg, n_jobs) -> unfitted Pipeline with a "model" step
                t0 = time.perf_counter()
                pipe.fit(X.iloc[fit], yv[fit])
                t1 = time.perf_counter()
                p_held = pipe.predict(X.iloc[held])
                t2 = time.perf_counter()
                p_fit = pipe.predict(X.iloc[fit])
            model = pipe.named_steps["model"]
            extra = {}
            if hasattr(model, "n_iter_") and model.n_iter_ is not None:
                extra["n_iter"] = int(np.max(model.n_iter_))
            if hasattr(model, "coef_"):
                extra["n_nonzero_coef"] = int(np.sum(np.asarray(model.coef_) != 0))
                extra["n_coef"] = int(np.asarray(model.coef_).size)
            if hasattr(model, "get_depth"):
                extra.update(tree_depth=int(model.get_depth()), tree_n_leaves=int(model.get_n_leaves()))
            n_conv = sum(1 for w in ws if w.category.__name__ == "ConvergenceWarning")
            rec.update(status="ok", error="", fit_time_s=t1 - t0, predict_time_s=t2 - t1, n_warnings=len(ws),
                       n_convergence_warnings=n_conv, warnings=_warning_text(ws), **extra)
            hm = regression_metrics(yv[held], p_held)
            fm = regression_metrics(yv[fit], p_fit)
            rec.update({m: hm[m] for m in METRICS})
            rec.update({"mean_residual": hm["mean_residual"], "n_negative_predictions": hm["n_negative_predictions"]})
            rec.update({f"train_{m}": fm[m] for m in METRICS})
            preds.append(pd.DataFrame({"position": held, "fold": k, "y_true": yv[held], "y_pred": p_held}))
        except Exception as exc:  # recorded, never hidden
            rec.update(status="failed", error=f"{type(exc).__name__}: {exc}", n_warnings=0, n_convergence_warnings=0,
                       warnings="")
        records.append(rec)
    return records, (pd.concat(preds, ignore_index=True) if preds else pd.DataFrame())


def run_search(configs, X, y, folds, n_jobs_rf: int = -1, progress=None):
    rows, oofs = [], {}
    for i, cfg in enumerate(configs):
        recs, oof = evaluate_config(cfg, X, y, folds, n_jobs=n_jobs_rf if cfg["family"] == "random_forest" else 1)
        rows += recs
        oofs[cfg["config_id"]] = oof
        if progress:
            progress(i + 1, len(configs), cfg["config_id"])
    return pd.DataFrame(rows), oofs


def summarize(fold_df: pd.DataFrame) -> pd.DataFrame:
    """Mean / SD over folds (ddof=1) of held-out and training metrics and of the gaps (held-out - training)."""
    df = fold_df.copy()
    keys = ["family", "config_id", "grid_order", "estimator", "representation", "params"]
    status = df.groupby("config_id", sort=False).agg(n_folds_ok=("status", lambda s: int((s == "ok").sum())),
                                                     n_warnings_total=("n_warnings", "sum"),
                                                     n_convergence_warnings_total=("n_convergence_warnings", "sum"))
    ok = df[df.status == "ok"].copy()
    for m in ("mae", "rmse"):
        ok[f"gap_{m}"] = ok[m] - ok[f"train_{m}"]
    ok["gap_r2"] = ok["train_r2"] - ok["r2"]
    cols = METRICS + [f"train_{m}" for m in METRICS] + ["gap_mae", "gap_rmse", "gap_r2", "fit_time_s", "predict_time_s"]
    cols += [c for c in ("n_iter", "n_nonzero_coef", "tree_depth", "tree_n_leaves") if c in ok]
    agg = ok.groupby("config_id", sort=False)[cols].agg(["mean", "std"])
    agg.columns = [f"{a}_{'mean' if b == 'mean' else 'sd'}" for a, b in agg.columns]
    first = df.drop_duplicates("config_id").set_index("config_id")[keys[:1] + keys[2:]]
    s = first.join(status).join(agg).reset_index()
    s = s[["family", "config_id"] + [c for c in s.columns if c not in ("family", "config_id")]]
    params = s.params.map(json.loads)
    for k in sorted({k for p in params for k in p}):
        s[f"param_{k}"] = params.map(lambda p, k=k: (("None" if p[k] is None else p[k]) if k in p else np.nan)).astype(object)
    return s


def select_best(summary: pd.DataFrame, metric: str = "mae") -> pd.DataFrame:
    """Per family: lowest mean CV MAE among configurations with all folds ok; ties -> lower SD -> grid order."""
    n_folds = summary.n_folds_ok.max()
    rows = []
    for fam, g in summary[summary.n_folds_ok == n_folds].groupby("family", sort=False):
        best = g[f"{metric}_mean"].min()
        tied = g[g[f"{metric}_mean"] <= best + TIE_TOL]
        tied = tied.sort_values([f"{metric}_sd", "grid_order"], kind="mergesort")
        r = tied.iloc[0].copy()
        r["n_tied_on_mean"] = len(tied)
        rows.append(r)
    return pd.DataFrame(rows).reset_index(drop=True)
