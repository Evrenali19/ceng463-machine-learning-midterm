"""Q4 tuning on the frozen 5 CV folds of the training partition (D-022, D-023).

Per fold: a fresh clone of the full Pipeline is fitted on the fit rows only; metrics are computed on the
held-out rows AND on the fit rows (training performance, for the generalization gap). Warnings are recorded,
failures are recorded with their error. Selection uses the unchanged Phase 4 rule (D-017).
"""

from __future__ import annotations

import json
import time
import warnings

import numpy as np
import pandas as pd

from src.classification.tuning import TIE_TOL, _warning_text, best_overall, select_best  # noqa: F401 (re-export)
from src.classification.tuning import summarize as _q2_summarize
from src.evaluation.metrics import full_metrics, positive_class_proba
from src.trees import curves as C
from src.trees.models import MAX_N_ESTIMATORS, make_pipeline

TRAIN_METRICS = ["macro_f1", "accuracy", "phishing_precision", "phishing_recall", "phishing_f1", "roc_auc",
                 "average_precision"]


def _wants_curves(cfg: dict) -> str | None:
    if cfg["family"] in ("adaboost", "gradient_boosting") and cfg["params"]["n_estimators"] == MAX_N_ESTIMATORS:
        return "staged"
    if cfg["family"] == "random_forest" and cfg["params"]["n_estimators"] == MAX_N_ESTIMATORS:
        return "subforest"
    return None


def evaluate_config(cfg: dict, X: pd.DataFrame, y: pd.Series, folds, with_curves: bool = True):
    """Returns (fold records, out-of-fold predictions, curve rows, diversity rows)."""
    yv = y.to_numpy()
    records, oof, curve_rows, div_rows = [], [], [], []
    kind = _wants_curves(cfg) if with_curves else None
    for k, (fit, held) in enumerate(folds):
        rec = {"family": cfg["family"], "config_id": cfg["config_id"], "grid_order": cfg["grid_order"],
               "estimator": cfg["estimator"], "representation": cfg["representation"],
               "params": json.dumps(cfg["params"], sort_keys=True), "fold": k,
               "n_fit_rows": len(fit), "n_heldout_rows": len(held)}
        try:
            with warnings.catch_warnings(record=True) as ws:
                warnings.simplefilter("always")
                pipe = make_pipeline(cfg)
                Xf, Xh = X.iloc[fit], X.iloc[held]
                t0 = time.perf_counter()
                pipe.fit(Xf, yv[fit])
                t1 = time.perf_counter()
                y_pred = pipe.predict(Xh)
                t2 = time.perf_counter()
                p = positive_class_proba(pipe, Xh)
                t3 = time.perf_counter()
                tr_pred = pipe.predict(Xf)
                tr_p = positive_class_proba(pipe, Xf)
                clf = pipe.named_steps["clf"]
                struct = {}
                if hasattr(clf, "get_depth"):
                    struct = {"tree_depth": clf.get_depth(), "tree_n_leaves": clf.get_n_leaves()}
                if kind == "staged":
                    curve_rows += [{"config_id": cfg["config_id"], "family": cfg["family"], "fold": k, **r}
                                   for r in C.boosting_staged_curve(pipe, Xf, yv[fit], Xh, yv[held])]
                elif kind == "subforest":
                    curve_rows += [{"config_id": cfg["config_id"], "family": cfg["family"], "fold": k, **r}
                                   for r in C.forest_subforest_curve(pipe, Xf, yv[fit], Xh, yv[held])]
                    div_rows.append({"config_id": cfg["config_id"], "fold": k, **cfg["params"],
                                     **C.forest_diversity(pipe, Xh, yv[held])})
            rec.update(status="ok", error="", fit_time_s=t1 - t0, predict_time_s=t2 - t1,
                       predict_proba_time_s=t3 - t2, n_warnings=len(ws), warnings=_warning_text(ws), **struct)
            rec.update(full_metrics(yv[held], y_pred, p))
            tm = full_metrics(yv[fit], tr_pred, tr_p)
            rec.update({f"train_{m}": tm[m] for m in TRAIN_METRICS})
            oof.append(pd.DataFrame({"row_id": X.index[held], "cv_fold": k, "y_true": yv[held],
                                     "y_pred": y_pred, "p_phishing": p}))
        except Exception as exc:  # recorded, never hidden
            rec.update(status="failed", error=f"{type(exc).__name__}: {exc}", n_warnings=0, warnings="")
        records.append(rec)
    oof_df = pd.concat(oof, ignore_index=True) if oof else pd.DataFrame()
    return records, oof_df, curve_rows, div_rows


def run_search(configs, X, y, folds, progress=None):
    rows, oofs, curves, divs = [], {}, [], []
    for i, cfg in enumerate(configs):
        recs, oof, cr, dr = evaluate_config(cfg, X, y, folds)
        rows += recs
        oofs[cfg["config_id"]] = oof
        curves += cr
        divs += dr
        if progress:
            progress(i + 1, len(configs), cfg["config_id"])
    return pd.DataFrame(rows), oofs, pd.DataFrame(curves), pd.DataFrame(divs)


def param_key(v) -> str:
    """Normalise a parameter value from memory or CSV ('10', 10.0, None, 'None', NaN, 'sqrt', 0.5) to a string key."""
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return "None"
    t = str(v).strip()
    if t in ("None", "nan", ""):
        return "None"
    if t in ("sqrt", "log2", "gini", "entropy", "log_loss"):
        return t
    f = float(t)
    return str(int(f)) if f.is_integer() else f"{f:g}"


def summarize(fold_df: pd.DataFrame) -> pd.DataFrame:
    """Phase 4 summary (mean/SD of held-out metrics) + training-fold metrics and generalization gaps."""
    fold_df = fold_df.assign(warnings=fold_df.warnings.astype(object).fillna(""))  # empty CSV cells read back as NaN
    s = _q2_summarize(fold_df)
    ok = fold_df[fold_df.status == "ok"].copy()
    for m in ("macro_f1", "accuracy"):
        ok[f"gap_{m}"] = ok[f"train_{m}"] - ok[m]
    extra_cols = [f"train_{m}" for m in TRAIN_METRICS] + ["gap_macro_f1", "gap_accuracy", "predict_proba_time_s"]
    extra_cols += [c for c in ("tree_depth", "tree_n_leaves") if c in ok]
    agg = ok.groupby("config_id", sort=False)[extra_cols].agg(["mean", "std"])
    agg.columns = [f"{a}_{'mean' if b == 'mean' else 'sd'}" for a, b in agg.columns]
    s = s.merge(agg.reset_index(), on="config_id", how="left")
    params = s.params.map(json.loads)
    keys = sorted({k for p in params for k in p})
    for k in keys:
        # absent key -> NaN (parameter of another family); explicit None (e.g. max_depth=None) -> "None"
        s[f"param_{k}"] = params.map(lambda p, k=k: (("None" if p[k] is None else p[k]) if k in p else np.nan)).astype(object)
    return s


def summarize_curves(curve_df: pd.DataFrame) -> pd.DataFrame:
    """Mean / SD over folds per (config, split, n_estimators)."""
    g = curve_df.groupby(["family", "config_id", "split", "n_estimators"], sort=False)
    out = g[["macro_f1", "accuracy"]].agg(["mean", "std", "count"])
    out.columns = [f"{a}_{'sd' if b == 'std' else b}" for a, b in out.columns]
    return out.reset_index()
