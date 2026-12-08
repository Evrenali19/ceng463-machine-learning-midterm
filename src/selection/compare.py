"""Q5(a): CV and validation comparison of the five frozen candidates + standardized timing (D-039, D-040)."""

from __future__ import annotations

import time

import numpy as np
import pandas as pd
from sklearn.base import clone
from threadpoolctl import threadpool_limits

from src.evaluation.metrics import LABELS, class_metrics, full_metrics, positive_class_proba
from src.selection.data import BY_KEY, CANDIDATES, KEYS, NAMES

CV_METRICS = ["macro_f1", "accuracy", "phishing_precision", "phishing_recall", "phishing_f1", "roc_auc",
              "average_precision"]
N_TIMING_REPEATS = 7


def _phase_file(key: str, sub: str, name: str) -> pd.DataFrame:
    return pd.read_csv(BY_KEY[key].phase_dir / sub / name)


# --------------------------------------------------------------------------- CV
def cv_comparison() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """(summary table, fold-level table, recomputation checks) from the saved Phase 4 / 5 CV files."""
    rows, folds, checks = [], [], []
    for c in CANDIDATES:
        summ = _phase_file(c.key, "tuning", "cv_selected_summary.csv").set_index("family").loc[c.source_family]
        allc = _phase_file(c.key, "tuning", "cv_all_candidates.csv")
        fr = allc[allc.config_id == summ.config_id].sort_values("fold")
        oof = _phase_file(c.key, "tuning", "cv_selected_oof_predictions.csv")
        oof = oof[oof.family == c.source_family]
        rec = {"key": c.key, "model": c.name, "question": c.question, "config_id": summ.config_id,
               "n_folds": int(summ.n_folds), "n_failed_folds": int(summ.n_failed_folds)}
        for m in CV_METRICS:
            rec[f"cv_{m}_mean"] = float(summ[f"{m}_mean"])
            rec[f"cv_{m}_sd"] = float(summ[f"{m}_sd"])
        rows.append(rec)
        for _, f in fr.iterrows():
            folds.append({"key": c.key, "model": c.name, "fold": int(f.fold),
                          **{m: float(f[m]) for m in CV_METRICS}})
        # recomputation 1: mean / SD (ddof=1) of the saved fold rows
        for m in CV_METRICS:
            checks.append({"key": c.key, "check": f"{m}: summary mean/SD == fold rows (ddof=1)",
                           "max_abs_diff": float(max(abs(fr[m].mean() - summ[f"{m}_mean"]),
                                                     abs(fr[m].std(ddof=1) - summ[f"{m}_sd"])))})
        # recomputation 2: fold metrics from the saved OOF predictions
        diffs = []
        for k, g in oof.groupby("cv_fold"):
            fm = full_metrics(g.y_true, g.y_pred, g.p_phishing)
            saved = fr.set_index("fold").loc[int(k)]
            diffs += [abs(fm[m] - saved[m]) for m in CV_METRICS]
        checks.append({"key": c.key, "check": "fold metrics recomputed from saved OOF predictions",
                       "max_abs_diff": float(max(diffs))})
    return pd.DataFrame(rows), pd.DataFrame(folds), pd.DataFrame(checks)


# --------------------------------------------------------------------------- validation
def saved_validation_predictions() -> pd.DataFrame:
    out = []
    for c in CANDIDATES:
        v = _phase_file(c.key, "validation", "validation_predictions.csv")
        v = v[v.family == c.source_family].copy()
        v["key"] = c.key
        out.append(v[["row_id", "key", "y_true", "y_pred", "p_phishing"]])
    return pd.concat(out, ignore_index=True)


def validation_comparison(models: dict, Xv: pd.DataFrame, yv: pd.Series):
    """Metrics from the saved predictions + check that the loaded models reproduce them exactly."""
    saved = saved_validation_predictions()
    rows, cls, cms, checks, preds = [], [], [], [], []
    for c in CANDIDATES:
        s = saved[saved.key == c.key].set_index("row_id").loc[Xv.index]
        pred = models[c.key].predict(Xv)
        proba = positive_class_proba(models[c.key], Xv)
        checks.append({"key": c.key, "row_order_equal": bool(np.array_equal(s.index, Xv.index)),
                       "y_true_equal": bool(np.array_equal(s.y_true, yv)),
                       "y_pred_equal_saved": bool(np.array_equal(s.y_pred, pred)),
                       "p_phishing_max_abs_diff": float(np.max(np.abs(s.p_phishing.to_numpy() - proba)))})
        m = full_metrics(yv, s.y_pred, s.p_phishing)
        rows.append({"key": c.key, "model": c.name, **{f"val_{k}": v for k, v in m.items()}})
        for r in class_metrics(yv, s.y_pred):
            cls.append({"key": c.key, "model": c.name, **r})
        cms.append({"key": c.key, "model": c.name, "labels_order": str(LABELS),
                    **{k: m[k] for k in ("true_-1_pred_-1", "true_-1_pred_1", "true_1_pred_-1", "true_1_pred_1")}})
        preds.append(pd.DataFrame({"row_id": Xv.index, "key": c.key, "y_true": yv.to_numpy(),
                                   "y_pred": s.y_pred.to_numpy(), "p_phishing": s.p_phishing.to_numpy()}))
    return (pd.DataFrame(rows), pd.DataFrame(cls), pd.DataFrame(cms), pd.DataFrame(checks),
            pd.concat(preds, ignore_index=True))


# --------------------------------------------------------------------------- timing
def timing_benchmark(models: dict, Xt, yt, Xv, saved_pred: pd.DataFrame, n_repeats: int = N_TIMING_REPEATS):
    """clone() of each saved pipeline: 1 warm-up + n timed sequential repeats, 1 thread (D-040)."""
    raw, checks = [], []
    y = yt.to_numpy()
    for c in CANDIDATES:
        ref = saved_pred[saved_pred.key == c.key].set_index("row_id").loc[Xv.index, "y_pred"].to_numpy()
        # (a) equality check under the DEFAULT threading used for every saved prediction (Phases 4, 5, 7A)
        chk = clone(models[c.key]).fit(Xt, y)
        clf_new, clf_old = chk.named_steps["clf"], models[c.key].named_steps["clf"]
        with threadpool_limits(limits=1):  # (b) observation: same SAVED model, predicted with one thread
            one_thread = models[c.key].predict(Xv)
        checks.append({"key": c.key, "refit_predictions_equal_saved": bool(np.array_equal(chk.predict(Xv), ref)),
                       "params_equal_saved": repr(clf_new.get_params()) == repr(clf_old.get_params()),
                       "saved_model_rows_differing_when_predicted_with_1_thread": int((one_thread != ref).sum())})
        # (c) timed runs, one thread
        with threadpool_limits(limits=1):
            for r in range(-1, n_repeats):
                pipe = clone(models[c.key])
                t0 = time.perf_counter()
                pipe.fit(Xt, y)
                t1 = time.perf_counter()
                pipe.predict(Xv)
                t2 = time.perf_counter()
                positive_class_proba(pipe, Xv)
                t3 = time.perf_counter()
                if r == -1:  # untimed warm-up
                    continue
                raw.append({"key": c.key, "model": c.name, "repeat": r, "fit_time_s": t1 - t0,
                            "predict_time_s": t2 - t1, "predict_proba_time_s": t3 - t2,
                            "n_fit_rows": len(Xt), "n_predict_rows": len(Xv)})
    raw = pd.DataFrame(raw)
    summ = raw.groupby(["key", "model"], sort=False).agg(
        fit_time_s_median=("fit_time_s", "median"), fit_time_s_min=("fit_time_s", "min"),
        fit_time_s_max=("fit_time_s", "max"), predict_time_s_median=("predict_time_s", "median"),
        predict_time_s_min=("predict_time_s", "min"), predict_time_s_max=("predict_time_s", "max"),
        predict_proba_time_s_median=("predict_proba_time_s", "median"), n_repeats=("repeat", "size"),
        n_fit_rows=("n_fit_rows", "first"), n_predict_rows=("n_predict_rows", "first")).reset_index()
    summ["predict_time_per_row_us_median"] = 1e6 * summ.predict_time_s_median / summ.n_predict_rows
    summ["conditions"] = (f"clone() of saved pipeline; 1 untimed warm-up + {n_repeats} sequential repeats; "
                          "threadpoolctl limits=1; n_jobs as saved; time.perf_counter; fit = full training partition; "
                          "predict = validation partition; wall times vary between runs")
    return raw, summ, pd.DataFrame(checks)


def integrated_table(cv: pd.DataFrame, val: pd.DataFrame, timing: pd.DataFrame) -> pd.DataFrame:
    t = timing.set_index("key")
    v = val.set_index("key")
    rows = []
    for k in KEYS:
        r = cv.set_index("key").loc[k]
        rows.append({
            "key": k, "model": NAMES[k], "question": BY_KEY[k].question,
            "cv_accuracy_mean": r.cv_accuracy_mean, "cv_accuracy_sd": r.cv_accuracy_sd,
            "cv_macro_f1_mean": r.cv_macro_f1_mean, "cv_macro_f1_sd": r.cv_macro_f1_sd,
            "val_accuracy": v.loc[k, "val_accuracy"], "val_macro_f1": v.loc[k, "val_macro_f1"],
            "val_phishing_precision": v.loc[k, "val_phishing_precision"],
            "val_phishing_recall": v.loc[k, "val_phishing_recall"], "val_phishing_f1": v.loc[k, "val_phishing_f1"],
            "val_roc_auc": v.loc[k, "val_roc_auc"], "val_average_precision": v.loc[k, "val_average_precision"],
            "fit_time_s_median": t.loc[k, "fit_time_s_median"], "predict_time_s_median": t.loc[k, "predict_time_s_median"],
            "val_tp_true-1_pred-1": v.loc[k, "val_true_-1_pred_-1"], "val_fn_true-1_pred1": v.loc[k, "val_true_-1_pred_1"],
            "val_fp_true1_pred-1": v.loc[k, "val_true_1_pred_-1"], "val_tn_true1_pred1": v.loc[k, "val_true_1_pred_1"],
        })
    return pd.DataFrame(rows)
