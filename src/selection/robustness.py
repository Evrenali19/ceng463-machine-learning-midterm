"""Q5(b): missing-feature robustness on Validation with the frozen pipelines (D-041).

Masks are MCAR over predictor cells: exactly round(s * n_rows * 30) cells per (severity, repetition), drawn
without replacement with seed = 7000 + 100 * percent + repetition. The same masks are applied to every model.
NaN is handled by each pipeline's TRAINING-fitted SimpleImputer(most_frequent); nothing is refitted.
"""

from __future__ import annotations

import joblib
import numpy as np
import pandas as pd

from src.evaluation.metrics import full_metrics, positive_class_proba
from src.selection.data import CANDIDATES

SEVERITIES = (0.0, 0.05, 0.10, 0.20)
N_REPETITIONS = 10
SEED_BASE = 7000
REPORT_METRICS = ["macro_f1", "accuracy", "phishing_precision", "phishing_recall", "phishing_f1",
                  "legitimate_f1", "roc_auc", "average_precision"]

PROTOCOL = {
    "scenario": "feature-extraction failure: predictor values replaced by NaN (missing completely at random over cells)",
    "partition": "validation (1,660 rows, frozen Phase 2 assignment, original row order)",
    "columns_corrupted": "the 30 original predictors only; target, row_id, group_id and split metadata are never in X",
    "severities_fraction_of_predictor_cells": list(SEVERITIES),
    "repetitions_per_nonzero_severity": N_REPETITIONS,
    "cells_per_mask": "exactly round(severity * n_rows * 30), chosen uniformly without replacement",
    "seed_rule": "numpy.random.default_rng(7000 + 100 * severity_percent + repetition); repetition = 0..9",
    "same_masks_for_all_models": True,
    "category_0": "valid code; never treated as missing (imputer missing_values = NaN only)",
    "missing_value_handling": "saved pipelines unchanged: training-fitted SimpleImputer(strategy='most_frequent') "
                              "replaces NaN with the Train mode of that feature, then the training-fitted one-hot encoder",
    "refitting": "none (verified: joblib.hash of each pipeline identical before and after; imputer statistics unchanged)",
    "metrics": REPORT_METRICS,
    "summary": "mean and sample SD (ddof=1) over repetitions; change relative to clean validation",
    "robustness_summary_formula": "RS_macro_f1 = (1/3) * sum over s in {0.05, 0.10, 0.20} of "
                                  "[mean_r MacroF1(s, r) - MacroF1(clean)]",
    "auxiliary_summaries": ["RS_accuracy (same formula with accuracy)", "mean Macro-F1 over the three nonzero severities",
                            "retention = mean corrupted Macro-F1 / clean Macro-F1"],
    "formula_fixed_before_computation": "D-041 (docs/experimental_decisions.md)",
}


def seed_for(severity: float, rep: int) -> int:
    return SEED_BASE + 100 * int(round(severity * 100)) + rep


def make_mask(n_rows: int, n_cols: int, severity: float, rep: int) -> np.ndarray:
    mask = np.zeros(n_rows * n_cols, dtype=bool)
    n = int(round(severity * n_rows * n_cols))
    if n:
        rng = np.random.default_rng(seed_for(severity, rep))
        mask[rng.choice(n_rows * n_cols, size=n, replace=False)] = True
    return mask.reshape(n_rows, n_cols)


def all_masks(n_rows: int, n_cols: int) -> dict[tuple[float, int], np.ndarray]:
    out = {(0.0, 0): np.zeros((n_rows, n_cols), dtype=bool)}
    for s in SEVERITIES[1:]:
        for r in range(N_REPETITIONS):
            out[(s, r)] = make_mask(n_rows, n_cols, s, r)
    return out


def mask_key(s: float, r: int) -> str:
    return f"severity_{int(round(s * 100)):02d}pct_rep_{r}"


def corrupt(X: pd.DataFrame, mask: np.ndarray) -> pd.DataFrame:
    Xc = X.astype(np.float64).copy()
    Xc = Xc.mask(pd.DataFrame(mask, index=X.index, columns=X.columns))
    return Xc


def mask_summary(masks: dict, columns: list[str]) -> tuple[pd.DataFrame, pd.DataFrame]:
    rows, per_feat = [], []
    for (s, r), m in masks.items():
        rows.append({"mask": mask_key(s, r), "severity": s, "repetition": r, "seed": seed_for(s, r) if s else None,
                     "n_cells": m.size, "n_missing": int(m.sum()), "realized_rate": float(m.mean()),
                     "rows_with_any_missing": int(m.any(1).sum()), "max_missing_in_one_row": int(m.sum(1).max()),
                     "min_missing_per_feature": int(m.sum(0).min()), "max_missing_per_feature": int(m.sum(0).max())})
        if s:
            per_feat += [{"mask": mask_key(s, r), "severity": s, "repetition": r, "feature": f, "n_missing": int(v)}
                         for f, v in zip(columns, m.sum(0))]
    return pd.DataFrame(rows), pd.DataFrame(per_feat)


def imputation_check(models: dict, X: pd.DataFrame, mask: np.ndarray) -> list[dict]:
    """Pipeline transform of the corrupted X == transform of X with NaN replaced by the saved Train modes."""
    Xc = corrupt(X, mask)
    out = []
    for c in CANDIDATES:
        prep = models[c.key].named_steps["prep"]
        imp = prep.named_transformers_["cat"].named_steps["impute"]
        manual = Xc.fillna(pd.Series(imp.statistics_, index=X.columns))
        a, b = prep.transform(Xc), prep.transform(manual)
        a = a.toarray() if hasattr(a, "toarray") else a
        b = b.toarray() if hasattr(b, "toarray") else b
        out.append({"key": c.key, "nan_in_transformed_output": bool(np.isnan(a).any()),
                    "transform_equals_train_mode_fill": bool(np.array_equal(a, b)),
                    "n_nan_input_cells": int(mask.sum())})
    return out


def run(models: dict, X: pd.DataFrame, y: pd.Series, masks: dict):
    """Repetition-level metrics and row-level predictions for every (model, severity, repetition)."""
    hashes_before = {k: joblib.hash(m) for k, m in models.items()}
    rows, preds = [], []
    yv = y.to_numpy()
    for (s, r), m in masks.items():
        Xc = corrupt(X, m)
        for c in CANDIDATES:
            pipe = models[c.key]
            yp = pipe.predict(Xc)
            pp = positive_class_proba(pipe, Xc)
            met = full_metrics(yv, yp, pp)
            rows.append({"key": c.key, "model": c.name, "severity": s, "repetition": r, "mask": mask_key(s, r),
                         "realized_rate": float(m.mean()), **{k: met[k] for k in REPORT_METRICS},
                         **{k: met[k] for k in ("true_-1_pred_-1", "true_-1_pred_1", "true_1_pred_-1", "true_1_pred_1")}})
            preds.append(pd.DataFrame({"mask": mask_key(s, r), "key": c.key, "row_id": X.index,
                                       "y_pred": yp.astype(np.int8), "p_phishing": pp.astype(np.float32)}))
    hashes_after = {k: joblib.hash(m) for k, m in models.items()}
    unchanged = {k: hashes_before[k] == hashes_after[k] for k in models}
    return pd.DataFrame(rows), pd.concat(preds, ignore_index=True), unchanged


def summarize(rep: pd.DataFrame) -> pd.DataFrame:
    clean = rep[rep.severity == 0].set_index("key")
    out = []
    for (k, s), g in rep.groupby(["key", "severity"], sort=False):
        rec = {"key": k, "model": g.model.iloc[0], "severity": s, "n_repetitions": len(g)}
        for m in REPORT_METRICS:
            rec[f"{m}_mean"] = g[m].mean()
            rec[f"{m}_sd"] = g[m].std(ddof=1) if len(g) > 1 else 0.0
            rec[f"{m}_min"] = g[m].min()
            rec[f"{m}_max"] = g[m].max()
        rec["delta_macro_f1_vs_clean"] = rec["macro_f1_mean"] - clean.loc[k, "macro_f1"]
        rec["delta_accuracy_vs_clean"] = rec["accuracy_mean"] - clean.loc[k, "accuracy"]
        rec["delta_phishing_recall_vs_clean"] = rec["phishing_recall_mean"] - clean.loc[k, "phishing_recall"]
        out.append(rec)
    return pd.DataFrame(out)


def robustness_scores(summary: pd.DataFrame) -> pd.DataFrame:
    """Numeric robustness summary (formula fixed in D-041 before computation)."""
    out = []
    for k, g in summary.groupby("key", sort=False):
        nz = g[g.severity > 0]
        clean = g[g.severity == 0].iloc[0]
        out.append({"key": k, "model": g.model.iloc[0],
                    "clean_macro_f1": clean.macro_f1_mean, "clean_accuracy": clean.accuracy_mean,
                    "RS_macro_f1": nz.delta_macro_f1_vs_clean.mean(),
                    "RS_accuracy": nz.delta_accuracy_vs_clean.mean(),
                    "mean_corrupted_macro_f1": nz.macro_f1_mean.mean(),
                    "mean_corrupted_accuracy": nz.accuracy_mean.mean(),
                    "retention_macro_f1": nz.macro_f1_mean.mean() / clean.macro_f1_mean,
                    "formula": PROTOCOL["robustness_summary_formula"]})
    return pd.DataFrame(out)
