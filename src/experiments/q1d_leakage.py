"""Q1(d) controlled leakage demonstration — training partition + frozen 5-fold CV ONLY.

Condition VALID:
    per fold: [OneHot -> SelectKBest(chi2, k) -> LogisticRegression] fitted on the fit-fold rows only.

Condition DELIBERATELY INVALID — DATA LEAKAGE:
    SelectKBest(chi2, k) is fitted ONCE on the ENTIRE training partition (all five folds, including
    every held-out fold's labels) before CV. Then LogisticRegression is cross-validated on the
    globally selected columns with the same frozen folds.

Everything else is identical: same rows, folds, encoding schema (verified per fold), k, estimator
parameters and metrics. The settings below were fixed BEFORE the experiment was first run and must
not be tuned on its results. The external validation and test partitions are never accessed.

!!! The invalid function exists only to demonstrate the problem. Never use it elsewhere. !!!
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.feature_selection import SelectKBest, chi2
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from src.evaluation.metrics import classification_metrics
from src.preprocessing.pipelines import build_preprocessor
from src.protocol.config import POSITIVE_LABEL, RANDOM_STATE
from src.protocol.split_io import cv_splits, get_train_groups, get_xy

INVALID_LABEL = "DELIBERATELY INVALID — DATA LEAKAGE"
VALID_LABEL = "VALID (fold-internal selection)"

# ---- Pre-registered settings (fixed before the first run; not tuned) ----
K_SELECTED_FEATURES = 10  # of 68 one-hot columns
LOGREG_PARAMS = dict(C=1.0, l1_ratio=0.0, solver="lbfgs", max_iter=1000, random_state=RANDOM_STATE)
ENCODING = dict(representation="onehot", sparse=True, categories="auto")
PARTITION_USED = "train"


def make_estimator() -> LogisticRegression:
    """Diagnostic estimator for Q1(d). NOT the tuned Question 2 logistic regression."""
    return LogisticRegression(**LOGREG_PARAMS)


def make_selector() -> SelectKBest:
    return SelectKBest(score_func=chi2, k=K_SELECTED_FEATURES)


def load_training_cv():
    """Training partition, frozen folds and groups. The only data access of this experiment."""
    X, y = get_xy(PARTITION_USED)
    folds = cv_splits()
    groups = get_train_groups().to_numpy()
    return X, y, folds, groups


def _proba_positive(clf, Z) -> np.ndarray:
    return clf.predict_proba(Z)[:, list(clf.classes_).index(POSITIVE_LABEL)]


def _fold_record(condition, k, fit, held, y, y_pred, selected, groups) -> dict:
    rec = {"condition": condition, "fold": k, "n_fit_rows": len(fit), "n_heldout_rows": len(held),
           "n_shared_groups_fit_heldout": len(set(groups[fit]) & set(groups[held]))}
    rec.update(classification_metrics(y[held], y_pred))
    rec["selected_features"] = "|".join(selected)
    return rec


def run_valid(X: pd.DataFrame, y: pd.Series, folds, groups):
    """VALID: encoding + feature selection + model all fitted inside each training fold."""
    yv = y.to_numpy()
    pipe = Pipeline([("prep", build_preprocessor(**ENCODING)), ("select", make_selector()),
                     ("clf", make_estimator())])
    records, preds = [], []
    for k, (fit, held) in enumerate(folds):
        model = clone(pipe).fit(X.iloc[fit], yv[fit])
        y_pred = model.predict(X.iloc[held])
        selected = list(model[:-1].get_feature_names_out())
        records.append(_fold_record("valid", k, fit, held, yv, y_pred, selected, groups))
        preds.append(pd.DataFrame({"row_id": X.index[held], "cv_fold": k, "y_true": yv[held],
                                   "condition": "valid", "y_pred": y_pred,
                                   "p_phishing": _proba_positive(model[-1], model[:-1].transform(X.iloc[held]))}))
    return records, pd.concat(preds, ignore_index=True)


def run_deliberately_invalid_global_selection(X: pd.DataFrame, y: pd.Series, folds, groups):
    """DELIBERATELY INVALID — DATA LEAKAGE.

    The supervised selector sees the labels of ALL training rows, including the rows that later
    serve as held-out folds. Only for the Q1(d) demonstration.
    """
    yv = y.to_numpy()
    encoder = build_preprocessor(**ENCODING).fit(X)  # unsupervised; schema verified identical below
    Z = encoder.transform(X)
    leaky_selector = make_selector().fit(Z, yv)  # <-- LEAK: uses held-out-fold labels
    Zs = leaky_selector.transform(Z)
    selected = list(leaky_selector.get_feature_names_out(encoder.get_feature_names_out()))
    records, preds, schema_checks = [], [], []
    for k, (fit, held) in enumerate(folds):
        # Same encoding as the valid condition? (fold-fitted encoder vs global encoder)
        fold_enc = build_preprocessor(**ENCODING).fit(X.iloc[fit])
        same = (list(fold_enc.get_feature_names_out()) == list(encoder.get_feature_names_out())
                and (fold_enc.transform(X) != Z).nnz == 0)
        schema_checks.append(bool(same))
        clf = make_estimator().fit(Zs[fit], yv[fit])
        y_pred = clf.predict(Zs[held])
        records.append(_fold_record("invalid", k, fit, held, yv, y_pred, selected, groups))
        preds.append(pd.DataFrame({"row_id": X.index[held], "cv_fold": k, "y_true": yv[held],
                                   "condition": "invalid", "y_pred": y_pred,
                                   "p_phishing": _proba_positive(clf, Zs[held])}))
    return records, pd.concat(preds, ignore_index=True), schema_checks


def run_experiment():
    """Run both conditions on identical rows/folds. Returns (fold_results, predictions, diagnostics)."""
    X, y, folds, groups = load_training_cv()
    rec_v, pred_v = run_valid(X, y, folds, groups)
    rec_i, pred_i, schema_checks = run_deliberately_invalid_global_selection(X, y, folds, groups)
    results = pd.DataFrame(rec_v + rec_i)
    global_sel = set(rec_i[0]["selected_features"].split("|"))
    jacc = []
    for r in rec_v:
        s = set(r["selected_features"].split("|"))
        jacc.append(len(s & global_sel) / len(s | global_sel))
    results["jaccard_with_global_selection"] = jacc + [1.0] * len(rec_i)
    results.insert(1, "condition_label", results["condition"].map({"valid": VALID_LABEL, "invalid": INVALID_LABEL}))
    diagnostics = {
        "n_training_rows": int(len(X)),
        "encoding_identical_across_conditions_per_fold": schema_checks,
        "identical_heldout_rows_across_conditions": bool(
            (pred_v.sort_values(["cv_fold", "row_id"])["row_id"].to_numpy()
             == pred_i.sort_values(["cv_fold", "row_id"])["row_id"].to_numpy()).all()),
        "global_selected_features": sorted(global_sel),
    }
    return results, pd.concat([pred_v, pred_i], ignore_index=True), diagnostics


# --------------------------------------------------------------------------- #
# Descriptive diagnostics (added after the first run; they do NOT change either condition)
# --------------------------------------------------------------------------- #
def selection_score_table(X: pd.DataFrame, y: pd.Series, folds) -> pd.DataFrame:
    """chi2 score and rank of every one-hot column: global (all training rows, the leaky fit) and
    per CV fit set (the valid fits). Explains whether the leak could change the selected set."""
    yv = y.to_numpy()
    rows = []
    sets = [("global_all_training_rows", np.arange(len(X)))] + [(f"fold_{k}_fit_rows", fit) for k, (fit, _) in enumerate(folds)]
    for name, idx in sets:
        enc = build_preprocessor(**ENCODING).fit(X.iloc[idx])
        sel = make_selector().fit(enc.transform(X.iloc[idx]), yv[idx])
        scores = pd.Series(sel.scores_, index=enc.get_feature_names_out())
        ranks = scores.rank(ascending=False, method="first").astype(int)
        support = pd.Series(sel.get_support(), index=scores.index)
        for col in scores.index:
            rows.append({"fit_set": name, "n_rows": len(idx), "onehot_column": col, "chi2_score": scores[col],
                         "rank": ranks[col], "selected": bool(support[col])})
    return pd.DataFrame(rows).sort_values(["fit_set", "rank"]).reset_index(drop=True)


def selection_margin_summary(scores: pd.DataFrame) -> pd.DataFrame:
    out = []
    for name, g in scores.groupby("fit_set", sort=False):
        g = g.sort_values("rank")
        s_k = g["chi2_score"].iloc[K_SELECTED_FEATURES - 1]
        s_k1 = g["chi2_score"].iloc[K_SELECTED_FEATURES]
        out.append({"fit_set": name, "n_rows": int(g["n_rows"].iloc[0]),
                    f"rank{K_SELECTED_FEATURES}_column": g["onehot_column"].iloc[K_SELECTED_FEATURES - 1],
                    f"rank{K_SELECTED_FEATURES}_chi2": s_k,
                    f"rank{K_SELECTED_FEATURES + 1}_column": g["onehot_column"].iloc[K_SELECTED_FEATURES],
                    f"rank{K_SELECTED_FEATURES + 1}_chi2": s_k1,
                    "gap_chi2": s_k - s_k1, "ratio": s_k / s_k1})
    return pd.DataFrame(out)


def prediction_agreement(preds: pd.DataFrame) -> pd.DataFrame:
    """Row-level comparison of the two conditions on identical held-out rows."""
    v = preds[preds.condition == "valid"].set_index(["cv_fold", "row_id"]).sort_index()
    i = preds[preds.condition == "invalid"].set_index(["cv_fold", "row_id"]).sort_index()
    assert v.index.equals(i.index)
    rows = []
    for k in sorted(v.index.get_level_values(0).unique()):
        a, b = v.loc[k], i.loc[k]
        rows.append({"fold": k, "n_heldout_rows": len(a),
                     "n_rows_different_prediction": int((a.y_pred != b.y_pred).sum()),
                     "max_abs_diff_p_phishing": float((a.p_phishing - b.p_phishing).abs().max())})
    return pd.DataFrame(rows)
