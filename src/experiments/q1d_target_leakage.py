"""Q1(d) — SECOND demonstration: direct target-derived feature leakage.

CHRONOLOGY: this demonstration was ADDED AFTER the student reviewed the zero measured difference of
the first demonstration (global feature-selection leakage, ``q1d_leakage.py``). The first
demonstration is unchanged. Settings below were fixed before this experiment's first run (D-015).

Data: training partition (7,731 rows) and its frozen 5 CV folds only. Validation/test never accessed.

Condition VALID BASELINE (features only):
    per fold: production one-hot preprocessor fitted on the fit rows -> LogisticRegression.
    Held-out labels are used for scoring only.

Condition DELIBERATELY INVALID — TARGET LEAKAGE:
    identical, plus exactly ONE appended column
        leaked_target_is_phishing = (Result == -1).astype(int)
    built from the TRUE labels of the fit rows AND of the held-out rows. Using held-out labels to
    build a predictor is forbidden in any real evaluation: each held-out example carries its answer.

Artificial educational construction. Never a deployable classifier. Never reuse this code.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import sparse as sp
from sklearn.metrics import confusion_matrix

from src.evaluation.metrics import LABELS, classification_metrics
from src.experiments import q1d_leakage as Q1
from src.preprocessing.pipelines import build_preprocessor
from src.protocol.config import POSITIVE_LABEL

ADDED_AFTER_FIRST_DEMONSTRATION = True
CHRONOLOGY = ("Added after the student reviewed the first Q1(d) demonstration (global chi2 feature "
              "selection), whose measured difference was exactly zero. First demonstration unchanged.")
VALID_LABEL = "VALID BASELINE (features only)"
INVALID_LABEL = "DELIBERATELY INVALID — TARGET LEAKAGE"
LEAKED_COLUMN = "leaked_target_is_phishing"
LEAKED_COLUMN_DEFINITION = "(Result == -1).astype(int)"

# Same encoding and estimator settings as the first demonstration; no feature selection here so that
# the ONLY difference between the conditions is the appended column (D-015).
ENCODING = Q1.ENCODING
LOGREG_PARAMS = Q1.LOGREG_PARAMS
FEATURE_SELECTION = None


def make_estimator():
    return Q1.make_estimator()


def forbidden_leaked_target_column(y_rows: np.ndarray) -> sp.csr_matrix:
    """FORBIDDEN in real evaluation: turns the TRUE labels of the given rows into a predictor.

    Called for fit rows and — deliberately — for held-out rows."""
    return sp.csr_matrix((np.asarray(y_rows) == POSITIVE_LABEL).astype(np.float64).reshape(-1, 1))


def _confusion(y_true, y_pred) -> dict:
    cm = confusion_matrix(y_true, y_pred, labels=LABELS)  # rows = true [-1, 1], cols = predicted
    return {"tp_phishing": int(cm[0, 0]), "fn_phishing": int(cm[0, 1]),
            "fp_phishing": int(cm[1, 0]), "tn_phishing": int(cm[1, 1])}


def run_target_leakage_experiment():
    """Returns (fold_results, predictions, diagnostics). Training partition + frozen folds only."""
    X, y, folds, groups = Q1.load_training_cv()
    yv = y.to_numpy()
    records, preds = [], []
    for k, (fit, held) in enumerate(folds):
        # One preprocessor per fold, fitted on the fit rows only, shared by both conditions,
        # so the encoding is identical by construction.
        prep = build_preprocessor(**ENCODING).fit(X.iloc[fit])
        Z_fit, Z_held = prep.transform(X.iloc[fit]), prep.transform(X.iloc[held])
        shared = len(set(groups[fit]) & set(groups[held]))

        # ---- VALID BASELINE: labels used for fitting (fit rows) and scoring (held-out rows) only
        clf_v = make_estimator().fit(Z_fit, yv[fit])
        pred_v = clf_v.predict(Z_held)
        p_v = clf_v.predict_proba(Z_held)[:, list(clf_v.classes_).index(POSITIVE_LABEL)]

        # ---- DELIBERATELY INVALID — TARGET LEAKAGE
        L_fit = forbidden_leaked_target_column(yv[fit])
        L_held = forbidden_leaked_target_column(yv[held])  # <-- held-out labels used as a predictor
        clf_i = make_estimator().fit(sp.hstack([Z_fit, L_fit], format="csr"), yv[fit])
        Zi_held = sp.hstack([Z_held, L_held], format="csr")
        pred_i = clf_i.predict(Zi_held)
        p_i = clf_i.predict_proba(Zi_held)[:, list(clf_i.classes_).index(POSITIVE_LABEL)]
        coef = clf_i.coef_.ravel()
        abs_rank = int((np.abs(coef) > abs(coef[-1])).sum()) + 1

        for cond, pred, n_cols, extra in (
            ("valid", pred_v, Z_fit.shape[1], {}),
            ("invalid", pred_i, Z_fit.shape[1] + 1,
             {"leaked_column_coefficient": float(coef[-1]), "leaked_column_abs_coef_rank": abs_rank,
              "max_abs_coef_other_columns": float(np.abs(coef[:-1]).max())}),
        ):
            rec = {"condition": cond, "condition_label": VALID_LABEL if cond == "valid" else INVALID_LABEL,
                   "fold": k, "n_fit_rows": len(fit), "n_heldout_rows": len(held),
                   "n_shared_groups_fit_heldout": shared, "n_input_columns": n_cols}
            rec.update(classification_metrics(yv[held], pred))
            rec.update(_confusion(yv[held], pred))
            rec["n_heldout_pred_differs_from_valid"] = int((pred != pred_v).sum())
            rec.update(extra)
            records.append(rec)
        preds.append(pd.DataFrame({"row_id": X.index[held], "cv_fold": k, "y_true": yv[held],
                                   "valid_y_pred": pred_v, "valid_p_phishing": p_v,
                                   "invalid_y_pred": pred_i, "invalid_p_phishing": p_i,
                                   LEAKED_COLUMN: L_held.toarray().ravel().astype(int)}))
    results = pd.DataFrame(records)
    predictions = pd.concat(preds, ignore_index=True)
    diagnostics = {
        "n_training_rows": int(len(X)),
        "n_heldout_predictions_per_condition": int(len(predictions)),
        "leaked_column_equals_label_indicator": bool(
            (predictions[LEAKED_COLUMN] == (predictions.y_true == POSITIVE_LABEL).astype(int)).all()),
        "n_rows_prediction_changed": int((predictions.valid_y_pred != predictions.invalid_y_pred).sum()),
        "invalid_pred_equals_leaked_column_rows": int(
            ((predictions.invalid_y_pred == POSITIVE_LABEL).astype(int) == predictions[LEAKED_COLUMN]).sum()),
    }
    return results, predictions, diagnostics


def pooled_confusion(results: pd.DataFrame) -> pd.DataFrame:
    """Long-format confusion matrices per fold and pooled (labels -1 = Phishing, 1 = Legitimate)."""
    rows = []
    for (cond, fold), g in list(results.groupby(["condition", "fold"])) + [
            ((c, "pooled"), results[results.condition == c]) for c in ("valid", "invalid")]:
        tp, fn, fp, tn = (int(g[c].sum()) for c in ("tp_phishing", "fn_phishing", "fp_phishing", "tn_phishing"))
        for t, p, n in ((-1, -1, tp), (-1, 1, fn), (1, -1, fp), (1, 1, tn)):
            rows.append({"condition": cond, "fold": fold, "true_label": t, "predicted_label": p, "count": n})
    return pd.DataFrame(rows)
