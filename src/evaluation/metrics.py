"""Classification metrics with an explicit positive class (Phishing = -1).

scikit-learn's default ``pos_label=1`` would silently report the LEGITIMATE class here, so every
positive-class metric passes ``pos_label=POSITIVE_LABEL`` explicitly.
"""

from __future__ import annotations

import numpy as np
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score

from src.protocol.config import POSITIVE_LABEL, TARGET_LABELS

LABELS = sorted(TARGET_LABELS)  # [-1, 1]
NEGATIVE_LABEL = [c for c in LABELS if c != POSITIVE_LABEL][0]


def classification_metrics(y_true, y_pred) -> dict:
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "macro_f1": f1_score(y_true, y_pred, average="macro", labels=LABELS),
        "phishing_precision": precision_score(y_true, y_pred, pos_label=POSITIVE_LABEL, zero_division=0),
        "phishing_recall": recall_score(y_true, y_pred, pos_label=POSITIVE_LABEL, zero_division=0),
        "phishing_f1": f1_score(y_true, y_pred, pos_label=POSITIVE_LABEL, zero_division=0),
        # reported to make the effect of the positive-class choice visible
        "legitimate_f1": f1_score(y_true, y_pred, pos_label=NEGATIVE_LABEL, zero_division=0),
    }


METRIC_NAMES = list(classification_metrics([1, -1], [1, -1]).keys())


# --------------------------------------------------------------------------- #
# Phase 4 additions (Q2). The functions above are unchanged.
# --------------------------------------------------------------------------- #
from sklearn.metrics import auc, average_precision_score, confusion_matrix, precision_recall_curve, roc_auc_score  # noqa: E402

CLASS_NAMES = {-1: "Phishing (-1)", 1: "Legitimate (1)"}


def positive_class_proba(estimator, X) -> np.ndarray:
    """P(Phishing) using the column of ``estimator.classes_`` equal to POSITIVE_LABEL (never by position)."""
    classes = list(estimator.classes_)
    if POSITIVE_LABEL not in classes:
        raise ValueError(f"positive label {POSITIVE_LABEL} not in classes_ {classes}")
    return estimator.predict_proba(X)[:, classes.index(POSITIVE_LABEL)]


def is_phishing(y_true) -> np.ndarray:
    return (np.asarray(y_true) == POSITIVE_LABEL).astype(int)


def score_metrics(y_true, p_phishing) -> dict:
    """Threshold-free metrics on P(Phishing). Undefined (NaN) if only one class is present."""
    t = is_phishing(y_true)
    p = np.asarray(p_phishing, dtype=float)
    if t.min() == t.max():
        return {"roc_auc": float("nan"), "average_precision": float("nan"), "pr_auc_trapezoid": float("nan")}
    prec, rec, _ = precision_recall_curve(t, p)
    return {"roc_auc": roc_auc_score(t, p),
            "average_precision": average_precision_score(t, p),  # step-wise sum (no interpolation)
            "pr_auc_trapezoid": auc(rec, prec)}                  # trapezoidal area under the PR curve


def confusion_counts(y_true, y_pred) -> dict:
    """Rows = true, columns = predicted, label order LABELS = [-1, 1]."""
    cm = confusion_matrix(y_true, y_pred, labels=LABELS)
    return {"true_-1_pred_-1": int(cm[0, 0]), "true_-1_pred_1": int(cm[0, 1]),
            "true_1_pred_-1": int(cm[1, 0]), "true_1_pred_1": int(cm[1, 1])}


def class_metrics(y_true, y_pred) -> list[dict]:
    """Per-class precision / recall / F1 / support / error rate, each class treated as positive in turn."""
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    out = []
    for c in LABELS:
        support = int((y_true == c).sum())
        out.append({"class": c, "class_name": CLASS_NAMES[c],
                    "precision": precision_score(y_true, y_pred, pos_label=c, zero_division=0),
                    "recall": recall_score(y_true, y_pred, pos_label=c, zero_division=0),
                    "f1": f1_score(y_true, y_pred, pos_label=c, zero_division=0),
                    "support": support, "n_predicted": int((y_pred == c).sum()),
                    "n_errors": int(((y_true == c) & (y_pred != c)).sum()),
                    "error_rate": float(((y_true == c) & (y_pred != c)).sum() / support) if support else float("nan")})
    return out


def full_metrics(y_true, y_pred, p_phishing=None) -> dict:
    """classification_metrics + legitimate precision/recall + confusion counts + score metrics."""
    m = classification_metrics(y_true, y_pred)
    m["legitimate_precision"] = precision_score(y_true, y_pred, pos_label=NEGATIVE_LABEL, zero_division=0)
    m["legitimate_recall"] = recall_score(y_true, y_pred, pos_label=NEGATIVE_LABEL, zero_division=0)
    m.update(confusion_counts(y_true, y_pred))
    if p_phishing is not None:
        m.update(score_metrics(y_true, p_phishing))
    return m
