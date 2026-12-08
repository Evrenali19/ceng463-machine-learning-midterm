"""Decision-threshold analysis (D-020). Rule: predict Phishing (-1) if p(Phishing) >= t.

t* is chosen on TRAINING out-of-fold probabilities only (argmax OOF Macro-F1; ties -> closest to 0.5).
Validation is then evaluated once at t = 0.5 (baseline) and once at t*.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.evaluation.metrics import NEGATIVE_LABEL, POSITIVE_LABEL, full_metrics

DEFAULT_THRESHOLD = 0.5
CANDIDATES = np.round(np.arange(0.10, 0.9001, 0.05), 2)


def predict_at(p_phishing, t: float) -> np.ndarray:
    return np.where(np.asarray(p_phishing) >= t, POSITIVE_LABEL, NEGATIVE_LABEL)


def oof_threshold_table(oof: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for t in CANDIDATES:
        m = full_metrics(oof.y_true, predict_at(oof.p_phishing, t))
        rows.append({"data": "training out-of-fold", "threshold": float(t), **m})
    return pd.DataFrame(rows)


def select_threshold(table: pd.DataFrame) -> float:
    best = table.macro_f1.max()
    tied = table[(best - table.macro_f1) < 1e-12].copy()
    tied["dist"] = (tied.threshold - DEFAULT_THRESHOLD).abs()
    return float(tied.sort_values(["dist", "threshold"]).threshold.iloc[0])


def validation_at(y_val, p_val, thresholds: dict) -> pd.DataFrame:
    return pd.DataFrame([{"data": "validation (evaluated once per threshold)", "threshold_role": role,
                          "threshold": float(t), **full_metrics(y_val, predict_at(p_val, t))}
                         for role, t in thresholds.items()])
