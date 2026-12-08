"""Q2(d): controlled class-weight intervention (D-018), separate from the grid search.

LogisticRegression on one-hot, C = 1.0 fixed; only class_weight varies. Training partition, frozen
5 folds, out-of-fold predictions. Class weights are computed by sklearn inside each fit (fit rows only).
"""

from __future__ import annotations

import pandas as pd

from src.classification.models import config_id
from src.classification.tuning import evaluate_config
from src.evaluation.metrics import class_metrics

FIXED_C = 1.0
CONDITIONS = {"A_class_weight_None": None, "B_class_weight_balanced": "balanced"}


def intervention_configs() -> list[dict]:
    out = []
    for i, (name, cw) in enumerate(CONDITIONS.items()):
        cfg = {"estimator": "LogisticRegression", "representation": "onehot_sparse",
               "params": {"C": FIXED_C, "class_weight": cw}}
        out.append({"family": "imbalance_intervention", "grid_order": i, "condition": name,
                    "config_id": config_id("imbalance_intervention", cfg), **cfg})
    return out


def run_intervention(X, y, folds):
    """Returns (fold metrics, pooled class-level table, out-of-fold predictions)."""
    rows, pooled, oofs = [], [], []
    for cfg in intervention_configs():
        recs, oof = evaluate_config(cfg, X, y, folds)
        for r in recs:
            r["condition"] = cfg["condition"]
        rows.extend(recs)
        oof["condition"] = cfg["condition"]
        oofs.append(oof)
        for c in class_metrics(oof.y_true, oof.y_pred):
            pooled.append({"condition": cfg["condition"], "class_weight": str(cfg["params"]["class_weight"]),
                           "scope": "pooled out-of-fold (7,731 training rows)",
                           "class_prevalence": c["support"] / len(oof), **c})
    return pd.DataFrame(rows), pd.DataFrame(pooled), pd.concat(oofs, ignore_index=True)
