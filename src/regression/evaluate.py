"""Refit each selected configuration on ALL training rows and evaluate it ONCE on validation (D-032)."""

from __future__ import annotations

import json
from importlib.metadata import version

import joblib
import numpy as np
import pandas as pd

from src.regression.metrics import regression_metrics, residuals
from src.regression.models import FAMILY_NAMES, make_pipeline


def cfg_from_selected(row) -> dict:
    return {"family": row.family, "config_id": row.config_id, "representation": row.representation,
            "params": json.loads(row.params), "estimator": row.estimator}


def refit_and_validate(selected: pd.DataFrame, X_train, y_train, X_val, y_val, meta_val: pd.DataFrame, model_dir):
    model_dir.mkdir(parents=True, exist_ok=True)
    metric_rows, pred_frames, fitted = [], [], {}
    for row in selected.itertuples(index=False):
        cfg = cfg_from_selected(row)
        pipe = make_pipeline(cfg, n_jobs=1)
        pipe.fit(X_train, y_train.to_numpy(dtype=float))
        fitted[row.family] = pipe
        p_val = pipe.predict(X_val)
        p_tr = pipe.predict(X_train)
        for data, yt, yp in (("validation", y_val, p_val), ("training (resubstitution, full Train refit)", y_train, p_tr)):
            metric_rows.append({"family": row.family, "model": FAMILY_NAMES[row.family], "config_id": row.config_id,
                                "data": data, **regression_metrics(yt, yp)})
        pred_frames.append(pd.DataFrame({"family": row.family, "row_id": meta_val.row_id.to_numpy(),
                                         "date": meta_val.date.to_numpy(), "local_date": meta_val.local_date.to_numpy(),
                                         "y_true": y_val.to_numpy(dtype=float), "y_pred": p_val,
                                         "residual": residuals(y_val, p_val)}))
        joblib.dump(pipe, model_dir / f"{row.family}.joblib")
        (model_dir / f"{row.family}.json").write_text(json.dumps({
            "family": row.family, "config_id": row.config_id, "params": cfg["params"],
            "representation": row.representation, "fitted_on": "all training-partition rows (Phase 6)",
            "sklearn_version": version("scikit-learn")}, indent=2, default=str) + "\n", encoding="utf-8")
    preds = pd.concat(pred_frames, ignore_index=True)
    preds["abs_residual"] = np.abs(preds.residual)
    return pd.DataFrame(metric_rows), preds, fitted
