"""Refit each selected Q4 pipeline on the full training partition, evaluate it ONCE on validation (D-023).

Also records resubstitution (training) metrics of the same refitted pipeline. The test partition is never
requested.
"""

from __future__ import annotations

import json
import time
import warnings

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.metrics import precision_recall_curve, roc_curve

from src.evaluation.metrics import CLASS_NAMES, LABELS, class_metrics, full_metrics, is_phishing, positive_class_proba
from src.trees.models import FAMILY_NAMES, make_pipeline


def cfg_from_selected(row) -> dict:
    return {"family": row["family"], "config_id": row["config_id"], "grid_order": int(row["grid_order"]),
            "estimator": row["estimator"], "representation": row["representation"], "params": json.loads(row["params"])}


def refit_and_validate(selected: pd.DataFrame, X_train, y_train, X_val, y_val, model_dir):
    """Returns dict of DataFrames (metrics, train_metrics, class_metrics, confusion, predictions, curves, costs)
    and the fitted pipelines."""
    model_dir.mkdir(parents=True, exist_ok=True)
    out = {k: [] for k in ("metrics", "class_metrics", "confusion", "predictions", "curves", "costs")}
    fitted = {}
    yt, yv = y_train.to_numpy(), y_val.to_numpy()
    for _, row in selected.iterrows():
        cfg = cfg_from_selected(row)
        fam = cfg["family"]
        with warnings.catch_warnings(record=True) as ws:
            warnings.simplefilter("always")
            pipe = make_pipeline(cfg)
            t0 = time.perf_counter()
            pipe.fit(X_train, yt)
            t1 = time.perf_counter()
            y_pred = pipe.predict(X_val)
            t2 = time.perf_counter()
            p = positive_class_proba(pipe, X_val)
            tr_pred = pipe.predict(X_train)
            tr_p = positive_class_proba(pipe, X_train)
        fitted[fam] = pipe
        base = {"family": fam, "model": FAMILY_NAMES[fam], "config_id": cfg["config_id"]}
        out["metrics"].append({**base, "data": "validation", "n_rows": len(yv), **full_metrics(yv, y_pred, p)})
        out["metrics"].append({**base, "data": "training (resubstitution, full Train refit)", "n_rows": len(yt),
                               **full_metrics(yt, tr_pred, tr_p)})
        for c in class_metrics(yv, y_pred):
            out["class_metrics"].append({**base, **c})
        for t in LABELS:
            for q in LABELS:
                out["confusion"].append({**base, "true_label": t, "true_name": CLASS_NAMES[t], "predicted_label": q,
                                         "predicted_name": CLASS_NAMES[q], "count": int(((yv == t) & (y_pred == q)).sum())})
        out["predictions"].append(pd.DataFrame({"row_id": X_val.index, "family": fam, "y_true": yv, "y_pred": y_pred,
                                                "p_phishing": p, "p_legitimate": 1 - p}))
        tgt = is_phishing(yv)
        fpr, tpr, thr = roc_curve(tgt, p)
        out["curves"].append(pd.DataFrame({"family": fam, "curve": "roc", "x": fpr, "y": tpr, "threshold": thr}))
        prec, rec, thr2 = precision_recall_curve(tgt, p)
        out["curves"].append(pd.DataFrame({"family": fam, "curve": "pr", "x": rec, "y": prec,
                                           "threshold": np.append(thr2, np.nan)}))
        out["costs"].append({**base, "stage": "final_refit_on_train (single run)", "n_fit_rows": len(yt),
                             "fit_time_s": t1 - t0, "n_predict_rows": len(yv), "predict_time_s": t2 - t1,
                             "n_warnings": len(ws)})
        path = model_dir / f"{fam}.joblib"
        joblib.dump(pipe, path)
        (model_dir / f"{fam}.json").write_text(json.dumps({
            "family": fam, "config": cfg, "fitted_on": f"training partition ({len(yt):,} rows)",
            "sklearn_version": sklearn.__version__, "classes_": [int(c) for c in pipe.classes_], "positive_label": -1,
            "load": f"joblib.load('{path.name}')"}, indent=2, default=str) + "\n", encoding="utf-8")
    frames = {k: (pd.concat(v, ignore_index=True) if k in ("predictions", "curves") else pd.DataFrame(v))
              for k, v in out.items()}
    return frames, fitted
