"""Q2(c): refit each selected pipeline on the full training partition and evaluate it once on the
frozen validation partition. The test partition is never requested."""

from __future__ import annotations

import json
import time
import warnings

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.metrics import precision_recall_curve, roc_curve

from src.classification.models import FAMILY_NAMES, make_pipeline
from src.evaluation.metrics import CLASS_NAMES, LABELS, class_metrics, full_metrics, is_phishing, positive_class_proba


def cfg_from_selected(row) -> dict:
    return {"family": row["family"], "config_id": row["config_id"], "grid_order": int(row["grid_order"]),
            "estimator": row["estimator"], "representation": row["representation"],
            "params": json.loads(row["params"])}


def refit_and_validate(selected: pd.DataFrame, X_train, y_train, X_val, y_val, model_dir):
    """Returns (model_metrics, class_metrics, confusion_long, predictions, curves, costs, fitted)."""
    model_dir.mkdir(parents=True, exist_ok=True)
    mm, cm_rows, conf, preds, curves, costs, fitted = [], [], [], [], [], [], {}
    yv = y_val.to_numpy()
    for _, row in selected.iterrows():
        cfg = cfg_from_selected(row)
        fam = cfg["family"]
        with warnings.catch_warnings(record=True) as ws:
            warnings.simplefilter("always")
            pipe = make_pipeline(cfg)
            t0 = time.perf_counter()
            pipe.fit(X_train, y_train.to_numpy())
            t1 = time.perf_counter()
            y_pred = pipe.predict(X_val)
            t2 = time.perf_counter()
            p = positive_class_proba(pipe, X_val)
        fitted[fam] = pipe
        m = {"family": fam, "model": FAMILY_NAMES[fam], "config_id": cfg["config_id"],
             "n_validation_rows": len(yv), **full_metrics(yv, y_pred, p)}
        mm.append(m)
        for c in class_metrics(yv, y_pred):
            cm_rows.append({"family": fam, "model": FAMILY_NAMES[fam], **c})
        for t in LABELS:
            for q in LABELS:
                conf.append({"family": fam, "model": FAMILY_NAMES[fam], "true_label": t, "true_name": CLASS_NAMES[t],
                             "predicted_label": q, "predicted_name": CLASS_NAMES[q],
                             "count": int(((yv == t) & (y_pred == q)).sum())})
        preds.append(pd.DataFrame({"row_id": X_val.index, "family": fam, "y_true": yv, "y_pred": y_pred,
                                   "p_phishing": p, "p_legitimate": 1 - p}))
        t = is_phishing(yv)
        fpr, tpr, thr = roc_curve(t, p)
        curves.append(pd.DataFrame({"family": fam, "curve": "roc", "x": fpr, "y": tpr, "threshold": thr}))
        prec, rec, thr2 = precision_recall_curve(t, p)
        curves.append(pd.DataFrame({"family": fam, "curve": "pr", "x": rec, "y": prec,
                                    "threshold": np.append(thr2, np.nan)}))
        costs.append({"family": fam, "model": FAMILY_NAMES[fam], "config_id": cfg["config_id"], "stage": "final_refit_on_train",
                      "n_fit_rows": len(X_train), "fit_time_s": t1 - t0, "n_predict_rows": len(X_val),
                      "predict_time_s": t2 - t1, "n_warnings": len(ws)})
        path = model_dir / f"{fam}.joblib"
        joblib.dump(pipe, path)
        (model_dir / f"{fam}.json").write_text(json.dumps({
            "family": fam, "config": cfg, "fitted_on": "training partition (7,731 rows)",
            "sklearn_version": sklearn.__version__, "classes_": [int(c) for c in pipe.classes_],
            "positive_label": -1, "load": f"joblib.load('{path.name}')"}, indent=2) + "\n", encoding="utf-8")
    return (pd.DataFrame(mm), pd.DataFrame(cm_rows), pd.DataFrame(conf), pd.concat(preds, ignore_index=True),
            pd.concat(curves, ignore_index=True), pd.DataFrame(costs), fitted)
