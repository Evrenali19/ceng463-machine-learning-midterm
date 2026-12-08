"""Regression metrics (Q3(e)). MAE and RMSE in people, R² dimensionless. residual = actual - predicted."""

from __future__ import annotations

import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

METRICS = ["mae", "rmse", "r2"]
UNITS = {"mae": "people", "rmse": "people", "r2": "dimensionless"}


def residuals(y_true, y_pred) -> np.ndarray:
    return np.asarray(y_true, dtype=float) - np.asarray(y_pred, dtype=float)


def regression_metrics(y_true, y_pred) -> dict:
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    r = residuals(y_true, y_pred)
    return {"mae": float(mean_absolute_error(y_true, y_pred)),
            "rmse": float(np.sqrt(mean_squared_error(y_true, y_pred))),
            "r2": float(r2_score(y_true, y_pred)),
            "mean_residual": float(r.mean()), "median_abs_residual": float(np.median(np.abs(r))),
            "max_abs_residual": float(np.abs(r).max()),
            "n": int(y_true.size), "n_negative_predictions": int((y_pred < 0).sum()),
            "min_prediction": float(y_pred.min())}
