"""Timing benchmark of the selected pipelines (D-027): sequential, single-threaded, repeated."""

from __future__ import annotations

import time

import pandas as pd

from src.evaluation.metrics import positive_class_proba
from src.trees.evaluate import cfg_from_selected
from src.trees.models import FAMILY_NAMES, make_pipeline

N_TIMING_REPEATS = 5


def benchmark(selected: pd.DataFrame, X_train, y_train, X_val, n_repeats: int = N_TIMING_REPEATS):
    """Raw timings (one row per model x repeat) and a summary (median / min / max)."""
    raw = []
    yt = y_train.to_numpy()
    for _, row in selected.iterrows():
        cfg = cfg_from_selected(row)
        for r in range(n_repeats):
            pipe = make_pipeline(cfg)
            t0 = time.perf_counter()
            pipe.fit(X_train, yt)
            t1 = time.perf_counter()
            pipe.predict(X_val)
            t2 = time.perf_counter()
            positive_class_proba(pipe, X_val)
            t3 = time.perf_counter()
            raw.append({"family": cfg["family"], "model": FAMILY_NAMES[cfg["family"]], "repeat": r,
                        "fit_time_s": t1 - t0, "predict_time_s": t2 - t1, "predict_proba_time_s": t3 - t2,
                        "n_fit_rows": len(X_train), "n_predict_rows": len(X_val)})
    raw = pd.DataFrame(raw)
    summ = raw.groupby(["family", "model"], sort=False).agg(
        fit_time_s_median=("fit_time_s", "median"), fit_time_s_min=("fit_time_s", "min"),
        fit_time_s_max=("fit_time_s", "max"), predict_time_s_median=("predict_time_s", "median"),
        predict_time_s_min=("predict_time_s", "min"), predict_time_s_max=("predict_time_s", "max"),
        predict_proba_time_s_median=("predict_proba_time_s", "median"), n_repeats=("repeat", "size"),
        n_fit_rows=("n_fit_rows", "first"), n_predict_rows=("n_predict_rows", "first")).reset_index()
    summ["predict_time_per_row_us_median"] = 1e6 * summ.predict_time_s_median / summ.n_predict_rows
    summ["note"] = (f"{n_repeats} sequential repeats, n_jobs=1 where available, time.perf_counter; "
                    "fit = full training partition, predict = validation partition; wall times vary between runs")
    return raw, summ


__all__ = ["N_TIMING_REPEATS", "benchmark"]
