"""Q3 timing benchmark (D-036): single-threaded refits on Train and predictions on validation."""

from __future__ import annotations

import time

import pandas as pd

from src.regression.evaluate import cfg_from_selected
from src.regression.models import FAMILY_NAMES, make_pipeline

N_TIMING_REPEATS = 5


def benchmark(selected: pd.DataFrame, X_train, y_train, X_val):
    raw = []
    yv = y_train.to_numpy(dtype=float)
    for row in selected.itertuples(index=False):
        cfg = cfg_from_selected(row)
        for r in range(N_TIMING_REPEATS):
            pipe = make_pipeline(cfg, n_jobs=1)
            t0 = time.perf_counter()
            pipe.fit(X_train, yv)
            t1 = time.perf_counter()
            pipe.predict(X_val)
            t2 = time.perf_counter()
            raw.append({"family": row.family, "model": FAMILY_NAMES[row.family], "repeat": r,
                        "fit_time_s": t1 - t0, "predict_time_s": t2 - t1})
    raw = pd.DataFrame(raw)
    summ = raw.groupby(["family", "model"], sort=False).agg(
        fit_time_s_median=("fit_time_s", "median"), fit_time_s_min=("fit_time_s", "min"),
        predict_time_s_median=("predict_time_s", "median"), predict_time_s_min=("predict_time_s", "min")).reset_index()
    summ["n_repeats"] = N_TIMING_REPEATS
    summ["n_train_rows"], summ["n_validation_rows"] = len(X_train), len(X_val)
    return raw, summ
