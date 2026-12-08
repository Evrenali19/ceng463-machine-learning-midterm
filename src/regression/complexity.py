"""Q3(c) complexity experiments (D-033): descriptive, never used for model selection.

(a) DecisionTreeRegressor max_depth 1..25 and None (min_samples_leaf=1, ccp_alpha=0).
(b) OLS on PolynomialFeatures(degree 1..4) of the 9 raw predictors (expansion + scaling inside the pipeline).
Both use the frozen expanding-window folds; training-fold and held-out errors are recorded per fold.
"""

from __future__ import annotations

import json

import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeRegressor

from src.regression.models import RANDOM_STATE
from src.regression.preprocessing import build_preprocessor, polynomial_preprocessor
from src.regression.tuning import evaluate_config, summarize

DT_DEPTHS = list(range(1, 26)) + [None]
POLY_DEGREES = [1, 2, 3, 4]


def dt_depth_configs() -> list[dict]:
    return [{"family": "dt_depth_curve", "estimator": "DecisionTreeRegressor", "representation": "tree_raw",
             "params": {"max_depth": d, "min_samples_leaf": 1, "ccp_alpha": 0.0}, "grid_order": i,
             "config_id": f"dt_depth_curve|tree_raw|max_depth={d}"} for i, d in enumerate(DT_DEPTHS)]


def poly_configs() -> list[dict]:
    return [{"family": "poly_ols_curve", "estimator": "LinearRegression", "representation": f"poly_degree_{d}",
             "params": {"degree": d}, "grid_order": i, "config_id": f"poly_ols_curve|raw|degree={d}"}
            for i, d in enumerate(POLY_DEGREES)]


def make_dt(cfg: dict, n_jobs: int = 1) -> Pipeline:
    return Pipeline([("pre", build_preprocessor("tree_raw")),
                     ("model", DecisionTreeRegressor(**cfg["params"], random_state=RANDOM_STATE))])


def make_poly(cfg: dict, n_jobs: int = 1) -> Pipeline:
    return Pipeline([("pre", polynomial_preprocessor(cfg["params"]["degree"])), ("model", LinearRegression())])


def run_complexity(X: pd.DataFrame, y: pd.Series, folds) -> tuple[pd.DataFrame, pd.DataFrame]:
    rows = []
    for cfgs, make in ((dt_depth_configs(), make_dt), (poly_configs(), make_poly)):
        for cfg in cfgs:
            recs, _ = evaluate_config(cfg, X, y, folds, make=make)
            rows += recs
    folds_df = pd.DataFrame(rows)
    s = summarize(folds_df)
    s["experiment"] = s.family.map({"dt_depth_curve": "decision_tree_max_depth", "poly_ols_curve": "ols_polynomial_degree"})
    s["complexity_parameter"] = s.family.map({"dt_depth_curve": "max_depth", "poly_ols_curve": "degree"})
    values = [p.get("max_depth", p.get("degree")) for p in s.params.map(json.loads)]
    s["complexity_value"] = pd.Series(["None" if v is None else v for v in values], index=s.index, dtype=object)
    if "n_coef" in folds_df:  # number of columns reaching LinearRegression (polynomial experiment)
        s = s.merge(folds_df.groupby("config_id").n_coef.max().rename("n_model_columns"), on="config_id", how="left")
    return folds_df, s
