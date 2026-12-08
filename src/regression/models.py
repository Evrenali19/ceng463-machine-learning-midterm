"""Q3 models, search spaces and pipelines (D-032). Grid order = itertools.product order (D-017-style tie-break)."""

from __future__ import annotations

import itertools

from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Lasso, LinearRegression, Ridge
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeRegressor

from src.regression.preprocessing import LINEAR_REPRESENTATIONS, build_preprocessor

RANDOM_STATE = 42
FAMILIES = ["dummy", "ols", "ridge", "lasso", "decision_tree", "random_forest"]
FAMILY_NAMES = {"dummy": "Dummy (mean)", "ols": "OLS", "ridge": "Ridge", "lasso": "Lasso",
                "decision_tree": "Decision Tree", "random_forest": "Random Forest"}
ESTIMATOR_OF = {"dummy": "DummyRegressor", "ols": "LinearRegression", "ridge": "Ridge", "lasso": "Lasso",
                "decision_tree": "DecisionTreeRegressor", "random_forest": "RandomForestRegressor"}
RIDGE_ALPHAS = [0.001, 0.01, 0.1, 1, 10, 100, 1000]
LASSO_ALPHAS = [0.0001, 0.001, 0.01, 0.1, 1, 10, 100]
LASSO_SETTINGS = {"max_iter": 100_000, "tol": 1e-4, "selection": "cyclic"}
RF_FIXED = {"max_features": 1.0, "bootstrap": True, "random_state": RANDOM_STATE}

# representation is part of the grid for the linear models; trees always use tree_raw, Dummy uses none
GRIDS = {
    "dummy": {"representation": ["none"], "strategy": ["mean"]},
    "ols": {"representation": list(LINEAR_REPRESENTATIONS)},
    "ridge": {"representation": list(LINEAR_REPRESENTATIONS), "alpha": RIDGE_ALPHAS},
    "lasso": {"representation": list(LINEAR_REPRESENTATIONS), "alpha": LASSO_ALPHAS},
    "decision_tree": {"representation": ["tree_raw"], "max_depth": [2, 3, 4, 6, 8, 10, 12, 15, 20, None],
                      "min_samples_leaf": [1, 5, 10, 20, 50], "ccp_alpha": [0.0, 0.01, 0.1, 1.0]},
    "random_forest": {"representation": ["tree_raw"], "n_estimators": [50, 100, 200], "max_depth": [10, 20, None],
                      "min_samples_leaf": [1, 5, 20]},
}


def config_id(family: str, rep: str, params: dict) -> str:
    p = ",".join(f"{k}={v}" for k, v in params.items())
    return f"{family}|{rep}|{p}" if p else f"{family}|{rep}"


def family_configs(family: str) -> list[dict]:
    grid = GRIDS[family]
    keys = list(grid)
    out = []
    for values in itertools.product(*(grid[k] for k in keys)):
        d = dict(zip(keys, values))
        rep = d.pop("representation")
        out.append({"family": family, "estimator": ESTIMATOR_OF[family], "representation": rep, "params": d,
                    "config_id": config_id(family, rep, d)})
    return out


def all_configs() -> list[dict]:
    cfgs = []
    for f in FAMILIES:
        for i, c in enumerate(family_configs(f)):
            cfgs.append({**c, "grid_order": i})
    return cfgs


def make_estimator(family: str, params: dict, n_jobs: int = 1):
    if family == "dummy":
        return DummyRegressor(**params)
    if family == "ols":
        return LinearRegression(**params)
    if family == "ridge":
        return Ridge(**params)
    if family == "lasso":
        return Lasso(**params, **LASSO_SETTINGS)
    if family == "decision_tree":
        return DecisionTreeRegressor(**params, random_state=RANDOM_STATE)
    if family == "random_forest":
        return RandomForestRegressor(**params, **RF_FIXED, n_jobs=n_jobs)
    raise ValueError(family)


def make_pipeline(cfg: dict, n_jobs: int = 1) -> Pipeline:
    est = make_estimator(cfg["family"], cfg["params"], n_jobs=n_jobs)
    if cfg["representation"] == "none":
        return Pipeline([("model", est)])
    return Pipeline([("pre", build_preprocessor(cfg["representation"])), ("model", est)])


def search_space_record() -> dict:
    return {"families": FAMILIES, "grids": {f: {k: [str(v) for v in vals] for k, vals in g.items()} for f, g in GRIDS.items()},
            "n_configurations": {f: len(family_configs(f)) for f in FAMILIES},
            "total_configurations": len(all_configs()),
            "fixed": {"lasso": LASSO_SETTINGS, "random_forest": RF_FIXED, "decision_tree": {"random_state": RANDOM_STATE,
                      "criterion": "squared_error"}, "ridge": "sklearn defaults (solver='auto', fit_intercept=True)",
                      "ols": "sklearn LinearRegression (scipy lstsq; minimum-norm solution if rank-deficient)"},
            "selection": "lowest mean 5-fold CV MAE; ties (< 1e-9) -> lower SD -> earlier grid order (D-032)",
            "secondary_metrics": ["rmse", "r2"], "decisions": ["D-031", "D-032"]}
