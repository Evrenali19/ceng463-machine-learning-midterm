"""Q3 preprocessing representations (D-031). All learned steps are inside sklearn Pipelines.

Every representation receives the same 9 predictor columns (``src.regression.data.PREDICTORS``) and differs only
in encoding. Nothing here looks at the target.
"""

from __future__ import annotations

import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, PolynomialFeatures, StandardScaler

from src.regression.data import BINARY_PREDICTORS, PREDICTORS

REPRESENTATIONS = ("tree_raw", "linear_raw", "linear_onehot", "linear_cyclical")
LINEAR_REPRESENTATIONS = ("linear_raw", "linear_onehot", "linear_cyclical")
ONEHOT_FEATURES = ["hour", "day_of_week", "month"]
NUMERIC_FEATURES = ["timestamp", "temperature"]
# (period, offset): angle = 2*pi*(x - offset)/period
CYCLES = {"timestamp": (86400.0, 0.0), "hour": (24.0, 0.0), "day_of_week": (7.0, 0.0), "month": (12.0, 1.0)}


def _cyclical(X):
    X = np.asarray(X, dtype=float)
    out = []
    for j, (period, offset) in enumerate(CYCLES.values()):
        ang = 2 * np.pi * (X[:, j] - offset) / period
        out += [np.sin(ang), np.cos(ang)]
    return np.column_stack(out)


def _cyclical_names(_, input_features):
    return np.array([f"{f}_{fn}" for f in input_features for fn in ("sin", "cos")], dtype=object)


def cyclical_transformer() -> FunctionTransformer:
    return FunctionTransformer(_cyclical, feature_names_out=_cyclical_names, validate=False)


def build_preprocessor(representation: str):
    if representation == "tree_raw":
        return ColumnTransformer([("num", SimpleImputer(strategy="median"), PREDICTORS)],
                                 verbose_feature_names_out=False)
    if representation == "linear_raw":
        return Pipeline([("impute", ColumnTransformer([("num", SimpleImputer(strategy="median"), PREDICTORS)],
                                                      verbose_feature_names_out=False)),
                         ("scale", StandardScaler())])
    if representation == "linear_onehot":
        ct = ColumnTransformer([
            ("onehot", Pipeline([("impute", SimpleImputer(strategy="most_frequent")),
                                 ("encode", OneHotEncoder(handle_unknown="ignore", sparse_output=False))]), ONEHOT_FEATURES),
            ("num", SimpleImputer(strategy="median"), NUMERIC_FEATURES),
            ("flag", SimpleImputer(strategy="most_frequent"), BINARY_PREDICTORS),
        ], verbose_feature_names_out=False)
        return Pipeline([("encode", ct), ("scale", StandardScaler())])
    if representation == "linear_cyclical":
        ct = ColumnTransformer([
            ("cyclic", Pipeline([("impute", SimpleImputer(strategy="median")), ("sincos", cyclical_transformer())]),
             list(CYCLES)),
            ("num", SimpleImputer(strategy="median"), ["temperature"]),
            ("flag", SimpleImputer(strategy="most_frequent"), BINARY_PREDICTORS),
        ], verbose_feature_names_out=False)
        return Pipeline([("encode", ct), ("scale", StandardScaler())])
    raise ValueError(f"unknown representation {representation!r}")


def polynomial_preprocessor(degree: int):
    """D-033(b): raw predictors -> imputer -> PolynomialFeatures -> StandardScaler (fitted per fit set)."""
    return Pipeline([("impute", ColumnTransformer([("num", SimpleImputer(strategy="median"), PREDICTORS)],
                                                  verbose_feature_names_out=False)),
                     ("poly", PolynomialFeatures(degree=degree, include_bias=False)),
                     ("scale", StandardScaler())])


def encoded_feature_names(pipe) -> list[str]:
    """Names of the columns that reach the estimator of a fitted pipeline."""
    pre = pipe.named_steps["pre"]
    return [str(n) for n in pre.get_feature_names_out()]


def original_feature(encoded: str) -> str:
    """Map an encoded column name back to its original predictor."""
    for f in sorted(PREDICTORS, key=len, reverse=True):
        if encoded == f or encoded.startswith(f + "_"):
            return f
    if " " in encoded:  # polynomial interaction terms
        return "interaction"
    raise ValueError(encoded)
