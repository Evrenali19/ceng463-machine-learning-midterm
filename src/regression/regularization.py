"""Q3(d) regularization evidence (D-034): coefficient extraction, Ridge / Lasso paths on the training partition,
OLS vs Ridge vs Lasso comparison, correlated-predictor summary. Descriptive; nothing here selects a model.
"""

from __future__ import annotations

import time
import warnings

import numpy as np
import pandas as pd
from sklearn.linear_model import Lasso, LinearRegression, Ridge
from sklearn.pipeline import Pipeline

from src.regression.data import PREDICTORS
from src.regression.metrics import regression_metrics
from src.regression.models import LASSO_ALPHAS, LASSO_SETTINGS, RIDGE_ALPHAS
from src.regression.preprocessing import build_preprocessor, encoded_feature_names, original_feature

PATH_ALPHAS = {
    "ridge": sorted(set(np.round(np.logspace(-3, 5, 50), 12)) | {float(a) for a in RIDGE_ALPHAS}),
    "lasso": sorted(set(np.round(np.logspace(-4, 2, 50), 12)) | {float(a) for a in LASSO_ALPHAS}),
}
COEF_REPRESENTATION = "linear_onehot"  # fixed in advance (D-034)


def extract_coefficients(pipe: Pipeline) -> pd.DataFrame:
    """Coefficients of a fitted linear pipeline on the encoded (standardized) columns."""
    names = encoded_feature_names(pipe)
    coef = np.asarray(pipe.named_steps["model"].coef_, dtype=float).ravel()
    if len(names) != coef.size:
        raise RuntimeError("coefficient / column count mismatch")
    return pd.DataFrame({"column": names, "original_feature": [original_feature(n) for n in names], "coefficient": coef})


def _linear(family: str, alpha: float | None):
    if family == "ols":
        return LinearRegression()
    if family == "ridge":
        return Ridge(alpha=alpha)
    if family == "lasso":
        return Lasso(alpha=alpha, **LASSO_SETTINGS)
    raise ValueError(family)


def fit_linear(family: str, representation: str, alpha, X: pd.DataFrame, y: pd.Series) -> tuple[Pipeline, dict]:
    pipe = Pipeline([("pre", build_preprocessor(representation)), ("model", _linear(family, alpha))])
    with warnings.catch_warnings(record=True) as ws:
        warnings.simplefilter("always")
        t0 = time.perf_counter()
        pipe.fit(X, y.to_numpy(dtype=float))
        fit_s = time.perf_counter() - t0
    info = {"fit_time_s": fit_s, "n_convergence_warnings": sum(w.category.__name__ == "ConvergenceWarning" for w in ws)}
    m = pipe.named_steps["model"]
    if getattr(m, "n_iter_", None) is not None:
        info["n_iter"] = int(np.max(m.n_iter_))
    return pipe, info


def coefficient_paths(family: str, representation: str, X: pd.DataFrame, y: pd.Series):
    long, summ = [], []
    for a in PATH_ALPHAS[family]:
        pipe, info = fit_linear(family, representation, a, X, y)
        c = extract_coefficients(pipe)
        c.insert(0, "alpha", a)
        c.insert(0, "representation", representation)
        c.insert(0, "model", family)
        long.append(c)
        tm = regression_metrics(y, pipe.predict(X))
        summ.append({"model": family, "representation": representation, "alpha": a,
                     "in_tuning_grid": a in {float(v) for v in (RIDGE_ALPHAS if family == "ridge" else LASSO_ALPHAS)},
                     "n_coefficients": len(c), "n_nonzero": int((c.coefficient != 0).sum()),
                     "l1_norm": float(c.coefficient.abs().sum()), "l2_norm": float(np.sqrt((c.coefficient ** 2).sum())),
                     "max_abs_coefficient": float(c.coefficient.abs().max()),
                     "intercept": float(pipe.named_steps["model"].intercept_),
                     "train_mae": tm["mae"], "train_rmse": tm["rmse"], "train_r2": tm["r2"], **info})
    return pd.concat(long, ignore_index=True), pd.DataFrame(summ)


def coefficient_comparison(representation: str, ridge_alpha: float, lasso_alpha: float, X, y) -> tuple[pd.DataFrame, dict]:
    """OLS vs Ridge vs Lasso coefficients (same representation, standardized columns, fitted on all Train rows)."""
    out, info = None, {}
    for fam, a in (("ols", None), ("ridge", ridge_alpha), ("lasso", lasso_alpha)):
        pipe, inf = fit_linear(fam, representation, a, X, y)
        c = extract_coefficients(pipe).rename(columns={"coefficient": f"{fam}_coefficient"})
        out = c if out is None else out.merge(c, on=["column", "original_feature"])
        info[fam] = {"alpha": a, "intercept": float(pipe.named_steps["model"].intercept_), **inf}
        if fam == "ols":
            Z = pipe.named_steps["pre"].transform(X)
            Zc = np.column_stack([np.ones(len(Z)), Z])
            info["design"] = {"n_rows": int(Z.shape[0]), "n_columns": int(Z.shape[1]),
                              "rank_with_intercept": int(np.linalg.matrix_rank(Zc)),
                              "n_columns_plus_intercept": int(Zc.shape[1]),
                              "n_constant_columns": int(np.sum(Z.std(axis=0) == 0))}
            info["design"]["rank_deficiency"] = info["design"]["n_columns_plus_intercept"] - info["design"]["rank_with_intercept"]
            info["ols_coefficients_unique"] = info["design"]["rank_deficiency"] == 0
    out["representation"] = representation
    out["ridge_alpha"], out["lasso_alpha"] = ridge_alpha, lasso_alpha
    out["lasso_is_zero"] = out.lasso_coefficient == 0
    out["ridge_minus_ols"] = out.ridge_coefficient - out.ols_coefficient
    return out, info


def correlated_predictors(X: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Train-only correlation evidence on the raw predictors and the one-hot encoded columns."""
    pear, spear = X.corr("pearson"), X.corr("spearman")
    pairs = []
    for i, a in enumerate(PREDICTORS):
        for b in PREDICTORS[i + 1:]:
            pairs.append({"level": "raw predictor", "column_a": a, "column_b": b, "pearson_r": pear.loc[a, b],
                          "spearman_rho": spear.loc[a, b]})
    enc = build_preprocessor(COEF_REPRESENTATION).fit(X)
    Z = pd.DataFrame(enc.transform(X), columns=[str(n) for n in enc.get_feature_names_out()])
    Z = Z.loc[:, Z.std() > 0]
    zc = Z.corr()
    cols = list(Z.columns)
    for i, a in enumerate(cols):
        for b in cols[i + 1:]:
            r = zc.loc[a, b]
            if abs(r) >= 0.7 and original_feature(a) != original_feature(b):  # across different predictors
                pairs.append({"level": f"{COEF_REPRESENTATION} encoded column", "column_a": a, "column_b": b,
                              "pearson_r": r, "spearman_rho": np.nan})
    pairs = pd.DataFrame(pairs)
    pairs["abs_pearson_ge_0.7"] = pairs.pearson_r.abs() >= 0.7
    # VIF on standardized raw predictors (constant columns -> NaN)
    Xs = (X - X.mean()) / X.std(ddof=0)
    vif = []
    for c in PREDICTORS:
        if X[c].std() == 0:
            vif.append({"predictor": c, "vif": np.nan, "note": "constant in Train"})
            continue
        others = [o for o in PREDICTORS if o != c and X[o].std() > 0]
        r2 = LinearRegression().fit(Xs[others], Xs[c]).score(Xs[others], Xs[c])
        vif.append({"predictor": c, "vif": (1 / (1 - r2)) if r2 < 1 else np.inf, "r2_on_other_predictors": r2, "note": ""})
    return {"pairs": pairs, "pearson": pear, "spearman": spear, "vif": pd.DataFrame(vif)}
