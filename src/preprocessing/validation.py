"""Runtime verification of the preprocessing components (written to preprocessing_validation.json).

Data used: training-partition rows (features; labels only to show the preprocessor ignores them) and
validation-partition FEATURE VALUES (unseen-category check, no labels). The test partition is not
accessed. No estimator is fitted.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import sparse as sp

from src.preprocessing.pipelines import (
    CATEGORICAL_NB_MIN_CATEGORIES,
    MODEL_FAMILY_PREPROCESSING,
    ORDINAL_UNKNOWN_INDEX,
    build_preprocessor,
    preprocessor_for_family,
)
from src.preprocessing.schema import CATEGORICAL_FEATURES, CATEGORY_LEVELS, N_ONEHOT_COLUMNS, NUMERIC_FEATURES
from src.protocol.split_io import cv_splits, get_xy


def _dense(A):
    return A.toarray() if sp.issparse(A) else np.asarray(A)


def expected_onehot_names() -> list[str]:
    return [f"{f}_{v}" for f in CATEGORICAL_FEATURES for v in CATEGORY_LEVELS[f]]


def run_checks() -> dict:
    X, y = get_xy("train")
    Xval, _ = get_xy("val")  # feature values only
    folds = cv_splits()
    checks: dict[str, dict] = {}

    def record(name, passed, **details):
        checks[name] = {"passed": bool(passed), **details}

    # 1. predictor-column isolation
    X_meta = X.assign(Result=y.to_numpy(), row_id=X.index, group_id="fv_x", group_index=0, cv_fold=0)
    pre = build_preprocessor().fit(X_meta)
    names = list(pre.get_feature_names_out())
    record("predictor_column_isolation", names == expected_onehot_names(),
           n_output_columns=len(names), expected=N_ONEHOT_COLUMNS,
           metadata_columns_in_input=["Result", "row_id", "group_id", "group_index", "cv_fold"])

    # 2. output types / shapes
    pre_sparse = build_preprocessor(sparse=True).fit(X)
    Zs = pre_sparse.transform(X)
    Zd = build_preprocessor(sparse=False).fit(X).transform(X)
    Zo = build_preprocessor("ordinal").fit(X).transform(X)
    record("output_shapes_and_types",
           sp.issparse(Zs) and Zs.format == "csr" and Zs.shape == (len(X), N_ONEHOT_COLUMNS)
           and isinstance(Zd, np.ndarray) and Zd.shape == (len(X), N_ONEHOT_COLUMNS)
           and Zo.shape == (len(X), len(CATEGORICAL_FEATURES)),
           onehot_sparse=f"{type(Zs).__name__} {Zs.shape} nnz={Zs.nnz}",
           onehot_dense=f"ndarray {Zd.shape}", ordinal=f"ndarray {Zo.shape} dtype={Zo.dtype}",
           onehot_density=round(Zs.nnz / np.prod(Zs.shape), 4),
           each_row_has_30_active_indicators=bool((np.asarray(Zs.sum(axis=1)).ravel() == 30).all()))

    # 3. zero is a category, never missing
    red0 = (X["Redirect"] == 0).to_numpy()
    zcol = names.index("Redirect_0")
    zero_ok = bool((_dense(Zs[:, zcol]).ravel() == red0.astype(float)).all())
    n_zero_cells = int((X.to_numpy() == 0).sum())
    record("zero_preserved_as_category", zero_ok and not np.isnan(Zd).any(),
           n_zero_cells_in_training_input=n_zero_cells,
           redirect_0_indicator_matches_input=zero_ok, nan_in_output=bool(np.isnan(Zd).any()),
           imputer_missing_values="np.nan only")

    # 4. unknown categories
    probe = X.iloc[:3].copy()
    probe.loc[probe.index[0], "URL_Length"] = 7  # code outside every domain
    out = _dense(pre_sparse.transform(probe))
    url_cols = [i for i, n in enumerate(names) if n.startswith("URL_Length_")]
    oz = build_preprocessor("ordinal").fit(X).transform(probe)
    record("unknown_category_handling",
           out[0, url_cols].sum() == 0 and out[0].sum() == 29 and oz[0, CATEGORICAL_FEATURES.index("URL_Length")] == ORDINAL_UNKNOWN_INDEX,
           onehot="unknown -> all-zero block for that feature (no error)",
           ordinal=f"unknown -> index {ORDINAL_UNKNOWN_INDEX}")

    # 5. target is not used by the preprocessor
    a = build_preprocessor().fit(X, y).transform(X)
    b = build_preprocessor().fit(X, -y).transform(X)
    c = build_preprocessor().fit(X).transform(X)
    record("no_target_dependency", (a != b).nnz == 0 and (a != c).nnz == 0,
           detail="fit with y, with flipped y and without y give identical outputs")

    # 6. determinism
    d1 = build_preprocessor().fit(X).transform(X)
    d2 = build_preprocessor().fit(X).transform(X)
    record("deterministic", (d1 != d2).nnz == 0)

    # 7. fit boundaries per CV fold (categories learned from fit rows only)
    fold_info, ok = [], True
    for k, (fit, held) in enumerate(folds):
        enc = build_preprocessor().fit(X.iloc[fit]).named_transformers_["cat"].named_steps["onehot"]
        learned = {f: sorted(int(v) for v in cats) for f, cats in zip(CATEGORICAL_FEATURES, enc.categories_)}
        from_fit = {f: sorted(int(v) for v in X.iloc[fit][f].unique()) for f in CATEGORICAL_FEATURES}
        all_levels = all(learned[f] == CATEGORY_LEVELS[f] for f in CATEGORICAL_FEATURES)
        ok &= learned == from_fit
        fold_info.append({"fold": k, "categories_equal_fit_rows_values": learned == from_fit,
                          "all_schema_levels_present_in_fit_rows": all_levels})
    sub = X[X["URL_Length"] != 0]  # fit on rows lacking one level -> that level becomes unknown
    enc_sub = build_preprocessor().fit(sub)
    zero_rows = X[X["URL_Length"] == 0].iloc[:5]
    blk = [i for i, n in enumerate(enc_sub.get_feature_names_out()) if n.startswith("URL_Length_")]
    boundary = _dense(enc_sub.transform(zero_rows))[:, blk].sum() == 0
    record("fit_boundaries", ok and boundary, per_fold=fold_info,
           level_absent_from_fit_rows_treated_as_unknown=bool(boundary))

    # 8. schema vs learned categories on the frozen folds
    record("auto_and_schema_categories_equivalent_on_frozen_folds",
           all(f["all_schema_levels_present_in_fit_rows"] for f in fold_info),
           detail="every declared level occurs in every CV fit set, so categories='auto' == 'schema'")

    # 9. validation feature values: any level unseen in training? (no labels used)
    unseen = {f: sorted(set(Xval[f].unique()) - set(X[f].unique())) for f in CATEGORICAL_FEATURES}
    unseen = {f: v for f, v in unseen.items() if v}
    record("validation_levels_seen_in_training", not unseen, unseen_levels=unseen,
           note="feature values only; test partition not accessed")

    # 10. model-family input contracts (no estimator fitted)
    fam = {}
    for name, spec in MODEL_FAMILY_PREPROCESSING.items():
        Z = preprocessor_for_family(name).fit(X).transform(X)
        Zd_ = _dense(Z)
        res = {"representation": spec["representation"], "sparse_output": bool(sp.issparse(Z)),
               "sparse_expected": spec["sparse"], "shape": list(Z.shape),
               "min": float(Zd_.min()), "max": float(Zd_.max())}
        res["contract_ok"] = (res["sparse_output"] == spec["sparse"]) and res["min"] >= 0
        if name == "categorical_nb":
            res["contract_ok"] &= bool(np.issubdtype(Zd_.dtype, np.integer)) and res["max"] < CATEGORICAL_NB_MIN_CATEGORIES
        if name == "bernoulli_nb":
            res["contract_ok"] &= set(np.unique(Zd_)) <= {0.0, 1.0}
        fam[name] = res
    record("model_family_input_contracts", all(v["contract_ok"] for v in fam.values()), families=fam)

    # 11. numeric branch
    record("numeric_branch", NUMERIC_FEATURES == [] and "num" not in dict(
        (n, t) for n, t, _ in build_preprocessor().transformers),
        numeric_features=NUMERIC_FEATURES,
        detail="no verified continuous predictor; numeric branch (median imputation + StandardScaler) "
               "is added automatically if numeric features are declared")

    return {"all_passed": all(c["passed"] for c in checks.values()),
            "data_accessed": {"train": "features (+labels only for the no-target-dependency check)",
                              "val": "feature values only (unseen-level check)", "test": "not accessed"},
            "checks": checks}
