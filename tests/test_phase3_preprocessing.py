"""Phase 3: reusable preprocessing (Q1(c)). No model experiment is run here; estimator smoke tests use
small SYNTHETIC data (random codes and labels), never the project's labelled rows."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from scipy import sparse as sp
from sklearn.base import clone
from sklearn.pipeline import Pipeline

from src.preprocessing.pipelines import (
    CATEGORICAL_NB_MIN_CATEGORIES,
    MODEL_FAMILY_PREPROCESSING,
    ORDINAL_UNKNOWN_INDEX,
    build_preprocessor,
    preprocessor_for_family,
)
from src.preprocessing.schema import CATEGORICAL_FEATURES, CATEGORY_LEVELS, N_ONEHOT_COLUMNS, NUMERIC_FEATURES
from src.protocol.split_io import cv_splits, get_train_groups, get_xy, load_split_manifest

EXPECTED_NAMES = [f"{f}_{v}" for f in CATEGORICAL_FEATURES for v in CATEGORY_LEVELS[f]]


@pytest.fixture(scope="module")
def train():
    return get_xy("train")


def _dense(A):
    return A.toarray() if sp.issparse(A) else np.asarray(A)


def synthetic(n=300, seed=0):
    """Random schema-valid codes + random labels (no project data)."""
    rng = np.random.default_rng(seed)
    X = pd.DataFrame({f: rng.choice(CATEGORY_LEVELS[f], size=n) for f in CATEGORICAL_FEATURES})
    y = rng.choice([-1, 1], size=n)
    return X, y


# ---- schema ------------------------------------------------------------------
def test_schema_counts_from_arff_declarations():
    assert len(CATEGORICAL_FEATURES) == 30 and NUMERIC_FEATURES == []
    sizes = [len(v) for v in CATEGORY_LEVELS.values()]
    assert sizes.count(2) == 22 and sizes.count(3) == 8  # 21 x {-1,1} + Redirect {0,1}; 8 x {-1,0,1}
    assert CATEGORY_LEVELS["Redirect"] == [0, 1]
    assert N_ONEHOT_COLUMNS == 68


# ---- (1) frozen partitions reused ------------------------------------------------
def test_train_partition_matches_frozen_manifest(train):
    X, y = train
    man = load_split_manifest()
    ids = man.loc[man.partition == "train", "row_id"].to_numpy()
    assert len(X) == 7731 and np.array_equal(X.index.to_numpy(), ids)


# ---- (9) predictor-column isolation --------------------------------------------
def test_metadata_and_target_columns_are_dropped(train):
    X, y = train
    Xm = X.assign(Result=y.to_numpy(), row_id=X.index, group_id="fv_abc", group_index=1, group_size=2,
                  group_is_conflicting=True, partition="train", cv_fold=3)
    pre = build_preprocessor().fit(Xm)
    assert list(pre.get_feature_names_out()) == EXPECTED_NAMES
    # changing metadata/target values must not change the output
    Xm2 = Xm.assign(Result=-Xm["Result"], cv_fold=0, group_index=999)
    assert (pre.transform(Xm) != pre.transform(Xm2)).nnz == 0


def test_get_xy_returns_only_the_30_features(train):
    X, _ = train
    assert list(X.columns) == CATEGORICAL_FEATURES


def test_column_order_of_input_does_not_matter(train):
    X, _ = train
    a = build_preprocessor().fit(X).transform(X)
    Xr = X[X.columns[::-1]]
    b = build_preprocessor().fit(Xr).transform(Xr)
    assert (a != b).nnz == 0


# ---- (8) zero is a category ----------------------------------------------------
def test_zero_is_encoded_as_category_not_missing(train):
    X, _ = train
    pre = build_preprocessor(sparse=False).fit(X)
    Z = pre.transform(X)
    names = list(pre.get_feature_names_out())
    for f in ["Redirect", "URL_Length", "SSLfinal_State"]:
        col = names.index(f"{f}_0")
        assert np.array_equal(Z[:, col], (X[f] == 0).to_numpy().astype(float))
    assert not np.isnan(Z).any()
    assert pre.named_transformers_["cat"].named_steps["impute"].missing_values is np.nan


def test_imputer_leaves_zero_unchanged_and_fills_only_nan():
    X, _ = synthetic(50)
    X.loc[0:4, "Redirect"] = 0
    X = X.astype(float)
    X.loc[5, "URL_Length"] = np.nan
    pre = build_preprocessor("ordinal").fit(X)
    imp = pre.named_transformers_["cat"].named_steps["impute"]
    out = imp.transform(X[CATEGORICAL_FEATURES])
    j = CATEGORICAL_FEATURES.index("Redirect")
    assert (out[0:5, j] == 0).all()
    assert not np.isnan(out).any()


# ---- (7) unknown categories -----------------------------------------------------
def test_unknown_category_onehot_gives_all_zero_block(train):
    X, _ = train
    pre = build_preprocessor().fit(X)
    probe = X.iloc[:2].copy()
    probe.iloc[0, CATEGORICAL_FEATURES.index("URL_Length")] = 5
    out = _dense(pre.transform(probe))
    block = [i for i, n in enumerate(pre.get_feature_names_out()) if n.startswith("URL_Length_")]
    assert out[0, block].sum() == 0 and out[0].sum() == 29 and out[1].sum() == 30


def test_unknown_category_ordinal_maps_to_reserved_index(train):
    X, _ = train
    pre = build_preprocessor("ordinal").fit(X)
    probe = X.iloc[:1].copy()
    probe.iloc[0, CATEGORICAL_FEATURES.index("SFH")] = 9
    out = pre.transform(probe)
    assert out[0, CATEGORICAL_FEATURES.index("SFH")] == ORDINAL_UNKNOWN_INDEX == 3


def test_level_absent_from_fit_rows_is_unknown_at_transform(train):
    X, _ = train
    pre = build_preprocessor().fit(X[X["URL_Length"] != 0])
    assert "URL_Length_0" not in pre.get_feature_names_out()
    rows = X[X["URL_Length"] == 0].iloc[:3]
    block = [i for i, n in enumerate(pre.get_feature_names_out()) if n.startswith("URL_Length_")]
    assert _dense(pre.transform(rows))[:, block].sum() == 0


def test_schema_categories_option_matches_auto_on_full_train(train):
    X, _ = train
    a = build_preprocessor(categories="auto").fit(X).transform(X)
    b = build_preprocessor(categories="schema").fit(X).transform(X)
    assert (a != b).nnz == 0


# ---- (6) fit boundaries ---------------------------------------------------------
def test_encoder_categories_come_from_fit_rows_only(train):
    X, _ = train
    for fit, _held in cv_splits():
        enc = build_preprocessor().fit(X.iloc[fit]).named_transformers_["cat"].named_steps["onehot"]
        for f, cats in zip(CATEGORICAL_FEATURES, enc.categories_):
            assert sorted(cats.tolist()) == sorted(X.iloc[fit][f].unique().tolist())


def test_preprocessor_ignores_target(train):
    X, y = train
    a = build_preprocessor().fit(X, y).transform(X)
    b = build_preprocessor().fit(X, -y).transform(X)
    assert (a != b).nnz == 0


def test_factory_returns_unfitted_independent_objects(train):
    X, _ = train
    p1, p2 = build_preprocessor(), build_preprocessor()
    assert p1 is not p2
    assert not hasattr(p1, "transformers_")
    p1.fit(X)
    assert not hasattr(p2, "transformers_")


def test_fitting_does_not_modify_input(train):
    X, _ = train
    before = X.copy()
    build_preprocessor().fit_transform(X)
    build_preprocessor("ordinal").fit_transform(X)
    pd.testing.assert_frame_equal(X, before)


# ---- determinism / shapes -------------------------------------------------------
def test_deterministic_transform(train):
    X, _ = train
    assert (build_preprocessor().fit(X).transform(X) != build_preprocessor().fit(X).transform(X)).nnz == 0


def test_output_shapes_and_sparsity(train):
    X, _ = train
    Zs = build_preprocessor(sparse=True).fit(X).transform(X)
    Zd = build_preprocessor(sparse=False).fit(X).transform(X)
    Zo = build_preprocessor("ordinal").fit(X).transform(X)
    assert sp.issparse(Zs) and Zs.shape == (7731, 68)
    assert isinstance(Zd, np.ndarray) and Zd.shape == (7731, 68)
    assert Zo.shape == (7731, 30) and np.issubdtype(Zo.dtype, np.integer)
    assert (np.asarray(Zs.sum(axis=1)).ravel() == 30).all()  # exactly one indicator per feature
    assert set(np.unique(Zo)) <= {0, 1, 2}


def test_numeric_branch_activates_only_for_declared_numeric_features():
    X, _ = synthetic(40)
    X["fake_numeric"] = np.linspace(0, 100, 40)  # synthetic column only for this unit test
    X.loc[3, "fake_numeric"] = np.nan
    pre = build_preprocessor(sparse=False, numeric=["fake_numeric"]).fit(X)
    Z = pre.transform(X)
    col = list(pre.get_feature_names_out()).index("fake_numeric")
    assert not np.isnan(Z[:, col]).any()
    assert abs(Z[:, col].mean()) < 1e-9 and abs(Z[:, col].std() - 1) < 1e-9
    assert "num" not in [n for n, _, _ in build_preprocessor().transformers]


# ---- model-family compatibility (synthetic data) -------------------------------
def _estimator(family):
    from sklearn.ensemble import AdaBoostClassifier, GradientBoostingClassifier, RandomForestClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.naive_bayes import BernoulliNB, CategoricalNB, MultinomialNB
    from sklearn.neighbors import KNeighborsClassifier
    from sklearn.neural_network import MLPClassifier
    from sklearn.tree import DecisionTreeClassifier
    return {
        "logistic_regression": LogisticRegression(max_iter=200),
        "knn": KNeighborsClassifier(n_neighbors=3),
        "multinomial_nb": MultinomialNB(),
        "bernoulli_nb": BernoulliNB(),
        "categorical_nb": CategoricalNB(min_categories=CATEGORICAL_NB_MIN_CATEGORIES),
        "decision_tree": DecisionTreeClassifier(random_state=0),
        "random_forest": RandomForestClassifier(n_estimators=5, random_state=0),
        "adaboost": AdaBoostClassifier(n_estimators=5, random_state=0),
        "gradient_boosting": GradientBoostingClassifier(n_estimators=5, random_state=0),
        "mlp": MLPClassifier(hidden_layer_sizes=(4,), max_iter=20, random_state=0),
    }[family]


@pytest.mark.filterwarnings("ignore::sklearn.exceptions.ConvergenceWarning")
@pytest.mark.parametrize("family", sorted(MODEL_FAMILY_PREPROCESSING))
def test_family_pipeline_fits_and_handles_unknown(family):
    X, y = synthetic(300)
    pipe = Pipeline([("prep", preprocessor_for_family(family)), ("clf", _estimator(family))]).fit(X, y)
    probe = X.iloc[:5].copy()
    probe.iloc[0, 0] = 7  # unseen code
    assert pipe.predict(probe).shape == (5,)
    Z = pipe[:-1].transform(X)
    assert sp.issparse(Z) == MODEL_FAMILY_PREPROCESSING[family]["sparse"]
    assert _dense(Z).min() >= 0  # NB variants need non-negative input


def test_categorical_nb_rejects_raw_negative_codes():
    from sklearn.naive_bayes import CategoricalNB
    X, y = synthetic(50)
    with pytest.raises(ValueError):
        CategoricalNB().fit(X.to_numpy(), y)


def test_pipeline_clone_is_unfitted(train):
    X, y = train
    pipe = Pipeline([("prep", build_preprocessor())])
    fitted = clone(pipe).fit(X)
    assert not hasattr(clone(fitted)[0], "transformers_")


def test_cv_splits_are_group_disjoint():
    groups = get_train_groups().to_numpy()
    for fit, held in cv_splits():
        assert not set(groups[fit]) & set(groups[held])
