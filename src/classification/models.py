"""Q2 model families, representations and search spaces (fixed before training; D-016).

Every candidate is a complete sklearn Pipeline [preprocessor -> estimator] built from the Phase 3
production factories, so all learned preprocessing is fitted on the rows passed to ``fit`` only.
"""

from __future__ import annotations

import itertools

from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import BernoulliNB, CategoricalNB, MultinomialNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline

from src.preprocessing.pipelines import CATEGORICAL_NB_MIN_CATEGORIES, build_preprocessor
from src.protocol.config import RANDOM_STATE

FAMILIES = ["dummy", "logistic_regression", "naive_bayes", "knn"]
FAMILY_NAMES = {"dummy": "Dummy (most frequent)", "logistic_regression": "Logistic Regression",
                "naive_bayes": "Naive Bayes", "knn": "k-Nearest Neighbours"}
TREE_FAMILIES: set[str] = set()  # none in Q2; all four families are non-tree

LOGREG_FIXED = dict(l1_ratio=0.0, solver="lbfgs", max_iter=1000, random_state=RANDOM_STATE)  # L2

# Representation per estimator (Phase 3 registry). preprocessor kwargs -> build_preprocessor(**kw)
REPRESENTATIONS = {
    "onehot_sparse": dict(representation="onehot", sparse=True),
    "onehot_dense": dict(representation="onehot", sparse=False),
    "ordinal": dict(representation="ordinal"),
}

# Grid order defines the final tie-break (D-017). Values copied from the Phase 4 prompt.
SEARCH_SPACES = {
    "dummy": [{"estimator": "DummyClassifier", "representation": "onehot_sparse",
               "params": {"strategy": "most_frequent"}}],
    "logistic_regression": [
        {"estimator": "LogisticRegression", "representation": "onehot_sparse",
         "params": {"C": C, "class_weight": cw}}
        for C, cw in itertools.product([0.01, 0.1, 1.0, 10.0], [None, "balanced"])],
    "naive_bayes": [
        {"estimator": est, "representation": rep, "params": {"alpha": a}}
        for (est, rep), a in itertools.product(
            [("BernoulliNB", "onehot_sparse"), ("MultinomialNB", "onehot_sparse"), ("CategoricalNB", "ordinal")],
            [0.01, 0.1, 1.0, 10.0])],
    "knn": [
        {"estimator": "KNeighborsClassifier", "representation": "onehot_dense",
         "params": {"n_neighbors": k, "weights": w, "metric": m}}
        for k, w, m in itertools.product([3, 5, 11, 21], ["uniform", "distance"], ["euclidean", "manhattan"])],
}

FIXED_ESTIMATOR_SETTINGS = {
    "DummyClassifier": {},
    "LogisticRegression": LOGREG_FIXED,
    "BernoulliNB": {"binarize": None},  # inputs are already 0/1 indicators
    "MultinomialNB": {},
    "CategoricalNB": {"min_categories": CATEGORICAL_NB_MIN_CATEGORIES},  # ordinal unknown index = 3
    "KNeighborsClassifier": {"algorithm": "brute", "n_jobs": 1},
}

_ESTIMATORS = {"DummyClassifier": DummyClassifier, "LogisticRegression": LogisticRegression,
               "BernoulliNB": BernoulliNB, "MultinomialNB": MultinomialNB, "CategoricalNB": CategoricalNB,
               "KNeighborsClassifier": KNeighborsClassifier}


def config_id(family: str, cfg: dict) -> str:
    p = ",".join(f"{k}={v}" for k, v in cfg["params"].items())
    return f"{family}|{cfg['estimator']}|{cfg['representation']}|{p}"


def all_configs() -> list[dict]:
    out = []
    for fam in FAMILIES:
        for order, cfg in enumerate(SEARCH_SPACES[fam]):
            out.append({"family": fam, "grid_order": order, "config_id": config_id(fam, cfg), **cfg})
    return out


def make_pipeline(cfg: dict) -> Pipeline:
    """Unfitted [preprocessor -> estimator] pipeline for one configuration."""
    est = _ESTIMATORS[cfg["estimator"]](**{**FIXED_ESTIMATOR_SETTINGS[cfg["estimator"]], **cfg["params"]})
    return Pipeline([("prep", build_preprocessor(**REPRESENTATIONS[cfg["representation"]])), ("clf", est)])


def search_space_record() -> dict:
    """Machine-readable record of the search spaces (model_search_spaces.json)."""
    return {
        "decision_log": "docs/experimental_decisions.md D-016, D-017",
        "fixed_before_training": True,
        "n_configurations": len(all_configs()),
        "families": {f: {"display_name": FAMILY_NAMES[f], "n_configurations": len(SEARCH_SPACES[f]),
                         "candidates": SEARCH_SPACES[f]} for f in FAMILIES},
        "fixed_estimator_settings": FIXED_ESTIMATOR_SETTINGS,
        "representations": REPRESENTATIONS,
        "representation_notes": {
            "onehot": "68 indicator columns (Phase 3), OneHotEncoder(handle_unknown='ignore'), fitted per fit set",
            "ordinal": "codes -> 0..k-1 per feature, unknown -> 3; CategoricalNB(min_categories=4)",
            "knn_distance": ("on 0/1 one-hot vectors: manhattan = 2 x (number of differing original features); "
                             "euclidean = sqrt of that; both are monotone in the Hamming count of original features"),
        },
        "selection": {"primary_metric": "mean 5-fold CV Macro-F1",
                      "tie_break": ["lower SD of fold Macro-F1 (if |diff| < 1e-9)", "earlier grid order"]},
    }
