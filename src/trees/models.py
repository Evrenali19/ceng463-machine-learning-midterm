"""Q4 model families, fixed settings and search spaces (fixed before training; D-022).

Every candidate is a full sklearn Pipeline [preprocessor -> estimator] built with the Phase 3 production
preprocessor, so the one-hot encoder is fitted only on the rows passed to ``fit``. The k-NN reference is the
Phase 4 configuration read from the saved Phase 4 selection, not retuned.
"""

from __future__ import annotations

import itertools
import json

from sklearn.ensemble import AdaBoostClassifier, GradientBoostingClassifier, RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier

from src.classification.models import FIXED_ESTIMATOR_SETTINGS as Q2_FIXED
from src.classification.models import REPRESENTATIONS
from src.data.paths import RESULTS_DIR
from src.preprocessing.pipelines import build_preprocessor
from src.protocol.config import RANDOM_STATE

PHASE4_SELECTION = RESULTS_DIR / "04_classification" / "configs" / "selected_hyperparameters.json"

TREE_FAMILIES = ["decision_tree", "random_forest", "adaboost", "gradient_boosting"]
FAMILIES = TREE_FAMILIES + ["knn_reference"]
FAMILY_NAMES = {"decision_tree": "Decision Tree", "random_forest": "Random Forest", "adaboost": "AdaBoost",
                "gradient_boosting": "Gradient Boosting", "knn_reference": "k-NN (Q2 reference)"}
ESTIMATOR_OF = {"decision_tree": "DecisionTreeClassifier", "random_forest": "RandomForestClassifier",
                "adaboost": "AdaBoostClassifier", "gradient_boosting": "GradientBoostingClassifier",
                "knn_reference": "KNeighborsClassifier"}
REPRESENTATION = "onehot_dense"  # D-022 (Phase 3 registry: trees -> one-hot, dense)

N_ESTIMATORS_GRID = [25, 50, 100, 200, 400]
MAX_N_ESTIMATORS = max(N_ESTIMATORS_GRID)
LEARNING_RATES = [0.01, 0.1, 0.5, 1.0]

GRIDS = {
    "decision_tree": dict(criterion=["gini", "entropy"], max_depth=[2, 3, 4, 5, 6, 8, 10, 12, 15, None],
                          min_samples_leaf=[1, 5, 10, 20], ccp_alpha=[0.0, 0.0001, 0.0005, 0.001, 0.005]),
    "random_forest": dict(n_estimators=N_ESTIMATORS_GRID, max_depth=[5, 10, 15, 20, None],
                          max_features=["sqrt", "log2", 0.5, None]),
    "adaboost": dict(n_estimators=N_ESTIMATORS_GRID, learning_rate=LEARNING_RATES),
    "gradient_boosting": dict(n_estimators=N_ESTIMATORS_GRID, learning_rate=LEARNING_RATES),
}

FIXED_SETTINGS = {
    "DecisionTreeClassifier": {"random_state": RANDOM_STATE},
    "RandomForestClassifier": {"random_state": RANDOM_STATE, "bootstrap": True, "n_jobs": 1},
    "AdaBoostClassifier": {"random_state": RANDOM_STATE},  # estimator = stump, set in _estimator()
    "GradientBoostingClassifier": {"random_state": RANDOM_STATE, "loss": "log_loss", "max_depth": 3, "subsample": 1.0},
    "KNeighborsClassifier": dict(Q2_FIXED["KNeighborsClassifier"]),  # algorithm=brute, n_jobs=1 (Phase 4)
}
ADABOOST_BASE = {"max_depth": 1}

_CLASSES = {"DecisionTreeClassifier": DecisionTreeClassifier, "RandomForestClassifier": RandomForestClassifier,
            "AdaBoostClassifier": AdaBoostClassifier, "GradientBoostingClassifier": GradientBoostingClassifier,
            "KNeighborsClassifier": KNeighborsClassifier}


def config_id(family: str, params: dict) -> str:
    p = ",".join(f"{k}={v}" for k, v in params.items())
    return f"{family}|{ESTIMATOR_OF[family]}|{REPRESENTATION}|{p}"


def knn_reference_config() -> dict:
    """The Phase 4 best non-tree configuration (D-017), read from the saved Phase 4 selection."""
    sel = json.loads(PHASE4_SELECTION.read_text(encoding="utf-8"))
    fam = sel["best_non_tree_classifier"]["family"]
    rec = sel["selected"][fam]
    if rec["estimator"] != "KNeighborsClassifier" or rec["representation"] != REPRESENTATION:
        raise RuntimeError(f"unexpected Phase 4 reference: {rec}")
    params = {k: rec["params"][k] for k in ("n_neighbors", "weights", "metric")}
    return {"family": "knn_reference", "grid_order": 0, "params": params, "estimator": "KNeighborsClassifier",
            "representation": REPRESENTATION, "config_id": config_id("knn_reference", params),
            "phase4_config_id": rec["config_id"]}


def family_configs(family: str) -> list[dict]:
    if family == "knn_reference":
        return [knn_reference_config()]
    grid = GRIDS[family]
    keys = list(grid)
    out = []
    for order, values in enumerate(itertools.product(*(grid[k] for k in keys))):
        params = dict(zip(keys, values))
        out.append({"family": family, "grid_order": order, "params": params, "estimator": ESTIMATOR_OF[family],
                    "representation": REPRESENTATION, "config_id": config_id(family, params)})
    return out


def all_configs() -> list[dict]:
    return [c for f in FAMILIES for c in family_configs(f)]


def _estimator(cfg: dict):
    est = cfg["estimator"]
    kw = {**FIXED_SETTINGS[est], **cfg["params"]}
    if est == "AdaBoostClassifier":
        kw["estimator"] = DecisionTreeClassifier(**ADABOOST_BASE)
    return _CLASSES[est](**kw)


def make_pipeline(cfg: dict) -> Pipeline:
    """Unfitted [one-hot preprocessor -> estimator] pipeline for one configuration."""
    return Pipeline([("prep", build_preprocessor(**REPRESENTATIONS[cfg["representation"]])), ("clf", _estimator(cfg))])


def search_space_record() -> dict:
    return {
        "decision_log": "docs/experimental_decisions.md D-022 - D-027 (selection rule D-017)",
        "fixed_before_training": True,
        "representation": {"name": REPRESENTATION, **REPRESENTATIONS[REPRESENTATION],
                           "note": "68 indicator columns, OneHotEncoder(handle_unknown='ignore') fitted per fit set; "
                                   "max_features of the forest counts these 68 columns"},
        "n_configurations": {f: len(family_configs(f)) for f in FAMILIES},
        "grids": {f: GRIDS[f] for f in TREE_FAMILIES},
        "grid_order": "itertools.product over the grid keys in the listed order (tie-break of D-017)",
        "fixed_estimator_settings": FIXED_SETTINGS,
        "adaboost_base_estimator": {"class": "DecisionTreeClassifier", **ADABOOST_BASE},
        "knn_reference": knn_reference_config(),
        "selection": {"primary_metric": "mean 5-fold CV Macro-F1",
                      "tie_break": ["lower SD of fold Macro-F1 (if |diff| < 1e-9)", "earlier grid order"],
                      "source": "D-017 (Phase 4), reused unchanged"},
        "criterion_note": "log_loss is the same Shannon criterion as entropy in sklearn; checked, not a grid value",
    }
