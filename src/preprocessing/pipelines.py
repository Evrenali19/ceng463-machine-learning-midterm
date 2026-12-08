"""Leakage-safe preprocessing factories (scikit-learn Pipeline / ColumnTransformer).

Every factory returns an UNFITTED transformer. It must be placed inside an sklearn ``Pipeline``
together with the estimator, so that ``fit`` happens only on the training partition or the training
fold of each CV split (``GridSearchCV(cv=cv_splits())``). Nothing here uses the target.

Representations
* ``"onehot"``  (main): train-fold mode imputation -> OneHotEncoder(handle_unknown="ignore").
  68 binary indicator columns (21 {-1,1} features x 2 + `Redirect` {0,1} x 2 + 8 {-1,0,1} x 3).
* ``"ordinal"``: train-fold mode imputation -> OrdinalEncoder mapping each feature's codes to
  0..k-1 (unknown -> MAX_LEVELS). Non-negative integer indices for CategoricalNB, and optionally
  for trees. The index order follows the code order (-1 < 0 < 1); it is NOT a distance.

Numeric branch (for genuine continuous features; none exist here): train-fold median imputation
-> StandardScaler.
"""

from __future__ import annotations

import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler

from src.preprocessing.schema import CATEGORICAL_FEATURES, CATEGORY_LEVELS, MAX_LEVELS, NUMERIC_FEATURES

# Index used by the ordinal representation for categories not seen at fit time.
ORDINAL_UNKNOWN_INDEX = MAX_LEVELS  # 3 -> CategoricalNB must use min_categories = MAX_LEVELS + 1
CATEGORICAL_NB_MIN_CATEGORIES = MAX_LEVELS + 1


def _categories(features: list[str], categories: str):
    if categories == "auto":
        return "auto"  # learned from the rows passed to fit (training fold only)
    if categories == "schema":
        return [np.array(CATEGORY_LEVELS[f], dtype=np.int64) for f in features]
    raise ValueError("categories must be 'auto' or 'schema'")


def categorical_onehot_pipeline(features: list[str] = CATEGORICAL_FEATURES, sparse: bool = True,
                                categories: str = "auto") -> Pipeline:
    return Pipeline([
        # missing_values=np.nan only: the valid category 0 is never treated as missing.
        ("impute", SimpleImputer(missing_values=np.nan, strategy="most_frequent")),
        ("onehot", OneHotEncoder(categories=_categories(features, categories), handle_unknown="ignore",
                                 sparse_output=sparse, dtype=np.float64)),
    ])


def categorical_ordinal_pipeline(features: list[str] = CATEGORICAL_FEATURES,
                                 categories: str = "auto") -> Pipeline:
    return Pipeline([
        ("impute", SimpleImputer(missing_values=np.nan, strategy="most_frequent")),
        ("ordinal", OrdinalEncoder(categories=_categories(features, categories),
                                   handle_unknown="use_encoded_value", unknown_value=ORDINAL_UNKNOWN_INDEX,
                                   dtype=np.int64)),
    ])


def numeric_pipeline() -> Pipeline:
    """For genuine continuous predictors only (none in the current dataset)."""
    return Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("scale", StandardScaler()),
    ])


def build_preprocessor(representation: str = "onehot", sparse: bool = True, categories: str = "auto",
                       categorical: list[str] | None = None,
                       numeric: list[str] | None = None) -> ColumnTransformer:
    """Unfitted ColumnTransformer. Columns are selected by name; everything else is dropped.

    ``remainder="drop"`` guarantees that the target, row/group IDs, partition or fold labels are
    never passed on as predictors, even if present in the input DataFrame.
    """
    categorical = list(CATEGORICAL_FEATURES if categorical is None else categorical)
    numeric = list(NUMERIC_FEATURES if numeric is None else numeric)
    if representation == "onehot":
        cat = categorical_onehot_pipeline(categorical, sparse=sparse, categories=categories)
    elif representation == "ordinal":
        cat = categorical_ordinal_pipeline(categorical, categories=categories)
        sparse = False
    else:
        raise ValueError("representation must be 'onehot' or 'ordinal'")
    transformers = [("cat", cat, categorical)]
    if numeric:
        transformers.append(("num", numeric_pipeline(), numeric))
    return ColumnTransformer(
        transformers,
        remainder="drop",
        verbose_feature_names_out=False,
        # Keep sparse output when requested. One-hot density here is 30/70 ~ 0.43, above the default
        # threshold of 0.3, which would silently densify.
        sparse_threshold=1.0 if sparse else 0.0,
    )


# --------------------------------------------------------------------------- #
# Model-family registry (documentation + factory). No estimator is trained in Phase 3.
# --------------------------------------------------------------------------- #
MODEL_FAMILY_PREPROCESSING: dict[str, dict] = {
    "logistic_regression": dict(
        representation="onehot", sparse=True, scaling_needed=False,
        notes="Linear model on indicators: one weight per category, no ordering imposed on codes. "
              "All columns are 0/1, so scaling is unnecessary. L2 regularisation handles the "
              "collinearity of a full one-hot block."),
    "knn": dict(
        representation="onehot", sparse=False, scaling_needed=False,
        notes="Full one-hot (no dropped level): squared Euclidean distance = 2 x number of features "
              "that differ, i.e. proportional to Hamming distance on the 30 original codes. Every "
              "feature has equal weight. Dropping a level for binary features would halve their weight."),
    "multinomial_nb": dict(
        representation="onehot", sparse=True, scaling_needed=False,
        notes="Requires non-negative count-like inputs. Indicators are valid. Raw codes (-1) are NOT valid."),
    "bernoulli_nb": dict(
        representation="onehot", sparse=True, scaling_needed=False,
        notes="Models binary presence/absence. One-hot indicators are already 0/1 (keep binarize=0.0). "
              "With full one-hot, indicators of one feature are mutually exclusive, which violates the "
              "independence assumption more than usual."),
    "categorical_nb": dict(
        representation="ordinal", sparse=False, scaling_needed=False,
        notes=f"Requires non-negative integer category indices per feature. Use the 'ordinal' "
              f"representation (codes -> 0..k-1). Raw codes (-1) must NOT be passed. Unknown "
              f"categories -> index {ORDINAL_UNKNOWN_INDEX}, so set "
              f"CategoricalNB(min_categories={CATEGORICAL_NB_MIN_CATEGORIES})."),
    "decision_tree": dict(
        representation="onehot", sparse=False, scaling_needed=False,
        notes="Trees are invariant to monotone transforms, so no scaling. One-hot allows one-vs-rest "
              "splits on ternary features. 'ordinal' would allow only splits consistent with the code "
              "order (-1<0<1). Both are valid; one-hot is the main choice."),
    "random_forest": dict(
        representation="onehot", sparse=False, scaling_needed=False,
        notes="As decision tree. Note: max_features counts encoded columns (68), not original features (30)."),
    "adaboost": dict(
        representation="onehot", sparse=False, scaling_needed=False,
        notes="Tree-based weak learners: as decision tree."),
    "gradient_boosting": dict(
        representation="onehot", sparse=False, scaling_needed=False,
        notes="Tree-based: as decision tree. Dense input recommended (11,055 x 68 is small)."),
    "mlp": dict(
        representation="onehot", sparse=False, scaling_needed=False,
        notes="OPTIONAL future model. Inputs are already bounded 0/1. StandardScaler is optional, not "
              "required. If used, it must stay inside the pipeline."),
}


def preprocessor_for_family(family: str, categories: str = "auto") -> ColumnTransformer:
    spec = MODEL_FAMILY_PREPROCESSING[family]
    return build_preprocessor(spec["representation"], sparse=spec["sparse"], categories=categories)
