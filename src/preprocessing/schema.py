"""Feature schema: which predictors are categorical / numeric and their documented code sets.

The category levels come from the ARFF ``@attribute`` declarations, i.e. the dataset's own schema.
They are NOT estimated from data rows, so using them reveals no information from any partition.
"""

from __future__ import annotations

from src.data.feature_metadata import FEATURE_NAMES
from src.data.load_arff import parse_arff_header
from src.data.paths import RAW_ARFF, TARGET_COLUMN

# All 30 predictors are nominal codes (Phase 1). -1/0/1 are labels, not measurements; 0 is a valid
# category (e.g. "Suspicious" in 3-outcome rules, or one of the two codes of `Redirect`), not missing.
CATEGORICAL_FEATURES: list[str] = list(FEATURE_NAMES)

# No verified continuous predictor exists in this dataset. The numeric branch of the preprocessor is
# kept so that genuine numeric features can be added later without changing the architecture.
NUMERIC_FEATURES: list[str] = []

# Columns that must never be used as predictors.
NON_PREDICTOR_COLUMNS = [TARGET_COLUMN, "row_id", "group_id", "group_index", "group_size",
                         "group_is_conflicting", "partition", "cv_fold"]


def schema_category_levels() -> dict[str, list[int]]:
    """Declared code set per feature, sorted ascending (e.g. [-1, 0, 1])."""
    header = parse_arff_header(RAW_ARFF)
    return {f: sorted(int(v) for v in header.domains[f]) for f in CATEGORICAL_FEATURES}


CATEGORY_LEVELS = schema_category_levels()
MAX_LEVELS = max(len(v) for v in CATEGORY_LEVELS.values())  # 3
N_ONEHOT_COLUMNS = sum(len(v) for v in CATEGORY_LEVELS.values())  # 68
