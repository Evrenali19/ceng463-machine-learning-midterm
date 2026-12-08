"""Single source of truth for the Phase 2 experimental protocol settings."""

from __future__ import annotations

RANDOM_STATE = 42

# Requested partition ratios (train / validation / test)
RATIOS = {"train": 0.70, "val": 0.15, "test": 0.15}
PARTITIONS = ("train", "val", "test")

# Primary strategy (C): StratifiedGroupKFold with 20 folds -> each fold ~5 % of rows.
# Folds are allocated to partitions by fold index (deterministic, fixed in advance):
#   folds 0-2 -> test (3 x 5 % = 15 %), folds 3-5 -> val (15 %), folds 6-19 -> train (70 %).
# Fold *contents* are randomised by shuffle=True + RANDOM_STATE, so a fixed index rule is unbiased.
N_ALLOCATION_FOLDS = 20
TEST_FOLDS = (0, 1, 2)
VAL_FOLDS = (3, 4, 5)

# Cross-validation inside the training partition (hyperparameter tuning in Q2/Q4, comparison in Q5)
CV_N_SPLITS = 5
CV_METHOD = "StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42) on the training partition"

# Seeds used only for the descriptive seed-sensitivity check of the split strategies.
# They are NOT used to choose the split: the primary split uses RANDOM_STATE, fixed beforehand.
SENSITIVITY_SEEDS = tuple(range(50))

STRATEGIES = {
    "A_random": "Ordinary random split: two-stage sklearn train_test_split, shuffle=True, no stratification, no groups.",
    "B_stratified": "Stratified random split: two-stage train_test_split with stratify=Result, no groups.",
    "C_group_stratified": (
        "PRIMARY. Group-aware, approximately stratified: StratifiedGroupKFold(n_splits=20, shuffle=True, "
        "random_state=42) over feature-vector groups; folds 0-2 -> test, 3-5 -> val, 6-19 -> train."
    ),
    "D_group_shuffle": (
        "REFERENCE ONLY. Group-aware, not stratified: two-stage GroupShuffleSplit "
        "(test_size is a fraction of GROUPS, not rows)."
    ),
}
PRIMARY_STRATEGY = "C_group_stratified"

# Target semantics — USER-SUPPLIED, not found in the DOCX or on the UCI page (see Phase 1 audit).
TARGET_LABELS = {-1: "Phishing", 1: "Legitimate"}
TARGET_LABELS_PROVENANCE = (
    "Supplied by the student in the Phase 2 prompt (2026-12-02), 'after a separate documentation "
    "review'. NOT independently verified by the assistant: neither 'Phishing Websites Features.docx' "
    "nor the UCI dataset page states the meaning of Result = -1 / 1 (Phase 1 finding)."
)

# Positive class for metrics that need one (precision/recall/F1 of the positive class, ROC/PR).
# Student decision (Phase 3 prompt): Phishing (-1) is the positive class.
POSITIVE_LABEL = -1
