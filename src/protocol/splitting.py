"""Split strategies, group-aware CV assignment and descriptive split statistics.

All functions return row-level partition labels ("train"/"val"/"test") aligned to the input
order. No model is trained and no preprocessing is fitted anywhere in this module.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit, StratifiedGroupKFold, train_test_split

from src.protocol.config import (
    CV_N_SPLITS,
    N_ALLOCATION_FOLDS,
    PARTITIONS,
    RANDOM_STATE,
    RATIOS,
    TEST_FOLDS,
    VAL_FOLDS,
)

_VAL_FRACTION_OF_REST = RATIOS["val"] / (RATIOS["train"] + RATIOS["val"])  # 0.15 / 0.85


# --------------------------------------------------------------------------- #
# Strategies
# --------------------------------------------------------------------------- #
def _labels_from_indices(n: int, val_idx, test_idx) -> np.ndarray:
    lab = np.full(n, "train", dtype=object)
    lab[np.asarray(val_idx)] = "val"
    lab[np.asarray(test_idx)] = "test"
    return lab


def split_random(y: np.ndarray, seed: int = RANDOM_STATE) -> np.ndarray:
    """Strategy A: ordinary random two-stage split (no stratification, no groups)."""
    idx = np.arange(len(y))
    rest, test = train_test_split(idx, test_size=RATIOS["test"], shuffle=True, random_state=seed)
    _, val = train_test_split(rest, test_size=_VAL_FRACTION_OF_REST, shuffle=True, random_state=seed)
    return _labels_from_indices(len(y), val, test)


def split_stratified(y: np.ndarray, seed: int = RANDOM_STATE) -> np.ndarray:
    """Strategy B: stratified random two-stage split (no groups)."""
    idx = np.arange(len(y))
    rest, test = train_test_split(idx, test_size=RATIOS["test"], shuffle=True, random_state=seed, stratify=y)
    _, val = train_test_split(rest, test_size=_VAL_FRACTION_OF_REST, shuffle=True, random_state=seed,
                              stratify=y[rest])
    return _labels_from_indices(len(y), val, test)


def allocation_folds(y: np.ndarray, groups: np.ndarray, seed: int = RANDOM_STATE) -> np.ndarray:
    """Strategy C helper: StratifiedGroupKFold(20) fold index per row."""
    sgkf = StratifiedGroupKFold(n_splits=N_ALLOCATION_FOLDS, shuffle=True, random_state=seed)
    fold = np.full(len(y), -1, dtype=int)
    for k, (_, held) in enumerate(sgkf.split(np.zeros(len(y)), y, groups)):
        fold[held] = k
    assert (fold >= 0).all()
    return fold


def split_group_stratified(y: np.ndarray, groups: np.ndarray, seed: int = RANDOM_STATE) -> np.ndarray:
    """Strategy C (PRIMARY): group-aware, approximately stratified 70/15/15."""
    fold = allocation_folds(y, groups, seed)
    lab = np.full(len(y), "train", dtype=object)
    lab[np.isin(fold, TEST_FOLDS)] = "test"
    lab[np.isin(fold, VAL_FOLDS)] = "val"
    return lab


def split_group_shuffle(y: np.ndarray, groups: np.ndarray, seed: int = RANDOM_STATE) -> np.ndarray:
    """Strategy D (reference): group-aware, NOT stratified; sizes are fractions of groups."""
    idx = np.arange(len(y))
    gss1 = GroupShuffleSplit(n_splits=1, test_size=RATIOS["test"], random_state=seed)
    rest, test = next(gss1.split(idx, y, groups))
    gss2 = GroupShuffleSplit(n_splits=1, test_size=_VAL_FRACTION_OF_REST, random_state=seed)
    _, val_rel = next(gss2.split(rest, y[rest], groups[rest]))
    return _labels_from_indices(len(y), rest[val_rel], test)


def run_strategy(name: str, y: np.ndarray, groups: np.ndarray, seed: int = RANDOM_STATE) -> np.ndarray:
    if name == "A_random":
        return split_random(y, seed)
    if name == "B_stratified":
        return split_stratified(y, seed)
    if name == "C_group_stratified":
        return split_group_stratified(y, groups, seed)
    if name == "D_group_shuffle":
        return split_group_shuffle(y, groups, seed)
    raise ValueError(name)


def cv_fold_assignment(y_train: np.ndarray, groups_train: np.ndarray, seed: int = RANDOM_STATE) -> np.ndarray:
    """5-fold StratifiedGroupKFold inside the training partition: held-out fold per row."""
    sgkf = StratifiedGroupKFold(n_splits=CV_N_SPLITS, shuffle=True, random_state=seed)
    fold = np.full(len(y_train), -1, dtype=int)
    for k, (_, held) in enumerate(sgkf.split(np.zeros(len(y_train)), y_train, groups_train)):
        fold[held] = k
    assert (fold >= 0).all()
    return fold


# --------------------------------------------------------------------------- #
# Descriptive statistics
# --------------------------------------------------------------------------- #
def class_distribution(y: np.ndarray, part: np.ndarray, strategy: str) -> pd.DataFrame:
    """Counts/proportions per partition and absolute deviation (percentage points) from overall."""
    n = len(y)
    overall = {c: (y == c).mean() for c in (-1, 1)}
    rows = [{
        "strategy": strategy, "partition": "ALL", "n_rows": n, "pct_of_dataset": 100.0,
        "n_result_-1": int((y == -1).sum()), "n_result_1": int((y == 1).sum()),
        "pct_result_-1": round(100 * overall[-1], 4), "pct_result_1": round(100 * overall[1], 4),
        "abs_dev_pct_points_result_-1": 0.0, "abs_dev_pct_points_result_1": 0.0,
    }]
    for p in PARTITIONS:
        m = part == p
        yp = y[m]
        p_neg, p_pos = (yp == -1).mean(), (yp == 1).mean()
        rows.append({
            "strategy": strategy, "partition": p, "n_rows": int(m.sum()),
            "pct_of_dataset": round(100 * m.mean(), 4),
            "n_result_-1": int((yp == -1).sum()), "n_result_1": int((yp == 1).sum()),
            "pct_result_-1": round(100 * p_neg, 4), "pct_result_1": round(100 * p_pos, 4),
            "abs_dev_pct_points_result_-1": round(100 * abs(p_neg - overall[-1]), 4),
            "abs_dev_pct_points_result_1": round(100 * abs(p_pos - overall[1]), 4),
        })
    return pd.DataFrame(rows)


def overlap_analysis(part: np.ndarray, groups: np.ndarray, y: np.ndarray, strategy: str) -> pd.DataFrame:
    """Cross-partition feature-vector overlap.

    For each ordered pair (reference A, evaluated B):
    * shared groups = feature vectors present in both partitions;
    * rows of B whose feature vector occurs in A, split into
      - exact_row_match: the same vector WITH THE SAME label occurs in A (exact-row duplicate);
      - label_conflict_only: the vector occurs in A only with the other label.
    """
    t = pd.DataFrame({"p": part, "g": groups, "y": y})
    pairs = [("train", "val"), ("train", "test"), ("val", "test")]
    rows = []
    for a, b in pairs:
        A, B = t[t.p == a], t[t.p == b]
        ga, gb = set(A.g), set(B.g)
        shared = ga & gb
        exact_keys = set(zip(A.g, A.y))
        b_in_shared = B.g.isin(shared)
        b_exact = np.array([(g, yy) in exact_keys for g, yy in zip(B.g, B.y)], dtype=bool)
        rows.append({
            "strategy": strategy, "reference_partition": a, "evaluated_partition": b,
            "n_shared_groups": len(shared),
            "n_rows_reference_in_shared_groups": int(A.g.isin(shared).sum()),
            "n_rows_evaluated_in_shared_groups": int(b_in_shared.sum()),
            "pct_rows_evaluated_with_vector_in_reference": round(100 * b_in_shared.mean(), 4),
            "n_rows_evaluated_exact_row_match_in_reference": int(b_exact.sum()),
            "n_rows_evaluated_label_conflict_only": int((b_in_shared & ~b_exact).sum()),
        })
    span = t.groupby("g").p.nunique()
    spanning = set(span[span > 1].index)
    rows.append({
        "strategy": strategy, "reference_partition": "ANY", "evaluated_partition": "ANY",
        "n_shared_groups": len(spanning),
        "n_rows_reference_in_shared_groups": None,
        "n_rows_evaluated_in_shared_groups": int(t.g.isin(spanning).sum()),
        "pct_rows_evaluated_with_vector_in_reference": round(100 * t.g.isin(spanning).mean(), 4),
        "n_rows_evaluated_exact_row_match_in_reference": None,
        "n_rows_evaluated_label_conflict_only": None,
    })
    out = pd.DataFrame(rows)
    for col in out.columns[3:]:
        if col != "pct_rows_evaluated_with_vector_in_reference":
            out[col] = out[col].astype("Int64")  # counts stay integers; ANY/ANY row has blanks
    return out


def partition_duplicate_stats(part: np.ndarray, groups: np.ndarray, y: np.ndarray, strategy: str) -> pd.DataFrame:
    """Within-partition duplicate / conflict statistics, plus split conflicting groups."""
    t = pd.DataFrame({"p": part, "g": groups, "y": y})
    global_conf = t.groupby("g").y.nunique()
    global_conf = set(global_conf[global_conf > 1].index)
    span = t.groupby("g").p.nunique()
    rows = []
    for p in PARTITIONS + ("ALL",):
        s = t if p == "ALL" else t[t.p == p]
        gsize = s.g.value_counts()
        nlab = s.groupby("g").y.nunique()
        conf_in = set(nlab[nlab > 1].index)
        minority = s[s.g.isin(conf_in)].groupby("g").y.agg(lambda v: min((v == -1).sum(), (v == 1).sum())).sum()
        gconf_here = set(s.g) & global_conf
        rows.append({
            "strategy": strategy, "partition": p, "n_rows": len(s), "n_groups": int(s.g.nunique()),
            "n_repeated_groups_within": int((gsize > 1).sum()),
            "n_rows_in_repeated_groups_within": int(gsize[gsize > 1].sum()),
            "n_exact_duplicate_rows_within_beyond_first": int(s.duplicated(["g", "y"]).sum()),
            "n_feature_vector_duplicate_rows_within_beyond_first": int(s.duplicated(["g"]).sum()),
            "n_conflicting_groups_within": len(conf_in),
            "n_rows_in_conflicting_groups_within": int(s.g.isin(conf_in).sum()),
            "n_minority_label_rows_in_within_conflicting_groups": int(minority),
            "n_globally_conflicting_groups_present": len(gconf_here),
            "n_globally_conflicting_groups_split_across_partitions":
                int(sum(span[g] > 1 for g in gconf_here)),
        })
    return pd.DataFrame(rows)


def summarize_strategy(strategy: str, part, groups, y, class_df, overlap_df) -> dict:
    sizes = {p: int((part == p).sum()) for p in PARTITIONS}
    n = len(y)
    cls = class_df[class_df.partition != "ALL"]
    ov = overlap_df.set_index(["reference_partition", "evaluated_partition"])
    rec = {"strategy": strategy}
    for p in PARTITIONS:
        rec[f"n_{p}"] = sizes[p]
        rec[f"pct_{p}"] = round(100 * sizes[p] / n, 4)
        rec[f"dev_from_requested_pct_points_{p}"] = round(100 * sizes[p] / n - 100 * RATIOS[p], 4)
    rec["max_abs_class_dev_pct_points"] = round(float(cls["abs_dev_pct_points_result_1"].max()), 4)
    rec["n_groups_spanning_partitions"] = int(ov.loc[("ANY", "ANY"), "n_shared_groups"])
    rec["n_rows_in_spanning_groups"] = int(ov.loc[("ANY", "ANY"), "n_rows_evaluated_in_shared_groups"])
    rec["pct_rows_in_spanning_groups"] = float(ov.loc[("ANY", "ANY"), "pct_rows_evaluated_with_vector_in_reference"])
    rec["pct_val_rows_vector_in_train"] = float(ov.loc[("train", "val"), "pct_rows_evaluated_with_vector_in_reference"])
    rec["pct_test_rows_vector_in_train"] = float(ov.loc[("train", "test"), "pct_rows_evaluated_with_vector_in_reference"])
    rec["n_test_rows_exact_row_in_train"] = int(ov.loc[("train", "test"), "n_rows_evaluated_exact_row_match_in_reference"])
    rec["n_test_rows_label_conflict_only_in_train"] = int(ov.loc[("train", "test"), "n_rows_evaluated_label_conflict_only"])
    return rec
