"""Phase 2: safeguards for later phases (no model or transformer is fitted here)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.data.feature_metadata import FEATURE_NAMES
from src.protocol import config as C
from src.protocol.split_io import (
    TestSetAccessError,
    assert_clean_feature_matrix,
    cv_splits,
    get_train_groups,
    get_xy,
    load_split_manifest,
)


def test_get_xy_returns_only_30_original_features():
    for p in ("train", "val"):
        X, y = get_xy(p)
        assert list(X.columns) == FEATURE_NAMES
        assert y.name == "Result"
        assert set(y.unique()) <= {-1, 1}


def test_test_partition_requires_explicit_permission():
    with pytest.raises(TestSetAccessError):
        get_xy("test")
    X, y = get_xy("test", allow_test=True)
    assert len(X) == len(y) > 0


def test_clean_feature_matrix_guard_rejects_metadata():
    X, _ = get_xy("train")
    bad = X.assign(group_index=0)
    with pytest.raises(ValueError):
        assert_clean_feature_matrix(bad)
    with pytest.raises(ValueError):
        assert_clean_feature_matrix(X.drop(columns=[FEATURE_NAMES[0]]))


def test_cv_splits_cover_train_disjointly():
    X, _ = get_xy("train")
    splits = cv_splits()
    assert len(splits) == C.CV_N_SPLITS
    held_all = np.concatenate([held for _, held in splits])
    assert np.array_equal(np.sort(held_all), np.arange(len(X)))  # each train row held out once
    for fit, held in splits:
        assert len(np.intersect1d(fit, held)) == 0
        assert len(fit) + len(held) == len(X)


def test_cv_splits_are_group_disjoint():
    g = get_train_groups().to_numpy()
    for fit, held in cv_splits():
        assert not set(g[fit]) & set(g[held])


def test_cv_indices_never_reach_validation_or_test_rows():
    manifest = load_split_manifest()
    train_rows = manifest.loc[manifest["partition"] == "train", "row_id"].to_numpy()
    X, _ = get_xy("train")
    assert np.array_equal(X.index.to_numpy(), train_rows)
    for fit, held in cv_splits():
        rows = X.index.to_numpy()[np.concatenate([fit, held])]
        assert set(manifest.set_index("row_id").loc[rows, "partition"]) == {"train"}


def test_partitions_are_disjoint_in_row_ids():
    Xtr, _ = get_xy("train")
    Xva, _ = get_xy("val")
    Xte, _ = get_xy("test", allow_test=True)
    ids = [set(Xtr.index), set(Xva.index), set(Xte.index)]
    assert not (ids[0] & ids[1]) and not (ids[0] & ids[2]) and not (ids[1] & ids[2])
    assert sum(len(i) for i in ids) == 11055


def test_feature_values_are_category_codes():
    X, _ = get_xy("train")
    assert all(pd.api.types.is_integer_dtype(X[c]) for c in X.columns)
    assert set(np.unique(X.to_numpy())) <= {-1, 0, 1}
