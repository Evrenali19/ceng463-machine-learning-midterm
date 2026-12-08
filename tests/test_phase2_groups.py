"""Phase 2: feature-vector group construction (requirements 1-3)."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from src.data.feature_metadata import FEATURE_NAMES
from src.data.load_arff import load_processed_csv
from src.data.paths import AUDIT_DIR, TARGET_COLUMN
from src.protocol.groups import compute_groups, feature_vector_key, group_table
from src.protocol.split_io import load_split_manifest


@pytest.fixture(scope="module")
def df():
    return load_processed_csv()


@pytest.fixture(scope="module")
def groups(df):
    return compute_groups(df)


@pytest.fixture(scope="module")
def manifest():
    return load_split_manifest()


# 1. deterministic group IDs ------------------------------------------------- #
def test_group_ids_deterministic(df, groups):
    pd.testing.assert_frame_equal(groups, compute_groups(df))


def test_group_id_independent_of_row_order(df, groups):
    shuffled = df.sample(frac=1.0, random_state=0)
    g2 = compute_groups(shuffled).set_index("row_id").loc[groups["row_id"]]
    assert (g2["group_id"].to_numpy() == groups["group_id"].to_numpy()).all()


def test_group_id_independent_of_target(df, groups):
    flipped = df.copy()
    flipped[TARGET_COLUMN] = -flipped[TARGET_COLUMN]
    g2 = compute_groups(flipped)
    assert (g2["group_id"] == groups["group_id"]).all()
    assert (g2["group_index"] == groups["group_index"]).all()


def test_frozen_manifest_group_ids_match_recomputation(groups, manifest):
    assert (manifest["group_id"].to_numpy() == groups["group_id"].to_numpy()).all()
    assert (manifest["group_index"].to_numpy() == groups["group_index"].to_numpy()).all()


# 2. identical vectors <-> same group --------------------------------------- #
def test_identical_vectors_share_one_group_and_distinct_vectors_differ(df, groups):
    key = feature_vector_key(df)
    per_key = pd.DataFrame({"key": key, "gid": groups["group_id"]}).groupby("key")["gid"].nunique()
    assert (per_key == 1).all()
    assert groups["group_id"].nunique() == key.nunique() == 5785
    assert groups["group_index"].nunique() == 5785


def test_group_size_column_correct(df, groups):
    counts = groups["group_index"].map(groups["group_index"].value_counts())
    assert (counts == groups["group_size"]).all()


# 3. conflicting-label groups intact ---------------------------------------- #
def test_conflicting_group_counts_match_phase1(df, groups):
    gt = group_table(df, groups)
    p1 = json.loads((AUDIT_DIR / "dataset_summary.json").read_text())["duplicates"]
    assert int(gt.is_conflicting.sum()) == p1["n_feature_vectors_with_conflicting_labels"] == 64
    assert int(gt.loc[gt.is_conflicting, "n_rows"].sum()) == p1["n_rows_in_conflicting_label_groups"] == 357


def test_conflicting_groups_in_single_partition_and_fold(manifest):
    conf = manifest[manifest["group_is_conflicting"]]
    assert conf["group_index"].nunique() == 64
    assert (conf.groupby("group_index")["partition"].nunique() == 1).all()
    train_conf = conf[conf["partition"] == "train"]
    assert (train_conf.groupby("group_index")["cv_fold"].nunique() == 1).all()


def test_conflicting_groups_keep_both_labels(df, manifest):
    conf = manifest[manifest["group_is_conflicting"]]
    labels = df.loc[conf["row_id"], TARGET_COLUMN].groupby(conf["group_index"].to_numpy()).nunique()
    assert (labels == 2).all()


def test_group_ids_not_feature_columns():
    assert not {"group_id", "group_index", "group_size"} & set(FEATURE_NAMES)
    assert np.all([not c.startswith("fv_") for c in FEATURE_NAMES])
