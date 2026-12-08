"""Phase 2: frozen primary split, CV folds, strategy statistics (requirements 4-12)."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from src.data.feature_metadata import FEATURE_NAMES
from src.data.load_arff import load_processed_csv, sha256_file
from src.data.paths import (
    PRIMARY_SPLIT_MANIFEST,
    PROCESSED_CSV,
    PROTOCOL_DIR,
    PROVENANCE_JSON,
    SPLIT_CONFIG_JSON,
    SPLIT_PROVENANCE_JSON,
    STRATEGY_ASSIGNMENTS_CSV,
    TARGET_COLUMN,
)
from src.protocol import config as C
from src.protocol.run_phase2 import build_primary_manifest, build_strategy_assignments
from src.protocol.split_io import load_dataset_with_split, load_split_manifest
from src.protocol.splitting import class_distribution, overlap_analysis

N = 11055


@pytest.fixture(scope="module")
def df():
    return load_processed_csv()


@pytest.fixture(scope="module")
def manifest():
    return load_split_manifest()


@pytest.fixture(scope="module")
def assignments():
    return pd.read_csv(STRATEGY_ASSIGNMENTS_CSV)


# 4 + 7. complete, unique row assignment ------------------------------------ #
def test_every_row_assigned_exactly_once(manifest):
    assert len(manifest) == N
    assert (manifest["row_id"].to_numpy() == np.arange(N)).all()
    assert manifest["row_id"].is_unique
    assert manifest["partition"].notna().all()
    assert set(manifest["partition"]) == set(C.PARTITIONS)


def test_cv_fold_only_for_train_rows(manifest):
    train = manifest["partition"] == "train"
    assert manifest.loc[train, "cv_fold"].notna().all()
    assert manifest.loc[~train, "cv_fold"].isna().all()
    assert set(manifest.loc[train, "cv_fold"].astype(int)) == set(range(C.CV_N_SPLITS))


def test_all_strategies_assign_every_row(assignments):
    assert len(assignments) == N
    for s in C.STRATEGIES:
        assert set(assignments[s]) == set(C.PARTITIONS)


# 5. no shared groups across primary partitions ---------------------------- #
def test_no_group_in_two_partitions(manifest):
    assert (manifest.groupby("group_index")["partition"].nunique() == 1).all()


def test_group_aware_strategies_have_zero_overlap(assignments):
    for s in ("C_group_stratified", "D_group_shuffle"):
        assert (assignments.groupby("group_index")[s].nunique() == 1).all(), s


def test_non_group_strategies_do_overlap(assignments):
    # sanity check that the overlap metric can detect leakage at all
    for s in ("A_random", "B_stratified"):
        assert (assignments.groupby("group_index")[s].nunique() > 1).sum() > 0


# 6. no shared groups between CV folds -------------------------------------- #
def test_no_group_in_two_cv_folds(manifest):
    train = manifest[manifest["partition"] == "train"]
    assert (train.groupby("group_index")["cv_fold"].nunique() == 1).all()


def test_cv_fold_class_balance(df, manifest):
    train = manifest[manifest["partition"] == "train"]
    y = df.loc[train["row_id"], TARGET_COLUMN].to_numpy()
    p = (y == 1).mean()
    for k in range(C.CV_N_SPLITS):
        held = train["cv_fold"].to_numpy() == k
        assert abs((y[held] == 1).mean() - p) < 0.01  # within 1 percentage point
        assert 0.18 < held.mean() < 0.22


# 8. original values preserved --------------------------------------------- #
def test_joined_data_preserves_original_values(df):
    joined = load_dataset_with_split()
    pd.testing.assert_frame_equal(joined[list(df.columns)], df)


def test_manifest_contains_no_feature_or_target_values(manifest):
    assert not set(manifest.columns) & (set(FEATURE_NAMES) | {TARGET_COLUMN})


# 9. deterministic reruns --------------------------------------------------- #
def test_primary_split_rerun_identical(df, manifest):
    rebuilt = build_primary_manifest(df)
    assert (rebuilt["partition"].to_numpy() == manifest["partition"].to_numpy()).all()
    assert (rebuilt["cv_fold"].astype("Int64").fillna(-1).to_numpy()
            == manifest["cv_fold"].fillna(-1).to_numpy()).all()


def test_strategy_assignments_rerun_identical(df, assignments):
    rebuilt = build_strategy_assignments(df)
    for s in C.STRATEGIES:
        assert (rebuilt[s].to_numpy() == assignments[s].to_numpy()).all(), s


def test_manifest_hash_matches_provenance():
    prov = json.loads(SPLIT_PROVENANCE_JSON.read_text())
    assert prov["outputs"]["data/splits/primary_split_manifest.csv"] == sha256_file(PRIMARY_SPLIT_MANIFEST)
    assert prov["outputs"]["data/splits/split_config.json"] == sha256_file(SPLIT_CONFIG_JSON)


# 10. class and partition counts -------------------------------------------- #
def test_reported_primary_counts_match_manifest(df, manifest):
    cls = pd.read_csv(PROTOCOL_DIR / "split_class_distributions.csv")
    prim = cls[cls.strategy == C.PRIMARY_STRATEGY].set_index("partition")
    y = df[TARGET_COLUMN].to_numpy()
    for p in C.PARTITIONS:
        m = manifest["partition"].to_numpy() == p
        assert prim.loc[p, "n_rows"] == m.sum()
        assert prim.loc[p, "n_result_-1"] == (y[m] == -1).sum()
        assert prim.loc[p, "n_result_1"] == (y[m] == 1).sum()
    assert prim.loc[list(C.PARTITIONS), "n_rows"].sum() == N


def test_partition_ratios_close_to_requested(manifest):
    share = manifest["partition"].value_counts(normalize=True)
    for p, r in C.RATIOS.items():
        assert abs(share[p] - r) < 0.005  # within 0.5 percentage points


def test_split_comparison_table_consistent(assignments):
    comp = pd.read_csv(PROTOCOL_DIR / "split_comparison.csv").set_index("strategy")
    for s in C.STRATEGIES:
        for p in C.PARTITIONS:
            assert comp.loc[s, f"n_{p}"] == (assignments[s] == p).sum()
    assert comp.loc["C_group_stratified", "n_groups_spanning_partitions"] == 0
    assert comp.loc["C_group_stratified", "pct_test_rows_vector_in_train"] == 0


# 11. stratification deviations --------------------------------------------- #
def test_class_distribution_deviation_toy_example():
    y = np.array([1] * 6 + [-1] * 4)  # overall P(1) = 0.6
    part = np.array(["train"] * 5 + ["val"] * 3 + ["test"] * 2)
    # train: 1,1,1,1,1 -> 1.0; val: 1,-1,-1 -> 1/3; test: -1,-1 -> 0.0
    cd = class_distribution(y, part, "toy").set_index("partition")
    assert cd.loc["train", "abs_dev_pct_points_result_1"] == pytest.approx(40.0)
    assert cd.loc["val", "abs_dev_pct_points_result_1"] == pytest.approx(100 * abs(1 / 3 - 0.6), abs=1e-3)
    assert cd.loc["test", "abs_dev_pct_points_result_-1"] == pytest.approx(60.0)


def test_reported_deviations_recomputed(df, assignments):
    cls = pd.read_csv(PROTOCOL_DIR / "split_class_distributions.csv")
    y = df[TARGET_COLUMN].to_numpy()
    overall = (y == 1).mean()
    for s in C.STRATEGIES:
        for p in C.PARTITIONS:
            m = assignments[s].to_numpy() == p
            expected = 100 * abs((y[m] == 1).mean() - overall)
            got = cls[(cls.strategy == s) & (cls.partition == p)]["abs_dev_pct_points_result_1"].iloc[0]
            assert got == pytest.approx(expected, abs=1e-3)


def test_overlap_analysis_toy_example():
    part = np.array(["train", "train", "test", "test", "val"])
    groups = np.array([0, 1, 0, 1, 2])
    y = np.array([1, -1, 1, 1, 1])
    ov = overlap_analysis(part, groups, y, "toy").set_index(["reference_partition", "evaluated_partition"])
    r = ov.loc[("train", "test")]
    assert r["n_shared_groups"] == 2
    assert r["n_rows_evaluated_exact_row_match_in_reference"] == 1  # group 0, label 1 in both
    assert r["n_rows_evaluated_label_conflict_only"] == 1  # group 1: train -1, test 1
    assert ov.loc[("train", "val"), "n_shared_groups"] == 0


# 12. Phase 1 source data unchanged ----------------------------------------- #
def test_processed_csv_unchanged_since_phase1():
    p1 = json.loads(PROVENANCE_JSON.read_text())
    p2 = json.loads(SPLIT_PROVENANCE_JSON.read_text())
    h = sha256_file(PROCESSED_CSV)
    assert h == p1["processed_files"]["phishing_websites.csv"]["sha256"] == p2["source_csv"]["sha256"]


# outputs ------------------------------------------------------------------- #
REQUIRED = ["split_comparison.csv", "split_class_distributions.csv", "group_overlap_analysis.csv",
            "duplicate_group_summary.csv", "conflicting_label_group_summary.csv", "cv_fold_summary.csv",
            "experimental_protocol.md", "split_comparison.png", "class_proportion_comparison.png",
            "experimental_protocol_diagram.png"]


@pytest.mark.parametrize("name", REQUIRED)
def test_required_phase2_output_exists(name):
    path = PROTOCOL_DIR / name
    assert path.exists() and path.stat().st_size > 0


def test_split_config_records_seed_and_mapping_provenance():
    cfg = json.loads(SPLIT_CONFIG_JSON.read_text())
    assert cfg["random_state"] == 42
    assert cfg["requested_ratios"] == {"train": 0.7, "val": 0.15, "test": 0.15}
    assert cfg["target_labels"] == {"-1": "Phishing", "1": "Legitimate"}
    assert "NOT independently verified" in cfg["target_labels_provenance"]
