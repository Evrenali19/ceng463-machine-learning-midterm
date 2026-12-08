"""Audit artefacts exist and agree with an independent recomputation from the CSV."""

from __future__ import annotations

import json

import pandas as pd
import pytest
from matplotlib import image as mpimg

from src.data.load_arff import load_processed_csv
from src.data.paths import AUDIT_DIR, DOCX_EXTRACT_MD, FEATURE_DICTIONARY_MD, TARGET_COLUMN

REQUIRED = [
    "dataset_audit.md", "dataset_summary.json", "feature_profile.csv", "class_distribution.csv",
    "missing_values.csv", "duplicate_summary.csv", "domain_violations.csv", "class_distribution.png",
]


@pytest.fixture(scope="module")
def df():
    return load_processed_csv()


@pytest.fixture(scope="module")
def summary():
    return json.loads((AUDIT_DIR / "dataset_summary.json").read_text(encoding="utf-8"))


@pytest.mark.parametrize("name", REQUIRED)
def test_required_artifact_exists(name):
    path = AUDIT_DIR / name
    assert path.exists() and path.stat().st_size > 0, path


def test_docs_generated():
    assert FEATURE_DICTIONARY_MD.exists() and DOCX_EXTRACT_MD.exists()


def test_summary_shape_and_classes(df, summary):
    assert summary["shape"] == {"rows": len(df), "columns": df.shape[1], "n_features": df.shape[1] - 1}
    vc = df[TARGET_COLUMN].value_counts()
    assert summary["target"]["counts"] == {str(k): int(v) for k, v in vc.items()}


def test_class_distribution_csv(df):
    cd = pd.read_csv(AUDIT_DIR / "class_distribution.csv")
    assert cd["count"].sum() == len(df)
    assert abs(cd["percent"].sum() - 100) < 0.02


def test_duplicate_numbers_recomputed(df, summary):
    X = df.drop(columns=[TARGET_COLUMN])
    d = summary["duplicates"]
    assert d["n_exact_duplicate_rows_beyond_first"] == int(df.duplicated().sum())
    assert d["n_unique_feature_vectors"] == int((~X.duplicated()).sum())
    conflicts = df.groupby(list(X.columns))[TARGET_COLUMN].nunique()
    assert d["n_feature_vectors_with_conflicting_labels"] == int((conflicts > 1).sum())
    groups = pd.read_csv(AUDIT_DIR / "conflicting_label_groups.csv")
    assert len(groups) == d["n_feature_vectors_with_conflicting_labels"]
    assert (groups["n_result_-1"] > 0).all() and (groups["n_result_1"] > 0).all()


def test_feature_profile_counts(df):
    prof = pd.read_csv(AUDIT_DIR / "feature_profile.csv")
    assert list(prof["column"]) == list(df.columns)
    for _, r in prof.iterrows():
        vc = df[r["column"]].value_counts()
        for code in (-1, 0, 1):
            assert r[f"count_{code}"] == int(vc.get(code, 0))


def test_missing_values_csv_all_zero(df):
    mv = pd.read_csv(AUDIT_DIR / "missing_values.csv")
    assert len(mv) == df.shape[1]
    assert mv[["n_missing_nan", "n_raw_question_mark_tokens", "n_raw_non_integer_tokens"]].sum().sum() == 0


def test_domain_violations_documented(df):
    dv = pd.read_csv(AUDIT_DIR / "domain_violations.csv")
    assert set(dv["column"]) == set(df.columns)
    assert dv["n_violating_rows"].sum() == 0
    assert dv["status"].str.startswith("OK").all()


def test_png_high_resolution():
    img = mpimg.imread(AUDIT_DIR / "class_distribution.png")
    assert img.shape[0] >= 1000 and img.shape[1] >= 1500
