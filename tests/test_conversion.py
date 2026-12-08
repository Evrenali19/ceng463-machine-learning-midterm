"""ARFF -> CSV conversion integrity tests (run after `python -m src.run_phase1`)."""

from __future__ import annotations

import json

import pandas as pd
import pytest

from src.data.feature_metadata import FEATURE_NAMES
from src.data.load_arff import (
    load_arff,
    load_processed_csv,
    parse_arff_header,
    read_arff_raw_text,
    sha256_file,
)
from src.data.paths import PROCESSED_CSV, PROVENANCE_JSON, RAW_ARFF, TARGET_COLUMN

EXPECTED_ROWS = 11055  # UCI page: "# Instances 11055"
EXPECTED_COLUMNS = 31  # 30 features + Result


@pytest.fixture(scope="module")
def csv_df() -> pd.DataFrame:
    assert PROCESSED_CSV.exists(), "Run `python -m src.run_phase1` first"
    return load_processed_csv(PROCESSED_CSV)


@pytest.fixture(scope="module")
def raw_tokens() -> pd.DataFrame:
    return read_arff_raw_text(RAW_ARFF)


@pytest.fixture(scope="module")
def arff_df() -> pd.DataFrame:
    return load_arff(RAW_ARFF)


def test_raw_data_line_count_matches_csv(csv_df):
    header = parse_arff_header(RAW_ARFF)
    with open(RAW_ARFF, encoding="utf-8") as fh:
        data_lines = [ln for i, ln in enumerate(fh, 1) if i >= header.data_start_line and ln.strip()]
    assert len(data_lines) == len(csv_df) == EXPECTED_ROWS


def test_row_count(csv_df, raw_tokens, arff_df):
    assert len(csv_df) == len(raw_tokens) == len(arff_df) == EXPECTED_ROWS


def test_column_count(csv_df, raw_tokens, arff_df):
    assert csv_df.shape[1] == raw_tokens.shape[1] == arff_df.shape[1] == EXPECTED_COLUMNS


def test_column_names_and_order(csv_df):
    header = parse_arff_header(RAW_ARFF)
    assert list(csv_df.columns) == header.attributes
    assert list(csv_df.columns) == FEATURE_NAMES + [TARGET_COLUMN]


def test_no_index_column_written(csv_df):
    assert not any(str(c).startswith("Unnamed") for c in csv_df.columns)
    first_line = PROCESSED_CSV.read_text(encoding="utf-8").splitlines()[0]
    assert first_line.split(",")[0] == "having_IP_Address"


def test_feature_values_equal_raw_tokens(csv_df, raw_tokens):
    feats = FEATURE_NAMES
    assert (csv_df[feats].astype(str).to_numpy() == raw_tokens[feats].astype(str).to_numpy()).all()


def test_target_values_equal_raw_tokens(csv_df, raw_tokens):
    assert (csv_df[TARGET_COLUMN].astype(str).to_numpy()
            == raw_tokens[TARGET_COLUMN].astype(str).to_numpy()).all()


def test_csv_equals_scipy_loader(csv_df, arff_df):
    pd.testing.assert_frame_equal(csv_df, arff_df, check_dtype=True)


def test_row_order_preserved(csv_df, raw_tokens):
    for i in (0, 1, len(csv_df) // 2, len(csv_df) - 1):
        assert csv_df.iloc[i].astype(str).tolist() == raw_tokens.iloc[i].astype(str).tolist()


def test_no_missing_values_introduced(csv_df, raw_tokens):
    assert int(csv_df.isna().sum().sum()) == 0
    assert int((raw_tokens == "?").sum().sum()) == 0


def test_integer_dtypes_and_code_domain(csv_df):
    header = parse_arff_header(RAW_ARFF)
    for col in csv_df.columns:
        assert pd.api.types.is_integer_dtype(csv_df[col]), col
        assert set(csv_df[col].unique()) <= {int(v) for v in header.domains[col]}, col


def test_target_is_binary_minus1_plus1(csv_df):
    assert set(csv_df[TARGET_COLUMN].unique()) == {-1, 1}


def test_csv_is_utf8_lf_no_bom():
    raw = PROCESSED_CSV.read_bytes()
    raw.decode("utf-8")  # raises if not UTF-8
    assert not raw.startswith(b"\xef\xbb\xbf")
    assert b"\r\n" not in raw


def test_provenance_matches_current_files():
    prov = json.loads(PROVENANCE_JSON.read_text(encoding="utf-8"))
    assert prov["processed_files"]["phishing_websites.csv"]["sha256"] == sha256_file(PROCESSED_CSV)
    assert all(prov["verification_checks"].values())
    for info in prov["raw_files"].values():
        assert info["unchanged"]
