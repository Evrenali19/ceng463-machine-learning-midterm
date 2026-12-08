"""Access to the FROZEN Phase 2 split for all later phases (Q1, Q2, Q4, Q5).

Later phases must use these helpers instead of re-splitting. Built-in safeguards:

* ``get_xy`` returns exactly the 30 original feature columns. Group IDs, partition and fold
  labels never enter X.
* The test partition is only returned with an explicit ``allow_test=True``. This keeps the
  test set out of tuning and model selection by construction.
* ``cv_splits`` returns precomputed group-aware (fit, held-out) index pairs for the training
  partition, for ``GridSearchCV(cv=...)`` / ``cross_validate(cv=...)``. Any transformer placed
  inside an sklearn ``Pipeline`` is then fitted on the fit-fold rows only.
* The manifest is checked against the SHA-256 of the processed CSV it was built from.

The frozen manifest is the source of truth. It is not recomputed, because sklearn's
StratifiedGroupKFold internals could change between versions.
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd

from src.data.feature_metadata import FEATURE_NAMES
from src.data.load_arff import load_processed_csv, sha256_file
from src.data.paths import PRIMARY_SPLIT_MANIFEST, PROCESSED_CSV, SPLIT_PROVENANCE_JSON, TARGET_COLUMN
from src.protocol.config import CV_N_SPLITS, PARTITIONS

METADATA_COLUMNS = ["row_id", "group_id", "group_index", "group_size", "group_is_conflicting",
                    "partition", "cv_fold"]


class TestSetAccessError(PermissionError):
    """Raised when the test partition is requested without explicit permission."""

    __test__ = False  # not a pytest test class


def load_split_manifest(verify_source: bool = True) -> pd.DataFrame:
    manifest = pd.read_csv(PRIMARY_SPLIT_MANIFEST, dtype={"cv_fold": "Int64"})
    if verify_source:
        prov = json.loads(SPLIT_PROVENANCE_JSON.read_text(encoding="utf-8"))
        expected = prov["source_csv"]["sha256"]
        actual = sha256_file(PROCESSED_CSV)
        if actual != expected:
            raise RuntimeError(f"processed CSV changed since the split was frozen ({actual} != {expected})")
    return manifest


def load_dataset_with_split() -> pd.DataFrame:
    """Original CSV rows (unchanged values, original order) joined with split metadata."""
    df = load_processed_csv()
    manifest = load_split_manifest()
    if not np.array_equal(manifest["row_id"].to_numpy(), df.index.to_numpy()):
        raise RuntimeError("manifest row_id does not match CSV row order")
    return pd.concat([df, manifest.drop(columns=["row_id"]).set_index(df.index)], axis=1)


def assert_clean_feature_matrix(X: pd.DataFrame) -> None:
    """X must contain exactly the 30 original features: no target, no group/partition metadata."""
    if list(X.columns) != FEATURE_NAMES:
        extra = sorted(set(X.columns) - set(FEATURE_NAMES))
        raise ValueError(f"feature matrix must be the 30 original features; unexpected: {extra}")


def get_xy(partition: str, allow_test: bool = False):
    """(X, y) for one partition. X has the 30 features only; y is the original Result code."""
    if partition not in PARTITIONS:
        raise ValueError(f"partition must be one of {PARTITIONS}")
    if partition == "test" and not allow_test:
        raise TestSetAccessError("test partition is reserved for final evaluation; pass allow_test=True")
    data = load_dataset_with_split()
    part = data[data["partition"] == partition]
    X = part[FEATURE_NAMES].copy()
    assert_clean_feature_matrix(X)
    return X, part[TARGET_COLUMN].copy()


def get_train_groups() -> pd.Series:
    """Group indices of training rows (same order as get_xy('train')); for metadata use only."""
    data = load_dataset_with_split()
    return data.loc[data["partition"] == "train", "group_index"].copy()


def cv_splits() -> list[tuple[np.ndarray, np.ndarray]]:
    """Frozen 5-fold group-aware CV: (fit, held-out) POSITIONAL indices into get_xy('train')."""
    manifest = load_split_manifest()
    fold = manifest.loc[manifest["partition"] == "train", "cv_fold"].to_numpy(dtype=int)
    pos = np.arange(len(fold))
    return [(pos[fold != k], pos[fold == k]) for k in range(CV_N_SPLITS)]
