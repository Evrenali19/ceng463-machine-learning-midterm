"""Feature-vector groups: identical 30-feature vectors share one group.

* ``group_id``    content-addressed: ``"fv_" + sha256("v1,v2,...,v30")[:12]``. It depends only
                  on the 30 feature values, so it does not change with row order or the target.
* ``group_index`` integer 0..G-1 in order of first appearance in the CSV (convenient for
                  scikit-learn ``groups=``). It is deterministic for the frozen row order.

Groups are METADATA. They must never be used as model input features.
Matching feature vectors do not prove that rows describe the same real-world website.
"""

from __future__ import annotations

import hashlib

import pandas as pd

from src.data.feature_metadata import FEATURE_NAMES
from src.data.paths import TARGET_COLUMN

GROUP_ID_HEX_CHARS = 12


def feature_vector_key(X: pd.DataFrame) -> pd.Series:
    """Canonical text key of the 30 feature values (original column order)."""
    missing = [c for c in FEATURE_NAMES if c not in X.columns]
    if missing:
        raise KeyError(f"feature columns missing: {missing}")
    return X[FEATURE_NAMES].astype("int64").astype(str).agg(",".join, axis=1)


def compute_groups(df: pd.DataFrame) -> pd.DataFrame:
    """Return per-row group metadata. Uses ONLY the 30 feature columns, never the target."""
    key = feature_vector_key(df)
    group_id = key.map(lambda k: "fv_" + hashlib.sha256(k.encode("utf-8")).hexdigest()[:GROUP_ID_HEX_CHARS])
    if group_id.nunique() != key.nunique():  # hash-prefix collision guard
        raise RuntimeError("group_id collision: increase GROUP_ID_HEX_CHARS")
    group_index = pd.Series(pd.factorize(key, sort=False)[0], index=df.index)
    size = group_index.map(group_index.value_counts())
    out = pd.DataFrame({
        "row_id": df.index.to_numpy(),
        "group_id": group_id.to_numpy(),
        "group_index": group_index.to_numpy(),
        "group_size": size.to_numpy(),
    })
    if TARGET_COLUMN in df.columns:  # label composition is DESCRIBED here; it does not define groups
        n_labels = df.groupby(group_index.to_numpy())[TARGET_COLUMN].transform("nunique")
        out["group_is_conflicting"] = (n_labels.to_numpy() > 1)
    return out


def group_table(df: pd.DataFrame, groups: pd.DataFrame) -> pd.DataFrame:
    """One row per group with its size and label composition (descriptive)."""
    y = df[TARGET_COLUMN].to_numpy()
    t = pd.DataFrame({"group_index": groups["group_index"], "group_id": groups["group_id"], "y": y,
                      "row_id": groups["row_id"]})
    agg = t.groupby("group_index").agg(
        group_id=("group_id", "first"),
        first_row_id=("row_id", "min"),
        n_rows=("y", "size"),
        n_result_minus1=("y", lambda s: int((s == -1).sum())),
        n_result_1=("y", lambda s: int((s == 1).sum())),
    )
    agg["is_repeated"] = agg["n_rows"] > 1
    agg["is_conflicting"] = (agg["n_result_minus1"] > 0) & (agg["n_result_1"] > 0)
    agg["n_minority_label_rows"] = agg[["n_result_minus1", "n_result_1"]].min(axis=1)
    return agg.reset_index()
