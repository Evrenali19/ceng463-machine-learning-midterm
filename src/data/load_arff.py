"""Reusable loaders for the UCI Phishing Websites dataset.

Two independent ARFF readers are provided on purpose:

* :func:`load_arff` — the main loader, based on ``scipy.io.arff``.
* :func:`read_arff_raw_text` — a minimal plain-text parser that keeps every
  value as the exact string token found in the file. It is used only to
  cross-check the scipy-based loader and the CSV conversion.

No modelling transformation (scaling, encoding, imputation, label remapping)
is performed here. The only change is a *type* change: scipy returns ARFF
nominal values as byte strings (``b'-1'``); they are decoded and stored as
integers (``-1``), which is lossless because every declared nominal label in
this file is an integer literal (verified in :func:`load_arff`).
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd
from scipy.io import arff

from src.data.paths import PROCESSED_CSV, RAW_ARFF, TARGET_COLUMN

_ATTR_RE = re.compile(r"^@attribute\s+('[^']*'|\"[^\"]*\"|\S+)\s+(.+)$", re.IGNORECASE)
_INT_RE = re.compile(r"^[+-]?\d+$")
MISSING_TOKEN = "?"


@dataclass
class ArffHeader:
    relation: str
    attributes: list[str] = field(default_factory=list)
    # attribute name -> declared nominal labels in declaration order (strings);
    # None for non-nominal attributes
    domains: dict[str, list[str] | None] = field(default_factory=dict)
    data_start_line: int = 0  # 1-based line number of the first line after @data


def sha256_file(path: Path, chunk_size: int = 1 << 16) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(chunk_size), b""):
            h.update(chunk)
    return h.hexdigest()


def parse_arff_header(path: Path = RAW_ARFF) -> ArffHeader:
    """Parse @relation / @attribute declarations from the raw ARFF text."""
    header = ArffHeader(relation="")
    with open(path, encoding="utf-8") as fh:
        for lineno, raw in enumerate(fh, start=1):
            line = raw.strip()
            if not line or line.startswith("%"):
                continue
            low = line.lower()
            if low.startswith("@relation"):
                header.relation = line.split(None, 1)[1].strip() if " " in line else ""
            elif low.startswith("@attribute"):
                m = _ATTR_RE.match(line)
                if not m:
                    raise ValueError(f"Unparseable @attribute at line {lineno}: {line!r}")
                name = m.group(1).strip("'\"")
                spec = m.group(2).strip()
                if spec.startswith("{") and spec.endswith("}"):
                    labels = [v.strip().strip("'\"") for v in spec[1:-1].split(",")]
                    header.domains[name] = labels
                else:
                    header.domains[name] = None
                header.attributes.append(name)
            elif low.startswith("@data"):
                header.data_start_line = lineno + 1
                break
    if not header.attributes or header.data_start_line == 0:
        raise ValueError(f"{path} does not look like a valid ARFF file")
    return header


def read_arff_raw_text(path: Path = RAW_ARFF) -> pd.DataFrame:
    """Independent plain-text parse: every cell is the exact string token."""
    header = parse_arff_header(path)
    rows: list[list[str]] = []
    with open(path, encoding="utf-8") as fh:
        for lineno, raw in enumerate(fh, start=1):
            if lineno < header.data_start_line:
                continue
            line = raw.strip()
            if not line or line.startswith("%"):
                continue
            tokens = [t.strip() for t in line.split(",")]
            if len(tokens) != len(header.attributes):
                raise ValueError(
                    f"Line {lineno}: expected {len(header.attributes)} values, got {len(tokens)}"
                )
            rows.append(tokens)
    return pd.DataFrame(rows, columns=header.attributes, dtype="string")


def load_arff(path: Path = RAW_ARFF) -> pd.DataFrame:
    """Load the ARFF with scipy and return integer-coded columns.

    Column order and row order are preserved exactly. Columns use ``int64``
    if no missing values (``?``) exist, otherwise pandas nullable ``Int64``.
    """
    data, meta = arff.loadarff(path)
    df = pd.DataFrame(data)
    for col in df.columns:
        kind, labels = meta[col]
        if kind != "nominal":
            raise TypeError(f"Unexpected non-nominal attribute {col!r} ({kind})")
        bad = [lab for lab in labels if not _INT_RE.match(lab)]
        if bad:
            raise ValueError(f"Attribute {col!r} has non-integer nominal labels: {bad}")
        decoded = df[col].map(lambda b: b.decode("utf-8") if isinstance(b, bytes) else b)
        if (decoded == MISSING_TOKEN).any():
            df[col] = pd.to_numeric(decoded.replace(MISSING_TOKEN, pd.NA)).astype("Int64")
        else:
            df[col] = decoded.astype("int64")
    df.attrs["arff_relation"] = meta.name
    df.attrs["arff_domains"] = {c: list(meta[c][1]) for c in meta.names()}
    return df


def load_processed_csv(path: Path = PROCESSED_CSV) -> pd.DataFrame:
    """Load the processed CSV (integer codes, original column/row order)."""
    return pd.read_csv(path, encoding="utf-8")


def split_features_target(df: pd.DataFrame, target: str = TARGET_COLUMN):
    """Convenience helper: (X, y) without altering any values."""
    return df.drop(columns=[target]), df[target]
