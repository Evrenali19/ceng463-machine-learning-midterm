"""Faithful ARFF -> CSV conversion with built-in verification and provenance.

Usage (from the project root):
    python -m src.data.convert
"""

from __future__ import annotations

import json
import platform
import sys
from datetime import datetime, timezone
from importlib import metadata

import pandas as pd

from src.data.load_arff import (
    load_arff,
    load_processed_csv,
    parse_arff_header,
    read_arff_raw_text,
    sha256_file,
)
from src.data.paths import (
    PROCESSED_CSV,
    PROVENANCE_JSON,
    RAW_ARFF,
    RAW_DIR,
    RAW_SHA256,
    relpath,
)


def verify_conversion(csv_df: pd.DataFrame, raw_tokens: pd.DataFrame, arff_df: pd.DataFrame) -> dict:
    """Compare the written CSV with both ARFF readers. Returns named checks."""
    checks = {
        "row_count_matches": len(csv_df) == len(raw_tokens) == len(arff_df),
        "column_count_matches": csv_df.shape[1] == raw_tokens.shape[1] == arff_df.shape[1],
        "column_names_match_in_order": list(csv_df.columns) == list(raw_tokens.columns) == list(arff_df.columns),
        "no_missing_values_in_csv": int(csv_df.isna().sum().sum()) == 0,
        "values_equal_scipy_loader": bool(csv_df.equals(arff_df)),
        # exact string tokens of the raw file vs CSV cells read back as text
        "values_equal_raw_text_tokens": bool(
            (csv_df.astype(str).to_numpy() == raw_tokens.astype(str).to_numpy()).all()
        ),
        "target_values_equal_raw_text_tokens": bool(
            (csv_df.iloc[:, -1].astype(str).to_numpy() == raw_tokens.iloc[:, -1].astype(str).to_numpy()).all()
        ),
    }
    return checks


def _package_versions() -> dict:
    out = {}
    for pkg in ["numpy", "pandas", "scipy", "python-docx", "scikit-learn", "matplotlib", "pytest"]:
        try:
            out[pkg] = metadata.version(pkg)
        except metadata.PackageNotFoundError:
            out[pkg] = None
    return out


def raw_file_hashes() -> dict:
    result = {}
    for name, expected in RAW_SHA256.items():
        path = RAW_DIR / name
        actual = sha256_file(path)
        result[name] = {
            "path": relpath(path),
            "bytes": path.stat().st_size,
            "sha256": actual,
            "sha256_recorded_at_phase1_start": expected,
            "unchanged": actual == expected,
        }
    return result


def main() -> int:
    header = parse_arff_header(RAW_ARFF)
    arff_df = load_arff(RAW_ARFF)
    raw_tokens = read_arff_raw_text(RAW_ARFF)

    PROCESSED_CSV.parent.mkdir(parents=True, exist_ok=True)
    arff_df.to_csv(PROCESSED_CSV, index=False, encoding="utf-8", lineterminator="\n")

    csv_df = load_processed_csv(PROCESSED_CSV)
    checks = verify_conversion(csv_df, raw_tokens, arff_df)

    provenance = {
        "generated_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "generator": "python -m src.data.convert",
        "source_dataset": {
            "name": "UCI Phishing Websites",
            "url": "https://archive.ics.uci.edu/dataset/327/phishing+websites",
            "doi": "10.24432/C51W2X",
            "license": "CC BY 4.0 (as stated on the UCI page)",
        },
        "raw_files": raw_file_hashes(),
        "processed_files": {
            "phishing_websites.csv": {
                "path": relpath(PROCESSED_CSV),
                "bytes": PROCESSED_CSV.stat().st_size,
                "sha256": sha256_file(PROCESSED_CSV),
                "rows": int(len(csv_df)),
                "columns": int(csv_df.shape[1]),
                "encoding": "utf-8",
                "index_column_written": False,
                "line_terminator": "LF",
            }
        },
        "arff_relation": header.relation,
        "conversion": {
            "transformations_applied": "none (faithful tabular conversion; row and column order preserved)",
            "type_changes": (
                "ARFF nominal attributes (scipy returns byte strings such as b'-1') are written "
                "as integer literals (-1, 0, 1). Every declared nominal label in the file is an "
                "integer literal, and CSV text tokens were verified to be identical to the raw "
                "ARFF text tokens, so the change is lossless. Note: these integers are category "
                "codes, not continuous measurements."
            ),
        },
        "verification_checks": checks,
        "environment": {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "packages": _package_versions(),
        },
    }
    PROVENANCE_JSON.write_text(json.dumps(provenance, indent=2) + "\n", encoding="utf-8")

    print(f"Wrote {relpath(PROCESSED_CSV)}  ({len(csv_df)} rows x {csv_df.shape[1]} columns)")
    print(f"Wrote {relpath(PROVENANCE_JSON)}")
    for name, ok in checks.items():
        print(f"  [{'PASS' if ok else 'FAIL'}] {name}")
    for name, info in provenance["raw_files"].items():
        print(f"  [{'PASS' if info['unchanged'] else 'FAIL'}] raw file unchanged: {name}")
    all_ok = all(checks.values()) and all(i["unchanged"] for i in provenance["raw_files"].values())
    return 0 if all_ok else 1


if __name__ == "__main__":
    sys.exit(main())
