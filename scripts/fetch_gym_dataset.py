"""Re-create `data/raw/gym_crowdedness/data.csv` byte-identically from the public OpenML copy (dataset 43752).

Provenance (verified in Phase 9B, see docs/references/source_verification.md):
* Original publisher: Kaggle dataset "Crowdedness at the Campus Gym" by Nick Rose (nsrose7224), version 2
  (2017-03-19), file data.csv, 3,447,605 bytes; licence as served by Kaggle: "Database: Open Database,
  Contents: Database Contents" (ODbL 1.0 / DbCL 1.0). Kaggle downloads require a Kaggle account.
* Public mirror used here: OpenML dataset 43752, version 1, file 22102577 (ARFF), md5 0419bb31...cb9f.
  Converting it with pandas reproduces the project CSV byte for byte (SHA-256 4904122...8ff4).

The script refuses to overwrite an existing file. It verifies the download (md5) and the result (SHA-256) and
makes the CSV read-only, as in the original project.

Usage (from the repository root):  python scripts/fetch_gym_dataset.py
"""

from __future__ import annotations

import hashlib
import io
import stat
import sys
import tempfile
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TARGET = ROOT / "data" / "raw" / "gym_crowdedness" / "data.csv"
OPENML_URL = "https://openml.org/data/v1/download/22102577/Crowdedness-at-the-Campus-Gym.arff"
OPENML_MD5 = "0419bb319481db6bdb11ce211212cb9f"
EXPECTED_SHA256 = "490412204d0d90c58036788adaaba1a16968dfab525fad3fefe78a18bc998ff4"  # = GYM_SHA256 in src/regression/data.py
EXPECTED_COLUMNS = ["number_people", "date", "timestamp", "day_of_week", "is_weekend", "is_holiday", "temperature",
                    "is_start_of_semester", "is_during_semester", "month", "hour"]


def arff_to_csv_bytes(arff_text: str) -> bytes:
    import pandas as pd

    lines = arff_text.splitlines()
    attrs = [ln.split(None, 2)[1].strip("'\"") for ln in lines if ln.strip().lower().startswith("@attribute")]
    if attrs != EXPECTED_COLUMNS:
        raise RuntimeError(f"unexpected ARFF attributes: {attrs}")
    start = next(i for i, ln in enumerate(lines) if ln.strip().lower() == "@data") + 1
    body = "\n".join(ln for ln in lines[start:] if ln.strip() and not ln.startswith("%"))
    df = pd.read_csv(io.StringIO(body), header=None, names=attrs, quotechar="'", skipinitialspace=True)
    return df.to_csv(index=False, lineterminator="\n").encode("utf-8")


def main() -> int:
    if TARGET.exists():
        h = hashlib.sha256(TARGET.read_bytes()).hexdigest()
        if h == EXPECTED_SHA256:
            print(f"{TARGET.relative_to(ROOT)} already present and verified (SHA-256 {h[:12]}...). Nothing to do.")
            return 0
        print(f"REFUSED: {TARGET.relative_to(ROOT)} exists but its SHA-256 {h} differs from the expected value.")
        return 2
    print(f"downloading {OPENML_URL}")
    with tempfile.TemporaryDirectory() as tmp:
        arff = Path(tmp) / "openml_43752.arff"
        urllib.request.urlretrieve(OPENML_URL, arff)
        raw = arff.read_bytes()
    md5 = hashlib.md5(raw).hexdigest()
    if md5 != OPENML_MD5:
        print(f"FAILED: downloaded file md5 {md5} != published OpenML md5 {OPENML_MD5}")
        return 1
    csv_bytes = arff_to_csv_bytes(raw.decode("utf-8"))
    sha = hashlib.sha256(csv_bytes).hexdigest()
    if sha != EXPECTED_SHA256:
        print(f"FAILED: converted CSV SHA-256 {sha} != expected {EXPECTED_SHA256}; nothing written")
        return 1
    TARGET.parent.mkdir(parents=True, exist_ok=True)
    TARGET.write_bytes(csv_bytes)
    TARGET.chmod(TARGET.stat().st_mode & ~(stat.S_IWUSR | stat.S_IWGRP | stat.S_IWOTH))
    print(f"wrote {TARGET.relative_to(ROOT)} ({len(csv_bytes):,} bytes, SHA-256 verified, read-only)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
