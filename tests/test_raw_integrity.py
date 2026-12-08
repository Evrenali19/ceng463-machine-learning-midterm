"""The original UCI files must remain byte-for-byte untouched."""

from __future__ import annotations

import pytest

from src.data.load_arff import sha256_file
from src.data.paths import RAW_DIR, RAW_SHA256


@pytest.mark.parametrize("name", sorted(RAW_SHA256))
def test_raw_file_hash_unchanged(name):
    path = RAW_DIR / name
    assert path.exists(), f"missing raw file {path}"
    assert sha256_file(path) == RAW_SHA256[name]


def test_no_unexpected_files_written_into_raw_dir():
    names = {p.name for p in RAW_DIR.iterdir()} - {".DS_Store"}
    assert names == set(RAW_SHA256)
