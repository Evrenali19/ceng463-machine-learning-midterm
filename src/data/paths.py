"""Central, relative project paths (pathlib-based, machine independent)."""

from __future__ import annotations

from pathlib import Path

# src/data/paths.py -> project root is two levels above src/
PROJECT_ROOT = Path(__file__).resolve().parents[2]

RAW_DIR = PROJECT_ROOT / "phishing+websites"
RAW_ARFF = RAW_DIR / "Training Dataset.arff"
RAW_DOCX = RAW_DIR / "Phishing Websites Features.docx"
# Hidden file shipped inside the official UCI zip; documented, NOT used for modelling.
RAW_OLD_ARFF = RAW_DIR / ".old.arff"

PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
PROCESSED_CSV = PROCESSED_DIR / "phishing_websites.csv"
PROVENANCE_JSON = PROCESSED_DIR / "provenance.json"

DOCS_DIR = PROJECT_ROOT / "docs"
DOCX_EXTRACT_DIR = DOCS_DIR / "source_extracts"
DOCX_EXTRACT_MD = DOCX_EXTRACT_DIR / "docx_full_extraction.md"
DOCX_EXTRACT_JSON = DOCX_EXTRACT_DIR / "docx_full_extraction.json"
FEATURE_DICTIONARY_MD = DOCS_DIR / "dataset_feature_dictionary.md"

RESULTS_DIR = PROJECT_ROOT / "results"
AUDIT_DIR = RESULTS_DIR / "01_dataset_audit"

# Phase 2: frozen split manifests (data) and protocol analysis outputs (results)
SPLITS_DIR = PROJECT_ROOT / "data" / "splits"
PRIMARY_SPLIT_MANIFEST = SPLITS_DIR / "primary_split_manifest.csv"
STRATEGY_ASSIGNMENTS_CSV = SPLITS_DIR / "strategy_comparison_assignments.csv"
SPLIT_CONFIG_JSON = SPLITS_DIR / "split_config.json"
SPLIT_PROVENANCE_JSON = SPLITS_DIR / "split_provenance.json"
PROTOCOL_DIR = RESULTS_DIR / "02_experimental_protocol"

# Phase 3: preprocessing + Q1(d) leakage demonstration outputs
PHASE3_DIR = RESULTS_DIR / "03_preprocessing_and_leakage"
# Second Q1(d) demonstration (direct target leakage; added after the first result, D-015)
TARGET_LEAKAGE_DIR = PHASE3_DIR / "target_leakage_demo"

TARGET_COLUMN = "Result"

# SHA-256 of the original UCI files, recorded at the very start of Phase 1
# (before any project code existed). Used to prove the raw files stay untouched.
RAW_SHA256 = {
    "Training Dataset.arff": "3bcf93b1612306537ee2737751f1bac185b2a77886ab376644c3bf0c7f7cb3e6",
    "Phishing Websites Features.docx": "f6f9326f45659a7b5ef947fa744cec2c379dbea17de56d34436312407faca43c",
    ".old.arff": "18841a0b7f3bd1e63e2897dca7ae7e75c6ed9ebcc1d9925cbbb3964754c19b51",
}


def relpath(path: Path) -> str:
    """Path relative to the project root, POSIX style (for portable reports)."""
    return Path(path).resolve().relative_to(PROJECT_ROOT).as_posix()
