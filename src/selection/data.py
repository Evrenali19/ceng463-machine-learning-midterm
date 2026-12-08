"""Test-free data access and the frozen candidate registry for Phase 7A (D-039).

* ``load_train_val`` reads the frozen split manifest (no labels) and parses the processed CSV while SKIPPING the
  test rows, so no test value enters memory. Whole files are still SHA-256 hashed (integrity only).
* ``forbid_test_access`` patches the shared loaders that read all rows (``get_xy``, ``load_dataset_with_split``,
  ``load_processed_csv``) so that any call during Phase 7A raises.
* ``CANDIDATES`` lists the five finalized pipelines (Q2: LR, k-NN; Q4: DT, RF, GB) and where their saved
  artifacts live. Nothing is refitted to obtain predictions.
"""

from __future__ import annotations

import contextlib
import importlib
import json
from dataclasses import dataclass
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from src.data.feature_metadata import FEATURE_NAMES
from src.data.load_arff import sha256_file
from src.data.paths import PRIMARY_SPLIT_MANIFEST, PROCESSED_CSV, RESULTS_DIR, TARGET_COLUMN, relpath
from src.protocol.split_io import load_split_manifest

P4 = RESULTS_DIR / "04_classification"
P5 = RESULTS_DIR / "05_trees_and_ensembles"
OUT = RESULTS_DIR / "07_robustness_model_selection"


class Phase7ATestAccessError(PermissionError):
    """Raised when anything tries to read the test partition during Phase 7A."""

    __test__ = False


@dataclass(frozen=True)
class Candidate:
    key: str
    name: str
    question: str
    phase_dir: Path
    artifact: str           # joblib file name under <phase_dir>/models/
    source_family: str      # family key in the phase's own result files

    @property
    def model_path(self) -> Path:
        return self.phase_dir / "models" / self.artifact

    @property
    def json_path(self) -> Path:
        return self.model_path.with_suffix(".json")


CANDIDATES: list[Candidate] = [
    Candidate("logistic_regression", "Logistic Regression", "Q2", P4, "logistic_regression.joblib", "logistic_regression"),
    Candidate("knn", "k-NN", "Q2", P4, "knn.joblib", "knn"),
    Candidate("decision_tree", "Decision Tree", "Q4", P5, "decision_tree.joblib", "decision_tree"),
    Candidate("random_forest", "Random Forest", "Q4", P5, "random_forest.joblib", "random_forest"),
    Candidate("gradient_boosting", "Gradient Boosting", "Q4", P5, "gradient_boosting.joblib", "gradient_boosting"),
]
KEYS = [c.key for c in CANDIDATES]
NAMES = {c.key: c.name for c in CANDIDATES}
BY_KEY = {c.key: c for c in CANDIDATES}


# --------------------------------------------------------------------------- guards
PATCH_TARGETS = [("src.protocol.split_io", "get_xy"), ("src.protocol.split_io", "load_dataset_with_split"),
                 ("src.protocol.split_io", "load_processed_csv"), ("src.data.load_arff", "load_processed_csv")]


@contextlib.contextmanager
def forbid_test_access():
    """Within the block, the shared all-row loaders raise Phase7ATestAccessError."""
    saved = []

    def _blocked(name):
        def f(*a, **k):
            raise Phase7ATestAccessError(f"{name} reads all rows incl. the test partition; blocked in Phase 7A")
        return f

    for mod_name, attr in PATCH_TARGETS:
        mod = importlib.import_module(mod_name)
        saved.append((mod, attr, getattr(mod, attr)))
        setattr(mod, attr, _blocked(f"{mod_name}.{attr}"))
    try:
        yield
    finally:
        for mod, attr, orig in saved:
            setattr(mod, attr, orig)


# --------------------------------------------------------------------------- data
def load_train_val() -> dict:
    """Train and validation rows only (original values, original row order); test rows skipped at parse time."""
    manifest = load_split_manifest(verify_source=True)  # hashes the CSV file; parses no CSV values
    if list(manifest.row_id) != list(range(len(manifest))):
        raise RuntimeError("manifest row_id must be 0..n-1 in CSV order")
    test_ids = set(manifest.loc[manifest.partition == "test", "row_id"].to_numpy().tolist())
    # line 0 is the header; line i + 1 holds row_id i
    df = pd.read_csv(PROCESSED_CSV, encoding="utf-8", skiprows=lambda i: i > 0 and (i - 1) in test_ids)
    keep = manifest[manifest.partition != "test"].reset_index(drop=True)
    if len(df) != len(keep):
        raise RuntimeError("row count after skipping test rows does not match the manifest")
    df.index = pd.Index(keep.row_id.to_numpy(), name="row_id")
    meta = keep.set_index("row_id")
    out = {}
    for part in ("train", "val"):
        ids = meta.index[meta.partition == part]
        X = df.loc[ids, FEATURE_NAMES].copy()
        if list(X.columns) != FEATURE_NAMES:
            raise RuntimeError("feature columns differ from the 30 original features")
        out[part] = {"X": X, "y": df.loc[ids, TARGET_COLUMN].copy(), "meta": meta.loc[ids].copy()}
    out["n_test_rows_skipped"] = len(test_ids)
    out["partition_sizes"] = {k: int(v) for k, v in manifest.partition.value_counts().items()}
    return out


# --------------------------------------------------------------------------- candidates
def load_candidate_models() -> dict:
    return {c.key: joblib.load(c.model_path) for c in CANDIDATES}


def selected_records() -> dict:
    """Selected configuration records copied from the Phase 4 / Phase 5 selection files."""
    s4 = json.loads((P4 / "configs" / "selected_hyperparameters.json").read_text(encoding="utf-8"))["selected"]
    s5 = json.loads((P5 / "configs" / "selected_hyperparameters.json").read_text(encoding="utf-8"))["selected"]
    return {c.key: (s4 if c.phase_dir == P4 else s5)[c.source_family] for c in CANDIDATES}


def _plain(v):
    return v if isinstance(v, (int, float, str, bool, type(None))) else repr(v)


def candidate_record(models: dict) -> list[dict]:
    """finalized_candidates.json content (everything read from saved artifacts)."""
    sel = selected_records()
    rec = []
    for c in CANDIDATES:
        pipe = models[c.key]
        meta = json.loads(c.json_path.read_text(encoding="utf-8"))
        clf = pipe.named_steps["clf"]
        cat = pipe.named_steps["prep"].named_transformers_["cat"]
        imp, enc = cat.named_steps["impute"], cat.named_steps["onehot"]
        rec.append({
            "key": c.key, "name": c.name, "question": c.question,
            "source_phase_dir": relpath(c.phase_dir),
            "artifact": relpath(c.model_path), "artifact_sha256": sha256_file(c.model_path),
            "artifact_json": relpath(c.json_path), "artifact_json_sha256": sha256_file(c.json_path),
            "config_id": meta["config"]["config_id"], "estimator": type(clf).__name__,
            "selected_params": meta["config"]["params"],
            "estimator_get_params": {k: _plain(v) for k, v in sorted(clf.get_params().items())},
            "representation": meta["config"]["representation"],
            "preprocessing": {"imputer": repr(imp), "imputer_strategy": imp.strategy,
                              "imputer_missing_values": "NaN only (code 0 is a valid category)",
                              "imputer_statistics_train_mode": [float(v) for v in imp.statistics_],
                              "encoder": repr(enc), "n_encoded_columns": int(sum(len(x) for x in enc.categories_)),
                              "column_transformer_remainder": pipe.named_steps["prep"].remainder,
                              "fitted_on": meta.get("fitted_on")},
            "classes_": [int(v) for v in pipe.classes_], "positive_label": int(meta["positive_label"]),
            "selection": {k: sel[c.key].get(k) for k in ("config_id", "cv_macro_f1_mean", "cv_macro_f1_sd",
                                                         "cv_accuracy_mean", "selection_note")},
            "selection_rule": "highest mean 5-fold CV Macro-F1; ties (<1e-9) -> lower SD -> earlier grid order (D-017)",
            "selected_using": "training-partition CV only (validation and test not used)",
            "sklearn_version_saved": meta.get("sklearn_version"),
        })
    return rec


def protected_hashes() -> dict[str, str]:
    """Every file of the data / split inputs and of the Phase 1-6 results (read-only in Phase 7A)."""
    from src.data.paths import (PROVENANCE_JSON, RAW_ARFF, RAW_DOCX, RAW_OLD_ARFF, SPLIT_CONFIG_JSON,
                                SPLIT_PROVENANCE_JSON, STRATEGY_ASSIGNMENTS_CSV)
    files = [RAW_ARFF, RAW_DOCX, RAW_OLD_ARFF, PROCESSED_CSV, PROVENANCE_JSON, PRIMARY_SPLIT_MANIFEST,
             STRATEGY_ASSIGNMENTS_CSV, SPLIT_CONFIG_JSON, SPLIT_PROVENANCE_JSON]
    for d in sorted(RESULTS_DIR.iterdir()):
        if d.is_dir() and d.name[:2] in ("01", "02", "03", "04", "05", "06"):
            files += sorted(p for p in d.rglob("*") if p.is_file() and "__pycache__" not in p.parts
                            and not (d.name.startswith("06") and "final_test" in p.relative_to(d).parts))
    # results/06_gym_regression/final_test/ is the Phase 8 output folder (D-050), not a Phase 1-6 file
    gym = RESULTS_DIR.parent / "data" / "raw" / "gym_crowdedness"
    files += sorted(p for p in gym.rglob("*") if p.is_file())
    return {relpath(p): sha256_file(p) for p in files}


def data_hashes() -> dict[str, str]:
    from src.data.paths import SPLIT_CONFIG_JSON, SPLIT_PROVENANCE_JSON
    return {relpath(p): sha256_file(p) for p in (PROCESSED_CSV, PRIMARY_SPLIT_MANIFEST, SPLIT_CONFIG_JSON,
                                                  SPLIT_PROVENANCE_JSON)}


def as_float(X: pd.DataFrame) -> pd.DataFrame:
    return X.astype(np.float64)
