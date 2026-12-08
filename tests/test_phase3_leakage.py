"""Phase 3: Q1(d) leakage experiment, metrics, separation of invalid code, serialization, integrity."""

from __future__ import annotations

import ast
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import src.experiments.q1d_leakage as Q
from src.data.load_arff import sha256_file
from src.data.paths import PHASE3_DIR, PROJECT_ROOT, RAW_SHA256
from src.evaluation.metrics import classification_metrics
from src.protocol import split_io
from src.protocol.split_io import cv_splits, get_train_groups, load_split_manifest

OUT = PHASE3_DIR


@pytest.fixture(scope="module")
def experiment():
    return Q.run_experiment()


@pytest.fixture(scope="module")
def saved():
    return {"results": pd.read_csv(OUT / "leakage_cv_results.csv"),
            "summary": pd.read_csv(OUT / "leakage_comparison_summary.csv"),
            "preds": pd.read_csv(OUT / "leakage_cv_predictions.csv"),
            "prov": json.loads((OUT / "phase3_provenance.json").read_text())}


# ---- (1)(2)(3) frozen partitions and folds ----------------------------------------
def test_experiment_uses_exact_training_rows_and_frozen_folds(saved):
    man = load_split_manifest()
    tr = man[man.partition == "train"]
    p = saved["preds"]
    for cond in ("valid", "invalid"):
        pc = p[p.condition == cond]
        assert len(pc) == 7731 and pc.row_id.is_unique
        merged = pc.merge(tr[["row_id", "cv_fold"]], on="row_id", suffixes=("", "_manifest"))
        assert len(merged) == 7731 and (merged.cv_fold == merged.cv_fold_manifest).all()


def test_five_folds_match_cv_splits():
    X, _y, folds, _g = Q.load_training_cv()
    man = load_split_manifest()
    tr = man[man.partition == "train"].reset_index(drop=True)
    assert len(folds) == 5
    for k, (fit, held) in enumerate(folds):
        assert set(tr.loc[held, "row_id"]) == set(tr.loc[tr.cv_fold == k, "row_id"])
        assert len(set(fit) | set(held)) == 7731 and not set(fit) & set(held)


def test_no_group_overlap_between_fit_and_heldout(experiment, saved):
    results, _, _ = experiment
    assert (results.n_shared_groups_fit_heldout == 0).all()
    assert (saved["results"].n_shared_groups_fit_heldout == 0).all()
    g = get_train_groups().to_numpy()
    for fit, held in cv_splits():
        assert not set(g[fit]) & set(g[held])


# ---- (4)(5) no test / no external validation access --------------------------------
def test_leakage_experiment_requests_only_train_partition(monkeypatch):
    calls = []
    real = split_io.get_xy

    def spy(partition, allow_test=False):
        calls.append((partition, allow_test))
        return real(partition, allow_test=allow_test)

    monkeypatch.setattr(Q, "get_xy", spy)
    Q.run_experiment()
    assert calls and all(c == ("train", False) for c in calls)


def test_test_partition_is_blocked():
    with pytest.raises(split_io.TestSetAccessError):
        split_io.get_xy("test")


def test_preprocessing_validation_never_requests_test(monkeypatch):
    import src.preprocessing.validation as V
    calls = []
    real = split_io.get_xy
    monkeypatch.setattr(V, "get_xy", lambda p, allow_test=False: calls.append(p) or real(p, allow_test=allow_test))
    assert V.run_checks()["all_passed"]
    assert set(calls) == {"train", "val"}  # val: feature values only (unseen-level check)


def test_predictions_contain_no_validation_or_test_rows(saved):
    man = load_split_manifest()
    other = set(man.loc[man.partition != "train", "row_id"])
    assert not set(saved["preds"].row_id) & other


# ---- (6) fit boundaries inside the valid condition ----------------------------------
def test_valid_condition_selects_on_fit_rows_only():
    from sklearn.feature_selection import chi2
    from src.preprocessing.pipelines import build_preprocessor
    X, y, folds, groups = Q.load_training_cv()
    fit, held = folds[0]
    # the fold-internal selection must equal chi2 computed on the fit rows alone
    enc = build_preprocessor(**Q.ENCODING).fit(X.iloc[fit])
    scores, _ = chi2(enc.transform(X.iloc[fit]), y.to_numpy()[fit])
    top = set(np.array(enc.get_feature_names_out())[np.argsort(-scores)[:Q.K_SELECTED_FEATURES]])
    rec, _ = Q.run_valid(X, y, [folds[0]], groups)
    assert set(rec[0]["selected_features"].split("|")) == top
    # changing held-out labels must not change the valid fold's selection or predictions
    y2 = y.copy()
    y2.iloc[held] = -y2.iloc[held]
    rec2, p2 = Q.run_valid(X, y2, [folds[0]], groups)
    _, p1 = Q.run_valid(X, y, [folds[0]], groups)
    assert rec2[0]["selected_features"] == rec[0]["selected_features"]
    assert np.array_equal(p1.y_pred.to_numpy(), p2.y_pred.to_numpy())


def test_invalid_condition_does_depend_on_heldout_labels():
    """Proves the deliberate leak exists: the global selector's scores change with held-out labels."""
    from sklearn.feature_selection import chi2
    from src.preprocessing.pipelines import build_preprocessor
    X, y, folds, groups = Q.load_training_cv()
    _, held = folds[0]
    Z = build_preprocessor(**Q.ENCODING).fit(X).transform(X)
    y2 = y.to_numpy().copy()
    y2[held] = -y2[held]
    s1, _ = chi2(Z, y.to_numpy())
    s2, _ = chi2(Z, y2)
    assert not np.allclose(s1, s2)


def test_conditions_share_rows_encoding_and_settings(experiment):
    _, preds, diag = experiment
    assert diag["identical_heldout_rows_across_conditions"]
    assert all(diag["encoding_identical_across_conditions_per_fold"])
    assert Q.LOGREG_PARAMS == dict(C=1.0, l1_ratio=0.0, solver="lbfgs", max_iter=1000, random_state=42)
    assert Q.K_SELECTED_FEATURES == 10


# ---- (10) positive class ----------------------------------------------------------
def test_metrics_use_phishing_as_positive_class():
    y_true = np.array([-1, -1, -1, -1, 1, 1])
    y_pred = np.array([-1, -1, 1, 1, 1, -1])
    m = classification_metrics(y_true, y_pred)
    assert m["phishing_recall"] == pytest.approx(2 / 4)     # TP=2 of 4 phishing
    assert m["phishing_precision"] == pytest.approx(2 / 3)  # 2 of 3 predicted phishing
    assert m["phishing_f1"] == pytest.approx(2 * (2 / 3) * 0.5 / (2 / 3 + 0.5))
    assert m["legitimate_f1"] == pytest.approx(0.4)          # sklearn default pos_label=1 would give this
    assert m["phishing_f1"] != m["legitimate_f1"]
    assert m["accuracy"] == pytest.approx(3 / 6)


def test_summary_records_pos_label(saved):
    s = saved["summary"].set_index("metric")
    assert (s.loc[["phishing_precision", "phishing_recall", "phishing_f1"], "pos_label"].astype(str) == "-1").all()


# ---- (11) reproducibility ---------------------------------------------------------
def test_experiment_is_reproducible(experiment):
    r1, p1, _ = experiment
    r2, p2, _ = Q.run_experiment()
    pd.testing.assert_frame_equal(r1, r2)
    pd.testing.assert_frame_equal(p1, p2)


def test_saved_results_equal_fresh_run(experiment, saved):
    r, _, _ = experiment
    cols = ["condition", "fold", "accuracy", "macro_f1", "phishing_precision", "phishing_recall", "phishing_f1"]
    pd.testing.assert_frame_equal(saved["results"][cols].reset_index(drop=True), r[cols].reset_index(drop=True),
                                  check_exact=False, rtol=1e-12)


# ---- (12) separation of invalid code ------------------------------------------------
PRODUCTION_PACKAGES = ["src/data", "src/protocol", "src/preprocessing", "src/evaluation", "src/reporting"]


def _imports(path: Path) -> set[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    mods = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            mods |= {a.name for a in node.names}
        elif isinstance(node, ast.ImportFrom) and node.module:
            mods.add(node.module)
    return mods


def test_production_code_never_imports_experiments():
    for pkg in PRODUCTION_PACKAGES:
        for f in (PROJECT_ROOT / pkg).rglob("*.py"):
            bad = [m for m in _imports(f) if m.startswith("src.experiments") or m == "src.run_phase3"]
            assert not bad, f"{f} imports {bad}"


def test_invalid_function_only_referenced_in_q1d_and_entry_point():
    users = [f.relative_to(PROJECT_ROOT).as_posix() for f in (PROJECT_ROOT / "src").rglob("*.py")
             if "run_deliberately_invalid_global_selection" in f.read_text(encoding="utf-8")]
    assert sorted(users) == ["src/experiments/q1d_leakage.py"]


def test_invalid_condition_is_labelled(saved):
    r = saved["results"]
    assert set(r.loc[r.condition == "invalid", "condition_label"]) == {"DELIBERATELY INVALID — DATA LEAKAGE"}


# ---- (13) serialization ----------------------------------------------------------
def test_saved_metrics_recompute_from_saved_predictions(saved):
    r, p = saved["results"], saved["preds"]
    for row in r.itertuples():
        sub = p[(p.condition == row.condition) & (p.cv_fold == row.fold)]
        m = classification_metrics(sub.y_true, sub.y_pred)
        for k, v in m.items():
            assert getattr(row, k) == pytest.approx(v, abs=1e-12)
        assert row.n_heldout_rows == len(sub)


def test_summary_equals_fold_aggregates(saved):
    r, s = saved["results"], saved["summary"].set_index("metric")
    for cond in ("valid", "invalid"):
        sub = r[r.condition == cond]
        assert s.loc["macro_f1", f"{cond}_mean"] == pytest.approx(sub.macro_f1.mean(), abs=1e-12)
        assert s.loc["macro_f1", f"{cond}_sd"] == pytest.approx(sub.macro_f1.std(ddof=1), abs=1e-12)
    d = r[r.condition == "invalid"].set_index("fold").accuracy - r[r.condition == "valid"].set_index("fold").accuracy
    assert s.loc["accuracy", "diff_invalid_minus_valid_mean"] == pytest.approx(d.mean(), abs=1e-12)


def test_output_hashes_match_provenance(saved):
    for rel, h in saved["prov"]["outputs"].items():
        assert sha256_file(PROJECT_ROOT / rel) == h, rel


def test_preprocessing_validation_file_all_passed():
    v = json.loads((OUT / "preprocessing_validation.json").read_text())
    assert v["all_passed"] and v["data_accessed"]["test"] == "not accessed"
    assert len(v["checks"]) >= 10


def test_required_outputs_exist():
    for f in ["preprocessing_config.json", "feature_encoding_summary.csv", "preprocessing_validation.json",
              "leakage_cv_results.csv", "leakage_comparison_summary.csv", "leakage_comparison.png",
              "q1_requirements_checklist.md", "phase3_technical_summary.md"]:
        assert (OUT / f).is_file() and (OUT / f).stat().st_size > 0, f


def test_feature_encoding_summary_consistent():
    e = pd.read_csv(OUT / "feature_encoding_summary.csv")
    assert len(e) == 30 and not e.scaling_applied.any()
    assert e.onehot_columns.str.split("|").str.len().sum() == 68
    assert e.loc[e.feature == "Redirect", "zero_is_valid_category"].item()
    counts = e[["train_count_code_-1", "train_count_code_0", "train_count_code_1"]].fillna(0).sum(axis=1)
    assert (counts == 7731).all()


def test_threat_inventory_has_confirmed_and_hypothetical_items():
    t = pd.read_csv(OUT / "validity_threats.csv")
    assert len(t) >= 3
    assert t.status.str.startswith("CONFIRMED").any() and t.status.str.startswith("HYPOTHETICAL").any()


# ---- (14) original data unchanged ---------------------------------------------------
def test_raw_processed_and_split_files_unchanged(saved):
    for rel, h in saved["prov"]["inputs_read_only"].items():
        assert sha256_file(PROJECT_ROOT / rel) == h, rel
    raw = {"phishing+websites/Training Dataset.arff": "Training Dataset.arff",
           "phishing+websites/Phishing Websites Features.docx": "Phishing Websites Features.docx",
           "phishing+websites/.old.arff": ".old.arff"}
    for rel, name in raw.items():
        assert saved["prov"]["inputs_read_only"][rel] == RAW_SHA256[name]
    assert saved["prov"]["inputs_read_only"]["data/processed/phishing_websites.csv"] == \
        "685e9fbdbe08c8b23fdb82e06cf5e154a8516e93f7b07f8a67328f17f86d0d72"
