"""Phase 7B verification on SAVED results only (D-048). No test in this file evaluates a model on the test partition:
``get_xy`` is replaced by a function that fails, and ``run_phase7b.evaluate`` is replaced by a stub."""

from __future__ import annotations

import ast
import json
import os

import numpy as np
import pandas as pd
import pytest

from src.data.load_arff import sha256_file
from src.data.paths import PROJECT_ROOT
from src.evaluation.metrics import full_metrics
from src.selection.data import KEYS, OUT

FINAL = OUT / "final_test_phase7b"
EVAL = FINAL / "evaluation"
AN = FINAL / "analysis"
RECORD = FINAL / "phase7b_execution_record.json"

pytestmark = pytest.mark.skipif(not RECORD.exists(), reason="Phase 7B not executed yet")


def _rec():
    return json.loads(RECORD.read_text())


def _block_test_access(monkeypatch):
    from src.protocol import split_io

    def boom(*a, **k):
        raise AssertionError("test data must not be read again")
    monkeypatch.setattr(split_io, "get_xy", boom)
    monkeypatch.setattr(split_io, "load_dataset_with_split", boom)


def _final_state():
    return sorted((str(p), sha256_file(p)) for p in FINAL.rglob("*") if p.is_file() and "analysis" not in p.parts)


def test_execution_record_completed_and_outputs_unchanged():
    rec = _rec()
    assert rec["status"] == "COMPLETED" and rec["n_test_rows"] == 1664
    assert sorted(rec["candidates_evaluated_once"]) == sorted(KEYS)
    assert not (FINAL / "EXECUTION_FAILED.json").exists() and (FINAL / "EXECUTION_STARTED.json").exists()
    for rel, h in rec["output_sha256"].items():
        assert sha256_file(PROJECT_ROOT / rel) == h, rel


def test_one_time_outputs_read_only():
    files = [p for p in FINAL.rglob("*") if p.is_file() and "analysis" not in p.parts]
    assert files and not [p for p in files if os.access(p, os.W_OK)]


def test_selection_frozen_before_test_and_is_random_forest():
    rec = _rec()
    man = json.loads((FINAL / "final_approved_selection_manifest.json").read_text())
    assert man["pretest_selected_model"] == rec["pretest_selected_model"] == "random_forest"
    assert man["selection_frozen_utc"] < rec["started_utc"]
    assert sha256_file(OUT / "pretest_freeze/pretest_freeze_manifest.json") == rec["manifest_sha256"]
    assert man["selection_ranking"][0]["key"] == "random_forest"
    assert abs(man["pretest_selected_model_score"] - 0.7123131498428935) < 1e-12
    checks = json.loads((FINAL / "phase7b_pretest_checks.json").read_text())
    assert checks["all_passed"] and len(checks["checks"]) == 12 and checks["test_data_read"] is False
    assert checks["generated_utc"] < rec["started_utc"]


def test_model_artifacts_unchanged_after_test():
    man = json.loads((FINAL / "final_approved_selection_manifest.json").read_text())
    for c in man["candidates"]:
        assert sha256_file(PROJECT_ROOT / c["artifact"]) == c["artifact_sha256"], c["key"]


def test_predictions_cover_exact_test_partition():
    pred = pd.read_csv(EVAL / "test_predictions.csv")
    sm = pd.read_csv(PROJECT_ROOT / "data/splits/primary_split_manifest.csv")
    tid = np.sort(sm[sm.partition == "test"].row_id.to_numpy())
    assert len(tid) == 1664
    for k in KEYS:
        g = pred[pred.key == k]
        assert len(g) == 1664 and np.array_equal(np.sort(g.row_id.to_numpy()), tid)
        assert set(g.y_pred) <= {-1, 1} and g.p_phishing.between(0, 1).all()
    rows = pd.read_csv(EVAL / "test_rows.csv")
    assert np.array_equal(np.sort(rows.row_id.to_numpy()), tid)
    assert (rows.Result == -1).sum() == 737 and (rows.Result == 1).sum() == 927


def test_saved_metrics_recompute_from_saved_predictions():
    pred = pd.read_csv(EVAL / "test_predictions.csv")
    mt = pd.read_csv(EVAL / "test_model_metrics.csv").set_index("key")
    for k in KEYS:
        g = pred[pred.key == k]
        m = full_metrics(g.y_true, g.y_pred, g.p_phishing)
        for c in ("accuracy", "macro_f1", "phishing_precision", "phishing_recall", "roc_auc", "average_precision"):
            assert abs(m[c] - mt.loc[k, f"test_{c}"]) < 1e-12, (k, c)
        assert mt.loc[k, ["TP", "FN", "FP", "TN"]].sum() == 1664
        assert mt.loc[k, "TP"] == ((g.y_true == -1) & (g.y_pred == -1)).sum()
    assert mt.pretest_selected.sum() == 1 and mt.pretest_selected["random_forest"]


def test_analysis_outputs_and_integrity():
    for f in ("unified_cv_val_test_comparison.csv", "per_class_metrics_validation_test.csv", "confusion_matrices_test.csv",
              "test_metrics_group_bootstrap_ci.csv", "rf_error_summary.csv", "rf_test_error_rows.csv",
              "official_pretest_selection_ranking.csv", "test_performance_ranking_DESCRIPTIVE_NOT_SELECTION.csv",
              "final_evaluation_methodology.md", "phase7b_technical_summary.md", "phase7b_requirements_checklist.md",
              "integrity_verification_report.md", "reproducibility_metadata.json"):
        assert (AN / f).exists(), f
    for fig in ("confusion_matrices", "roc_pr_curves", "cv_val_test_comparison", "rf_error_analysis", "rf_feature_error_rates"):
        for ext in ("png", "pdf"):
            assert (AN / "figures" / f"fig_7b_{fig}.{ext}").stat().st_size > 1000
    integ = json.loads((AN / "integrity_verification_report.json").read_text())
    assert not integ["failed"] and all(c["passed"] for c in integ["checks"])
    uni = pd.read_csv(AN / "unified_cv_val_test_comparison.csv").set_index("key")
    assert uni.loc["random_forest", "selection_rank_pretest"] == 1 and uni.pretest_selected.sum() == 1
    es = pd.read_csv(AN / "rf_error_summary.csv").set_index("partition")
    mt = pd.read_csv(EVAL / "test_model_metrics.csv").set_index("key")
    assert es.loc["test", ["TP", "FN", "FP", "TN"]].tolist() == mt.loc["random_forest", ["TP", "FN", "FP", "TN"]].tolist()
    err = pd.read_csv(AN / "rf_test_error_rows.csv")
    assert len(err) == mt.loc["random_forest", "FN"] + mt.loc["random_forest", "FP"]


def test_phase7b_rerun_refused_without_reading_test(monkeypatch, capsys):
    from src import run_phase7b
    _block_test_access(monkeypatch)
    called = []
    monkeypatch.setattr(run_phase7b, "evaluate", lambda man: called.append(1) or 99)
    before = _final_state()
    assert run_phase7b.main([run_phase7b.CONFIRM_FLAG]) == 2
    assert "one-time" in capsys.readouterr().err and not called
    assert run_phase7b.main(["--pretest-checks-only"]) == 2
    assert _final_state() == before


def test_phase7a_and_review_refuse_after_test(monkeypatch, capsys):
    from src import run_phase7a, run_phase7a_review
    _block_test_access(monkeypatch)
    assert run_phase7a.main(["--stage", "selection"]) == 2
    assert run_phase7a.main([]) == 2
    assert run_phase7a_review.main([]) == 2
    assert capsys.readouterr().err.count("REFUSED") == 3


def test_report_code_never_requests_test_or_predicts():
    for rel in ("src/run_phase7b_report.py", "src/selection/final_analysis.py", "src/selection/final_figures.py"):
        tree = ast.parse((PROJECT_ROOT / rel).read_text(encoding="utf-8"))
        names = {n.id for n in ast.walk(tree) if isinstance(n, ast.Name)} | \
                {n.attr for n in ast.walk(tree) if isinstance(n, ast.Attribute)} | \
                {a.name for n in ast.walk(tree) if isinstance(n, (ast.Import, ast.ImportFrom)) for a in n.names}
        assert not names & {"get_xy", "load_dataset_with_split", "load_processed_csv", "predict", "predict_proba",
                            "joblib", "load_model"}, rel
        assert not [n for n in ast.walk(tree) if isinstance(n, ast.Call) and any(k.arg == "allow_test" for k in n.keywords)], rel
