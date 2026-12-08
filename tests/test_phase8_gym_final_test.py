"""Phase 8 (Q3 final regression test, D-050). No test in this file reads the regression test partition: the data
accessors are replaced by failing functions and ``run_phase8.evaluate`` by a stub. Post-execution tests check SAVED
outputs only and are skipped until the one-time evaluation has run."""

from __future__ import annotations

import ast
import json
import os

import numpy as np
import pandas as pd
import pytest

from src.data.load_arff import sha256_file
from src.data.paths import PROJECT_ROOT
from src.regression import final_test as FT
from src.regression.models import FAMILIES

executed = pytest.mark.skipif(not FT.RECORD.exists(), reason="Phase 8 test evaluation not executed yet")


def _block(monkeypatch):
    from src.regression import data as D

    def boom(*a, **k):
        raise AssertionError("regression test data must not be read by tests")
    monkeypatch.setattr(D, "get_xy", boom)
    monkeypatch.setattr(D, "get_meta", boom)


def _state():
    return sorted((str(p), sha256_file(p)) for p in FT.FINAL.rglob("*") if p.is_file() and "analysis" not in p.parts) \
        if FT.FINAL.exists() else []


# --------------------------------------------------------------------------- always
def test_selection_manifest_frozen_random_forest():
    man = FT.read_json(FT.MANIFEST)
    assert FT.MANIFEST_SHA.read_text().strip() == sha256_file(FT.MANIFEST)
    assert man["official_pretest_selected_model"] == "random_forest" == man["best_model_by_train_cv_mae"]
    assert man["best_model_by_validation_mae"] == "dummy"
    assert [r["family"] for r in man["selection_ranking"]] == ["random_forest", "decision_tree", "lasso", "ridge", "ols",
                                                               "dummy"]
    rf = next(c for c in man["candidates"] if c["family"] == "random_forest")
    p = rf["all_estimator_parameters"]
    assert (p["n_estimators"], p["max_depth"], p["min_samples_leaf"], p["max_features"], p["bootstrap"],
            p["random_state"]) == (50, 10, 20, 1.0, True, 42)
    for c in man["candidates"]:
        assert sha256_file(PROJECT_ROOT / c["artifact"]) == c["artifact_sha256"] == c["artifact_sha256_recorded_phase7a"]
    assert "unclipped" in man["postprocessing"] and "No refit" in man["training_protocol"]


def test_train_val_loader_skips_test_rows():
    d = FT.load_train_val()
    man = d["manifest"]
    assert len(d["train"]["X"]) == 43555 and len(d["validation"]["X"]) == 9325
    test_ids = set(man[man.partition == "test"].row_id)
    assert not test_ids & set(d["train"]["X"].index) and not test_ids & set(d["validation"]["X"].index)
    assert d["train"]["meta"].chron_order.is_monotonic_increasing


def test_final_metrics_definitions():
    y = np.array([0.0, 10, 20, 30])
    p = np.array([2.0, 4, 26, 30])
    m = FT.final_metrics(y, p)
    r = y - p
    assert m["mae"] == pytest.approx(np.abs(r).mean()) and m["rmse"] == pytest.approx(np.sqrt((r ** 2).mean()))
    assert m["mean_error_actual_minus_predicted"] == pytest.approx(r.mean())
    assert m["pct_within_5_people"] == 50.0 and m["pct_within_10_people"] == 100.0
    assert m["r2"] == pytest.approx(m["r2_from_sse_sst"])
    c = FT.final_metrics(y, np.full(4, 40.0))  # constant prediction c: R2 = -(ybar - c)^2 / Var(y)
    assert c["r2"] == pytest.approx(-(y.mean() - 40) ** 2 / y.var())


def test_entry_point_refuses_without_confirmation_and_never_runs_in_tests(monkeypatch, capsys):
    from src import run_phase8
    _block(monkeypatch)
    called = []
    monkeypatch.setattr(run_phase8, "evaluate", lambda man: called.append(1) or 99)
    before = _state()
    assert run_phase8.main([]) == 2
    assert "REFUSED" in capsys.readouterr().err
    if FT.evaluation_started():
        assert run_phase8.main([run_phase8.CONFIRM_FLAG]) == 2 and not called
        assert "one-time" in capsys.readouterr().err
        assert run_phase8.main(["--pretest-checks-only"]) == 2
        assert run_phase8.main(["--freeze-selection"]) == 2
    assert _state() == before


def test_only_phase8_entry_point_requests_regression_test():
    for rel in ("src/regression/final_test.py", "src/regression/final_analysis.py", "src/regression/final_figures.py",
                "src/run_phase8_report.py"):
        f = PROJECT_ROOT / rel
        if not f.exists():
            continue
        tree = ast.parse(f.read_text(encoding="utf-8"))
        for n in ast.walk(tree):
            if isinstance(n, ast.Call):
                assert all(k.arg != "allow_test" for k in n.keywords), rel
                assert getattr(n.func, "attr", getattr(n.func, "id", "")) not in ("get_xy", "get_meta", "predict"), rel
    src = (PROJECT_ROOT / "src/run_phase8.py").read_text(encoding="utf-8")
    assert src.count("allow_test=True") == 2  # get_xy and get_meta of the single evaluation


# --------------------------------------------------------------------------- after the one-time evaluation
@executed
def test_execution_record_and_outputs_unchanged():
    rec = FT.read_json(FT.RECORD)
    assert rec["status"] == "COMPLETED" and rec["n_test_rows"] == 9304
    assert sorted(rec["models_evaluated_once"]) == sorted(FAMILIES)
    assert rec["official_pretest_selected_model"] == "random_forest"
    assert rec["selection_frozen_utc"] < rec["started_utc"]
    assert not FT.FAILED.exists()
    for rel, h in rec["output_sha256"].items():
        assert sha256_file(PROJECT_ROOT / rel) == h, rel
    assert not [p for p in FT.FINAL.rglob("*") if p.is_file() and "analysis" not in p.parts and os.access(p, os.W_OK)]


@executed
def test_predictions_cover_test_partition_once_and_align():
    pred = pd.read_csv(FT.EVAL / "test_predictions.csv")
    rows = pd.read_csv(FT.EVAL / "test_rows.csv")
    man = pd.read_csv(FT.MANIFEST_CSV)
    tid = man[man.partition == "test"].sort_values("chron_order").row_id.to_numpy()
    assert len(tid) == 9304 and np.array_equal(rows.row_id.to_numpy(), tid)
    for f in FAMILIES:
        g = pred[pred.family == f]
        assert len(g) == 9304 and g.row_id.is_unique and np.array_equal(g.row_id.to_numpy(), tid)
        assert np.array_equal(g.y_true.to_numpy(), rows.number_people.to_numpy(dtype=float))
        assert np.allclose(g.residual, g.y_true - g.y_pred, atol=1e-9)
    assert (rows.local_date.min(), rows.local_date.max()) == ("2016-11-18", "2017-03-18")


@executed
def test_saved_metrics_recompute_from_saved_predictions():
    from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
    pred = pd.read_csv(FT.EVAL / "test_predictions.csv")
    mt = pd.read_csv(FT.EVAL / "test_metrics.csv").set_index("family")
    for f in FAMILIES:
        g = pred[pred.family == f]
        y, p = g.y_true.to_numpy(), g.y_pred.to_numpy()
        assert mt.loc[f, "mae"] == pytest.approx(mean_absolute_error(y, p), abs=1e-9)
        assert mt.loc[f, "rmse"] == pytest.approx(np.sqrt(mean_squared_error(y, p)), abs=1e-9)
        assert mt.loc[f, "r2"] == pytest.approx(r2_score(y, p), abs=1e-9)
        assert mt.loc[f, "mean_error_actual_minus_predicted"] == pytest.approx((y - p).mean(), abs=1e-9)
        assert mt.loc[f, "pct_within_10_people"] == pytest.approx(100 * np.mean(np.abs(y - p) <= 10), abs=1e-9)
        assert mt.loc[f, "n_negative_predictions"] == (p < 0).sum()
    assert mt.official_pretest_selected.sum() == 1 and mt.official_pretest_selected["random_forest"]


@executed
def test_artifacts_and_phase6_evidence_unchanged_after_test():
    man = FT.read_json(FT.MANIFEST)
    for c in man["candidates"]:
        assert sha256_file(PROJECT_ROOT / c["artifact"]) == c["artifact_sha256"]
    for rel, h in man["file_hashes"].items():
        assert sha256_file(PROJECT_ROOT / rel) == h, rel


@executed
def test_phase6_runners_refuse_after_test(monkeypatch, capsys):
    from src import run_phase6, run_phase6_audit
    _block(monkeypatch)
    assert run_phase6.main([]) == 2
    assert run_phase6_audit.main() == 2
    assert capsys.readouterr().err.count("REFUSED") == 2


@executed
def test_analysis_outputs_and_integrity():
    an = FT.ANALYSIS
    for f in ("unified_cv_val_test_comparison.csv", "final_test_metrics.csv", "rf_residual_summary.csv",
              "rf_errors_by_hour.csv", "rf_errors_by_month.csv", "rf_errors_by_weekday_weekend.csv",
              "rf_errors_by_actual_range.csv", "rf_largest_errors.csv", "target_distribution_comparison.csv",
              "test_mae_date_block_bootstrap.csv", "final_evaluation_methodology.md", "phase8_technical_summary.md",
              "phase8_requirements_checklist.md", "integrity_verification_report.md", "reproducibility_metadata.json"):
        assert (an / f).exists(), f
    integ = FT.read_json(an / "integrity_verification_report.json")
    assert not integ["failed"] and all(c["passed"] for c in integ["checks"])
    for p in (an / "figures").glob("*.png"):
        assert (an / "figures" / (p.stem + ".pdf")).exists()
    u = pd.read_csv(an / "unified_cv_val_test_comparison.csv").set_index("family")
    assert u.loc["random_forest", "official_pretest_selected"] and u.official_pretest_selected.sum() == 1
