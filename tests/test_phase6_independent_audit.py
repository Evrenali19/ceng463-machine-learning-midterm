"""Phase 6 independent-audit tests (docs/prompts/phase6_audit_prompt.md).

Areas: prediction/target row correspondence (incl. deliberate corruption), stable sorting and timestamps, metric
computations (SSE / SST), Train/Validation feature consistency (incl. feature-order corruption), no leakage, no test
access, no inverse transformation, reproducibility of the independent reconstructions, integrity of earlier files.
Requires the outputs of ``python -m src.run_phase6`` and ``python -m src.run_phase6_audit``.
"""

from __future__ import annotations

import ast
import json
from datetime import datetime

import numpy as np
import pandas as pd
import pytest

from src.data.load_arff import sha256_file
from src.data.paths import PROJECT_ROOT
from src.regression import independent_audit as IA

AUD, P6 = IA.AUD, IA.P6


@pytest.fixture(scope="module")
def data():
    tv, feats_all, man = IA.load_rows()
    tr, va = IA.split_xy(tv)
    preds, met, comp, sel, models = IA.load_saved()
    return {"tv": tv, "feats": feats_all, "man": man, "tr": tr, "va": va, "preds": preds, "met": met,
            "sel": sel, "models": models}


def _aligned(preds_family: pd.DataFrame, tv: pd.DataFrame) -> bool:
    return np.array_equal(preds_family.y_true.to_numpy(float), tv.loc[preds_family.row_id, IA.TARGET].to_numpy(float))


# ----------------------------------------------------------------------------- row correspondence
def test_saved_predictions_aligned_with_raw_targets(data):
    for f in IA.FAMILIES:
        assert _aligned(data["preds"][data["preds"].family == f], data["tv"]), f


def test_alignment_check_detects_corruption(data):
    g = data["preds"][data["preds"].family == "ridge"].copy()
    g["row_id"] = np.roll(g.row_id.to_numpy(), 1)  # deliberately shift row IDs by one position
    assert not _aligned(g, data["tv"])
    g2 = data["preds"][data["preds"].family == "ridge"].copy()
    g2["y_true"] = g2.y_true.sample(frac=1, random_state=0).to_numpy()  # shuffle targets
    assert not _aligned(g2, data["tv"])
    assert IA.np_metrics(g2.y_true, g2.y_pred)["mae"] != pytest.approx(IA.np_metrics(
        data["preds"][data["preds"].family == "ridge"].y_true, g2.y_pred)["mae"])


def test_saved_models_reproduce_saved_predictions_on_independent_x(data):
    va = data["va"]
    for f, m in data["models"].items():
        saved = data["preds"][data["preds"].family == f].set_index("row_id").loc[va.index, "y_pred"].to_numpy()
        np.testing.assert_allclose(m.predict(va[IA.PREDICTORS]), saved, rtol=0, atol=1e-9)


def test_validation_order_equals_manifest(data):
    order = data["man"][data["man"].partition == "validation"].sort_values("chron_order").row_id.to_numpy()
    assert np.array_equal(data["va"].index.to_numpy(), order)
    for f in IA.FAMILIES:
        assert np.array_equal(data["preds"][data["preds"].family == f].row_id.to_numpy(), order)


# ----------------------------------------------------------------------------- sorting and timestamps
def test_chronological_order_strict_and_timestamp_definition(data):
    feats = data["feats"].sort_values("chron_order")
    utc = np.array([datetime.fromisoformat(s).timestamp() for s in feats["date"]])
    assert (np.diff(utc) > 0).all()
    wall = [datetime.fromisoformat(s[:19]) for s in feats["date"]]
    secs = np.array([w.hour * 3600 + w.minute * 60 + w.second for w in wall])
    assert np.array_equal(secs, feats.timestamp.to_numpy())
    assert np.array_equal([w.weekday() for w in wall], feats.day_of_week.to_numpy())


def test_temporal_validation_table_has_no_violations():
    t = pd.read_csv(AUD / "temporal_feature_validation.csv")
    must_be_zero = [c for c in t.check if not c.startswith(("wall-clock time in a DST", "consecutive", "raw file in"))]
    assert (t.set_index("check").loc[must_be_zero, "n_violations"] == 0).all()
    assert pd.read_csv(AUD / "manual_record_checks.csv").all_derived_match.all()


# ----------------------------------------------------------------------------- metrics
def test_numpy_metrics_hand_example():
    y, p = np.array([0.0, 10.0, 20.0, 30.0]), np.array([5.0, 10.0, 10.0, 40.0])
    d = IA.r2_decomposition(y, p)
    assert d["mae"] == pytest.approx(6.25)
    assert d["sse"] == pytest.approx(25 + 0 + 100 + 100)
    assert d["sst"] == pytest.approx(225 + 25 + 25 + 225)
    assert d["r2"] == pytest.approx(1 - 225 / 500) == pytest.approx(d["r2_from_decomposition"])


def test_constant_prediction_r2_identity(data):
    yv = data["va"][IA.TARGET].to_numpy(float)
    c = data["tr"][IA.TARGET].mean()
    d = IA.np_metrics(yv, np.full(len(yv), c))
    assert d["r2"] == pytest.approx(-((yv.mean() - c) ** 2) / yv.var())  # R^2 of any constant prediction
    assert IA.np_metrics(yv, np.full(len(yv), yv.mean()))["r2"] == pytest.approx(0.0, abs=1e-12)


def test_saved_metric_tables_match_numpy():
    m = pd.read_csv(AUD / "independent_metric_verification.csv")
    assert (m.max_abs_diff_numpy_vs_saved.fillna(0) < 1e-10).all()
    assert m[m.data == "validation"].y_true_in_csv_equals_raw.all()
    b = pd.read_csv(AUD / "r2_sse_sst_breakdown.csv")
    np.testing.assert_allclose(b.r2, 1 - b.sse / b.sst, rtol=1e-12)
    np.testing.assert_allclose(b.r2, b.r2_from_decomposition, rtol=1e-10, atol=1e-12)


# ----------------------------------------------------------------------------- feature consistency / leakage
def test_train_validation_encoding_consistent(data):
    tr, va = data["tr"], data["va"]
    enc = IA.OneHotScaled().fit(tr[IA.PREDICTORS])
    for f in ("ols", "ridge", "lasso"):
        pre = data["models"][f].named_steps["pre"]
        np.testing.assert_allclose(pre.transform(va[IA.PREDICTORS]), enc.transform(va[IA.PREDICTORS]), atol=1e-9)
        np.testing.assert_allclose(pre.named_steps["scale"].mean_, enc.mean, atol=1e-9)
    enc_tv = IA.OneHotScaled().fit(data["tv"][IA.PREDICTORS])
    assert np.max(np.abs(enc_tv.mean - enc.mean)) > 1  # Train+Validation statistics would differ visibly


def test_feature_order_corruption_is_detected_or_harmless(data):
    va, rf = data["va"], data["models"]["random_forest"]
    p = rf.predict(va[IA.PREDICTORS])
    est = rf.named_steps["model"]
    bad = est.predict(va[IA.PREDICTORS[::-1]].to_numpy(float))  # raw array, columns in the wrong order
    assert np.max(np.abs(bad - p)) > 1  # a corrupted order changes predictions -> would be caught by the checks
    try:
        np.testing.assert_allclose(rf.predict(va[IA.PREDICTORS[::-1]]), p, atol=1e-9)  # by-name selection
    except ValueError:
        pass  # rejected by sklearn: also safe


def test_no_target_in_features_and_no_target_transform(data):
    for f, m in data["models"].items():
        assert list(m.feature_names_in_) == IA.PREDICTORS and IA.TARGET not in m.feature_names_in_
        assert type(m.steps[-1][1]).__name__ != "TransformedTargetRegressor"
    p = data["preds"]
    assert p.y_pred.max() < 200 and p.y_pred.min() > -50  # predictions are on the people scale (no log / scaling)


def test_check_tables_all_pass():
    for name in ("row_alignment_checks.csv", "preprocessing_integrity_checks.csv"):
        t = pd.read_csv(AUD / name)
        assert len(t) > 20 and (t.result == "PASS").all(), name


# ----------------------------------------------------------------------------- no test access
def test_loader_drops_test_targets(data):
    assert set(data["tv"].partition) == {"train", "validation"}
    assert IA.TARGET not in data["feats"].columns
    assert len(data["feats"]) == 62184


def test_audit_code_never_requests_test_partition():
    for f in (PROJECT_ROOT / "src" / "regression" / "independent_audit.py", PROJECT_ROOT / "src" / "run_phase6_audit.py"):
        tree = ast.parse(f.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Call):
                for kw in node.keywords:
                    assert kw.arg != "allow_test", f
                if getattr(node.func, "attr", getattr(node.func, "id", "")) in ("get_xy", "get_meta"):
                    raise AssertionError(f"{f} uses the Phase 6 data accessors")
            if isinstance(node, ast.ImportFrom):
                assert not (node.module or "").startswith("src.experiments")
    prov = json.loads((AUD / "audit_provenance.json").read_text())
    assert prov["test_targets_read"] is False and prov["test_predictions_made"] is False


# ----------------------------------------------------------------------------- reproducibility
def test_independent_reconstruction_reproducible_and_matches_saved(data):
    r1, _ = IA.reconstruct_models(data["tr"], data["va"], data["sel"])
    r2, _ = IA.reconstruct_models(data["tr"], data["va"], data["sel"])
    pd.testing.assert_frame_equal(r1, r2)
    for f in IA.FAMILIES:
        saved = data["preds"][data["preds"].family == f].set_index("row_id").loc[r1.row_id, "y_pred"].to_numpy()
        np.testing.assert_allclose(r1[f], saved, rtol=0, atol=1e-6)
    t = pd.read_csv(AUD / "independently_retrained_models.csv")
    assert t["reproduced_within_1e-6"].all()


def test_ols_validation_predictions_unique_despite_rank_deficiency():
    s = pd.read_csv(AUD / "ols_solver_sensitivity.csv").set_index("variant")
    assert s.loc["null-space check", "max_abs_validation_component_in_null_space"] < 1e-9
    assert s.loc["numpy lstsq (default rcond)", "max_abs_pred_diff_vs_saved"] < 1e-9


# ----------------------------------------------------------------------------- integrity of earlier files
def test_previous_phase_files_unchanged_by_audit():
    prov = json.loads((AUD / "audit_provenance.json").read_text())
    assert prov["protected_files_changed"] == [] and prov["phase6_provenance_outputs_mismatching"] == []
    p6 = json.loads((P6 / "phase6_provenance.json").read_text())
    for rel, h in p6["outputs"].items():
        assert "independent_audit" not in rel
        assert sha256_file(PROJECT_ROOT / rel) == h, rel
    for rel, h in p6["inputs_read_only"].items():
        assert sha256_file(PROJECT_ROOT / rel) == h, rel


def test_audit_outputs_present_and_hashed():
    prov = json.loads((AUD / "audit_provenance.json").read_text())
    for name in ("independent_metric_verification.csv", "r2_sse_sst_breakdown.csv", "row_alignment_checks.csv",
                 "temporal_feature_validation.csv", "train_validation_distribution_comparison.csv",
                 "monthly_occupancy_comparison.csv", "sampling_frequency_analysis.csv",
                 "preprocessing_integrity_checks.csv", "independently_retrained_models.csv", "diagnostic_baselines.csv"):
        rel = f"results/06_gym_regression/independent_audit/{name}"
        assert sha256_file(PROJECT_ROOT / rel) == prov["audit_outputs"][rel], name
    b = pd.read_csv(AUD / "diagnostic_baselines.csv")
    assert b.label.str.contains("DIAGNOSTIC ONLY").all()
    assert b[~b.uses_only_information_available_at_prediction_time].label.str.contains("NOT DEPLOYABLE").all()
