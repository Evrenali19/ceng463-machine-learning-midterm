"""Q1(d) demonstration 2 (direct target leakage; added after demonstration 1, D-015)."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

import src.experiments.q1d_leakage as Q1
import src.experiments.q1d_target_leakage as TL
from src.data.load_arff import sha256_file
from src.data.paths import PHASE3_DIR, PROCESSED_CSV, PROJECT_ROOT, SPLIT_PROVENANCE_JSON, TARGET_LEAKAGE_DIR
from src.evaluation.metrics import classification_metrics
from src.preprocessing.pipelines import MODEL_FAMILY_PREPROCESSING, build_preprocessor, preprocessor_for_family
from src.protocol import split_io
from src.protocol.split_io import get_xy, load_split_manifest

OUT = TARGET_LEAKAGE_DIR

# SHA-256 of demonstration 1 / preprocessing outputs from the FIRST Phase 3 run (before this extension).
# They must never change. (validity_threats.csv, q1_requirements_checklist.md and the technical summary
# were intentionally updated by the extension.)
ORIGINAL_PHASE3_HASHES = {
    "preprocessing_config.json": "e2bd30845a685cc95bf561fcb9acf62f163f8d45282e0bcde6a14f4ce519dd7d",
    "feature_encoding_summary.csv": "4657b79a9d2430c2b1735074077f82ccf377bd23bd25c997d3cf1b7a52718e62",
    "preprocessing_validation.json": "8707001535608e8ff2ff5ebbce63a7fc37a7a423bac64a190b5e4366b835da7d",
    "leakage_cv_results.csv": "cbbc5286a28b9a91119ed212b1c002cd407c727a56bd0f3b4570bbc9e244b317",
    "leakage_comparison_summary.csv": "8c1f3f12d1e5ad0b0238bddf5d52596fec652ee2f3f762e6db823427c3690549",
    "leakage_cv_predictions.csv": "4b245656a6975848fb939036c1c5ee254ea6bd5d724822b01371d268f51cfc22",
    "leakage_selection_chi2_scores.csv": "55f70be308aa263f390e11f8cae3459e0668a4ae33973f26c72ab427c046a9c0",
    "leakage_selection_margin.csv": "cca91b1fcd58bf136e7bc9da5ab5dd1c60742119d59f15d63b41cd8fbd87edb6",
    "leakage_prediction_agreement.csv": "d3a3ce67e497aa5eb399b5f2cd0623d22ab753bd21ffde6ed106278bd9d304a2",
    "q1_dataset_audit_table.csv": "0838b1ccfe903cacfa9453af66ecf7fb7e69d89b4d821e6d174ae5333d6ff45f",
}


@pytest.fixture(scope="module")
def experiment():
    return TL.run_target_leakage_experiment()


@pytest.fixture(scope="module")
def saved():
    return {"results": pd.read_csv(OUT / "target_leakage_cv_results.csv"),
            "summary": pd.read_csv(OUT / "target_leakage_summary.csv"),
            "preds": pd.read_csv(OUT / "target_leakage_cv_predictions.csv"),
            "cm": pd.read_csv(OUT / "target_leakage_confusion_matrices.csv"),
            "config": json.loads((OUT / "target_leakage_config.json").read_text()),
            "prov": json.loads((OUT / "target_leakage_provenance.json").read_text()),
            "demo": pd.read_csv(OUT / "q1d_demonstrations_comparison.csv")}


# ---- frozen partitions / folds ---------------------------------------------------
def test_frozen_split_files_unchanged():
    prov = json.loads(SPLIT_PROVENANCE_JSON.read_text())
    for rel, h in prov["outputs"].items():
        assert sha256_file(PROJECT_ROOT / rel) == h
    assert sha256_file(PROCESSED_CSV) == prov["source_csv"]["sha256"]


def test_uses_training_rows_and_frozen_folds(saved):
    man = load_split_manifest()
    tr = man[man.partition == "train"][["row_id", "cv_fold"]]
    p = saved["preds"]
    assert len(p) == 7731 and p.row_id.is_unique
    m = p.merge(tr, on="row_id", suffixes=("", "_manifest"))
    assert len(m) == 7731 and (m.cv_fold == m.cv_fold_manifest).all()
    assert (saved["results"].n_shared_groups_fit_heldout == 0).all()


# ---- no external validation / test --------------------------------------------------
def test_only_training_partition_requested(monkeypatch):
    calls = []
    real = split_io.get_xy
    monkeypatch.setattr(Q1, "get_xy", lambda p, allow_test=False: calls.append((p, allow_test)) or real(p, allow_test=allow_test))
    TL.run_target_leakage_experiment()
    assert calls and all(c == ("train", False) for c in calls)


def test_no_validation_or_test_rows_in_predictions(saved):
    man = load_split_manifest()
    assert not set(saved["preds"].row_id) & set(man.loc[man.partition != "train", "row_id"])


# ---- demonstration 1 untouched ---------------------------------------------------
def test_original_demonstration_outputs_unchanged():
    for f, h in ORIGINAL_PHASE3_HASHES.items():
        assert sha256_file(PHASE3_DIR / f) == h, f


def test_original_demonstration_still_reproducible():
    r, _, _ = Q1.run_experiment()
    saved = pd.read_csv(PHASE3_DIR / "leakage_cv_results.csv")
    for col in ("accuracy", "macro_f1", "phishing_f1"):
        np.testing.assert_allclose(saved[col].to_numpy(), r[col].to_numpy(), rtol=0, atol=1e-12)
    assert Q1.K_SELECTED_FEATURES == 10
    assert Q1.LOGREG_PARAMS == dict(C=1.0, l1_ratio=0.0, solver="lbfgs", max_iter=1000, random_state=42)


# ---- only the invalid condition receives the leaked predictor ----------------------
def test_only_invalid_condition_has_extra_column(experiment):
    r, _, _ = experiment
    assert (r.loc[r.condition == "valid", "n_input_columns"] == 68).all()
    assert (r.loc[r.condition == "invalid", "n_input_columns"] == 69).all()
    assert r.loc[r.condition == "valid", "leaked_column_coefficient"].isna().all()


def test_same_estimator_settings_as_demonstration_1():
    assert TL.LOGREG_PARAMS == Q1.LOGREG_PARAMS and TL.ENCODING == Q1.ENCODING
    assert TL.FEATURE_SELECTION is None


def _flip_heldout_labels_of_fold0(monkeypatch):
    real = Q1.load_training_cv

    def flipped():
        X, y, folds, groups = real()
        y = y.copy()
        held = folds[0][1]
        y.iloc[held] = -y.iloc[held]
        return X, y, folds, groups

    monkeypatch.setattr(Q1, "load_training_cv", flipped)


def test_valid_baseline_never_uses_heldout_labels_as_predictors(experiment, monkeypatch):
    """Changing held-out labels must not change the valid predictions (labels used for scoring only),
    but must change the invalid predictions (labels used as a predictor)."""
    _, p0, _ = experiment
    _flip_heldout_labels_of_fold0(monkeypatch)
    _, p1, _ = TL.run_target_leakage_experiment()
    a, b = p0[p0.cv_fold == 0], p1[p1.cv_fold == 0]
    assert np.array_equal(a.valid_y_pred.to_numpy(), b.valid_y_pred.to_numpy())
    np.testing.assert_allclose(a.valid_p_phishing.to_numpy(), b.valid_p_phishing.to_numpy(), atol=0)
    assert (a.invalid_y_pred.to_numpy() != b.invalid_y_pred.to_numpy()).any()


def test_leaked_column_called_only_for_invalid_condition(monkeypatch):
    calls = []
    real = TL.forbidden_leaked_target_column
    monkeypatch.setattr(TL, "forbidden_leaked_target_column", lambda y: calls.append(len(y)) or real(y))
    TL.run_target_leakage_experiment()
    assert len(calls) == 10  # fit rows + held-out rows, once per fold, invalid condition only
    assert sum(calls) == 5 * 7731


def test_leaked_feature_encodes_label(experiment, saved):
    _, p, d = experiment
    assert d["leaked_column_equals_label_indicator"]
    assert (saved["preds"][TL.LEAKED_COLUMN] == (saved["preds"].y_true == -1).astype(int)).all()
    col = TL.forbidden_leaked_target_column(np.array([-1, 1, -1, 1, 1])).toarray().ravel()
    assert col.tolist() == [1.0, 0.0, 1.0, 0.0, 0.0]


# ---- artificial column cannot enter production pipelines ----------------------------
def test_production_preprocessors_drop_leaked_column():
    X, y = get_xy("train")
    Xl = X.assign(**{TL.LEAKED_COLUMN: (y.to_numpy() == -1).astype(int)})
    for fam in MODEL_FAMILY_PREPROCESSING:
        pre = preprocessor_for_family(fam).fit(Xl)
        assert not any(TL.LEAKED_COLUMN in n for n in pre.get_feature_names_out())
    a = build_preprocessor().fit(X).transform(X)
    b = build_preprocessor().fit(Xl).transform(Xl)
    assert (a != b).nnz == 0


def test_leaked_column_absent_from_data_and_production_code():
    assert TL.LEAKED_COLUMN not in pd.read_csv(PROCESSED_CSV, nrows=1).columns
    assert TL.LEAKED_COLUMN not in get_xy("train")[0].columns
    for pkg in ["src/data", "src/protocol", "src/preprocessing", "src/evaluation"]:
        for f in (PROJECT_ROOT / pkg).rglob("*.py"):
            assert TL.LEAKED_COLUMN not in f.read_text(encoding="utf-8"), f
    users = sorted(f.relative_to(PROJECT_ROOT).as_posix() for f in (PROJECT_ROOT / "src").rglob("*.py")
                   if "forbidden_leaked_target_column" in f.read_text(encoding="utf-8"))
    assert users == ["src/experiments/q1d_target_leakage.py"]


# ---- saved results reflect actual computations ------------------------------------
def test_saved_results_equal_fresh_run(experiment, saved):
    r, p, _ = experiment
    cols = ["condition", "fold", "accuracy", "macro_f1", "phishing_precision", "phishing_recall", "phishing_f1",
            "tp_phishing", "fn_phishing", "fp_phishing", "tn_phishing"]
    pd.testing.assert_frame_equal(saved["results"][cols], r[cols], check_exact=False, rtol=1e-12, check_dtype=False)
    assert np.array_equal(saved["preds"].invalid_y_pred.to_numpy(), p.invalid_y_pred.to_numpy())


def test_metrics_recompute_from_saved_predictions(saved):
    r, p = saved["results"], saved["preds"]
    for row in r.itertuples():
        sub = p[p.cv_fold == row.fold]
        pred = sub[f"{row.condition}_y_pred"]
        m = classification_metrics(sub.y_true, pred)
        for k, v in m.items():
            assert getattr(row, k) == pytest.approx(v, abs=1e-12)
        assert row.tp_phishing == int(((sub.y_true == -1) & (pred == -1)).sum())
        assert row.fp_phishing == int(((sub.y_true == 1) & (pred == -1)).sum())
        assert row.tp_phishing + row.fn_phishing + row.fp_phishing + row.tn_phishing == len(sub)


def test_summary_and_confusion_aggregates(saved):
    r, s, cm = saved["results"], saved["summary"].set_index("metric"), saved["cm"]
    for cond in ("valid", "invalid"):
        sub = r[r.condition == cond]
        assert s.loc["accuracy", f"{cond}_mean"] == pytest.approx(sub.accuracy.mean(), abs=1e-12)
        assert s.loc["macro_f1", f"{cond}_sd"] == pytest.approx(sub.macro_f1.std(ddof=1), abs=1e-12)
        pooled = cm[(cm.condition == cond) & (cm.fold == "pooled")]
        assert pooled["count"].sum() == 7731
        tp = pooled[(pooled.true_label == -1) & (pooled.predicted_label == -1)]["count"].item()
        assert tp == sub.tp_phishing.sum()


def test_demonstrations_table_matches_both_summaries(saved):
    d = saved["demo"]
    s1 = pd.read_csv(PHASE3_DIR / "leakage_comparison_summary.csv").set_index("metric")
    s2 = saved["summary"].set_index("metric")
    assert len(d) == 2
    assert d.loc[0, "diff_macro_f1"] == pytest.approx(s1.loc["macro_f1", "diff_invalid_minus_valid_mean"], abs=1e-12)
    assert d.loc[1, "diff_macro_f1"] == pytest.approx(s2.loc["macro_f1", "diff_invalid_minus_valid_mean"], abs=1e-12)
    assert d.loc[1, "added_after_first_result"].startswith("yes")
    assert d.loc[0, "added_after_first_result"].startswith("no")
    assert set(d.invalid_condition_label) == {Q1.INVALID_LABEL, TL.INVALID_LABEL}


def test_config_records_chronology_and_labels(saved):
    c = saved["config"]
    assert c["added_after_first_demonstration"] is True and "zero" in c["chronology"]
    assert c["conditions"]["invalid"]["label"] == "DELIBERATELY INVALID — TARGET LEAKAGE"
    assert c["conditions"]["invalid"]["deployable"] is False
    assert c["data"]["validation_partition"] == "not accessed" and c["data"]["test_partition"] == "not accessed"


def test_output_hashes_and_inputs_match_provenance(saved):
    for rel, h in saved["prov"]["outputs"].items():
        assert sha256_file(PROJECT_ROOT / rel) == h, rel
    for rel, h in saved["prov"]["inputs_read_only"].items():
        assert sha256_file(PROJECT_ROOT / rel) == h, rel
