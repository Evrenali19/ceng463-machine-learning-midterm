"""Phase 7A pre-test selection review tests (D-047). Requires ``python -m src.run_phase7a --stage selection`` and
``python -m src.run_phase7a_review`` outputs.

Covers: approved weights (exact, sum 1, recorded), qualitative scores still pending, unchanged candidates / models /
validation predictions / Phase 7A evidence, recomputation of both rankings, worked example, contribution
decomposition, sensitivity weight vectors, determinism of the review outputs, review manifest (approved vs
unapproved fields, no selected model), Phase 7B still refusing, no test access in the review code.
"""

from __future__ import annotations

import ast
import json

import numpy as np
import pandas as pd
import pytest

from src.data.load_arff import sha256_file
from src.data.paths import PROJECT_ROOT
from src.selection import mcda as M
from src.selection import review as R
from src.selection.data import KEYS, NAMES, OUT

REV = OUT / "selection_review"
ARCH = REV / "archive_equal_weight_provisional_run"
APPROVED = {"performance": 0.40, "robustness": 0.25, "interpretability": 0.15, "training_cost": 0.05,
            "inference_cost": 0.10, "implementation_complexity": 0.05}


def _cfg():
    return json.loads((OUT / "model_selection" / "model_selection_config.json").read_text())


def _ev():
    return pd.read_csv(OUT / "model_selection" / "model_selection_evidence.csv")


def _arch_cfg():
    return json.loads((ARCH / "model_selection" / "model_selection_config.json").read_text())


def test_approved_weights_exact_and_recorded():
    cfg = _cfg()
    w = {c: cfg["criteria"][c]["weight"] for c in M.CRITERIA}
    assert w == APPROVED == R.APPROVED_WEIGHTS
    assert sum(w.values()) == pytest.approx(1.0, abs=1e-12)
    assert cfg["approval"]["criteria_weights_approved"] is True
    assert cfg["criteria_weights_approval"]["weights"] == APPROVED
    aw = json.loads((REV / "approved_weights.json").read_text())
    assert aw["weights"] == APPROVED and aw["sum"] == pytest.approx(1.0)
    assert cfg["criteria"]["performance"]["sub_weights"] == {"cv_macro_f1_mean": 0.25, "cv_accuracy_mean": 0.25,
                                                             "val_macro_f1": 0.25, "val_accuracy": 0.25,
                                                             "val_phishing_recall": 0.0}
    assert cfg["normalization"] == "minmax" and cfg["criteria"]["robustness"]["metric"] == "RS_macro_f1"
    assert cfg["tie_break"] == _arch_cfg()["tie_break"]


def test_qualitative_scores_pending_in_review_and_unchanged():
    cfg = _cfg()
    arch = _arch_cfg()
    approved = M.is_approved(cfg)
    if not approved:
        assert cfg["approval"]["qualitative_scores_approved"] is False and cfg["approval"]["approved_by"] is None
    for q in M.QUALITATIVE:
        for k in KEYS:
            st = cfg["qualitative_scores"][q][k]["status"]
            assert st.startswith("APPROVED by the student") if approved else st.startswith("PENDING STUDENT APPROVAL")
            assert cfg["qualitative_scores"][q][k]["score"] == arch["qualitative_scores"][q][k]["score"] \
                == R.QUALITATIVE_REVIEW[(q, k)]["score"]
    qr = pd.read_csv(REV / "qualitative_score_review.csv")  # review snapshot (pre-approval)
    assert len(qr) == 10 and (qr.status == "PENDING STUDENT APPROVAL").all() and not qr.changed_by_review.any()
    for col in ("measured_facts", "judgment", "assumptions_uncertainty", "rubric_level_descriptor"):
        assert qr[col].str.len().min() > 10
    for (q, k), r in R.QUALITATIVE_REVIEW.items():
        alt = r["boundary_alternative"]
        assert alt is None or (1 <= alt <= 5 and abs(alt - r["score"]) == 1)


def test_candidates_models_and_evidence_unchanged():
    frozen = json.loads((OUT / "pretest_freeze" / "pretest_freeze_manifest.json").read_text())
    fc = json.loads((OUT / "configurations" / "finalized_candidates.json").read_text())
    assert [c["key"] for c in frozen["candidates"]] == KEYS == [c["key"] for c in fc["candidates"]]
    for c, f in zip(frozen["candidates"], fc["candidates"]):
        assert c["artifact_sha256"] == f["artifact_sha256"] == sha256_file(PROJECT_ROOT / c["artifact"])
        assert c["selected_params"] == f["selected_params"]
    prov = json.loads((REV / "review_provenance.json").read_text())
    ch = prov["checks"]
    assert prov["problems"] == [] and prov["protected_files_changed"] == []
    assert ch["phase7a_evidence_files_checked"] >= 20 and ch["phase7a_evidence_files_changed"] == []
    assert ch["evidence_numeric_max_abs_diff_vs_equal_weight_run"] == 0
    old = json.loads((ARCH / "provenance" / "phase7a_provenance.json").read_text())["deterministic_outputs"]
    rel = "results/07_robustness_model_selection/validation_comparison/validation_predictions_all_candidates.csv"
    assert sha256_file(PROJECT_ROOT / rel) == old[rel]


def test_archive_intact():
    am = json.loads((ARCH / "ARCHIVE_MANIFEST.json").read_text())["files_sha256"]
    assert len(am) >= 20
    for rel, h in am.items():
        assert sha256_file(ARCH / rel) == h
    old = json.loads((ARCH / "model_selection" / "model_selection_config.json").read_text())
    assert all(abs(old["criteria"][c]["weight"] - 1 / 6) < 1e-9 for c in M.CRITERIA)


def test_rankings_recomputed():
    ev, cfg = _ev(), _cfg()
    st = M.score_table(ev, cfg).set_index("key")
    rr = pd.read_csv(REV / "revised_model_ranking.csv").set_index("key")
    cur = pd.read_csv(OUT / "model_selection" / "model_selection_scores.csv").set_index("key")
    np.testing.assert_allclose(rr.loc[KEYS, "composite_score"], st.loc[KEYS, "score"], atol=1e-12)
    np.testing.assert_allclose(cur.loc[KEYS, "score"], st.loc[KEYS, "score"], atol=1e-12)
    assert list(rr["rank"]) == sorted(rr["rank"]) and set(rr["rank"]) == {1, 2, 3, 4, 5}
    w = M.weights(cfg)
    N = M.normalized_matrix(ev, cfg)[M.CRITERIA].to_numpy()
    np.testing.assert_allclose(rr.loc[KEYS, "composite_score"], N @ w, atol=1e-12)
    old = M.score_table(ev, R.with_weights(cfg, {c: _arch_cfg()["criteria"][c]["weight"] for c in M.CRITERIA}))
    arch = pd.read_csv(ARCH / "model_selection" / "model_selection_scores.csv").set_index("key")
    np.testing.assert_allclose(old.set_index("key").loc[KEYS, "score"], arch.loc[KEYS, "score"], atol=1e-12)
    np.testing.assert_allclose(rr.loc[KEYS, "equal_weight_score"], arch.loc[KEYS, "score"], atol=1e-12)
    assert (rr.loc[KEYS, "equal_weight_rank"].to_numpy() == arch.loc[KEYS, "rank"].to_numpy()).all()
    status = pd.read_csv(OUT / "model_selection" / "model_selection_scores.csv").configuration_status
    assert status.str.startswith("PARTIALLY APPROVED").all() or (status == "APPROVED").all()


def test_contribution_decomposition():
    cc = pd.read_csv(REV / "criterion_contributions.csv")
    rr = pd.read_csv(REV / "revised_model_ranking.csv").set_index("key")
    np.testing.assert_allclose(cc.contribution_approved, cc.approved_weight * cc.normalized_value, atol=1e-12)
    np.testing.assert_allclose(cc.normalized_value, cc.normalized_value_equal_weight_run, atol=0)
    np.testing.assert_allclose(cc.delta_contribution,
                               (cc.approved_weight - cc.equal_weight) * cc.normalized_value, atol=1e-12)
    tot = cc.groupby("key").agg(a=("contribution_approved", "sum"), d=("delta_contribution", "sum"))
    np.testing.assert_allclose(tot.loc[KEYS, "a"], rr.loc[KEYS, "composite_score"], atol=1e-12)
    np.testing.assert_allclose(tot.loc[KEYS, "d"], rr.loc[KEYS, "score_change"], atol=1e-12)


def test_worked_example_matches():
    ev, cfg = _ev(), _cfg()
    st = M.score_table(ev, cfg).set_index("key")
    for k in KEYS:
        lines, total = R.worked_example(ev, cfg, k)
        assert total == pytest.approx(st.loc[k, "score"], abs=1e-12)
    text = (REV / "worked_example_calculations.md").read_text()
    top = st["rank"].idxmin()
    assert f"Candidate: {top}" in text and f"composite score = {st.loc[top, 'score']:.6f}" in text


def test_sensitivity_weights_normalized_and_baseline():
    ws = pd.read_csv(REV / "sensitivity_weight_scenarios.csv")
    wc = [f"w_{c}" for c in M.CRITERIA]
    np.testing.assert_allclose(ws[wc].sum(axis=1), 1.0, atol=1e-9)
    assert (ws[wc] >= -1e-12).all().all()
    base = ws[ws.family == "approved baseline"]
    assert len(base) == 1 and all(base.iloc[0][f"w_{c}"] == pytest.approx(APPROVED[c]) for c in M.CRITERIA)
    rr = pd.read_csv(REV / "revised_model_ranking.csv")
    assert base.iloc[0].top_model == rr.key.iloc[0]
    fw = pd.read_csv(OUT / "sensitivity" / "sensitivity_analysis.csv")
    np.testing.assert_allclose(fw[wc].sum(axis=1), 1.0, atol=1e-9)
    fb = fw[fw.scenario_family == "base"].iloc[0]
    assert all(fb[f"w_{c}"] == pytest.approx(APPROVED[c]) for c in M.CRITERIA) and fb.top_model == rr.key.iloc[0]
    # emphasis scenarios change exactly the named group
    e = ws[ws.family == "emphasis"]
    assert len(e) == 11
    summ = pd.read_csv(REV / "sensitivity_analysis_summary.csv")
    sh = summ[[f"share_{k}" for k in KEYS]].sum(axis=1)
    np.testing.assert_allclose(sh, 1.0, atol=1e-9)
    mf = pd.read_csv(REV / "min_weight_change_to_flip.csv")
    for _, r in mf.iterrows():
        w = np.array([r[c] for c in wc])
        assert w.sum() == pytest.approx(1, abs=1e-7) and (w >= -1e-9).all()
        assert r.min_L1_weight_change == pytest.approx(np.abs(w - R.weights_vec(APPROVED)).sum(), abs=1e-7)


def test_review_outputs_deterministic():
    ev, cfg = _ev(), _cfg()
    ws = R.evaluate_weight_scenarios(ev, cfg, R.APPROVED_WEIGHTS, NAMES)
    pd.testing.assert_frame_equal(ws, pd.read_csv(REV / "sensitivity_weight_scenarios.csv"), check_dtype=False, atol=1e-11)
    ld = pd.concat([R.local_dirichlet(ev, cfg, R.APPROVED_WEIGHTS, k) for k in R.LOCAL_DIRICHLET_KAPPAS], ignore_index=True)
    pd.testing.assert_frame_equal(ld, pd.read_csv(REV / "local_dirichlet_summary.csv"), check_dtype=False, atol=1e-11)
    q = R.qualitative_sensitivity(ev, cfg, NAMES)
    pd.testing.assert_frame_equal(q["pm1_summary"], pd.read_csv(REV / "qualitative_pm1_summary.csv"),
                                  check_dtype=False, atol=1e-11)
    assert q["n_combinations"] == 3 ** 10
    prov = json.loads((REV / "review_provenance.json").read_text())
    for rel, h in prov["deterministic_outputs"].items():
        assert sha256_file(PROJECT_ROOT / rel) == h, rel


def test_review_manifest_distinguishes_approval():
    man = json.loads((REV / "updated_pretest_manifest.json").read_text())
    assert man["pretest_selected_model"] is None and man["test_partition_accessed"] is False
    assert "NOT" in man["status"] and "NOT the frozen manifest" in man["manifest_type"]
    assert man["approved_fields"]["criterion_weights"]["values"] == APPROVED
    assert man["approved_fields"]["criterion_weights"]["status"] == "APPROVED"
    uf = man["unapproved_fields"]
    assert uf["qualitative_scores"]["status"] == "PENDING STUDENT APPROVAL"
    for k in ("performance_sub_weights", "normalization", "robustness_score", "tie_breaking_rule"):
        assert "approval flag not set" in uf[k]["status"]
    assert "NOT student-approved" in man["proposed_highest_ranked_candidate"]["status"]
    rr = pd.read_csv(REV / "revised_model_ranking.csv")
    assert man["proposed_highest_ranked_candidate"]["key"] == rr.key.iloc[0]
    assert man["most_relevant_alternative"]["key"] == rr.key.iloc[1]
    assert man["frozen_manifest"]["pretest_selected_model"] is None and man["frozen_manifest"]["sha256_file_matches"]
    fm = json.loads((OUT / "pretest_freeze" / "pretest_freeze_manifest.json").read_text())
    assert fm["criteria_weights"] == APPROVED
    if fm["pretest_selected_model"] is not None:  # after the student's approval (D-048): same candidate as proposed
        assert fm["pretest_selected_model"] == man["proposed_highest_ranked_candidate"]["key"]
    assert man["model_artifact_sha256"] == {c["key"]: c["artifact_sha256"] for c in fm["candidates"]}
    assert man["phase7b_gate_check"]["phase7b_refuses"] is True
    assert len(man["remaining_approval_requirements"]) >= 4


def test_phase7b_never_triggered_by_tests(monkeypatch, capsys):
    from src import run_phase7b
    from src.protocol import split_io

    def boom(*a, **k):
        raise AssertionError("test data must not be read")
    called = []
    monkeypatch.setattr(split_io, "get_xy", boom)
    monkeypatch.setattr(run_phase7b, "evaluate", lambda man: called.append(1) or 99)
    used = run_phase7b._final_dir_used()
    r = run_phase7b.main([run_phase7b.CONFIRM_FLAG])
    assert r in (2, 99)
    if used:
        assert r == 2 and not called and "one-time" in capsys.readouterr().err


def test_review_code_never_requests_test():
    for f in (PROJECT_ROOT / "src" / "selection" / "review.py", PROJECT_ROOT / "src" / "selection" / "review_figures.py",
              PROJECT_ROOT / "src" / "run_phase7a_review.py"):
        tree = ast.parse(f.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Call):
                assert all(kw.arg != "allow_test" for kw in node.keywords), f
                name = getattr(node.func, "attr", getattr(node.func, "id", ""))
                assert name not in ("get_xy", "load_dataset_with_split", "load_processed_csv", "load_train_val"), (f, name)
            if isinstance(node, ast.ImportFrom):
                assert not (node.module or "").startswith("src.experiments"), f
