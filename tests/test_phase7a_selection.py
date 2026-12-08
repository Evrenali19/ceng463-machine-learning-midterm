"""Phase 7A tests (Question 5 a-d + preparation of e). Requires the outputs of ``python -m src.run_phase7a``.

Covers: frozen data / split / model integrity, candidate prediction consistency, corruption masks (identity across
models, rates, no target / metadata corruption, no refitting), metric computation, paired (group) bootstrap,
multi-criteria normalization / weights / sensitivity, no test access (incl. the Phase 7B gates), reproducibility
and preservation of earlier phases.
"""

from __future__ import annotations

import ast
import json

import joblib
import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import accuracy_score, f1_score

from src.data.feature_metadata import FEATURE_NAMES
from src.data.load_arff import sha256_file
from src.data.paths import PROJECT_ROOT, relpath
from src.evaluation.metrics import classification_metrics, full_metrics
from src.selection import bootstrap as BS
from src.selection import mcda as M
from src.selection import robustness as ROB
from src.selection.data import (CANDIDATES, KEYS, OUT, Phase7ATestAccessError, data_hashes, forbid_test_access,
                                load_candidate_models, load_train_val, protected_hashes)

SEL, PRE = OUT / "model_selection", OUT / "pretest_freeze"


@pytest.fixture(scope="module")
def ctx():
    with forbid_test_access():
        d = load_train_val()
        models = load_candidate_models()
    return {"d": d, "models": models, "Xv": d["val"]["X"], "yv": d["val"]["y"], "Xt": d["train"]["X"]}


def _csv(sub, name):
    return pd.read_csv(OUT / sub / name)


# ----------------------------------------------------------------------------- data / split / models
def test_frozen_dataset_and_split_integrity(ctx):
    man = json.loads((PRE / "pretest_freeze_manifest.json").read_text())
    assert data_hashes() == man["data_and_split_hashes"]
    assert ctx["d"]["partition_sizes"] == {"train": 7731, "val": 1660, "test": 1664}
    assert len(ctx["Xt"]) == 7731 and len(ctx["Xv"]) == 1660 and ctx["d"]["n_test_rows_skipped"] == 1664
    assert set(ctx["d"]["val"]["meta"].partition) == {"val"} and set(ctx["d"]["train"]["meta"].partition) == {"train"}
    assert list(ctx["Xv"].columns) == FEATURE_NAMES


def test_frozen_model_configurations():
    fc = json.loads((OUT / "configurations" / "finalized_candidates.json").read_text())
    p4 = json.loads((PROJECT_ROOT / "results/04_classification/configs/selected_hyperparameters.json").read_text())["selected"]
    p5 = json.loads((PROJECT_ROOT / "results/05_trees_and_ensembles/configs/selected_hyperparameters.json").read_text())["selected"]
    assert [c["key"] for c in fc["candidates"]] == KEYS
    for c, cand in zip(fc["candidates"], CANDIDATES):
        assert sha256_file(cand.model_path) == c["artifact_sha256"]
        src = (p4 if "04_" in c["source_phase_dir"] else p5)[cand.source_family]
        assert c["config_id"] == src["config_id"] and c["selected_params"] == src["params"]
        for k, v in src["params"].items():
            assert c["estimator_get_params"][k] == v
        assert c["positive_label"] == -1 and c["classes_"] == [-1, 1]
    assert fc["retuned"] is False and fc["refitted_for_predictions"] is False


def test_candidate_predictions_consistent(ctx):
    chk = _csv("validation_comparison", "validation_prediction_checks.csv")
    assert chk.row_order_equal.all() and chk.y_true_equal.all() and chk.y_pred_equal_saved.all()
    assert (chk.p_phishing_max_abs_diff == 0).all()
    vp = _csv("validation_comparison", "validation_predictions_all_candidates.csv")
    for k in KEYS:
        g = vp[vp.key == k]
        assert np.array_equal(g.row_id, ctx["Xv"].index) and np.array_equal(g.y_true, ctx["yv"])
        assert np.array_equal(ctx["models"][k].predict(ctx["Xv"]), g.y_pred)
    t = _csv("validation_comparison", "timing_refit_checks.csv")
    assert t.refit_predictions_equal_saved.all() and t.params_equal_saved.all()


def test_cv_values_match_saved_phase_files():
    chk = _csv("cv_comparison", "cv_recomputation_checks.csv")
    assert (chk.max_abs_diff < 1e-12).all()
    cv = _csv("cv_comparison", "cv_model_comparison.csv")
    folds = _csv("cv_comparison", "cv_fold_metrics.csv")
    for k in KEYS:
        f = folds[folds.key == k]
        assert len(f) == 5
        r = cv.set_index("key").loc[k]
        assert r.cv_macro_f1_mean == pytest.approx(f.macro_f1.mean(), abs=1e-12)
        assert r.cv_accuracy_sd == pytest.approx(f.accuracy.std(ddof=1), abs=1e-12)


# ----------------------------------------------------------------------------- corruption
def test_masks_reproducible_and_identical_across_models(ctx):
    z = np.load(OUT / "robustness" / "corruption_masks.npz")
    assert np.array_equal(z["row_id"], ctx["Xv"].index) and list(z["feature_names"]) == FEATURE_NAMES
    for s in ROB.SEVERITIES[1:]:
        for r in range(ROB.N_REPETITIONS):
            assert np.array_equal(z[ROB.mask_key(s, r)], ROB.make_mask(1660, 30, s, r))
    rep = _csv("robustness", "robustness_repetition_results.csv")
    assert (rep.groupby("mask").key.nunique() == len(KEYS)).all()
    assert (rep.groupby("mask").realized_rate.nunique() == 1).all()
    # the same mask reproduces each model's saved repetition metrics
    m = z[ROB.mask_key(0.10, 3)]
    Xc = ROB.corrupt(ctx["Xv"], m)
    for k in ("logistic_regression", "gradient_boosting"):
        row = rep[(rep.key == k) & (rep["mask"] == ROB.mask_key(0.10, 3))].iloc[0]
        assert classification_metrics(ctx["yv"], ctx["models"][k].predict(Xc))["macro_f1"] == pytest.approx(row.macro_f1, abs=1e-12)


def test_missingness_rates_exact():
    ms = _csv("robustness", "corruption_mask_summary.csv")
    for _, r in ms.iterrows():
        assert r.n_missing == int(round(r.severity * 1660 * 30))
        assert r.realized_rate == pytest.approx(r.severity, abs=1 / (1660 * 30))
    assert set(ms[ms.severity > 0].groupby("severity").size()) == {ROB.N_REPETITIONS}
    assert ms.seed.dropna().nunique() == 3 * ROB.N_REPETITIONS


def test_no_target_or_metadata_corruption_and_zero_is_valid(ctx):
    Xv = ctx["Xv"]
    assert "Result" not in Xv.columns and not set(Xv.columns) & {"row_id", "group_id", "partition", "cv_fold"}
    clean = ROB.corrupt(Xv, np.zeros(Xv.shape, dtype=bool))
    assert not clean.isna().any().any() and np.array_equal(clean.to_numpy(), Xv.to_numpy())
    assert (Xv == 0).sum().sum() > 0  # category 0 exists and is kept
    m = ROB.make_mask(*Xv.shape, 0.20, 0)
    Xc = ROB.corrupt(Xv, m)
    assert int(Xc.isna().sum().sum()) == int(m.sum())
    assert np.array_equal(Xc.to_numpy()[~m], Xv.to_numpy()[~m])  # untouched cells unchanged (incl. zeros)
    assert np.array_equal(Xc.index, Xv.index)
    integ = json.loads((OUT / "robustness" / "robustness_integrity.json").read_text())
    assert integ["target_in_X"] is False and integ["metadata_in_X"] == []


def test_no_validation_time_fitting(ctx):
    before = {k: joblib.hash(m) for k, m in ctx["models"].items()}
    Xc = ROB.corrupt(ctx["Xv"], ROB.make_mask(1660, 30, 0.20, 1))
    for m in ctx["models"].values():
        m.predict(Xc)
    assert before == {k: joblib.hash(m) for k, m in ctx["models"].items()}
    # imputer statistics = Train modes (SimpleImputer most_frequent: smallest value among ties)
    Xt = ctx["Xt"]
    modes = [min(v for v, c in Xt[f].value_counts().items() if c == Xt[f].value_counts().max()) for f in FEATURE_NAMES]
    for k, m in ctx["models"].items():
        imp = m.named_steps["prep"].named_transformers_["cat"].named_steps["impute"]
        assert np.array_equal(imp.statistics_, modes), k
    chk = _csv("robustness", "imputation_checks.csv")
    assert chk.transform_equals_train_mode_fill.all() and not chk.nan_in_transformed_output.any()
    integ = json.loads((OUT / "robustness" / "robustness_integrity.json").read_text())
    assert all(integ["pipelines_unchanged_joblib_hash"].values())
    assert all(integ["clean_baseline_equals_validation_macro_f1"].values())


def test_robustness_summary_and_score_formula():
    rep = _csv("robustness", "robustness_repetition_results.csv")
    s = _csv("robustness", "robustness_summary.csv")
    sc = _csv("robustness", "robustness_scores.csv").set_index("key")
    for k in KEYS:
        g = rep[rep.key == k]
        clean = g[g.severity == 0].macro_f1.iloc[0]
        means = [g[g.severity == v].macro_f1.mean() for v in (0.05, 0.10, 0.20)]
        assert sc.loc[k, "RS_macro_f1"] == pytest.approx(np.mean(means) - clean, abs=1e-12)
        r = s[(s.key == k) & (s.severity == 0.10)].iloc[0]
        assert r.macro_f1_sd == pytest.approx(g[g.severity == 0.10].macro_f1.std(ddof=1), abs=1e-12)


# ----------------------------------------------------------------------------- metrics
def test_accuracy_and_macro_f1_computation():
    y = np.array([-1, -1, -1, 1, 1, 1, 1, 1])
    p = np.array([-1, -1, 1, 1, 1, 1, -1, 1])
    m = classification_metrics(y, p)
    f1_phish, f1_leg = 2 * 2 / (2 * 2 + 1 + 1), 2 * 4 / (2 * 4 + 1 + 1)
    assert m["accuracy"] == pytest.approx(6 / 8) and m["macro_f1"] == pytest.approx((f1_phish + f1_leg) / 2)
    vp = _csv("validation_comparison", "validation_predictions_all_candidates.csv")
    vc = _csv("validation_comparison", "validation_model_comparison.csv").set_index("key")
    for k in KEYS:
        g = vp[vp.key == k]
        assert vc.loc[k, "val_accuracy"] == pytest.approx(accuracy_score(g.y_true, g.y_pred), abs=1e-15)
        assert vc.loc[k, "val_macro_f1"] == pytest.approx(f1_score(g.y_true, g.y_pred, average="macro"), abs=1e-15)


# ----------------------------------------------------------------------------- bootstrap
def test_weighted_metrics_equal_explicit_resample():
    rng = np.random.default_rng(1)
    y, a = rng.choice([-1, 1], 40), rng.choice([-1, 1], 40)
    w = rng.integers(0, 4, (5, 40)).astype(float)
    mf, acc = BS.weighted_metrics(w, y, a)
    for i in range(5):
        yy, aa = np.repeat(y, w[i].astype(int)), np.repeat(a, w[i].astype(int))
        assert mf[i] == pytest.approx(f1_score(yy, aa, average="macro", labels=[-1, 1]), abs=1e-12)
        assert acc[i] == pytest.approx(accuracy_score(yy, aa), abs=1e-12)


def test_group_bootstrap_preserves_groups():
    codes = np.array([0, 0, 0, 1, 2, 2, 3, 4, 4, 4, 4])
    rng = np.random.default_rng(0)
    for draws, w in BS.group_weights(codes, rng, n_boot=50, chunk=20):
        for i in range(len(draws)):
            counts = np.bincount(draws[i], minlength=5)
            assert np.array_equal(w[i], counts[codes])  # every row of a group gets the group's draw count
            assert draws[i].size == 5  # G groups drawn per resample


def test_bootstrap_reproducible_and_summary_consistent():
    b = _csv("bootstrap", "bootstrap_input_predictions.csv")
    saved = _csv("bootstrap", "paired_bootstrap_samples.csv")
    summ = json.loads((OUT / "bootstrap" / "paired_bootstrap_summary.json").read_text())
    again = BS.paired_bootstrap(b.y_true, b.y_pred_gradient_boosting, b.y_pred_logistic_regression, groups=b.group_id,
                                n_boot=BS.N_BOOT, seed=BS.SEED_GROUP)
    np.testing.assert_allclose(again.macro_f1_diff, saved.macro_f1_diff, atol=1e-15)
    g = summ["group_bootstrap"]
    assert g["n_resamples"] == len(saved) == 10_000 and g["seed"] == 42 and g["n_groups"] == 868 and g["n_rows"] == 1660
    assert g["macro_f1_diff"]["percentile_2.5"] == pytest.approx(np.percentile(saved.macro_f1_diff, 2.5), abs=1e-15)
    assert g["macro_f1_diff"]["percentile_97.5"] == pytest.approx(np.percentile(saved.macro_f1_diff, 97.5), abs=1e-15)
    obs = classification_metrics(b.y_true, b.y_pred_gradient_boosting)["macro_f1"] - \
        classification_metrics(b.y_true, b.y_pred_logistic_regression)["macro_f1"]
    assert summ["observed"]["macro_f1_diff"] == pytest.approx(obs, abs=1e-15)
    vp = _csv("validation_comparison", "validation_predictions_all_candidates.csv")
    assert np.array_equal(vp[vp.key == "gradient_boosting"].y_pred, b.y_pred_gradient_boosting)
    assert np.array_equal(vp[vp.key == "logistic_regression"].y_pred, b.y_pred_logistic_regression)
    assert summ["row_bootstrap"]["role"].startswith("SECONDARY")


# ----------------------------------------------------------------------------- multi-criteria
def test_normalization_rules():
    x = np.array([0.90, 0.95, 0.92])
    n = M.normalize(x, "higher", "minmax")
    assert n.min() == 0 and n.max() == 1 and n[1] == 1
    c = M.normalize(np.array([0.01, 1.0, 0.1]), "lower", "minmax", "log10")
    np.testing.assert_allclose(c, [1.0, 0.0, 0.5])
    assert np.array_equal(M.normalize(np.array([3.0, 3.0]), "higher", "minmax"), [1.0, 1.0])
    np.testing.assert_allclose(M.normalize(x, "higher", "ratio"), x / 0.95)
    np.testing.assert_allclose(M.normalize(np.array([2.0, 4.0]), "lower", "ratio"), [1.0, 0.5])
    ev = _csv("model_selection", "model_selection_evidence.csv")
    cfg = json.loads((SEL / "model_selection_config.json").read_text())
    N = M.normalized_matrix(ev, cfg)
    assert ((N[M.CRITERIA] >= 0) & (N[M.CRITERIA] <= 1)).all().all()
    for q in M.QUALITATIVE:
        np.testing.assert_allclose(N[q], (ev[f"{q}_score"] - 1) / 4)


def test_weights_validation():
    cfg = json.loads((SEL / "model_selection_config.json").read_text())
    assert M.validate_config(cfg, KEYS) == []
    assert sum(cfg["criteria"][c]["weight"] for c in M.CRITERIA) == pytest.approx(1, abs=1e-9)
    bad = json.loads(json.dumps(cfg))
    bad["criteria"]["robustness"]["weight"] += 0.1
    assert any("sum" in p for p in M.validate_config(bad, KEYS))
    neg = json.loads(json.dumps(cfg))
    neg["criteria"]["robustness"]["weight"] = -0.1
    neg["criteria"]["performance"]["weight"] += 0.1 + cfg["criteria"]["robustness"]["weight"]
    assert any("negative" in p for p in M.validate_config(neg, KEYS))
    q = json.loads(json.dumps(cfg))
    q["qualitative_scores"]["interpretability"]["knn"]["score"] = 7
    assert M.validate_config(q, KEYS)


def test_score_table_and_sensitivity_calculations():
    ev = _csv("model_selection", "model_selection_evidence.csv")
    cfg = json.loads((SEL / "model_selection_config.json").read_text())
    st = _csv("model_selection", "model_selection_scores.csv").set_index("key")
    N = M.normalized_matrix(ev, cfg)[M.CRITERIA].to_numpy()
    w = M.weights(cfg)
    np.testing.assert_allclose(st.loc[KEYS, "score"], N @ w, atol=1e-12)
    sc = _csv("sensitivity", "sensitivity_analysis.csv")
    wcols = [f"w_{c}" for c in M.CRITERIA]
    np.testing.assert_allclose(sc[wcols].sum(axis=1), 1.0, atol=1e-9)
    assert (sc[wcols] >= -1e-12).all().all()
    oat = sc[sc.scenario_family == "one_at_a_time"]
    for _, r in oat.iterrows():
        assert r[f"w_{r.varied_criterion}"] == pytest.approx(r.varied_weight)
        ww = r[wcols].to_numpy(float)
        np.testing.assert_allclose([r[f"score_{k}"] for k in KEYS], N @ ww, atol=1e-12)
    base = sc[sc.scenario_family == "base"].iloc[0]
    np.testing.assert_allclose([base[f"score_{k}"] for k in KEYS], st.loc[KEYS, "score"], atol=1e-12)
    assert base.top_model == st["rank"].idxmin()
    d = _csv("sensitivity", "sensitivity_dirichlet_summary.csv")
    assert d.share_ranked_first.sum() == pytest.approx(1.0)
    q = _csv("sensitivity", "sensitivity_qualitative_pm1_summary.csv")
    assert q.share_ranked_first.sum() == pytest.approx(1.0)
    again = M.sensitivity(ev, cfg)
    pd.testing.assert_frame_equal(again["dirichlet_summary"].reset_index(drop=True), d, check_dtype=False)


def test_tie_break_rule():
    ev = _csv("model_selection", "model_selection_evidence.csv")
    order = M.rank(pd.Series(0.5, index=ev.key), ev)
    assert order[0] == ev.sort_values("cv_macro_f1_mean", ascending=False).key.iloc[0]


# ----------------------------------------------------------------------------- no test access
def test_phase7a_code_never_requests_test():
    files = sorted((PROJECT_ROOT / "src" / "selection").glob("*.py")) + [PROJECT_ROOT / "src" / "run_phase7a.py"]
    for f in files:
        tree = ast.parse(f.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Call):
                assert all(kw.arg != "allow_test" for kw in node.keywords), f
                name = getattr(node.func, "attr", getattr(node.func, "id", ""))
                assert name not in ("get_xy", "load_dataset_with_split", "load_processed_csv"), (f, name)
            if isinstance(node, ast.ImportFrom):
                assert not (node.module or "").startswith("src.experiments"), f
    prov = json.loads((OUT / "provenance" / "phase7a_provenance.json").read_text())
    assert prov["test_partition_accessed"] is False and prov["test_rows_skipped_unread"] == 1664


def test_guard_blocks_all_row_loaders():
    from src.protocol import split_io
    from src.data import load_arff
    with forbid_test_access():
        for f in (lambda: split_io.get_xy("test", allow_test=True), lambda: split_io.get_xy("train"),
                  split_io.load_dataset_with_split, load_arff.load_processed_csv):
            with pytest.raises(Phase7ATestAccessError):
                f()


def _final_state(run_phase7b):
    d = run_phase7b.FINAL_DIR
    return sorted((str(p), sha256_file(p)) for p in d.rglob("*") if p.is_file()) if d.exists() else None


def test_phase7b_refuses_without_confirmation_and_reads_nothing(monkeypatch, capsys):
    from src import run_phase7b
    from src.protocol import split_io

    def boom(*a, **k):
        raise AssertionError("test data must not be read")
    called = []
    monkeypatch.setattr(split_io, "get_xy", boom)
    monkeypatch.setattr(run_phase7b, "evaluate", lambda man: called.append(1) or 99)  # never the real evaluation
    before = _final_state(run_phase7b)
    assert run_phase7b.main([]) == 2
    assert "REFUSED" in capsys.readouterr().err
    r = run_phase7b.main([run_phase7b.CONFIRM_FLAG])
    err = capsys.readouterr().err
    assert r in (2, 99)
    if before:  # Phase 7B already executed: permanently refused
        assert r == 2 and "one-time" in err and not called
    assert _final_state(run_phase7b) == before


def test_pretest_manifest_frozen_and_not_approved():
    man = json.loads((PRE / "pretest_freeze_manifest.json").read_text())
    assert sha256_file(PRE / "pretest_freeze_manifest.json") == (PRE / "manifest_sha256.txt").read_text().strip()
    cfg = json.loads((SEL / "model_selection_config.json").read_text())
    assert man["approval"] == cfg["approval"]
    if not M.is_approved(cfg):
        assert man["pretest_selected_model"] is None and man["selection_status"].startswith("NOT SELECTED")
    for k in ("candidates", "data_and_split_hashes", "metric_definitions", "robustness_protocol", "bootstrap_design",
              "selection_criteria", "criteria_weights", "qualitative_scores", "model_selection_formula",
              "tie_breaking_rule", "approval", "pretest_selected_model"):
        assert k in man
    for c in man["candidates"]:
        assert sha256_file(PROJECT_ROOT / c["artifact"]) == c["artifact_sha256"]
    assert man["test_partition_accessed_in_phase7a"] is False


# ----------------------------------------------------------------------------- preservation / reproducibility
def test_previous_phase_artifacts_unchanged():
    prov = json.loads((OUT / "provenance" / "phase7a_provenance.json").read_text())
    assert prov["protected_files_changed"] == [] and prov["problems"] == []
    now = protected_hashes()
    assert now == prov["inputs_read_only"]
    assert any(k.startswith("results/06_gym_regression/") for k in now)


def test_deterministic_outputs_match_files():
    prov = json.loads((OUT / "provenance" / "phase7a_provenance.json").read_text())
    for rel, h in prov["deterministic_outputs"].items():
        assert sha256_file(PROJECT_ROOT / rel) == h, rel
    assert relpath(OUT / "robustness" / "robustness_repetition_results.csv") in prov["deterministic_outputs"]
