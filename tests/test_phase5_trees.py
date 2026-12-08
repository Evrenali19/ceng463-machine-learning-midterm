"""Phase 5 (Question 4) tests: split integrity, group-aware CV, no test access, no preprocessing leakage,
determinism, metric definitions / positive class, reproducible selection, feature-importance mapping,
preservation of previous artifacts.

Most tests recompute values from the frozen split and the saved outputs of ``python -m src.run_phase5``.
"""

from __future__ import annotations

import ast
import json

import joblib
import numpy as np
import pandas as pd
import pytest
from sklearn.inspection import permutation_importance
from sklearn.metrics import accuracy_score, average_precision_score, f1_score, precision_score, recall_score, roc_auc_score

from src.classification.tuning import TIE_TOL
from src.data.load_arff import sha256_file
from src.data.paths import PROJECT_ROOT, SPLIT_PROVENANCE_JSON
from src.evaluation.metrics import LABELS, confusion_counts, is_phishing, positive_class_proba
from src.preprocessing.schema import CATEGORICAL_FEATURES, CATEGORY_LEVELS, N_ONEHOT_COLUMNS
from src.protocol.split_io import TestSetAccessError, cv_splits, get_xy, load_split_manifest
from src.trees import importance as IMP
from src.trees import models as M
from src.trees.interpret import leaf_paths, onehot_columns
from src.trees.tuning import evaluate_config, select_best, summarize

OUT = PROJECT_ROOT / "results" / "05_trees_and_ensembles"
P4 = PROJECT_ROOT / "results" / "04_classification"
ID_COLS = ["row_id", "group_id", "group_index", "group_size", "group_is_conflicting", "partition", "cv_fold", "Result"]


@pytest.fixture(scope="module")
def train():
    return get_xy("train")


@pytest.fixture(scope="module")
def val():
    return get_xy("val")


@pytest.fixture(scope="module")
def manifest():
    return load_split_manifest()


@pytest.fixture(scope="module")
def folds_df():
    return pd.read_csv(OUT / "tuning" / "cv_all_candidates.csv")


@pytest.fixture(scope="module")
def summary():
    return pd.read_csv(OUT / "tuning" / "cv_model_summary.csv")


@pytest.fixture(scope="module")
def selected():
    return pd.read_csv(OUT / "tuning" / "cv_selected_summary.csv")


@pytest.fixture(scope="module")
def preds():
    return pd.read_csv(OUT / "validation" / "validation_predictions.csv")


def _model(fam):
    return joblib.load(OUT / "models" / f"{fam}.joblib")


def _cfg(row) -> dict:
    return {"family": row["family"], "config_id": row["config_id"], "grid_order": int(row["grid_order"]),
            "estimator": row["estimator"], "representation": row["representation"], "params": json.loads(row["params"])}


# 1. frozen split integrity ---------------------------------------------------------------------------
def test_frozen_split_files_unchanged():
    sp = json.loads(SPLIT_PROVENANCE_JSON.read_text(encoding="utf-8"))
    for rel, h in sp["outputs"].items():
        assert sha256_file(PROJECT_ROOT / rel) == h, rel


def test_partition_sizes_used(train, val):
    cfg = json.loads((OUT / "configs" / "run_config.json").read_text(encoding="utf-8"))
    assert len(train[0]) == cfg["partitions_used"]["train"] == 7731
    assert len(val[0]) == cfg["partitions_used"]["validation"] == 1660
    assert cfg["partitions_used"]["test"] == "not accessed"


# 2. group-aware CV separation ------------------------------------------------------------------------
def test_frozen_folds_are_group_disjoint(manifest):
    tr = manifest[manifest.partition == "train"].reset_index(drop=True)
    for fit, held in cv_splits():
        assert not set(tr.group_id.iloc[fit]) & set(tr.group_id.iloc[held])
        assert set(tr.cv_fold.iloc[held].astype(int)) == {int(tr.cv_fold.iloc[held[0]])}


def test_every_configuration_uses_the_same_frozen_folds(folds_df):
    folds = cv_splits()
    n = sum(len(M.family_configs(f)) for f in M.FAMILIES)
    assert folds_df.config_id.nunique() == n == 541 and len(folds_df) == n * 5
    for k, (fit, held) in enumerate(folds):
        g = folds_df[folds_df.fold == k]
        assert (g.n_fit_rows == len(fit)).all() and (g.n_heldout_rows == len(held)).all()


def test_oof_rows_match_manifest_folds(manifest):
    oof = pd.read_csv(OUT / "tuning" / "cv_selected_oof_predictions.csv")
    m = manifest.set_index("row_id")
    assert (m.loc[oof.row_id, "partition"] == "train").all()
    assert (m.loc[oof.row_id, "cv_fold"].astype(int).to_numpy() == oof.cv_fold.to_numpy()).all()
    for fam, g in oof.groupby("family"):
        assert len(g) == 7731 and g.row_id.is_unique, fam


# 3. no test access -----------------------------------------------------------------------------------
PHASE5_SOURCES = sorted((PROJECT_ROOT / "src" / "trees").glob("*.py")) + [PROJECT_ROOT / "src" / "run_phase5.py"]


@pytest.mark.parametrize("path", PHASE5_SOURCES, ids=lambda p: p.name)
def test_phase5_source_never_requests_test(path):
    src = path.read_text(encoding="utf-8")
    assert "allow_test" not in src
    assert 'get_xy("test"' not in src and "get_xy('test'" not in src


def test_test_partition_still_guarded():
    with pytest.raises(TestSetAccessError):
        get_xy("test")


def test_validation_predictions_cover_validation_rows_only(preds, manifest):
    val_ids = set(manifest.loc[manifest.partition == "val", "row_id"])
    for fam, g in preds.groupby("family"):
        assert set(g.row_id) == val_ids and len(g) == 1660, fam


@pytest.mark.parametrize("path", PHASE5_SOURCES, ids=lambda p: p.name)
def test_phase5_never_imports_experiments(path):
    tree = ast.parse(path.read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            assert not (node.module or "").startswith("src.experiments")
        elif isinstance(node, ast.Import):
            assert not any(a.name.startswith("src.experiments") for a in node.names)


# 4. no preprocessing leakage ------------------------------------------------------------------------
def test_feature_matrix_has_no_metadata_or_target(train, val):
    for X, _ in (train, val):
        assert list(X.columns) == CATEGORICAL_FEATURES
        assert not set(ID_COLS) & set(X.columns)


def test_encoder_learns_categories_from_fit_rows_only(train):
    X, y = train
    f = "SSLfinal_State"
    sub = X[X[f] != 0]
    cfg = M.family_configs("decision_tree")[0]
    pipe = M.make_pipeline(cfg).fit(sub, y.loc[sub.index])
    assert [c for ff, c, _ in onehot_columns(pipe) if ff == f] == [-1, 1]  # code 0 absent from the fit rows
    assert len(onehot_columns(pipe)) == N_ONEHOT_COLUMNS - 1


def test_pipeline_ignores_extra_columns(train, manifest):
    X, y = train
    cfg = M.family_configs("random_forest")[0]
    pipe = M.make_pipeline(cfg).fit(X, y.to_numpy())
    extra = X.copy()
    meta = manifest.set_index("row_id").loc[X.index]
    for c in ("group_id", "group_size", "cv_fold"):
        extra[c] = meta[c].to_numpy()
    extra["Result"] = y.to_numpy()
    pipe2 = M.make_pipeline(cfg).fit(extra, y.to_numpy())
    assert np.array_equal(pipe.predict(X), pipe2.predict(extra))


@pytest.mark.parametrize("family", ["decision_tree", "random_forest", "adaboost", "gradient_boosting", "knn_reference"])
def test_tuning_reproduces_saved_fold_metrics(family, train, folds_df):
    """Manual refit on each fold's fit rows only reproduces the saved held-out and training-fold metrics."""
    X, y = train
    cfg = M.family_configs(family)[0]
    recs, _, _, _ = evaluate_config(cfg, X, y, cv_splits(), with_curves=False)
    saved = folds_df[folds_df.config_id == cfg["config_id"]].sort_values("fold")
    for m in ("macro_f1", "accuracy", "roc_auc", "average_precision", "train_macro_f1", "train_accuracy"):
        assert np.allclose([r[m] for r in recs], saved[m].to_numpy(), atol=1e-12), m


# 5. determinism --------------------------------------------------------------------------------------
def test_repeated_fit_is_deterministic(train, val):
    X, y = train
    Xv, _ = val
    cfg = [c for c in M.family_configs("random_forest") if c["params"]["n_estimators"] == 25][0]
    a = M.make_pipeline(cfg).fit(X, y.to_numpy())
    b = M.make_pipeline(cfg).fit(X, y.to_numpy())
    assert np.array_equal(positive_class_proba(a, Xv), positive_class_proba(b, Xv))


def test_saved_models_reproduce_saved_predictions(val, preds):
    Xv, _ = val
    for fam in M.FAMILIES:
        g = preds[preds.family == fam].set_index("row_id").loc[Xv.index]
        pipe = _model(fam)
        assert np.array_equal(pipe.predict(Xv), g.y_pred.to_numpy()), fam
        assert np.allclose(positive_class_proba(pipe, Xv), g.p_phishing.to_numpy(), atol=1e-12), fam


def test_dense_curves_equal_independent_fits():
    c = pd.read_csv(OUT / "curves" / "curve_vs_grid_consistency.csv")
    assert len(c) == 20 * 4 + 4 * 4 * 2 and c.equal_to_independent_fit.all()


# 6. metric definitions and positive class ------------------------------------------------------------
def test_saved_probability_column_is_phishing(val):
    Xv, _ = val
    for fam in M.FAMILIES:
        pipe = _model(fam)
        j = list(pipe.classes_).index(-1)
        assert np.allclose(pipe.predict_proba(Xv)[:, j], positive_class_proba(pipe, Xv))


def test_saved_validation_metrics_recomputed(preds):
    vm = pd.read_csv(OUT / "validation" / "train_and_validation_metrics.csv")
    vm = vm[vm.data == "validation"].set_index("family")
    for fam, g in preds.groupby("family"):
        t, p, s = g.y_true.to_numpy(), g.y_pred.to_numpy(), g.p_phishing.to_numpy()
        r = vm.loc[fam]
        assert np.isclose(r.accuracy, accuracy_score(t, p))
        assert np.isclose(r.macro_f1, f1_score(t, p, average="macro", labels=LABELS))
        assert np.isclose(r.phishing_precision, precision_score(t, p, pos_label=-1))
        assert np.isclose(r.phishing_recall, recall_score(t, p, pos_label=-1))
        assert np.isclose(r.phishing_f1, f1_score(t, p, pos_label=-1))
        assert np.isclose(r.roc_auc, roc_auc_score(is_phishing(t), s))
        assert np.isclose(r.average_precision, average_precision_score(is_phishing(t), s))
        assert confusion_counts(t, p)["true_-1_pred_-1"] == r["true_-1_pred_-1"]


def test_training_resubstitution_metrics(train):
    X, y = train
    vm = pd.read_csv(OUT / "validation" / "train_and_validation_metrics.csv")
    tr = vm[vm.data != "validation"].set_index("family")
    for fam in M.FAMILIES:
        p = _model(fam).predict(X)
        assert np.isclose(tr.loc[fam, "macro_f1"], f1_score(y, p, average="macro", labels=LABELS)), fam
        assert np.isclose(tr.loc[fam, "accuracy"], accuracy_score(y, p)), fam


def test_confusion_matrices_match_predictions(preds):
    conf = pd.read_csv(OUT / "validation" / "confusion_matrices.csv")
    for fam, g in preds.groupby("family"):
        c = conf[conf.family == fam]
        for t in LABELS:
            for q in LABELS:
                n = int(((g.y_true == t) & (g.y_pred == q)).sum())
                assert c[(c.true_label == t) & (c.predicted_label == q)]["count"].item() == n


def test_model_comparison_keeps_cv_and_validation_separate(selected):
    comp = pd.read_csv(OUT / "model_comparison.csv").set_index("family")
    vm = pd.read_csv(OUT / "validation" / "train_and_validation_metrics.csv")
    v = vm[vm.data == "validation"].set_index("family")
    s = selected.set_index("family")
    for fam in M.FAMILIES:
        assert np.isclose(comp.loc[fam, "cv_macro_f1_mean"], s.loc[fam, "macro_f1_mean"])
        assert np.isclose(comp.loc[fam, "cv_accuracy_mean"], s.loc[fam, "accuracy_mean"])
        assert np.isclose(comp.loc[fam, "val_macro_f1"], v.loc[fam, "macro_f1"])
        assert np.isclose(comp.loc[fam, "val_accuracy"], v.loc[fam, "accuracy"])
    assert {"cv_macro_f1_mean", "cv_accuracy_mean", "val_macro_f1", "val_accuracy", "fit_time_s_median",
            "predict_time_s_median"} <= set(comp.columns)


# 7. reproducible model selection ---------------------------------------------------------------------
def test_grids_match_decision_log():
    assert M.GRIDS["decision_tree"] == dict(criterion=["gini", "entropy"], max_depth=[2, 3, 4, 5, 6, 8, 10, 12, 15, None],
                                            min_samples_leaf=[1, 5, 10, 20], ccp_alpha=[0.0, 0.0001, 0.0005, 0.001, 0.005])
    assert M.GRIDS["random_forest"] == dict(n_estimators=[25, 50, 100, 200, 400], max_depth=[5, 10, 15, 20, None],
                                            max_features=["sqrt", "log2", 0.5, None])
    for f in ("adaboost", "gradient_boosting"):
        assert M.GRIDS[f] == dict(n_estimators=[25, 50, 100, 200, 400], learning_rate=[0.01, 0.1, 0.5, 1.0])
    assert M.FIXED_SETTINGS["RandomForestClassifier"]["n_jobs"] == 1
    assert all(M.FIXED_SETTINGS[e].get("random_state", 42) == 42 for e in M.FIXED_SETTINGS)


def test_summary_recomputed_from_folds(folds_df, summary):
    again = summarize(folds_df)
    a, b = again.set_index("config_id"), summary.set_index("config_id")
    for c in ("macro_f1_mean", "macro_f1_sd", "accuracy_mean", "train_macro_f1_mean", "gap_macro_f1_mean"):
        assert np.allclose(a.loc[b.index, c].to_numpy(dtype=float), b[c].to_numpy(dtype=float), atol=1e-12), c


def test_saved_selection_matches_rule(summary, selected):
    again = select_best(summary).set_index("family")
    for r in selected.itertuples():
        assert again.loc[r.family, "config_id"] == r.config_id
        g = summary[(summary.family == r.family) & (summary.n_failed_folds == 0)]
        assert r.macro_f1_mean >= g.macro_f1_mean.max() - TIE_TOL


def test_selection_rule_tie_break_synthetic():
    s = pd.DataFrame({"family": ["x"] * 3, "config_id": ["a", "b", "c"], "grid_order": [0, 1, 2],
                      "macro_f1_mean": [0.9, 0.9 + 5e-10, 0.9], "macro_f1_sd": [0.02, 0.01, 0.01], "n_failed_folds": [0, 0, 0]})
    assert select_best(s).iloc[0].config_id == "b"  # tie on mean -> lower SD -> earlier grid order (b before c)


def test_knn_reference_is_phase4_config_not_retuned(selected):
    p4 = json.loads((P4 / "configs" / "selected_hyperparameters.json").read_text(encoding="utf-8"))
    ref = p4["selected"][p4["best_non_tree_classifier"]["family"]]
    s = selected.set_index("family").loc["knn_reference"]
    assert json.loads(s.params) == {k: ref["params"][k] for k in ("n_neighbors", "weights", "metric")}
    assert len(M.family_configs("knn_reference")) == 1
    sel = json.loads((OUT / "configs" / "selected_hyperparameters.json").read_text(encoding="utf-8"))
    assert sel["knn_reference"]["cv_fold_metrics_equal_phase4"] is True and sel["knn_reference"]["retuned"] is False


def test_no_failed_fits(folds_df):
    assert (folds_df.status == "ok").all()


# 8. feature-importance mapping -----------------------------------------------------------------------
def test_onehot_column_mapping(train):
    pipe = _model("random_forest")
    cols = onehot_columns(pipe)
    assert len(cols) == N_ONEHOT_COLUMNS
    for f, c, name in cols:
        assert name == f"{f}_{c}" and c in CATEGORY_LEVELS[f]
    assert [f for f, _, _ in cols] == [f for f in CATEGORICAL_FEATURES for _ in CATEGORY_LEVELS[f]]


def test_builtin_importance_aggregation():
    col = pd.read_csv(OUT / "feature_importance" / "builtin_importance_transformed_columns.csv")
    feat = pd.read_csv(OUT / "feature_importance" / "builtin_importance_original_features.csv")
    for fam in M.TREE_FAMILIES:
        c, f = col[col.family == fam], feat[feat.family == fam].set_index("feature")
        assert np.allclose(c.importance.to_numpy(), _model(fam).named_steps["clf"].feature_importances_)
        agg = c.groupby("feature").importance.sum()
        assert np.allclose(f.loc[agg.index, "importance"], agg) and np.isclose(f.importance.sum(), 1.0)
        assert len(f) == 30 and (f.n_onehot_columns == pd.Series({k: len(v) for k, v in CATEGORY_LEVELS.items()})[f.index]).all()


def test_permutation_moves_whole_onehot_block(val):
    Xv, _ = val
    pipe = _model("decision_tree")
    Xp = Xv.copy()
    Xp["SSLfinal_State"] = np.random.RandomState(0).permutation(Xv["SSLfinal_State"].to_numpy())
    Z = pipe.named_steps["prep"].transform(Xp)
    start = 0
    for f in CATEGORICAL_FEATURES:
        k = len(CATEGORY_LEVELS[f])
        assert (Z[:, start:start + k].sum(axis=1) == 1).all(), f  # every row still has exactly one active code
        start += k


def test_permutation_importance_reproduced_for_decision_tree(val):
    Xv, yv = val
    saved = pd.read_csv(OUT / "feature_importance" / "permutation_importance_validation.csv")
    saved = saved[(saved.family == "decision_tree")]
    res = permutation_importance(_model("decision_tree"), Xv, yv.to_numpy(), scoring=IMP.SCORERS, n_repeats=IMP.N_REPEATS,
                                 random_state=42, n_jobs=1)
    for metric in ("macro_f1", "accuracy"):
        s = saved[saved.metric == metric].set_index("feature").loc[list(Xv.columns)]
        assert np.allclose(s.importance_mean.to_numpy(), res[metric].importances_mean, atol=1e-12), metric
    proc = json.loads((OUT / "feature_importance" / "permutation_procedure.json").read_text(encoding="utf-8"))
    assert proc["n_repeats"] == 30 and proc["random_state"] == 42 and proc["used_for_tuning"] is False


def test_rank_comparison_consistent():
    r = pd.read_csv(OUT / "feature_importance" / "importance_rank_comparison.csv")
    for fam, g in r.groupby("family"):
        assert len(g) == 30 and g.feature.is_unique
        assert (g.builtin_rank == g.builtin_importance.rank(ascending=False, method="min")).all()
        assert (g.permutation_rank == g.permutation_importance_mean.rank(ascending=False, method="min")).all()


def test_grouped_pairs_are_top_cramers_v(train):
    X, _ = train
    v = pd.read_csv(OUT / "feature_importance" / "feature_pair_cramers_v_train.csv")
    g = pd.read_csv(OUT / "feature_importance" / "grouped_permutation_associated_pairs.csv")
    top = set(zip(v.head(IMP.N_PAIRS).feature_a, v.head(IMP.N_PAIRS).feature_b))
    assert set(zip(g.feature_a, g.feature_b)) == top and len(v) == 30 * 29 // 2
    a, b = v.iloc[0].feature_a, v.iloc[0].feature_b
    assert np.isclose(IMP.cramers_v_train(X[[a, b]]).cramers_v_train.item(), v.iloc[0].cramers_v_train)


# decision-tree interpretation ------------------------------------------------------------------------
def test_small_tree_paths(train):
    X, y = train
    p = pd.read_csv(OUT / "decision_tree" / "small_tree_decision_paths.csv")
    info = json.loads((OUT / "decision_tree" / "small_tree_info.json").read_text(encoding="utf-8"))
    assert 3 <= len(p) <= 8 and p.depth.max() <= 3 and p.n_train_rows.sum() == 7731
    assert (p.n_train_phishing + p.n_train_legitimate == p.n_train_rows).all()
    from src.trees.interpret import small_tree_config
    pipe = M.make_pipeline(small_tree_config(info["config"]["params"]["criterion"])).fit(X, y.to_numpy())
    again = leaf_paths(pipe, X, y, p.model.iloc[0])
    pd.testing.assert_frame_equal(again, p, check_dtype=False, rtol=1e-12)
    leaf = pipe.named_steps["clf"].apply(pipe.named_steps["prep"].transform(X))
    pred = pipe.predict(X)
    for r in p.itertuples():
        assert (pred[leaf == r.leaf_node_id] == r.predicted_class).all()


def test_criterion_alias_check():
    a = json.loads((OUT / "configs" / "criterion_alias_check.json").read_text(encoding="utf-8"))
    assert len(a["folds"]) == 5 and isinstance(a["all_identical"], bool)


def test_rf_diversity_ranges():
    d = pd.read_csv(OUT / "random_forest" / "rf_diversity_folds.csv")
    assert len(d) == 5 * 5 * 4 and (d.n_trees == M.MAX_N_ESTIMATORS).all()
    assert d.mean_pairwise_disagreement.between(0, 1).all()
    assert d.mean_pairwise_corr_p_phishing.dropna().between(-1, 1).all()
    assert d.forest_macro_f1.between(0, 1).all()


def test_timing_summary_consistent():
    raw = pd.read_csv(OUT / "timing" / "timing_benchmark_raw.csv")
    s = pd.read_csv(OUT / "timing" / "timing_benchmark_summary.csv").set_index("family")
    assert set(raw.family) == set(M.FAMILIES) and (raw.groupby("family").size() == 5).all()
    for fam, g in raw.groupby("family"):
        assert np.isclose(s.loc[fam, "fit_time_s_median"], g.fit_time_s.median())


# 9. preservation of previous phase artifacts ----------------------------------------------------------
def test_previous_phase_artifacts_unchanged():
    prov = json.loads((OUT / "phase5_provenance.json").read_text(encoding="utf-8"))
    assert any(k.startswith("results/04_classification/") for k in prov["inputs_read_only"])
    for rel, h in prov["inputs_read_only"].items():
        assert sha256_file(PROJECT_ROOT / rel) == h, rel


def test_phase4_outputs_match_phase4_provenance():
    prov = json.loads((P4 / "phase4_provenance.json").read_text(encoding="utf-8"))
    for rel, h in prov["outputs"].items():
        assert sha256_file(PROJECT_ROOT / rel) == h, rel


def test_phase5_outputs_match_provenance():
    prov = json.loads((OUT / "phase5_provenance.json").read_text(encoding="utf-8"))
    assert len(prov["outputs"]) > 30
    for rel, h in prov["outputs"].items():
        assert sha256_file(PROJECT_ROOT / rel) == h, rel


def test_figures_exist_in_both_formats():
    caps = json.loads((OUT / "figures" / "figure_captions.json").read_text(encoding="utf-8"))
    assert len(caps) == 14
    for c in caps:
        for f in c["files"]:
            assert (OUT / "figures" / f).stat().st_size > 0
