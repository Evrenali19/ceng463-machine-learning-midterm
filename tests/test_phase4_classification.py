"""Phase 4 (Question 2) tests: protocol, metrics, selection, imbalance isolation, error analysis, provenance.

Most tests recompute values from the frozen split / saved outputs of ``python -m src.run_phase4``.
"""

from __future__ import annotations

import ast
import json

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import average_precision_score, f1_score, precision_score, recall_score, roc_auc_score

from src.classification import models as M
from src.classification.error_analysis import N_PER_ERROR_TYPE
from src.classification.evaluate import refit_and_validate
from src.classification.imbalance import FIXED_C, intervention_configs
from src.classification.threshold import CANDIDATES, predict_at, select_threshold
from src.classification.tuning import TIE_TOL, evaluate_config, select_best, summarize
from src.data.load_arff import sha256_file
from src.data.paths import PROJECT_ROOT, SPLIT_PROVENANCE_JSON
from src.evaluation.metrics import (CLASS_NAMES, class_metrics, confusion_counts, full_metrics, is_phishing,
                                    positive_class_proba, score_metrics)
from src.preprocessing.pipelines import ORDINAL_UNKNOWN_INDEX
from src.preprocessing.schema import CATEGORICAL_FEATURES, N_ONEHOT_COLUMNS
from src.protocol import split_io
from src.protocol.split_io import TestSetAccessError, cv_splits, get_xy, load_split_manifest

OUT = PROJECT_ROOT / "results" / "04_classification"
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


def _csv(rel):
    return pd.read_csv(OUT / rel)


# 1. frozen split ------------------------------------------------------------------------------------
def test_frozen_split_files_unchanged():
    sp = json.loads(SPLIT_PROVENANCE_JSON.read_text(encoding="utf-8"))
    for rel, h in sp["outputs"].items():
        assert sha256_file(PROJECT_ROOT / rel) == h, rel


def test_partition_sizes_used(train, val):
    cfg = json.loads((OUT / "configs" / "run_config.json").read_text(encoding="utf-8"))
    assert len(train[0]) == cfg["partitions_used"]["train"] == 7731
    assert len(val[0]) == cfg["partitions_used"]["validation"] == 1660
    assert cfg["partitions_used"]["test"] == "not accessed"


# 2. identical folds ---------------------------------------------------------------------------------
def test_every_configuration_uses_the_same_frozen_folds():
    folds = cv_splits()
    f = _csv("tuning/cv_all_candidates.csv")
    assert f.config_id.nunique() == len(M.all_configs()) == 37
    assert len(f) == 37 * 5
    for k, (fit, held) in enumerate(folds):
        g = f[f.fold == k]
        assert (g.n_fit_rows == len(fit)).all() and (g.n_heldout_rows == len(held)).all()


def test_oof_rows_match_manifest_folds(manifest):
    oof = _csv("tuning/cv_selected_oof_predictions.csv")
    tr = manifest[manifest.partition == "train"].set_index("row_id").cv_fold
    for cid, g in oof.groupby("config_id"):
        assert len(g) == 7731 and g.row_id.is_unique
        assert (g.set_index("row_id").cv_fold == tr.loc[g.row_id]).all()


# 3. no test access ----------------------------------------------------------------------------------
PHASE4_SOURCES = sorted((PROJECT_ROOT / "src" / "classification").glob("*.py")) + [PROJECT_ROOT / "src" / "run_phase4.py"]


def test_phase4_source_never_requests_test():
    for p in PHASE4_SOURCES:
        txt = p.read_text(encoding="utf-8")
        assert "allow_test" not in txt, p
        assert 'get_xy("test"' not in txt and "get_xy('test'" not in txt, p


def test_test_partition_still_guarded():
    with pytest.raises(TestSetAccessError):
        get_xy("test")


def test_validation_predictions_cover_validation_rows_only(manifest):
    p = _csv("validation/validation_predictions.csv")
    val_ids = set(manifest.loc[manifest.partition == "val", "row_id"])
    test_ids = set(manifest.loc[manifest.partition == "test", "row_id"])
    for fam, g in p.groupby("family"):
        assert set(g.row_id) == val_ids
        assert not set(g.row_id) & test_ids


# 4. no target leakage -------------------------------------------------------------------------------
def test_feature_matrix_has_no_metadata_or_target(train, val):
    for X, _ in (train, val):
        assert list(X.columns) == CATEGORICAL_FEATURES
        assert not set(X.columns) & set(ID_COLS)


@pytest.mark.parametrize("cfg", [c for c in M.all_configs() if c["grid_order"] == 0], ids=lambda c: c["family"])
def test_pipelines_ignore_extra_columns(cfg, train):
    X, y = train
    pipe = M.make_pipeline(cfg).fit(X, y.to_numpy())
    X_extra = X.assign(Result=y.to_numpy(), row_id=X.index.to_numpy())
    np.testing.assert_array_equal(pipe.predict(X), pipe.predict(X_extra))
    out = pipe.named_steps["prep"].transform(X_extra)
    assert out.shape[1] == (N_ONEHOT_COLUMNS if cfg["representation"] != "ordinal" else 30)


def test_onehot_feature_names_are_original_features_only(train):
    X, y = train
    pipe = M.make_pipeline(M.all_configs()[1]).fit(X, y.to_numpy())
    names = pipe.named_steps["prep"].get_feature_names_out()
    assert len(names) == N_ONEHOT_COLUMNS
    assert not any(c in n for n in names for c in ("Result", "row_id", "group", "fold", "partition"))


# 5. positive-class probability extraction --------------------------------------------------------------
class _Fake:
    def __init__(self, classes):
        self.classes_ = np.array(classes)

    def predict_proba(self, X):
        return np.column_stack([np.full(len(X), 0.2), np.full(len(X), 0.8)])


def test_positive_class_proba_uses_classes_attribute():
    X = np.zeros((3, 1))
    np.testing.assert_allclose(positive_class_proba(_Fake([-1, 1]), X), 0.2)
    np.testing.assert_allclose(positive_class_proba(_Fake([1, -1]), X), 0.8)
    with pytest.raises(ValueError):
        positive_class_proba(_Fake([0, 1]), X)


def test_saved_probabilities_match_fitted_models(val):
    import joblib
    p = _csv("validation/validation_predictions.csv")
    X, _ = val
    for fam in M.FAMILIES:
        pipe = joblib.load(OUT / "models" / f"{fam}.joblib")
        g = p[p.family == fam].set_index("row_id").loc[X.index]
        col = list(pipe.classes_).index(-1)
        np.testing.assert_allclose(g.p_phishing, pipe.predict_proba(X)[:, col])
        np.testing.assert_array_equal(g.y_pred, pipe.predict(X))


# 6. class-wise metrics ------------------------------------------------------------------------------
def test_class_metrics_small_example():
    yt = np.array([-1, -1, -1, 1, 1, 1, 1])
    yp = np.array([-1, -1, 1, 1, 1, -1, 1])
    cm = {c["class"]: c for c in class_metrics(yt, yp)}
    assert cm[-1]["precision"] == pytest.approx(2 / 3) and cm[-1]["recall"] == pytest.approx(2 / 3)
    assert cm[1]["precision"] == pytest.approx(3 / 4) and cm[1]["recall"] == pytest.approx(3 / 4)
    assert cm[-1]["support"] == 3 and cm[1]["support"] == 4
    assert cm[-1]["class_name"] == "Phishing (-1)" and cm[1]["class_name"] == "Legitimate (1)"


def test_saved_class_metrics_recomputed_from_predictions():
    p, c = _csv("validation/validation_predictions.csv"), _csv("validation/validation_class_metrics.csv")
    for fam, g in p.groupby("family"):
        for cls in (-1, 1):
            row = c[(c.family == fam) & (c["class"] == cls)].iloc[0]
            assert row.precision == pytest.approx(precision_score(g.y_true, g.y_pred, pos_label=cls, zero_division=0))
            assert row.recall == pytest.approx(recall_score(g.y_true, g.y_pred, pos_label=cls, zero_division=0))
            assert row.f1 == pytest.approx(f1_score(g.y_true, g.y_pred, pos_label=cls, zero_division=0))
            assert row.support == (g.y_true == cls).sum()


def test_saved_macro_f1_and_accuracy():
    p, m = _csv("validation/validation_predictions.csv"), _csv("validation/validation_model_metrics.csv")
    for fam, g in p.groupby("family"):
        r = m[m.family == fam].iloc[0]
        assert r.macro_f1 == pytest.approx(f1_score(g.y_true, g.y_pred, average="macro"))
        assert r.accuracy == pytest.approx((g.y_true == g.y_pred).mean())


# 7. confusion label order ---------------------------------------------------------------------------
def test_confusion_counts_label_order():
    yt = np.array([-1, -1, -1, 1, 1])
    yp = np.array([-1, 1, 1, -1, 1])
    assert confusion_counts(yt, yp) == {"true_-1_pred_-1": 1, "true_-1_pred_1": 2, "true_1_pred_-1": 1, "true_1_pred_1": 1}


def test_saved_confusion_matrices_match_predictions():
    p, c = _csv("validation/validation_predictions.csv"), _csv("validation/confusion_matrices.csv")
    for _, r in c.iterrows():
        g = p[p.family == r.family]
        assert r["count"] == ((g.y_true == r.true_label) & (g.y_pred == r.predicted_label)).sum()
        assert r.true_name == CLASS_NAMES[r.true_label] and r.predicted_name == CLASS_NAMES[r.predicted_label]


# 8. ROC / PR -----------------------------------------------------------------------------------------
def test_score_metrics_use_phishing_as_positive():
    yt = np.array([-1, -1, 1, 1])
    p = np.array([0.9, 0.4, 0.6, 0.1])
    s = score_metrics(yt, p)
    assert s["roc_auc"] == pytest.approx(roc_auc_score([1, 1, 0, 0], p))
    assert s["average_precision"] == pytest.approx(average_precision_score([1, 1, 0, 0], p))
    assert np.isnan(score_metrics(np.array([1, 1]), np.array([0.2, 0.3]))["roc_auc"])
    np.testing.assert_array_equal(is_phishing(yt), [1, 1, 0, 0])


def test_saved_roc_pr_recomputed():
    p, m = _csv("validation/validation_predictions.csv"), _csv("validation/validation_model_metrics.csv")
    for fam, g in p.groupby("family"):
        r = m[m.family == fam].iloc[0]
        t = (g.y_true == -1).astype(int)
        assert r.roc_auc == pytest.approx(roc_auc_score(t, g.p_phishing))
        assert r.average_precision == pytest.approx(average_precision_score(t, g.p_phishing))
    knn = m[m.family == "knn"].iloc[0]
    assert knn.average_precision != knn.pr_auc_trapezoid  # two distinct PR summaries are reported


# 9. preprocessing fitted on training folds only ---------------------------------------------------------
def test_encoder_learns_categories_from_fit_rows_only(train):
    X, y = train
    fit, _ = cv_splits()[0]
    sub = X.iloc[fit].copy()
    sub_small = sub[sub["having_IP_Address"] == 1]  # one level only for this feature
    pipe = M.make_pipeline(M.all_configs()[1]).fit(sub_small, y.iloc[fit].loc[sub_small.index].to_numpy())
    enc = pipe.named_steps["prep"].named_transformers_["cat"].named_steps["onehot"]
    cats = dict(zip(CATEGORICAL_FEATURES, enc.categories_))
    assert list(cats["having_IP_Address"]) == [1]


def test_cv_fit_uses_fit_rows_only(train):
    X, y = train
    fit, held = cv_splits()[2]
    cfg = M.all_configs()[1]
    recs, oof = evaluate_config(cfg, X, y, [(fit, held)])
    manual = M.make_pipeline(cfg).fit(X.iloc[fit], y.to_numpy()[fit])
    np.testing.assert_array_equal(oof.y_pred, manual.predict(X.iloc[held]))
    assert set(oof.row_id) == set(X.index[held])


# 10. NB variant compatibility -----------------------------------------------------------------------
def test_categorical_nb_receives_non_negative_indices(train):
    X, y = train
    cfg = next(c for c in M.all_configs() if c["estimator"] == "CategoricalNB")
    pipe = M.make_pipeline(cfg).fit(X, y.to_numpy())
    Z = pipe.named_steps["prep"].transform(X)
    assert Z.min() >= 0 and Z.max() <= ORDINAL_UNKNOWN_INDEX
    assert pipe.named_steps["clf"].min_categories == ORDINAL_UNKNOWN_INDEX + 1
    assert (X.to_numpy() < 0).any()  # raw codes contain -1, so the ordinal step is necessary


@pytest.mark.parametrize("est", ["BernoulliNB", "MultinomialNB"])
def test_onehot_nb_receives_binary_indicators(est, train):
    X, y = train
    cfg = next(c for c in M.all_configs() if c["estimator"] == est)
    pipe = M.make_pipeline(cfg).fit(X, y.to_numpy())
    Z = pipe.named_steps["prep"].transform(X)
    Z = Z.toarray() if hasattr(Z, "toarray") else Z
    assert set(np.unique(Z)) <= {0.0, 1.0} and Z.shape[1] == N_ONEHOT_COLUMNS


def test_no_failed_fits():
    f = _csv("tuning/cv_all_candidates.csv")
    assert (f.status == "ok").all()


# 11. hyperparameter selection -----------------------------------------------------------------------
def test_selection_rule_on_synthetic_ties():
    s = pd.DataFrame({"family": ["a"] * 4, "config_id": list("wxyz"), "grid_order": [0, 1, 2, 3],
                      "macro_f1_mean": [0.90, 0.95, 0.95 + TIE_TOL / 10, 0.95],
                      "macro_f1_sd": [0.01, 0.02, 0.02, 0.01], "n_failed_folds": [0, 0, 0, 0]})
    assert select_best(s).config_id.item() == "z"  # tie on mean -> lower SD
    s.loc[3, "macro_f1_sd"] = 0.02
    assert select_best(s).config_id.item() == "x"  # tie on mean and SD -> earlier grid order
    s.loc[1, "n_failed_folds"] = 1
    assert select_best(s).config_id.item() == "y"  # configs with failed folds are not eligible


def test_saved_selection_matches_rule():
    summ = _csv("tuning/cv_model_summary.csv")
    again = select_best(summ)
    saved = json.loads((OUT / "configs" / "selected_hyperparameters.json").read_text(encoding="utf-8"))
    for _, r in again.iterrows():
        assert saved["selected"][r.family]["config_id"] == r.config_id
    best = again.sort_values(["macro_f1_mean", "macro_f1_sd", "grid_order"], ascending=[False, True, True]).iloc[0]
    assert saved["best_non_tree_classifier"]["config_id"] == best.config_id


def test_summary_recomputed_from_folds():
    f, s = _csv("tuning/cv_all_candidates.csv"), _csv("tuning/cv_model_summary.csv").set_index("config_id")
    g = f.groupby("config_id").macro_f1
    np.testing.assert_allclose(s.loc[g.mean().index, "macro_f1_mean"], g.mean())
    np.testing.assert_allclose(s.loc[g.std().index, "macro_f1_sd"], g.std(ddof=1))


def test_search_spaces_match_prompt():
    sp = M.SEARCH_SPACES
    assert sorted({c["params"]["C"] for c in sp["logistic_regression"]}) == [0.01, 0.1, 1.0, 10.0]
    assert {c["params"]["class_weight"] for c in sp["logistic_regression"]} == {None, "balanced"}
    assert sorted({c["params"]["alpha"] for c in sp["naive_bayes"]}) == [0.01, 0.1, 1.0, 10.0]
    assert sorted({c["params"]["n_neighbors"] for c in sp["knn"]}) == [3, 5, 11, 21]
    assert {c["params"]["weights"] for c in sp["knn"]} == {"uniform", "distance"}
    assert {c["params"]["metric"] for c in sp["knn"]} == {"euclidean", "manhattan"}
    assert sp["dummy"][0]["params"] == {"strategy": "most_frequent"}


# 12. reproducible tuning ----------------------------------------------------------------------------
DET_COLS = ["accuracy", "macro_f1", "phishing_precision", "phishing_recall", "roc_auc", "average_precision"]


@pytest.mark.parametrize("cid", ["logistic_regression|LogisticRegression|onehot_sparse|C=0.1,class_weight=balanced",
                                 "knn|KNeighborsClassifier|onehot_dense|n_neighbors=21,weights=distance,metric=manhattan",
                                 "naive_bayes|CategoricalNB|ordinal|alpha=0.01"])
def test_tuning_reproduces_saved_fold_metrics(cid, train):
    X, y = train
    cfg = next(c for c in M.all_configs() if c["config_id"] == cid)
    recs, _ = evaluate_config(cfg, X, y, cv_splits())
    saved = _csv("tuning/cv_all_candidates.csv")
    saved = saved[saved.config_id == cid].sort_values("fold")
    np.testing.assert_allclose(pd.DataFrame(recs)[DET_COLS].to_numpy(), saved[DET_COLS].to_numpy(), rtol=0, atol=1e-12)


# 13. imbalance isolation ----------------------------------------------------------------------------
def test_intervention_varies_only_class_weight():
    a, b = intervention_configs()
    assert {k: v for k, v in a["params"].items() if k != "class_weight"} == {k: v for k, v in b["params"].items() if k != "class_weight"}
    assert a["params"]["C"] == b["params"]["C"] == FIXED_C
    assert (a["params"]["class_weight"], b["params"]["class_weight"]) == (None, "balanced")
    assert a["estimator"] == b["estimator"] and a["representation"] == b["representation"]


def test_intervention_is_separate_from_grid_and_consistent():
    grid = _csv("tuning/cv_all_candidates.csv")
    imb = _csv("imbalance/imbalance_experiment.csv")
    assert not grid.config_id.str.startswith("imbalance").any()
    assert set(imb.condition) == {"A_class_weight_None", "B_class_weight_balanced"}
    for cond, cw in (("A_class_weight_None", "None"), ("B_class_weight_balanced", "balanced")):
        gid = f"logistic_regression|LogisticRegression|onehot_sparse|C={FIXED_C},class_weight={cw}"
        np.testing.assert_allclose(imb[imb.condition == cond].sort_values("fold")[DET_COLS].to_numpy(),
                                   grid[grid.config_id == gid].sort_values("fold")[DET_COLS].to_numpy(), atol=1e-12)


def test_imbalance_pooled_table(train):
    _, y = train
    c = _csv("imbalance/imbalance_class_metrics.csv")
    prev = (y == -1).mean()
    assert np.allclose(c[c["class"] == -1].class_prevalence, prev)
    assert (c.groupby("condition").support.sum() == 7731).all()


# 14. error rows mapped to validation records -----------------------------------------------------------
def test_review_examples_are_validation_errors(val, manifest):
    X, y = val
    r = _csv("error_analysis/misclassified_validation_examples.csv").set_index("row_id")
    p = _csv("validation/validation_predictions.csv")
    best = json.loads((OUT / "configs" / "selected_hyperparameters.json").read_text(encoding="utf-8"))["best_non_tree_classifier"]["family"]
    p = p[p.family == best].set_index("row_id")
    assert len(r) >= 10 and r.group_id.is_unique
    assert set(r.index) <= set(manifest.loc[manifest.partition == "val", "row_id"])
    assert (r[CATEGORICAL_FEATURES] == X.loc[r.index, CATEGORICAL_FEATURES]).all().all()
    assert (r.y_true == y.loc[r.index]).all() and (r.y_true != r.y_pred).all()
    np.testing.assert_allclose(r.p_phishing, p.loc[r.index, "p_phishing"])
    assert (r.y_pred == p.loc[r.index, "y_pred"]).all()
    m = manifest.set_index("row_id")
    assert (r.group_id == m.loc[r.index, "group_id"]).all()
    assert (r.error_type == "missed phishing (FN)").sum() == N_PER_ERROR_TYPE


def test_all_errors_complete():
    p = _csv("validation/validation_predictions.csv")
    best = json.loads((OUT / "configs" / "selected_hyperparameters.json").read_text(encoding="utf-8"))["best_non_tree_classifier"]["family"]
    g = p[p.family == best]
    e = _csv("error_analysis/all_validation_errors.csv")
    assert set(e.row_id) == set(g.loc[g.y_true != g.y_pred, "row_id"])


def test_code_meanings_flagged_undocumented():
    long = _csv("error_analysis/review_examples_feature_context.csv")
    assert long.code_meaning.str.startswith("UNDOCUMENTED").all()
    assert len(long) == 30 * long.row_id.nunique()


# threshold analysis ---------------------------------------------------------------------------------
def test_default_threshold_reproduces_predict():
    p = _csv("validation/validation_predictions.csv")
    for fam, g in p.groupby("family"):
        if fam == "dummy":
            continue
        np.testing.assert_array_equal(predict_at(g.p_phishing, 0.5), g.y_pred)


def test_threshold_selected_on_oof_only():
    t = _csv("threshold/threshold_analysis.csv")
    oof = t[t.data == "training out-of-fold"]
    assert np.allclose(sorted(oof.threshold), CANDIDATES)
    t_star = select_threshold(oof)
    v = t[t.data.str.startswith("validation")]
    assert set(v.threshold_role) == {"default", "oof_selected_t_star"}
    assert v.loc[v.threshold_role == "oof_selected_t_star", "threshold"].item() == pytest.approx(t_star)


# 15. no modification of previous artifacts --------------------------------------------------------------
def test_previous_phase_artifacts_unchanged():
    prov = json.loads((OUT / "phase4_provenance.json").read_text(encoding="utf-8"))
    assert len(prov["inputs_read_only"]) > 30
    for rel, h in prov["inputs_read_only"].items():
        assert sha256_file(PROJECT_ROOT / rel) == h, rel


def test_phase4_outputs_match_provenance():
    prov = json.loads((OUT / "phase4_provenance.json").read_text(encoding="utf-8"))
    for rel, h in prov["outputs"].items():
        assert sha256_file(PROJECT_ROOT / rel) == h, rel


def test_full_metrics_keys():
    m = full_metrics(np.array([-1, 1, 1]), np.array([-1, 1, -1]), np.array([0.9, 0.2, 0.6]))
    for k in ("accuracy", "macro_f1", "phishing_precision", "legitimate_recall", "roc_auc", "average_precision",
              "pr_auc_trapezoid", "true_-1_pred_-1"):
        assert k in m


# 16. no import of the deliberately invalid code ---------------------------------------------------------
def _imports(path):
    tree = ast.parse(path.read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            yield from (a.name for a in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            yield node.module


@pytest.mark.parametrize("path", PHASE4_SOURCES, ids=lambda p: p.name)
def test_phase4_never_imports_experiments(path):
    assert not any(m.startswith("src.experiments") for m in _imports(path)), path
    txt = path.read_text(encoding="utf-8")
    assert "run_deliberately_invalid" not in txt and "forbidden_leaked_target_column" not in txt
