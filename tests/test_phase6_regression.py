"""Phase 6 (Question 3) tests: Gym Crowdedness regression.

Covers the 15 required areas: dataset integrity, target identification, chronological ordering, no future rows in
training folds, disjoint partitions, no test access, training-only imputation / scaling, categorical and temporal
transformations, deterministic CV and selection, metric definitions, coefficient extraction, residuals, raw-data
preservation, Phase 1-5 preservation, reproducible figures / exported results.

Several tests recompute values from the frozen split and the saved outputs of ``python -m src.run_phase6``.
"""

from __future__ import annotations

import ast
import json

import joblib
import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from src.data.load_arff import sha256_file
from src.data.paths import PROJECT_ROOT
from src.regression import protocol as PR
from src.regression.data import (GYM_CSV, GYM_SHA256, MANIFEST_CSV, OUT, PREDICTORS, RAW_COLUMNS, TARGET,
                                 GymTestAccessError, cv_folds, get_meta, get_xy, load_manifest, load_raw, time_columns)
from src.regression.metrics import regression_metrics, residuals
from src.regression.models import FAMILIES, GRIDS, all_configs, family_configs, make_pipeline
from src.regression.preprocessing import (CYCLES, LINEAR_REPRESENTATIONS, ONEHOT_FEATURES, build_preprocessor,
                                          encoded_feature_names, original_feature)
from src.regression.regularization import coefficient_comparison, extract_coefficients
from src.regression.residuals import attach_features, clipping_intervention, large_residuals
from src.regression.tuning import TIE_TOL, evaluate_config, select_best, summarize

FORBIDDEN = ["row_id", "date", "local_date", "partition", "cv_block", "chron_order", TARGET]


@pytest.fixture(scope="module")
def raw():
    return load_raw()


@pytest.fixture(scope="module")
def manifest():
    return load_manifest()


@pytest.fixture(scope="module")
def train():
    return get_xy("train")


@pytest.fixture(scope="module")
def folds():
    return cv_folds()


def _csv(rel):
    return pd.read_csv(OUT / rel)


# ----------------------------------------------------------------------------- 1. dataset integrity
def test_raw_hash_shape_and_columns(raw):
    assert sha256_file(GYM_CSV) == GYM_SHA256
    assert raw.shape == (62184, 11)
    assert list(raw.columns) == RAW_COLUMNS
    assert int(raw.isna().sum().sum()) == 0


def test_time_columns_consistent_with_raw(raw):
    t = time_columns(raw)
    assert (t.local_wallclock.dt.hour.to_numpy() == raw.hour.to_numpy()).all()
    secs = t.local_wallclock.dt.hour * 3600 + t.local_wallclock.dt.minute * 60 + t.local_wallclock.dt.second
    assert (secs.to_numpy() == raw.timestamp.to_numpy()).all()
    assert (t.local_wallclock.dt.day_of_week.to_numpy() == raw.day_of_week.to_numpy()).all()


def test_audit_files_exist_and_report_facts():
    for f in ("dataset_audit.md", "feature_dictionary.md", "missing_values.csv", "correlation_matrix_pearson.csv",
              "leakage_risk_summary.csv", "outlier_summary.csv", "daily_coverage.csv"):
        assert (OUT / "audit" / f).exists(), f
    s = json.loads((OUT / "audit" / "audit_summary.json").read_text())
    assert (s["shape"]["rows"], s["shape"]["columns"]) == (62184, 11)
    assert s["missing_cells_total"] == 0


# ----------------------------------------------------------------------------- 2. target identification
def test_target_is_number_people_and_not_a_predictor(train):
    X, y = train
    assert TARGET == "number_people" and y.name == TARGET
    assert list(X.columns) == PREDICTORS and len(PREDICTORS) == 9
    assert not set(FORBIDDEN) & set(X.columns)


def test_target_untransformed_integer_count(raw, train):
    X, y = train
    assert (y.to_numpy() == raw.loc[X.index, TARGET].to_numpy()).all()
    assert (y >= 0).all() and (y == y.round()).all()


# ----------------------------------------------------------------------------- 3. chronological ordering
def test_manifest_chronological_and_partition_order(manifest):
    m = manifest.sort_values("chron_order")
    assert (m.chron_order.to_numpy() == np.arange(len(m))).all()
    t = pd.to_datetime(m.obs_time_utc)
    assert t.is_monotonic_increasing and t.is_unique  # UTC instants strictly increase in chronological order
    order = {"train": 0, "validation": 1, "test": 2}
    assert (np.diff(m.partition.map(order).to_numpy()) >= 0).all()
    last = {p: pd.to_datetime(m[m.partition == p].obs_time_utc).max() for p in order}
    first = {p: pd.to_datetime(m[m.partition == p].obs_time_utc).min() for p in order}
    assert last["train"] < first["validation"] and last["validation"] < first["test"]


def test_whole_dates_per_partition_and_sizes(manifest):
    assert (manifest.groupby("local_date").partition.nunique() == 1).all()
    pct = manifest.partition.value_counts(normalize=True)
    assert abs(pct["train"] - 0.70) < 0.01 and abs(pct["validation"] - 0.15) < 0.01


def test_split_recomputation_matches_frozen(raw):
    assert MANIFEST_CSV.read_text(encoding="utf-8") == PR.build_manifest(raw).to_csv(index=False)


def test_get_xy_returns_chronological_order(train, manifest):
    X, _ = train
    order = manifest.set_index("row_id").chron_order.loc[X.index].to_numpy()
    assert (np.diff(order) > 0).all()


# ----------------------------------------------------------------------------- 4. no future rows in training folds
def test_expanding_folds_fit_strictly_before_heldout(folds, train):
    X, _ = train
    meta = get_meta("train")
    assert len(folds) == 5
    prev_fit = 0
    for fit, held in folds:
        assert fit.max() < held.min()
        assert meta.chron_order.iloc[fit].max() < meta.chron_order.iloc[held].min()
        assert meta.local_date.iloc[fit].max() < meta.local_date.iloc[held].min()
        assert not set(meta.local_date.iloc[fit]) & set(meta.local_date.iloc[held])
        assert len(fit) > prev_fit
        prev_fit = len(fit)
    assert sum(len(h) for _, h in folds) + len(folds[0][0]) == len(X)


def test_cv_fold_summary_file_matches_folds(folds):
    s = _csv("splits/cv_fold_summary.csv")
    assert s.fit_ends_before_heldout_starts.all()
    assert s.n_fit.tolist() == [len(f) for f, _ in folds]
    assert s.n_heldout.tolist() == [len(h) for _, h in folds]


# ----------------------------------------------------------------------------- 5. disjoint partitions
def test_row_ids_disjoint_and_complete(manifest, raw):
    ids = {p: set(manifest[manifest.partition == p].row_id) for p in ("train", "validation", "test")}
    assert not ids["train"] & ids["validation"] and not ids["train"] & ids["test"]
    assert not ids["validation"] & ids["test"]
    assert set().union(*ids.values()) == set(raw.index)
    assert manifest.row_id.is_unique


# ----------------------------------------------------------------------------- 6. no test access
def test_test_partition_guarded():
    with pytest.raises(GymTestAccessError):
        get_xy("test")
    with pytest.raises(GymTestAccessError):
        get_meta("test")


def test_no_allow_test_in_phase6_code_and_no_experiments_import():
    files = list((PROJECT_ROOT / "src" / "regression").glob("*.py")) + [PROJECT_ROOT / "src" / "run_phase6.py"]
    for f in files:
        src = f.read_text(encoding="utf-8")
        tree = ast.parse(src)
        for node in ast.walk(tree):
            if isinstance(node, ast.Call):  # no call passes allow_test=True (or any non-False value)
                for kw in node.keywords:
                    if kw.arg == "allow_test":
                        assert isinstance(kw.value, ast.Constant) and kw.value.value is False, f
            if isinstance(node, ast.ImportFrom):
                assert not (node.module or "").startswith("src.experiments"), f
            if isinstance(node, ast.Import):
                assert not any(a.name.startswith("src.experiments") for a in node.names), f


def test_outputs_contain_no_test_rows(manifest):
    test_ids = set(manifest[manifest.partition == "test"].row_id)
    val_ids = set(manifest[manifest.partition == "validation"].row_id)
    p = _csv("validation/validation_predictions.csv")
    assert set(p.row_id) == val_ids and not set(p.row_id) & test_ids
    for rel in ("residual_analysis/large_validation_residuals.csv", "tuning/cv_selected_oof_predictions.csv"):
        assert not set(_csv(rel).row_id) & test_ids, rel
    oof = _csv("tuning/cv_selected_oof_predictions.csv")
    assert set(oof.row_id) <= set(manifest[manifest.partition == "train"].row_id)
    prov = json.loads((OUT / "phase6_provenance.json").read_text())
    assert "not accessed" in json.loads((OUT / "configs" / "run_config.json").read_text())["test_partition"]
    assert prov["stage"] == "all"


# ----------------------------------------------------------------------------- 7. training-only imputation / scaling
@pytest.mark.parametrize("rep", LINEAR_REPRESENTATIONS)
def test_scaler_fitted_on_fit_rows_only(rep, train, folds):
    X, _ = train
    fit, held = folds[0]
    pre = build_preprocessor(rep).fit(X.iloc[fit])
    Z = pre.transform(X.iloc[fit])
    np.testing.assert_allclose(Z.mean(axis=0), 0, atol=1e-8)
    X_alt = X.copy()
    X_alt.iloc[held, X.columns.get_loc("temperature")] += 1000.0  # change held-out rows only
    pre2 = build_preprocessor(rep).fit(X_alt.iloc[fit])
    np.testing.assert_array_equal(pre.transform(X.iloc[held]), pre2.transform(X.iloc[held]))


def test_imputer_medians_from_fit_rows(train, folds):
    X, _ = train
    fit, _ = folds[1]
    pre = build_preprocessor("tree_raw").fit(X.iloc[fit])
    imp = pre.named_transformers_["num"]
    np.testing.assert_allclose(imp.statistics_, X.iloc[fit].median().to_numpy())


def test_pipeline_refits_preprocessing_inside_each_fold(train, folds):
    X, y = train
    cfg = {"family": "ridge", "representation": "linear_raw", "params": {"alpha": 1.0}, "config_id": "t"}
    fit, _ = folds[0]
    p = make_pipeline(cfg).fit(X.iloc[fit], y.iloc[fit])
    sc = p.named_steps["pre"].named_steps["scale"]
    np.testing.assert_allclose(sc.mean_, X.iloc[fit].mean().to_numpy())


# ----------------------------------------------------------------------------- 8. categorical / temporal transformations
def test_onehot_columns_and_rank(train):
    X, _ = train
    pre = build_preprocessor("linear_onehot").fit(X)
    names = [str(n) for n in pre.get_feature_names_out()]
    for f in ONEHOT_FEATURES:
        assert {n for n in names if original_feature(n) == f} == {f"{f}_{v}" for v in sorted(X[f].unique())}
    Z = pre.named_steps["encode"].transform(X)
    oh = Z[:, :sum(X[f].nunique() for f in ONEHOT_FEATURES)]
    np.testing.assert_allclose(oh.sum(axis=1), len(ONEHOT_FEATURES))  # exactly one level per predictor


def test_unseen_category_encodes_to_zero(train):
    X, _ = train
    pre = build_preprocessor("linear_onehot").fit(X[X.month != 12])
    row = X.iloc[[0]].copy()
    row["month"] = 12
    Z = pre.named_steps["encode"].transform(row)
    names = list(pre.named_steps["encode"].get_feature_names_out())
    assert not any(n == "month_12" for n in names)
    assert Z[0, [i for i, n in enumerate(names) if n.startswith("month_")]].sum() == 0


def test_cyclical_encoding_values(train):
    X, _ = train
    pre = build_preprocessor("linear_cyclical").fit(X)
    enc = pre.named_steps["encode"]
    names = list(enc.get_feature_names_out())
    assert names[:8] == [f"{f}_{s}" for f in CYCLES for s in ("sin", "cos")]
    Z = enc.transform(X.iloc[:200])
    for j, (f, (period, off)) in enumerate(CYCLES.items()):
        ang = 2 * np.pi * (X[f].iloc[:200].to_numpy() - off) / period
        np.testing.assert_allclose(Z[:, 2 * j], np.sin(ang), atol=1e-12)
        np.testing.assert_allclose(Z[:, 2 * j + 1], np.cos(ang), atol=1e-12)
    np.testing.assert_allclose(Z[:, 0] ** 2 + Z[:, 1] ** 2, 1, atol=1e-12)


def test_tree_raw_passes_predictors_unchanged(train):
    X, _ = train
    pre = build_preprocessor("tree_raw").fit(X)
    np.testing.assert_array_equal(pre.transform(X), X.to_numpy(dtype=float))


# ----------------------------------------------------------------------------- 9. deterministic CV and selection
def test_grid_sizes_and_config_ids():
    n = {f: len(family_configs(f)) for f in FAMILIES}
    assert n == {"dummy": 1, "ols": 3, "ridge": 21, "lasso": 21, "decision_tree": 200, "random_forest": 27}
    cfgs = all_configs()
    assert len(cfgs) == 273 and len({c["config_id"] for c in cfgs}) == 273
    s = json.loads((OUT / "configs" / "regression_search_spaces.json").read_text())
    assert s["total_configurations"] == 273
    assert s["grids"]["ridge"]["alpha"] == [str(a) for a in GRIDS["ridge"]["alpha"]]


def test_cv_results_complete_and_recomputed(train, folds):
    fd = _csv("tuning/regression_cv_results.csv")
    assert len(fd) == 273 * 5 and (fd.status == "ok").all()
    X, y = train
    for cid in ("ridge|linear_onehot|alpha=10", "decision_tree|tree_raw|max_depth=8,min_samples_leaf=5,ccp_alpha=0.0",
                "dummy|none|strategy=mean"):
        cfg = next(c for c in all_configs() if c["config_id"] == cid)
        recs, _ = evaluate_config(cfg, X, y, folds)
        saved = fd[fd.config_id == cid].sort_values("fold")
        np.testing.assert_allclose([r["mae"] for r in recs], saved.mae, rtol=1e-10)
        np.testing.assert_allclose([r["r2"] for r in recs], saved.r2, rtol=1e-10)


def test_summary_and_selection_reproducible():
    fd = _csv("tuning/regression_cv_results.csv")
    s = summarize(fd)
    saved = _csv("tuning/regression_cv_summary.csv")
    np.testing.assert_allclose(s.mae_mean, saved.mae_mean, rtol=1e-12)
    np.testing.assert_allclose(s.mae_sd, saved.mae_sd, rtol=1e-12)
    sel = select_best(s).set_index("family")
    js = json.loads((OUT / "configs" / "selected_regression_hyperparameters.json").read_text())
    for f in FAMILIES:
        assert sel.loc[f, "config_id"] == js[f]["config_id"]
        g = s[s.family == f]
        assert sel.loc[f, "mae_mean"] <= g.mae_mean.min() + TIE_TOL


def test_selection_tie_breaking():
    s = pd.DataFrame({"family": ["a"] * 3, "config_id": ["x", "y", "z"], "grid_order": [0, 1, 2], "n_folds_ok": 5,
                      "mae_mean": [1.0, 1.0, 1.0 + 1e-12], "mae_sd": [0.2, 0.1, 0.05]})
    r = select_best(s).iloc[0]
    assert r.config_id == "z" and r.n_tied_on_mean == 3
    s.loc[2, "mae_mean"] = 1.1
    assert select_best(s).iloc[0].config_id == "y"


def test_random_state_fixed():
    for f in ("decision_tree", "random_forest"):
        cfg = family_configs(f)[0]
        assert make_pipeline(cfg).named_steps["model"].random_state == 42


# ----------------------------------------------------------------------------- 10. metric definitions
def test_metrics_against_sklearn_and_hand_computation():
    yt = np.array([0, 3, 10, 25, 7], dtype=float)
    yp = np.array([1.5, 2.0, 12.0, 20.0, -1.0])
    m = regression_metrics(yt, yp)
    r = yt - yp
    assert m["mae"] == pytest.approx(np.mean(np.abs(r))) == pytest.approx(mean_absolute_error(yt, yp))
    assert m["rmse"] == pytest.approx(np.sqrt(np.mean(r ** 2))) == pytest.approx(np.sqrt(mean_squared_error(yt, yp)))
    assert m["r2"] == pytest.approx(1 - np.sum(r ** 2) / np.sum((yt - yt.mean()) ** 2)) == pytest.approx(r2_score(yt, yp))
    assert m["n_negative_predictions"] == 1 and m["min_prediction"] == -1.0
    assert m["mean_residual"] == pytest.approx(r.mean())


def test_saved_validation_metrics_recomputed_from_predictions():
    p = _csv("validation/validation_predictions.csv")
    v = _csv("validation/regression_validation_metrics.csv")
    v = v[v.data == "validation"].set_index("family")
    comp = _csv("regression_model_comparison.csv").set_index("family")
    for f, g in p.groupby("family"):
        m = regression_metrics(g.y_true, g.y_pred)
        for k in ("mae", "rmse", "r2"):
            assert v.loc[f, k] == pytest.approx(m[k], rel=1e-12)
            assert comp.loc[f, f"val_{k}"] == pytest.approx(m[k], rel=1e-12)


def test_dummy_predicts_train_mean(train):
    X, y = train
    p = _csv("validation/validation_predictions.csv")
    d = p[p.family == "dummy"]
    np.testing.assert_allclose(d.y_pred, y.mean())


# ----------------------------------------------------------------------------- 11. coefficient extraction
def test_extract_coefficients_reconstructs_predictions(train):
    X, y = train
    cfg = {"family": "ridge", "representation": "linear_onehot", "params": {"alpha": 10.0}}
    pipe = make_pipeline(cfg).fit(X, y)
    c = extract_coefficients(pipe)
    assert c.column.tolist() == encoded_feature_names(pipe)
    Z = pipe.named_steps["pre"].transform(X.iloc[:500])
    manual = pipe.named_steps["model"].intercept_ + Z @ c.coefficient.to_numpy()
    np.testing.assert_allclose(manual, pipe.predict(X.iloc[:500]), rtol=1e-10)
    assert set(c.original_feature) == set(PREDICTORS)


def test_coefficient_table_matches_refit(train):
    X, y = train
    t = _csv("regularization/ridge_lasso_coefficient_analysis.csv")
    t = t[t.representation == "linear_onehot"]
    a = float(t.ridge_alpha.iloc[0])
    pipe = make_pipeline({"family": "ridge", "representation": "linear_onehot", "params": {"alpha": a}}).fit(X, y)
    ref = extract_coefficients(pipe)
    np.testing.assert_allclose(t.ridge_coefficient.to_numpy(), ref.coefficient.to_numpy(), rtol=1e-8, atol=1e-10)
    assert (t.lasso_is_zero == (t.lasso_coefficient == 0)).all()


def test_coefficient_comparison_reports_rank_deficiency(train):
    X, y = train
    _, info = coefficient_comparison("linear_raw", 1.0, 0.01, X.iloc[:5000], y.iloc[:5000])
    assert info["design"]["rank_deficiency"] >= 0
    assert info["ols_coefficients_unique"] == (info["design"]["rank_deficiency"] == 0)
    saved = json.loads((OUT / "regularization" / "coefficient_comparison_info.json").read_text())
    assert saved["linear_onehot"]["design"]["rank_deficiency"] >= 1  # one-hot blocks + intercept are collinear


def test_lasso_nonzero_counts_monotone_trend():
    ps = _csv("regularization/coefficient_path_summary.csv")
    l = ps[(ps.model == "lasso") & (ps.representation == "linear_onehot")].sort_values("alpha")
    assert l.n_nonzero.iloc[-1] < l.n_nonzero.iloc[0]
    assert (l.n_nonzero <= l.n_coefficients).all()


# ----------------------------------------------------------------------------- 12. residuals
def test_residual_sign_convention():
    np.testing.assert_array_equal(residuals([10, 0], [7, 2]), [3, -2])
    p = _csv("validation/validation_predictions.csv")
    np.testing.assert_allclose(p.residual, p.y_true - p.y_pred)
    np.testing.assert_allclose(p.abs_residual, np.abs(p.residual))


def test_large_residual_tables():
    t = _csv("residual_analysis/large_validation_residuals.csv")
    p = _csv("validation/validation_predictions.csv")
    for f, g in t.groupby("family"):
        assert len(g) >= 5
        assert g.abs_residual.is_monotonic_decreasing
        assert g.abs_residual.iloc[0] == pytest.approx(p[p.family == f].abs_residual.max())
        for c in ["row_id", "date", "y_true", "y_pred", "residual", "abs_residual"] + PREDICTORS:
            assert c in g
    raw = load_raw()
    np.testing.assert_array_equal(t.y_true.to_numpy(), raw.loc[t.row_id, TARGET].to_numpy())
    np.testing.assert_array_equal(t.hour.to_numpy(), raw.loc[t.row_id, "hour"].to_numpy())


def test_residual_helpers_on_toy_data():
    preds = pd.DataFrame({"family": "m", "row_id": [5, 6, 7], "date": ["a", "b", "c"], "local_date": ["d1", "d1", "d2"],
                          "y_true": [10.0, 0.0, 4.0], "y_pred": [2.0, -3.0, 5.0]})
    preds["residual"] = preds.y_true - preds.y_pred
    preds["abs_residual"] = preds.residual.abs()
    X = pd.DataFrame({c: [1, 2, 3] for c in PREDICTORS}, index=pd.Index([5, 6, 7], name="row_id"))
    rp = attach_features(preds, X)
    top, distinct = large_residuals(rp)
    assert top.row_id.tolist() == [5, 6, 7] and distinct.row_id.tolist() == [5, 7]
    c = clipping_intervention(rp).iloc[0]
    assert c.n_negative_predictions == 1
    assert c.mae_clipped_at_0 == pytest.approx(np.mean([8, 0, 1]))
    assert c.mae_unclipped == pytest.approx(np.mean([8, 3, 1]))


def test_main_predictions_not_clipped():
    p = _csv("validation/validation_predictions.csv")
    comp = _csv("regression_model_comparison.csv").set_index("family")
    for f, g in p.groupby("family"):
        assert int((g.y_pred < 0).sum()) == comp.loc[f, "val_n_negative_predictions"]


# ----------------------------------------------------------------------------- 13. raw data preservation
def test_raw_csv_unchanged_and_read_only():
    assert sha256_file(GYM_CSV) == GYM_SHA256
    prov = json.loads((OUT / "phase6_provenance.json").read_text())
    assert prov["dataset"]["sha256"] == GYM_SHA256
    split_prov = json.loads((OUT / "splits" / "regression_split_provenance.json").read_text())
    assert split_prov["source_csv"]["sha256"] == GYM_SHA256


# ----------------------------------------------------------------------------- 14. Phase 1-5 preservation
def test_previous_phase_files_unchanged():
    from src.run_phase6 import protected_hashes
    prov = json.loads((OUT / "phase6_provenance.json").read_text())
    now = protected_hashes()
    assert prov["inputs_read_only"] == now
    assert any(k.startswith("results/05_trees_and_ensembles") for k in now)
    assert any(k.startswith("results/04_classification") for k in now)


# ----------------------------------------------------------------------------- 15. reproducible figures / exports
def test_required_outputs_exist():
    for rel in ("audit/dataset_audit.md", "audit/feature_dictionary.md", "splits/regression_split_manifest.csv",
                "splits/regression_split_config.json", "splits/cv_fold_summary.csv",
                "configs/regression_search_spaces.json", "tuning/regression_cv_results.csv",
                "regression_model_comparison.csv", "validation/regression_validation_metrics.csv",
                "configs/selected_regression_hyperparameters.json",
                "regularization/ridge_lasso_coefficient_analysis.csv", "complexity/complexity_curve_data.csv",
                "residual_analysis/large_validation_residuals.csv", "phase6_technical_summary.md",
                "q3_requirements_checklist.md"):
        assert (OUT / rel).exists(), rel


def test_figures_png_pdf_and_captions():
    caps = json.loads((OUT / "figures" / "figure_captions.json").read_text())
    assert len(caps) == 15
    for c in caps:
        for f in c["files"]:
            assert (OUT / "figures" / f).stat().st_size > 0, f
        assert c["caption"]
    from PIL import Image
    with Image.open(OUT / "figures" / "fig_model_comparison.png") as im:
        dpi = im.info.get("dpi", (0, 0))
    assert round(dpi[0]) == 300


def test_saved_models_reproduce_validation_predictions():
    X_val, _ = get_xy("validation")
    p = _csv("validation/validation_predictions.csv")
    for f in FAMILIES:
        model = joblib.load(OUT / "models" / f"{f}.joblib")
        np.testing.assert_allclose(model.predict(X_val), p[p.family == f].y_pred.to_numpy(), rtol=1e-10, atol=1e-10)


def test_complexity_curve_data_complete():
    cx = pd.read_csv(OUT / "complexity/complexity_curve_data.csv", dtype={"complexity_value": str}, keep_default_na=False)
    dt = cx[cx.experiment == "decision_tree_max_depth"]
    assert len(dt) == 26 and set(dt.complexity_value.astype(str)) >= {"1", "25", "None"}
    for c in ("mae_mean", "mae_sd", "train_mae_mean", "rmse_mean", "r2_mean", "gap_mae_mean"):
        assert c in cx and pd.to_numeric(cx[c]).notna().all()
    assert len(cx[cx.experiment == "ols_polynomial_degree"]) == 4


def test_output_hashes_in_provenance_match_files():
    prov = json.loads((OUT / "phase6_provenance.json").read_text())
    assert len(prov["outputs"]) > 30
    for rel, h in prov["outputs"].items():
        assert sha256_file(PROJECT_ROOT / rel) == h, rel
