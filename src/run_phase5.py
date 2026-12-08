"""Phase 5 entry point — Question 4 (decision trees, random forests, boosting, k-NN reference).

    python -m src.run_phase5

Steps: (1) verify raw / processed / split provenance and hash every read-only input (incl. all Phase 4
results), (2) 5-fold CV of all configurations on the training partition (fit-fold + held-out metrics, dense
curves, RF diversity), (3) selection per family (D-017 rule) + criterion alias check, (4) refit on Train and
evaluate once on validation, (5) decision-tree analysis (depth, hyperparameters, small tree, paths),
(6) random-forest and boosting tables, (7) feature importance (built-in vs validation permutation),
(8) timing benchmark, (9) figures, checklist, summary, provenance, output validation.

The test partition is never requested. Nothing from ``src.experiments`` is imported. Settings: D-022 - D-027.
"""

from __future__ import annotations

import json
import os
import platform
import sys
import time
from datetime import datetime, timezone
from importlib.metadata import version

import numpy as np
import pandas as pd

from src.data.load_arff import sha256_file
from src.data.paths import RESULTS_DIR, relpath
from src.protocol.config import POSITIVE_LABEL, RANDOM_STATE
from src.protocol.split_io import cv_splits, get_xy, load_split_manifest
from src.run_phase4 import _md, protected_hashes as _phase4_protected, verify_provenance
from src.trees import figures as F
from src.trees import importance as IMP
from src.trees import interpret as INT
from src.trees.evaluate import refit_and_validate
from src.trees.models import (FAMILIES, FAMILY_NAMES, GRIDS, MAX_N_ESTIMATORS, TREE_FAMILIES, all_configs,
                              family_configs, knn_reference_config, make_pipeline, search_space_record)
from src.trees.timing import N_TIMING_REPEATS, benchmark
from src.trees.tuning import (best_overall, evaluate_config, param_key, run_search, select_best, summarize,
                              summarize_curves)

OUT = RESULTS_DIR / "05_trees_and_ensembles"
PHASE4_OUT = RESULTS_DIR / "04_classification"
SUB = {k: OUT / k for k in ("configs", "tuning", "curves", "validation", "decision_tree", "random_forest", "boosting",
                            "feature_importance", "timing", "figures", "models")}
PACKAGES = ["numpy", "pandas", "scipy", "scikit-learn", "matplotlib", "joblib", "pytest"]
EXCLUDED_FROM_HASHES = (".png", ".pdf", ".joblib")
UNHASHED_NAMES = ("phase5_provenance.json", "phase5_technical_summary.md", "run_config.json")


def protected_hashes() -> dict[str, str]:
    """Phase 1-3 inputs (as in Phase 4) + every Phase 4 output file."""
    h = _phase4_protected()
    h.update({relpath(p): sha256_file(p) for p in sorted(PHASE4_OUT.rglob("*")) if p.is_file()})
    return h


def _pick(summary: pd.DataFrame, family: str, **params) -> pd.DataFrame:
    """Rows of one family whose parameters equal the given values (normalised keys); never empty."""
    s = summary[summary.family == family]
    for k, v in params.items():
        s = s[s[f"param_{k}"].map(param_key) == param_key(v)]
    if s.empty:
        raise RuntimeError(f"no {family} configuration with {params}")
    return s


def _selected_params(selected: pd.DataFrame, family: str) -> dict:
    return json.loads(selected.set_index("family").loc[family, "params"])


def main() -> int:
    t_start = time.perf_counter()
    started = datetime.now(timezone.utc).isoformat(timespec="seconds")
    for d in SUB.values():
        d.mkdir(parents=True, exist_ok=True)

    print("[1/9] provenance")
    prov = verify_provenance()
    protected_before = protected_hashes()
    X, y = get_xy("train")
    folds = cv_splits()
    manifest = load_split_manifest()

    print("[2/9] 5-fold CV of all configurations (training partition only)")
    configs = all_configs()
    (SUB["configs"] / "model_search_spaces.json").write_text(json.dumps(search_space_record(), indent=2, default=str) + "\n",
                                                             encoding="utf-8")
    t0 = time.perf_counter()
    fold_df, oofs, curve_df, div_df = run_search(
        configs, X, y, folds, progress=lambda i, n, c: print(f"   {i:>3}/{n} {c}") if i % 50 == 0 or i == n else None)
    search_seconds = time.perf_counter() - t0
    fold_df.to_csv(SUB["tuning"] / "cv_all_candidates.csv", index=False)
    summary = summarize(fold_df)
    summary.to_csv(SUB["tuning"] / "cv_model_summary.csv", index=False)
    curve_df.to_csv(SUB["curves"] / "cv_complexity_curves_folds.csv", index=False)
    curve_sum = summarize_curves(curve_df)
    curve_sum.to_csv(SUB["curves"] / "cv_complexity_curves_summary.csv", index=False)
    for c in ("max_depth", "max_features"):  # explicit None -> "None" (not an empty CSV cell)
        div_df[c] = div_df[c].map(lambda v: "None" if v is None else v).astype(object)
    div_df.to_csv(SUB["random_forest"] / "rf_diversity_folds.csv", index=False)

    # k-NN reference reproduces the Phase 4 fold metrics (same folds, same configuration)
    knn = knn_reference_config()
    p4 = pd.read_csv(PHASE4_OUT / "tuning" / "cv_all_candidates.csv")
    p4k = p4[p4.config_id == knn["phase4_config_id"]].set_index("fold")
    p5k = fold_df[fold_df.family == "knn_reference"].set_index("fold")
    knn_cv_matches_phase4 = bool(all(np.allclose(p5k[m].to_numpy(), p4k.loc[p5k.index, m].to_numpy(), atol=1e-12)
                                     for m in ("macro_f1", "accuracy", "phishing_f1", "roc_auc", "average_precision")))

    print("[3/9] selection (D-017 rule) + criterion alias check")
    selected = select_best(summary)
    selected = selected.set_index("family").loc[FAMILIES].reset_index()
    selected.to_csv(SUB["tuning"] / "cv_selected_summary.csv", index=False)
    best_tree = best_overall(selected, exclude_families=("knn_reference",))
    sel_oof = pd.concat([oofs[c].assign(family=f, config_id=c) for f, c in zip(selected.family, selected.config_id)],
                        ignore_index=True)
    sel_oof.to_csv(SUB["tuning"] / "cv_selected_oof_predictions.csv", index=False)
    dt_params = _selected_params(selected, "decision_tree")
    alias_rows = []
    for k, (fit, held) in enumerate(folds):
        pr = {}
        for crit in ("entropy", "log_loss"):
            cfg = {"family": "decision_tree", "estimator": "DecisionTreeClassifier", "representation": "onehot_dense",
                   "params": {**dt_params, "criterion": crit}}
            pr[crit] = make_pipeline(cfg).fit(X.iloc[fit], y.to_numpy()[fit])
        te, tl = pr["entropy"].named_steps["clf"].tree_, pr["log_loss"].named_steps["clf"].tree_
        same_tree = bool(te.node_count == tl.node_count and np.array_equal(te.feature, tl.feature)
                         and np.array_equal(te.threshold, tl.threshold) and np.array_equal(te.value, tl.value))
        same_pred = bool(np.array_equal(pr["entropy"].predict(X.iloc[held]), pr["log_loss"].predict(X.iloc[held])))
        alias_rows.append({"fold": k, "identical_tree_structure": same_tree, "identical_heldout_predictions": same_pred})
    alias = {"check": "DecisionTree criterion='entropy' vs 'log_loss' with the other selected DT parameters",
             "selected_dt_params": dt_params, "folds": alias_rows,
             "all_identical": all(r["identical_tree_structure"] and r["identical_heldout_predictions"] for r in alias_rows)}
    (SUB["configs"] / "criterion_alias_check.json").write_text(json.dumps(alias, indent=2, default=str) + "\n", encoding="utf-8")
    (SUB["configs"] / "selected_hyperparameters.json").write_text(json.dumps({
        "selection_rule": "highest mean 5-fold CV Macro-F1; ties (<1e-9) -> lower SD -> earlier grid order (D-017)",
        "selected": {r.family: {"config_id": r.config_id, "estimator": r.estimator, "params": json.loads(r.params),
                                "cv_macro_f1_mean": r.macro_f1_mean, "cv_macro_f1_sd": r.macro_f1_sd,
                                "cv_accuracy_mean": r.accuracy_mean, "cv_accuracy_sd": r.accuracy_sd,
                                "n_tied_on_mean": int(r.n_tied_on_mean), "selection_note": r.selection_note}
                     for r in selected.itertuples()},
        "best_tree_based_by_cv": {"family": best_tree.family, "config_id": best_tree.config_id,
                                  "cv_macro_f1_mean": best_tree.macro_f1_mean},
        "knn_reference": {**knn, "retuned": False, "cv_fold_metrics_equal_phase4": knn_cv_matches_phase4},
        "frozen": True, "selected_using": "training-partition CV only (validation and test not used)",
    }, indent=2, default=str) + "\n", encoding="utf-8")

    print("[4/9] refit on Train, evaluate once on validation")
    X_val, y_val = get_xy("val")
    frames, fitted = refit_and_validate(selected, X, y, X_val, y_val, SUB["models"])
    frames["metrics"].to_csv(SUB["validation"] / "train_and_validation_metrics.csv", index=False)
    frames["class_metrics"].to_csv(SUB["validation"] / "validation_class_metrics.csv", index=False)
    frames["confusion"].to_csv(SUB["validation"] / "confusion_matrices.csv", index=False)
    frames["predictions"].to_csv(SUB["validation"] / "validation_predictions.csv", index=False)
    frames["curves"].to_csv(SUB["validation"] / "validation_roc_pr_curves.csv", index=False)
    p4v = pd.read_csv(PHASE4_OUT / "validation" / "validation_predictions.csv")
    p4v = p4v[p4v.family == "knn"].set_index("row_id")
    p5v = frames["predictions"][frames["predictions"].family == "knn_reference"].set_index("row_id")
    knn_val_matches_phase4 = bool((p5v.y_pred == p4v.loc[p5v.index, "y_pred"]).all()
                                  and np.allclose(p5v.p_phishing, p4v.loc[p5v.index, "p_phishing"], atol=1e-12))

    print("[5/9] decision-tree analysis")
    dt_sum = summary[summary.family == "decision_tree"].copy()
    dt_sum["param_max_depth"] = dt_sum.param_max_depth.map(param_key)
    dt_sum["param_min_samples_leaf"] = dt_sum.param_min_samples_leaf.map(lambda v: int(float(v)))
    keep = ["config_id", "grid_order", "param_criterion", "param_max_depth", "param_min_samples_leaf", "param_ccp_alpha",
            "macro_f1_mean", "macro_f1_sd", "accuracy_mean", "accuracy_sd", "train_macro_f1_mean", "train_accuracy_mean",
            "gap_macro_f1_mean", "gap_accuracy_mean", "tree_depth_mean", "tree_n_leaves_mean", "fit_time_s_mean"]
    dt_sum[keep].to_csv(SUB["decision_tree"] / "dt_hyperparameter_comparison.csv", index=False)
    depth_slice = pd.concat([_pick(summary, "decision_tree", criterion=c, min_samples_leaf=dt_params["min_samples_leaf"],
                                   ccp_alpha=dt_params["ccp_alpha"]) for c in GRIDS["decision_tree"]["criterion"]])
    depth_slice[keep].assign(slice=f"min_samples_leaf={dt_params['min_samples_leaf']}, ccp_alpha={dt_params['ccp_alpha']}") \
        .to_csv(SUB["decision_tree"] / "dt_depth_slice_at_selected.csv", index=False)
    env = []
    for (crit, depth), g in dt_sum.groupby(["param_criterion", "param_max_depth"], sort=False):
        b = select_best(g.assign(family="decision_tree")).iloc[0]
        env.append({"criterion": crit, "max_depth": depth, "best_config_id": b.config_id, "macro_f1_mean": b.macro_f1_mean,
                    "macro_f1_sd": b.macro_f1_sd, "accuracy_mean": b.accuracy_mean, "train_macro_f1_mean": b.train_macro_f1_mean,
                    "train_accuracy_mean": b.train_accuracy_mean, "gap_macro_f1_mean": b.gap_macro_f1_mean})
    pd.DataFrame(env).to_csv(SUB["decision_tree"] / "dt_depth_best_per_depth.csv", index=False)
    marg = []
    for p in ("criterion", "max_depth", "min_samples_leaf", "ccp_alpha"):
        for v, g in dt_sum.groupby(f"param_{p}", sort=False):
            b = select_best(g.assign(family="decision_tree")).iloc[0]
            marg.append({"parameter": p, "value": v, "n_configs": len(g), "best_macro_f1_mean": b.macro_f1_mean,
                         "best_config_id": b.config_id, "mean_of_macro_f1_means": g.macro_f1_mean.mean(),
                         "best_accuracy_mean": b.accuracy_mean, "mean_gap_macro_f1": g.gap_macro_f1_mean.mean()})
    pd.DataFrame(marg).to_csv(SUB["decision_tree"] / "dt_parameter_marginals.csv", index=False)
    crit_cmp = []
    for d_ in GRIDS["decision_tree"]["max_depth"]:
        for msl in GRIDS["decision_tree"]["min_samples_leaf"]:
            for ccp in GRIDS["decision_tree"]["ccp_alpha"]:
                g = _pick(summary, "decision_tree", max_depth=d_, min_samples_leaf=msl, ccp_alpha=ccp).set_index("param_criterion")
                crit_cmp.append({"max_depth": "None" if d_ is None else d_, "min_samples_leaf": msl, "ccp_alpha": ccp,
                                 "gini_macro_f1_mean": g.loc["gini", "macro_f1_mean"],
                                 "entropy_macro_f1_mean": g.loc["entropy", "macro_f1_mean"],
                                 "entropy_minus_gini": g.loc["entropy", "macro_f1_mean"] - g.loc["gini", "macro_f1_mean"]})
    pd.DataFrame(crit_cmp).to_csv(SUB["decision_tree"] / "dt_criterion_paired_comparison.csv", index=False)
    small_cfg = INT.small_tree_config(dt_params["criterion"])
    small_recs, _, _, _ = evaluate_config(small_cfg, X, y, folds, with_curves=False)
    small_folds = pd.DataFrame(small_recs)
    small_folds.to_csv(SUB["decision_tree"] / "small_tree_cv_folds.csv", index=False)
    small = make_pipeline(small_cfg).fit(X, y.to_numpy())
    small_nodes = INT.tree_nodes(small)
    small_nodes.to_csv(SUB["decision_tree"] / "small_tree_nodes.csv", index=False)
    small_paths = INT.leaf_paths(small, X, y, f"small tree (depth {INT.SMALL_TREE_DEPTH}, {dt_params['criterion']})")
    small_paths.to_csv(SUB["decision_tree"] / "small_tree_decision_paths.csv", index=False)
    (SUB["decision_tree"] / "small_tree_export_text.txt").write_text(INT.tree_text(small), encoding="utf-8")
    sel_paths = INT.leaf_paths(fitted["decision_tree"], X, y, "selected (tuned) decision tree")
    sel_paths.sort_values(["n_train_rows", "leaf_node_id"], ascending=[False, True]).head(10) \
        .to_csv(SUB["decision_tree"] / "selected_tree_largest_leaves_paths.csv", index=False)
    sel_tree = fitted["decision_tree"].named_steps["clf"]
    small_info = {"config": small_cfg, "fitted_on": "training partition (7,731 rows)",
                  "cv_macro_f1_mean": float(small_folds.macro_f1.mean()), "cv_macro_f1_sd": float(small_folds.macro_f1.std(ddof=1)),
                  "cv_accuracy_mean": float(small_folds.accuracy.mean()), "cv_accuracy_sd": float(small_folds.accuracy.std(ddof=1)),
                  "n_leaves": int(small.named_steps["clf"].get_n_leaves()), "depth": int(small.named_steps["clf"].get_depth()),
                  "validation": "not evaluated (D-024)",
                  "selected_tree": {"depth": int(sel_tree.get_depth()), "n_leaves": int(sel_tree.get_n_leaves())}}
    (SUB["decision_tree"] / "small_tree_info.json").write_text(json.dumps(small_info, indent=2, default=str) + "\n", encoding="utf-8")

    print("[6/9] random-forest and boosting tables")
    rf_p = _selected_params(selected, "random_forest")
    rf_cols = ["config_id", "param_n_estimators", "param_max_depth", "param_max_features", "macro_f1_mean", "macro_f1_sd",
               "accuracy_mean", "accuracy_sd", "train_macro_f1_mean", "train_accuracy_mean", "gap_macro_f1_mean",
               "gap_accuracy_mean", "fit_time_s_mean", "predict_time_s_mean"]
    rf_sum = summary[summary.family == "random_forest"]
    rf_sum[rf_cols].to_csv(SUB["random_forest"] / "rf_hyperparameter_comparison.csv", index=False)
    _pick(summary, "random_forest", max_depth=rf_p["max_depth"], max_features=rf_p["max_features"])[rf_cols] \
        .to_csv(SUB["random_forest"] / "rf_n_estimators_slice_at_selected.csv", index=False)
    _pick(summary, "random_forest", n_estimators=rf_p["n_estimators"])[rf_cols] \
        .to_csv(SUB["random_forest"] / "rf_depth_by_max_features_at_selected_n.csv", index=False)
    _pick(summary, "random_forest", n_estimators=rf_p["n_estimators"], max_depth=rf_p["max_depth"])[rf_cols] \
        .to_csv(SUB["random_forest"] / "rf_max_features_at_selected.csv", index=False)
    div_metrics = [c for c in div_df.columns if c.startswith(("mean_", "forest_", "sd_single"))]
    div_sum = div_df.groupby(["max_depth", "max_features"], dropna=False, sort=False)[div_metrics].agg(["mean", "std"])
    div_sum.columns = [f"{a}_{'mean' if b == 'mean' else 'sd'}_over_folds" for a, b in div_sum.columns]
    div_sum = div_sum.reset_index()
    div_sum["n_estimators"] = MAX_N_ESTIMATORS
    div_sum.to_csv(SUB["random_forest"] / "rf_diversity_summary.csv", index=False)
    b_cols = ["family", "config_id", "param_n_estimators", "param_learning_rate", "macro_f1_mean", "macro_f1_sd",
              "accuracy_mean", "accuracy_sd", "train_macro_f1_mean", "train_accuracy_mean", "gap_macro_f1_mean",
              "gap_accuracy_mean", "fit_time_s_mean", "predict_time_s_mean"]
    summary[summary.family.isin(["adaboost", "gradient_boosting"])][b_cols] \
        .to_csv(SUB["boosting"] / "boosting_hyperparameter_comparison.csv", index=False)
    # curve points at grid n must equal the independent grid fits (D-023)
    curve_checks = []
    for fam in ("random_forest", "adaboost", "gradient_boosting"):
        for cid in curve_df[curve_df.family == fam].config_id.unique():
            base = json.loads(summary.set_index("config_id").loc[cid, "params"])
            for n in [m for m in GRIDS[fam]["n_estimators"] if m < MAX_N_ESTIMATORS]:
                other = summary[(summary.family == fam) & (summary.params == json.dumps({**base, "n_estimators": n}, sort_keys=True))]
                c = curve_df[(curve_df.config_id == cid) & (curve_df.split == "heldout") & (curve_df.n_estimators == n)].sort_values("fold")
                f = fold_df[fold_df.config_id == other.config_id.iloc[0]].sort_values("fold")
                curve_checks.append({"family": fam, "curve_config": cid, "n_estimators": n,
                                     "equal_to_independent_fit": bool(np.allclose(c.macro_f1.to_numpy(), f.macro_f1.to_numpy(), atol=1e-12)
                                                                      and np.allclose(c.accuracy.to_numpy(), f.accuracy.to_numpy(), atol=1e-12))})
    curve_checks = pd.DataFrame(curve_checks)
    curve_checks.to_csv(SUB["curves"] / "curve_vs_grid_consistency.csv", index=False)

    print("[7/9] feature importance (built-in vs validation permutation)")
    names = FAMILY_NAMES
    bcol, bfeat = IMP.builtin_importance(fitted, TREE_FAMILIES, names)
    bcol.to_csv(SUB["feature_importance"] / "builtin_importance_transformed_columns.csv", index=False)
    bfeat.to_csv(SUB["feature_importance"] / "builtin_importance_original_features.csv", index=False)
    perm, perm_raw = IMP.permutation(fitted, TREE_FAMILIES, names, X_val, y_val)
    perm.to_csv(SUB["feature_importance"] / "permutation_importance_validation.csv", index=False)
    perm_raw.to_csv(SUB["feature_importance"] / "permutation_importance_validation_repeats.csv", index=False)
    cv_pairs = IMP.cramers_v_train(X)
    cv_pairs.to_csv(SUB["feature_importance"] / "feature_pair_cramers_v_train.csv", index=False)
    grouped = IMP.grouped_permutation(fitted, TREE_FAMILIES, names, X_val, y_val, cv_pairs.head(IMP.N_PAIRS))
    grouped.to_csv(SUB["feature_importance"] / "grouped_permutation_associated_pairs.csv", index=False)
    rank_tab, rank_corr = IMP.rank_comparison(bfeat, perm, cv_pairs)
    rank_tab.to_csv(SUB["feature_importance"] / "importance_rank_comparison.csv", index=False)
    rank_corr.to_csv(SUB["feature_importance"] / "importance_rank_agreement.csv", index=False)
    (SUB["feature_importance"] / "permutation_procedure.json").write_text(json.dumps({
        **IMP.PROCEDURE, "grouped_pairs": {"selection": f"top {IMP.N_PAIRS} feature pairs by Cramér's V on the training partition",
                                           "routine": "own: identical row permutations (np.random.RandomState(42), 30 repeats) "
                                                      "for the individual and the joint permutation"},
        "builtin": "feature_importances_ (impurity-based; training data); original-feature value = sum over its one-hot columns",
        "sd": "standard deviation over repeats with ddof=0 (sklearn convention)"}, indent=2) + "\n", encoding="utf-8")

    print("[8/9] timing benchmark")
    t_raw, t_sum = benchmark(selected, X, y, X_val)
    t_raw.to_csv(SUB["timing"] / "timing_benchmark_raw.csv", index=False)
    t_sum.to_csv(SUB["timing"] / "timing_benchmark_summary.csv", index=False)
    cv_cost = (fold_df.groupby(["family", "config_id"], sort=False)
               .agg(fit_time_s_mean=("fit_time_s", "mean"), predict_time_s_mean=("predict_time_s", "mean"),
                    predict_proba_time_s_mean=("predict_proba_time_s", "mean"), n_fit_rows_mean=("n_fit_rows", "mean"),
                    n_heldout_rows_mean=("n_heldout_rows", "mean")).reset_index())
    cv_cost.to_csv(SUB["timing"] / "cv_fold_costs.csv", index=False)

    # main comparison table (CV, training and validation kept in separate, prefixed columns)
    vm = frames["metrics"]
    val = vm[vm.data == "validation"].set_index("family")
    trn = vm[vm.data != "validation"].set_index("family")
    ts = t_sum.set_index("family")
    comp = []
    for r in selected.itertuples():
        f = r.family
        comp.append({"family": f, "model": FAMILY_NAMES[f], "config_id": r.config_id,
                     "cv_macro_f1_mean": r.macro_f1_mean, "cv_macro_f1_sd": r.macro_f1_sd,
                     "cv_accuracy_mean": r.accuracy_mean, "cv_accuracy_sd": r.accuracy_sd,
                     "cv_train_fold_macro_f1_mean": r.train_macro_f1_mean, "cv_train_fold_accuracy_mean": r.train_accuracy_mean,
                     "cv_gap_macro_f1_mean": r.gap_macro_f1_mean,
                     "train_resub_macro_f1": trn.loc[f, "macro_f1"], "train_resub_accuracy": trn.loc[f, "accuracy"],
                     "val_macro_f1": val.loc[f, "macro_f1"], "val_accuracy": val.loc[f, "accuracy"],
                     "val_phishing_precision": val.loc[f, "phishing_precision"], "val_phishing_recall": val.loc[f, "phishing_recall"],
                     "val_phishing_f1": val.loc[f, "phishing_f1"], "val_roc_auc": val.loc[f, "roc_auc"],
                     "val_average_precision": val.loc[f, "average_precision"],
                     "val_tp_true-1_pred-1": int(val.loc[f, "true_-1_pred_-1"]), "val_fn_true-1_pred1": int(val.loc[f, "true_-1_pred_1"]),
                     "val_fp_true1_pred-1": int(val.loc[f, "true_1_pred_-1"]), "val_tn_true1_pred1": int(val.loc[f, "true_1_pred_1"]),
                     "fit_time_s_median": ts.loc[f, "fit_time_s_median"], "predict_time_s_median": ts.loc[f, "predict_time_s_median"],
                     "cv_fit_time_s_mean": r.fit_time_s_mean, "cv_predict_time_s_mean": r.predict_time_s_mean})
    comp = pd.DataFrame(comp)
    comp.to_csv(OUT / "model_comparison.csv", index=False)

    print("[9/9] figures, documentation, validation")
    rd = lambda p: pd.read_csv(p)  # noqa: E731
    captions: list = []
    fig = SUB["figures"]
    s_all = rd(SUB["tuning"] / "cv_model_summary.csv")
    sel_s = rd(SUB["tuning"] / "cv_selected_summary.csv")
    F.model_comparison(rd(OUT / "model_comparison.csv"), fig / "fig_model_comparison", captions)
    F.confusion_matrices(rd(SUB["validation"] / "confusion_matrices.csv"), fig / "fig_confusion_matrices", captions)
    F.roc_pr(rd(SUB["validation"] / "validation_roc_pr_curves.csv"), rd(OUT / "model_comparison.csv"),
             float((y_val == POSITIVE_LABEL).mean()), fig / "fig_roc_pr_curves", captions)
    F.timing(rd(SUB["timing"] / "timing_benchmark_raw.csv"), fig / "fig_timing", captions)
    F.dt_depth(rd(SUB["decision_tree"] / "dt_depth_slice_at_selected.csv"), dt_params, fig / "fig_dt_depth_curves", captions)
    F.dt_hyperparameters(s_all[s_all.family == "decision_tree"], dt_params, fig / "fig_dt_hyperparameters", captions)
    F.small_tree(rd(SUB["decision_tree"] / "small_tree_nodes.csv"), small_info, fig / "fig_dt_small_tree", captions)
    F.rf_n_estimators(rd(SUB["curves"] / "cv_complexity_curves_summary.csv"), s_all, rf_p, fig / "fig_rf_n_estimators", captions)
    F.rf_depth(rd(SUB["random_forest"] / "rf_depth_by_max_features_at_selected_n.csv"), rf_p, fig / "fig_rf_depth", captions)
    F.rf_max_features(rd(SUB["random_forest"] / "rf_max_features_at_selected.csv"), rd(SUB["random_forest"] / "rf_diversity_summary.csv"),
                      rf_p, fig / "fig_rf_max_features_diversity", captions)
    F.boosting_complexity(rd(SUB["curves"] / "cv_complexity_curves_summary.csv"), s_all, sel_s, fig / "fig_boosting_complexity", captions)
    F.boosting_cost(s_all, fig / "fig_boosting_cost", captions)
    F.importance(rd(SUB["feature_importance"] / "importance_rank_comparison.csv"), fig / "fig_feature_importance", captions)
    F.importance_ranks(rd(SUB["feature_importance"] / "importance_rank_comparison.csv"),
                       rd(SUB["feature_importance"] / "importance_rank_agreement.csv"), fig / "fig_importance_rank_comparison", captions)
    (fig / "figure_captions.json").write_text(json.dumps(captions, indent=2) + "\n", encoding="utf-8")

    runtime = time.perf_counter() - t_start
    versions = {p: version(p) for p in PACKAGES}
    env = {"python": platform.python_version(), "platform": platform.platform(), "machine": platform.machine(),
           "processor": platform.processor(), "cpu_count": os.cpu_count()}
    run_cfg = {"generated_utc": started, "generator": "python -m src.run_phase5", "random_state": RANDOM_STATE,
               "positive_label": POSITIVE_LABEL,
               "partitions_used": {"train": len(X), "validation": len(X_val), "test": "not accessed"},
               "cv": "frozen manifest column cv_fold (5 folds, StratifiedGroupKFold, seed 42)",
               "n_configurations": {f: len(family_configs(f)) for f in FAMILIES}, "n_cv_fits": len(fold_df),
               "packages": versions, "environment": env, "decision_log": ["D-017", "D-022", "D-023", "D-024", "D-025", "D-026", "D-027"],
               "input_provenance": prov, "search_runtime_s": search_seconds, "total_runtime_s": runtime,
               "timing_repeats": N_TIMING_REPEATS}
    (SUB["configs"] / "run_config.json").write_text(json.dumps(run_cfg, indent=2, default=str) + "\n", encoding="utf-8")

    ctx = dict(summary=summary, selected=selected, best_tree=best_tree, comp=comp, frames=frames, fold_df=fold_df,
               alias=alias, knn_cv=knn_cv_matches_phase4, knn_val=knn_val_matches_phase4, curve_checks=curve_checks,
               small_info=small_info, small_paths=small_paths, div_sum=div_sum, rank_corr=rank_corr, grouped=grouped,
               perm=perm, t_sum=t_sum, runtime=runtime, search_seconds=search_seconds, versions=versions, env=env,
               captions=captions, n_val=len(X_val), rf_p=rf_p, dt_params=dt_params)
    write_checklist(ctx, OUT / "q4_requirements_checklist.md")
    write_summary(ctx, OUT / "phase5_technical_summary.md")

    problems = []
    if protected_hashes() != protected_before:
        problems.append("a raw / split / Phase 1-4 file changed during the run")
    if len(fold_df) != len(configs) * 5:
        problems.append(f"expected {len(configs) * 5} CV fits")
    if (fold_df.status != "ok").any():
        problems.append(f"{int((fold_df.status != 'ok').sum())} CV fits failed (recorded in cv_all_candidates.csv)")
    if set(frames["predictions"].row_id) != set(manifest.loc[manifest.partition == "val", "row_id"]):
        problems.append("validation predictions do not match validation rows")
    if not knn_cv_matches_phase4 or not knn_val_matches_phase4:
        problems.append("k-NN reference does not reproduce Phase 4")
    if not curve_checks.equal_to_independent_fit.all():
        problems.append("dense curve points differ from independent grid fits")
    outputs = sorted(p for p in OUT.rglob("*") if p.is_file() and p.suffix not in EXCLUDED_FROM_HASHES
                     and p.name not in UNHASHED_NAMES)
    (OUT / "phase5_provenance.json").write_text(json.dumps({
        "generated_utc": started, "generator": "python -m src.run_phase5", "packages": versions, "environment": env,
        "inputs_read_only": protected_before, "outputs": {relpath(p): sha256_file(p) for p in outputs},
        "note": "PNG/PDF figures, joblib models, run_config.json and the technical summary (timestamps, timings) are "
                "excluded from output hashes; timing columns in the CSVs below vary between runs",
    }, indent=2) + "\n", encoding="utf-8")
    if problems:
        print("OUTPUT VALIDATION FAILED:\n  " + "\n  ".join(problems), file=sys.stderr)
        return 1
    print(f"done in {runtime:.1f} s (search {search_seconds:.1f} s)")
    print(comp[["model", "cv_macro_f1_mean", "cv_accuracy_mean", "val_macro_f1", "val_accuracy"]].round(4).to_string(index=False))
    return 0


# --------------------------------------------------------------------------- #
def write_checklist(ctx, path):
    o = relpath(OUT)
    n = {f: len(family_configs(f)) for f in FAMILIES}
    lines = [
        "# Question 4 — technical evidence checklist",
        "",
        "Generated by `python -m src.run_phase5`. Lists artifacts per Q4 sub-question. No interpretation.",
        "Wording checked against the local course PDF (Question 4 a–e).",
        "",
        "| Part | Requirement | Status | Artifacts | Student must write |",
        "|---|---|---|---|---|",
        f"| Q4(a) | Decision Tree, Random Forest, AdaBoost, Gradient Boosting + strongest non-tree Q2 classifier as reference; consistent protocol | Done (same frozen folds, same selection rule D-017, one validation evaluation each; k-NN not retuned, reproduces Phase 4: CV {ctx['knn_cv']}, validation {ctx['knn_val']}) | `{o}/model_comparison.csv`, `{o}/tuning/`, `{o}/validation/`, `{o}/configs/`, `{o}/figures/fig_model_comparison.*`, `fig_confusion_matrices.*`, `fig_roc_pr_curves.*` | Comparison of the models |",
        f"| Q4(b) | Gini vs entropy/log loss; tune max_depth, min_samples_leaf + one more control; visualise a small tree; interpret ≥3 decision paths | Done ({n['decision_tree']} DT configurations; ccp_alpha as further control; log_loss = entropy checked: {ctx['alias']['all_identical']}; {len(ctx['small_paths'])} leaf paths of the depth-3 tree) | `{o}/decision_tree/` (comparison, depth slice, best per depth, marginals, paired criterion comparison, small tree nodes/paths/text, largest leaves of the tuned tree), `{o}/configs/criterion_alias_check.json`, figures `fig_dt_depth_curves.*`, `fig_dt_hyperparameters.*`, `fig_dt_small_tree.*` | Interpretation of ≥3 decision paths; criterion and complexity discussion |",
        f"| Q4(c) | RF: number of trees, max depth, max features; training and validation behaviour; bagging / feature subsampling vs variance and tree correlation | Done ({n['random_forest']} RF configurations; dense 1–{MAX_N_ESTIMATORS}-tree curves; diversity quantities per (depth, max_features)) | `{o}/random_forest/`, `{o}/curves/`, figures `fig_rf_n_estimators.*`, `fig_rf_depth.*`, `fig_rf_max_features_diversity.*` | Explanation of variance and tree correlation |",
        f"| Q4(d) | AdaBoost and Gradient Boosting: n_estimators, learning rate; ≥1 plot vs ensemble complexity; sequential vs bagged learners | Done ({n['adaboost']} + {n['gradient_boosting']} configurations; staged curves 1–{MAX_N_ESTIMATORS}) | `{o}/boosting/`, `{o}/curves/`, figures `fig_boosting_complexity.*`, `fig_boosting_cost.*` | Sequential error correction vs independent bagged learners |",
        f"| Q4(e) | Macro-F1, accuracy, training / inference time, feature importance; permutation importance on held-out validation vs built-in; ≥2 cases where importance misleads; no test influence | Done (permutation: 30 repeats, seed 42, Macro-F1 and accuracy; not used for tuning) | `{o}/model_comparison.csv`, `{o}/timing/`, `{o}/feature_importance/` (built-in per column / per feature, permutation summary + repeats, rank comparison, associated-pair grouped permutation, Cramér's V, procedure), figures `fig_timing.*`, `fig_feature_importance.*`, `fig_importance_rank_comparison.*` | ≥2 cases where importance can mislead, using the evidence files |",
        "",
        "Test partition: not accessed. Phase 3 invalid demonstration code: not imported. Phase 1–4 artifacts hashed before and after the run.",
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_summary(ctx, path):
    comp = ctx["comp"]
    sel = ctx["selected"]
    st = sel[["family", "config_id", "macro_f1_mean", "macro_f1_sd", "accuracy_mean", "accuracy_sd", "n_tied_on_mean",
              "n_warnings_total"]]
    c1 = comp[["model", "cv_macro_f1_mean", "cv_macro_f1_sd", "cv_accuracy_mean", "cv_accuracy_sd", "train_resub_macro_f1",
               "train_resub_accuracy", "val_macro_f1", "val_accuracy"]]
    c2 = comp[["model", "val_phishing_precision", "val_phishing_recall", "val_phishing_f1", "val_roc_auc",
               "val_average_precision", "fit_time_s_median", "predict_time_s_median"]]
    cf = comp[["model", "val_tp_true-1_pred-1", "val_fn_true-1_pred1", "val_fp_true1_pred-1", "val_tn_true1_pred1"]]
    rc = ctx["rank_corr"][["model", "spearman_rho_builtin_vs_permutation", "top10_overlap", "n_features_builtin_zero",
                           "n_features_permutation_within_2sd_of_zero"]]
    warn = ctx["fold_df"][ctx["fold_df"].n_warnings > 0]
    lines = [
        "# Phase 5 — technical summary (factual)",
        "",
        "Generated by `python -m src.run_phase5`. Numbers copied from this run. No interpretation.",
        "",
        "## Protocol",
        "",
        f"- Training partition (7,731 rows), frozen 5-fold group-aware CV; {len(ctx['summary'])} configurations, "
        f"{len(ctx['fold_df'])} CV fits. Representation: dense one-hot (68 columns) fitted per fit set.",
        "- Selection: highest mean CV Macro-F1 per family (ties -> lower SD -> grid order; D-017). Refit on Train, evaluated "
        f"once on validation ({ctx['n_val']:,} rows). Test partition not accessed.",
        f"- k-NN reference: Phase 4 configuration, not retuned; CV fold metrics equal Phase 4: {ctx['knn_cv']}; validation "
        f"predictions equal Phase 4: {ctx['knn_val']}.",
        f"- CV fits with warnings: {len(warn)}; failed fits: {int((ctx['fold_df'].status != 'ok').sum())}.",
        f"- Dense-curve points equal the independent grid fits: {bool(ctx['curve_checks'].equal_to_independent_fit.all())} "
        f"({len(ctx['curve_checks'])} checks).",
        f"- DecisionTree criterion 'entropy' vs 'log_loss' identical in all folds: {ctx['alias']['all_identical']}.",
        "",
        "## Selected configurations (training CV)",
        "",
        _md(st),
        "",
        "## Main comparison (CV = training-partition 5-fold; train = resubstitution of the full-Train refit; val = validation)",
        "",
        _md(c1),
        "",
        _md(c2, fmt="{:.4f}"),
        "",
        "Timing: median of 5 sequential refits on the full training partition / predictions on validation, single-threaded.",
        "",
        "### Confusion matrices (validation; Phishing = -1 positive)",
        "",
        _md(cf, fmt="{:.0f}"),
        "",
        "## Small tree (visualisation aid, D-024)",
        "",
        f"- Depth {ctx['small_info']['depth']}, {ctx['small_info']['n_leaves']} leaves, criterion {ctx['dt_params']['criterion']}; "
        f"training CV Macro-F1 {ctx['small_info']['cv_macro_f1_mean']:.4f} ± {ctx['small_info']['cv_macro_f1_sd']:.4f}, "
        f"accuracy {ctx['small_info']['cv_accuracy_mean']:.4f} ± {ctx['small_info']['cv_accuracy_sd']:.4f}. Not evaluated on validation.",
        f"- Selected (tuned) tree refitted on Train: depth {ctx['small_info']['selected_tree']['depth']}, "
        f"{ctx['small_info']['selected_tree']['n_leaves']} leaves.",
        "",
        "## Feature importance agreement (built-in vs validation permutation, Macro-F1)",
        "",
        _md(rc),
        "",
        "## Environment",
        "",
        f"- Python {ctx['env']['python']}, {ctx['env']['platform']}, {ctx['env']['cpu_count']} CPUs",
        "- " + ", ".join(f"{k} {v}" for k, v in ctx["versions"].items()),
        f"- Runtime: total {ctx['runtime']:.1f} s, CV search {ctx['search_seconds']:.1f} s",
        "",
        "## Figures",
        "",
    ] + [f"- `figures/{c['figure']}` (.png 300 dpi, .pdf): {c['caption']}" for c in ctx["captions"]]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    raise SystemExit(main())
