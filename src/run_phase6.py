"""Phase 6 entry point — Question 3 (numerical regression on the Gym Crowdedness dataset).

    python -m src.run_phase6                 # everything (audit, protocol, experiments)
    python -m src.run_phase6 --stage audit   # Phase 6A audit + frozen temporal protocol only (no model)

Steps: (1) provenance: Gym CSV hash, phishing raw / split hashes, hashes of every Phase 1-5 artifact;
(2) audit (all rows, descriptive); (3) chronological split + expanding-window CV (frozen on first run, verified
afterwards); (4) CV of all configurations on Train; (5) complexity experiments; (6) refit + one validation
evaluation per selected model; (7) regularization evidence (Train only); (8) validation residual analysis;
(9) timing; (10) figures, checklist, summary, provenance, output validation.

The regression test partition is never requested. Nothing from ``src.experiments`` is imported. Settings:
D-029 - D-036.
"""

from __future__ import annotations

import argparse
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
from src.regression import complexity as CX
from src.regression import figures as F
from src.regression import protocol as PR
from src.regression import regularization as REG
from src.regression import residuals as RES
from src.regression.audit import _md, run_audit
from src.regression.data import (GYM_CSV, GYM_ORIGIN, GYM_SHA256, MANIFEST_CSV, OUT, PREDICTORS, TARGET, cv_folds,
                                 get_meta, get_xy, load_manifest, load_raw, verify_raw)
from src.regression.evaluate import refit_and_validate
from src.regression.metrics import METRICS
from src.regression.models import FAMILIES, FAMILY_NAMES, all_configs, search_space_record
from src.regression.preprocessing import LINEAR_REPRESENTATIONS
from src.regression.timing import N_TIMING_REPEATS, benchmark
from src.regression.tuning import run_search, select_best, summarize
from src.run_phase4 import verify_provenance
from src.run_phase5 import protected_hashes as _phase5_protected

PHASE5_OUT = RESULTS_DIR / "05_trees_and_ensembles"
SUB = {k: OUT / k for k in ("audit", "splits", "preprocessing", "tuning", "validation", "regularization", "complexity",
                            "residual_analysis", "figures", "models", "configs", "timing")}
PACKAGES = ["numpy", "pandas", "scipy", "scikit-learn", "matplotlib", "joblib", "pytest"]
EXCLUDED_FROM_HASHES = (".png", ".pdf", ".joblib")
UNHASHED_NAMES = ("phase6_provenance.json", "phase6_technical_summary.md", "run_config.json")


def protected_hashes() -> dict[str, str]:
    """Phase 1-4 inputs/outputs (as in Phase 5) + every Phase 5 output file."""
    h = _phase5_protected()
    h.update({relpath(p): sha256_file(p) for p in sorted(PHASE5_OUT.rglob("*")) if p.is_file()})
    return h


def _json(path, obj):
    path.write_text(json.dumps(obj, indent=2, default=str) + "\n", encoding="utf-8")


# ----------------------------------------------------------------------------- stage: audit + protocol
def stage_audit(captions: list) -> dict:
    df = load_raw()
    res = run_audit(df, SUB["audit"])
    F.target_distribution(df[TARGET], res["tables"]["target_by_hour.csv"], SUB["figures"] / "fig_target_distribution", captions)
    pear = res["tables"]["correlation_matrix_pearson.csv"].set_index("column")
    F.correlation_heatmap(pear, SUB["figures"] / "fig_correlation_heatmap", captions)
    status = PR.freeze_or_verify(df)
    m = load_manifest()
    PR.split_summary(m).to_csv(SUB["splits"] / "split_summary.csv", index=False)
    PR.boundary_gaps(m).to_csv(SUB["splits"] / "boundary_gaps.csv", index=False)
    PR.block_summary(m).to_csv(SUB["splits"] / "cv_block_summary.csv", index=False)
    y_train_only = df.loc[m[m.partition == "train"].row_id, TARGET]  # target statistics for Train rows only
    PR.cv_fold_summary(m, y_train_only).to_csv(SUB["splits"] / "cv_fold_summary.csv", index=False)
    F.temporal_coverage(res["tables"]["daily_coverage.csv"], m, res["tables"]["large_sampling_gaps.csv"],
                        SUB["figures"] / "fig_temporal_coverage", captions)
    F.cv_scheme(m, SUB["figures"] / "fig_cv_scheme", captions)
    return {"audit": res["summary"], "split_status": status["status"]}


# ----------------------------------------------------------------------------- stage: experiments
def stage_experiments(captions: list, timings: dict) -> dict:
    X, y = get_xy("train")
    X_val, y_val = get_xy("validation")
    meta_val = get_meta("validation")
    folds = cv_folds()
    _preprocessing_record(X)

    print("[4/10] CV of all configurations (training partition, expanding window)")
    configs = all_configs()
    _json(SUB["configs"] / "regression_search_spaces.json", search_space_record())
    t0 = time.perf_counter()
    fold_df, oofs = run_search(configs, X, y, folds,
                               progress=lambda i, n, c: print(f"   {i:>3}/{n} {c}") if i % 40 == 0 or i == n else None)
    timings["cv_search_s"] = time.perf_counter() - t0
    fold_df.to_csv(SUB["tuning"] / "regression_cv_results.csv", index=False)
    summary = summarize(fold_df)
    summary.to_csv(SUB["tuning"] / "regression_cv_summary.csv", index=False)
    selected = select_best(summary).set_index("family").loc[FAMILIES].reset_index()
    selected.to_csv(SUB["tuning"] / "cv_selected_summary.csv", index=False)
    _json(SUB["configs"] / "selected_regression_hyperparameters.json",
          {r.family: {"config_id": r.config_id, "representation": r.representation, "params": json.loads(r.params),
                      "cv_mae_mean": r.mae_mean, "cv_mae_sd": r.mae_sd, "n_tied_on_mean": int(r.n_tied_on_mean)}
           for r in selected.itertuples()} | {"selection_rule": search_space_record()["selection"]})
    meta_train = get_meta("train")
    sel_oof = pd.concat([oofs[c].assign(family=f, config_id=c) for f, c in zip(selected.family, selected.config_id)],
                        ignore_index=True)
    sel_oof["row_id"] = meta_train.row_id.to_numpy()[sel_oof.position]
    sel_oof["residual"] = sel_oof.y_true - sel_oof.y_pred
    sel_oof.to_csv(SUB["tuning"] / "cv_selected_oof_predictions.csv", index=False)

    print("[5/10] complexity experiments (descriptive)")
    cx_folds, cx = CX.run_complexity(X, y, folds)
    cx_folds.to_csv(SUB["complexity"] / "complexity_curve_folds.csv", index=False)
    cx.to_csv(SUB["complexity"] / "complexity_curve_data.csv", index=False)
    dt_sum = summary[summary.family == "decision_tree"]
    dt_sum.to_csv(SUB["complexity"] / "decision_tree_grid_summary.csv", index=False)
    summary[summary.family == "random_forest"].to_csv(SUB["complexity"] / "random_forest_grid_summary.csv", index=False)

    print("[6/10] refit on Train, evaluate once on validation")
    metrics, preds, fitted = refit_and_validate(selected, X, y, X_val, y_val, meta_val, SUB["models"])
    metrics.to_csv(SUB["validation"] / "regression_validation_metrics.csv", index=False)
    preds.to_csv(SUB["validation"] / "validation_predictions.csv", index=False)

    print("[7/10] regularization evidence (Train only)")
    corr = REG.correlated_predictors(X)
    corr["pairs"].to_csv(SUB["regularization"] / "correlated_predictors_train.csv", index=False)
    corr["vif"].to_csv(SUB["regularization"] / "vif_train.csv", index=False)
    corr["pearson"].reset_index(names="column").to_csv(SUB["regularization"] / "correlation_matrix_train_pearson.csv", index=False)
    sel_rep = selected.set_index("family").representation
    reps = [REG.COEF_REPRESENTATION] + sorted({sel_rep["ridge"], sel_rep["lasso"]} - {REG.COEF_REPRESENTATION})
    paths, psums, cmps, cinfo = [], [], [], {}
    for rep in reps:
        for fam in ("ridge", "lasso"):
            p, ps = REG.coefficient_paths(fam, rep, X, y)
            paths.append(p), psums.append(ps)
        best_alpha = {fam: float(summary[(summary.family == fam) & (summary.representation == rep)]
                                 .sort_values(["mae_mean", "mae_sd", "grid_order"]).param_alpha.iloc[0])
                      for fam in ("ridge", "lasso")}
        cmp, info = REG.coefficient_comparison(rep, best_alpha["ridge"], best_alpha["lasso"], X, y)
        cmp["alpha_rule"] = "lowest mean CV MAE within this representation (D-034)"
        cmps.append(cmp)
        cinfo[rep] = info
    paths, psums, cmps = pd.concat(paths), pd.concat(psums), pd.concat(cmps)
    paths.to_csv(SUB["regularization"] / "ridge_lasso_coefficient_paths.csv", index=False)
    psums.to_csv(SUB["regularization"] / "coefficient_path_summary.csv", index=False)
    cmps.to_csv(SUB["regularization"] / "ridge_lasso_coefficient_analysis.csv", index=False)
    _json(SUB["regularization"] / "coefficient_comparison_info.json", cinfo)
    lin = summary[summary.family.isin(["ols", "ridge", "lasso"])]
    lin.to_csv(SUB["regularization"] / "linear_models_cv_summary.csv", index=False)

    print("[8/10] validation residual analysis")
    rp = RES.attach_features(preds, X_val)
    top, distinct = RES.large_residuals(rp)
    top.to_csv(SUB["residual_analysis"] / "large_validation_residuals.csv", index=False)
    distinct.to_csv(SUB["residual_analysis"] / "large_validation_residuals_distinct_dates.csv", index=False)
    patterns = RES.pattern_tables(rp)
    patterns.to_csv(SUB["residual_analysis"] / "residual_patterns.csv", index=False)
    RES.top_share(rp).to_csv(SUB["residual_analysis"] / "top100_residual_concentration.csv", index=False)
    clip = RES.clipping_intervention(rp)
    clip.to_csv(SUB["residual_analysis"] / "clipping_intervention_validation.csv", index=False)

    print("[9/10] timing benchmark")
    t_raw, t_sum = benchmark(selected, X, y, X_val)
    t_raw.to_csv(SUB["timing"] / "timing_benchmark_raw.csv", index=False)
    t_sum.to_csv(SUB["timing"] / "timing_benchmark_summary.csv", index=False)

    comp = _comparison_table(selected, metrics, t_sum)
    comp.to_csv(OUT / "regression_model_comparison.csv", index=False)

    print("[10/10] figures")
    F.model_comparison(comp, SUB["figures"] / "fig_model_comparison", captions)
    F.ridge_lasso_cv(summary, selected, SUB["figures"] / "fig_ridge_lasso_cv", captions)
    sel_alpha = {fam: float(cmps[cmps.representation == REG.COEF_REPRESENTATION][f"{fam}_alpha"].iloc[0])
                 for fam in ("ridge", "lasso")}
    F.coefficient_paths(paths, psums, REG.COEF_REPRESENTATION, sel_alpha, SUB["figures"] / "fig_coefficient_paths", captions)
    F.coefficient_comparison(cmps[cmps.representation == REG.COEF_REPRESENTATION].reset_index(drop=True),
                             cinfo[REG.COEF_REPRESENTATION], SUB["figures"] / "fig_coefficient_comparison", captions)
    F.complexity_curve(cx, "decision_tree_max_depth", SUB["figures"] / "fig_complexity_dt_depth", captions)
    F.complexity_curve(cx, "ols_polynomial_degree", SUB["figures"] / "fig_complexity_polynomial", captions, cx_folds)
    F.actual_vs_predicted(preds, comp, SUB["figures"] / "fig_actual_vs_predicted", captions)
    F.residuals_vs_predicted(preds, SUB["figures"] / "fig_residuals_vs_predicted", captions)
    F.residual_distribution(preds, SUB["figures"] / "fig_residual_distribution", captions)
    F.residual_patterns(patterns, SUB["figures"] / "fig_residual_patterns", captions)
    F.timing(t_raw, SUB["figures"] / "fig_timing", captions)
    return {"selected": selected, "summary": summary, "comp": comp, "metrics": metrics, "preds": preds, "cx": cx,
            "cinfo": cinfo, "psums": psums, "cmps": cmps, "top": top, "distinct": distinct, "clip": clip,
            "fold_df": fold_df, "patterns": patterns, "corr": corr, "n_train": len(X), "n_val": len(X_val)}


def _preprocessing_record(X):
    from src.regression.preprocessing import build_preprocessor
    rows = []
    for rep in ("tree_raw",) + LINEAR_REPRESENTATIONS:
        pre = build_preprocessor(rep).fit(X)
        names = [str(n) for n in pre.get_feature_names_out()]
        rows.append({"representation": rep, "input_predictors": " ".join(PREDICTORS), "n_output_columns": len(names),
                     "output_columns": " ".join(names),
                     "used_by": "decision_tree, random_forest" if rep == "tree_raw" else "ols, ridge, lasso (tuned dimension)"})
    pd.DataFrame(rows).to_csv(SUB["preprocessing"] / "feature_representations.csv", index=False)
    _json(SUB["preprocessing"] / "preprocessing_config.json", {
        "predictors": PREDICTORS, "target": TARGET, "not_used_as_predictor": ["date", "row_id", "partition", "cv_block"],
        "fitted_on": "fit rows of each CV fold; all Train rows for the final refit",
        "representations": {r["representation"]: r["output_columns"].split() for r in rows},
        "dummy": "DummyRegressor(strategy='mean') receives the predictors but uses only the fit-set target mean",
        "decision": "D-031"})


def _comparison_table(selected, metrics, t_sum) -> pd.DataFrame:
    val = metrics[metrics.data == "validation"].set_index("family")
    tr = metrics[metrics.data != "validation"].set_index("family")
    ts = t_sum.set_index("family")
    rows = []
    for r in selected.itertuples():
        rec = {"family": r.family, "model": FAMILY_NAMES[r.family], "config_id": r.config_id,
               "representation": r.representation, "best_hyperparameters": r.params}
        for m in METRICS:
            rec[f"cv_{m}_mean"] = getattr(r, f"{m}_mean")
            rec[f"cv_{m}_sd"] = getattr(r, f"{m}_sd")
        for m in METRICS:
            rec[f"cv_train_fold_{m}_mean"] = getattr(r, f"train_{m}_mean")
        for m in METRICS:
            rec[f"train_resub_{m}"] = tr.loc[r.family, m]
        for m in METRICS:
            rec[f"val_{m}"] = val.loc[r.family, m]
        rec["val_n_negative_predictions"] = val.loc[r.family, "n_negative_predictions"]
        rec["fit_time_s_median"] = ts.loc[r.family, "fit_time_s_median"]
        rec["predict_time_s_median"] = ts.loc[r.family, "predict_time_s_median"]
        rec["n_tied_on_mean"] = int(r.n_tied_on_mean)
        rows.append(rec)
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------- documentation
def checklist(res: dict) -> str:
    o = relpath(OUT)
    rows = [
        ("Q3(a)", "Real dataset with continuous response; audit missing data, target distribution, high-correlation "
         "predictors, outliers; leakage-safe partitions and preprocessing",
         "Done. Target is an integer count (limitation, D-029)",
         f"`{o}/audit/` (dataset_audit.md, feature_dictionary.md, missing_values.csv, correlation matrices, outlier_summary.csv, "
         f"leakage_risk_summary.csv), `{o}/splits/`, `{o}/preprocessing/`, figures fig_target_distribution, "
         "fig_correlation_heatmap, fig_temporal_coverage, fig_cv_scheme",
         "Continuous-response wording vs count target; temporal split and leakage controls"),
        ("Q3(b)", "Dummy, OLS, Ridge, Lasso, >= 1 nonlinear model; scaling inside pipelines",
         "Done (Dummy, OLS, Ridge, Lasso, DecisionTree, RandomForest; 273 configurations)",
         f"`{o}/tuning/`, `{o}/configs/`, `{o}/regression_model_comparison.csv`, `{o}/validation/`, fig_model_comparison",
         "Role of scaling per model family"),
        ("Q3(c)", "Under/overfitting by varying complexity; training-vs-validation (CV) curves; bias-variance explanation",
         "Done (DT depth 1–25 + None; polynomial degree 1–4); explanation = student",
         f"`{o}/complexity/complexity_curve_data.csv`, `complexity_curve_folds.csv`, figures fig_complexity_dt_depth, "
         "fig_complexity_polynomial", "Bias-variance interpretation of the measured gaps"),
        ("Q3(d)", "Tune Ridge / Lasso alpha by CV; shrinkage vs sparsity; effect of correlated predictors",
         "Done (7 alphas x 3 representations each; paths on Train)",
         f"`{o}/regularization/` (coefficient paths, path summary, coefficient comparison, correlated predictors, VIF, "
         "design rank), figures fig_ridge_lasso_cv, fig_coefficient_paths, fig_coefficient_comparison",
         "Shrinkage vs sparsity; correlated predictors (hour/timestamp, weekday/weekend, one-hot rank deficiency)"),
        ("Q3(e)", "MAE, RMSE, R² with units; predicted-vs-actual and residual-vs-predicted plots; >= 5 large validation "
         "residuals; residual patterns",
         "Done (CV mean ± SD and validation in separate columns; 20 + 10 large residuals per model)",
         f"`{o}/regression_model_comparison.csv`, `{o}/validation/regression_validation_metrics.csv`, "
         f"`{o}/residual_analysis/` (large_validation_residuals*.csv, residual_patterns.csv, clipping_intervention_validation.csv), "
         "figures fig_actual_vs_predicted, fig_residuals_vs_predicted, fig_residual_distribution, fig_residual_patterns",
         "What the residual patterns suggest (student)"),
    ]
    lines = ["# Q3 requirements checklist (Phase 6)", "",
             "Evidence map only. Interpretation and discussion are written by the student.", "",
             "| Item | Requirement | Status | Evidence | For the student's discussion |", "|---|---|---|---|---|"]
    lines += [f"| {a} | {b} | {c} | {d} | {e} |" for a, b, c, d, e in rows]
    lines += ["", "Test partition: not accessed (no call with `allow_test=True`).", ""]
    return "\n".join(lines)


def technical_summary(audit: dict, res: dict, run: dict) -> str:
    comp, sel = res["comp"], res["selected"]
    m = load_manifest()
    split = PR.split_summary(m)
    t = audit["target"]
    cmp_cols = ["model", "best_hyperparameters", "cv_mae_mean", "cv_mae_sd", "cv_rmse_mean", "cv_r2_mean", "val_mae",
                "val_rmse", "val_r2"]
    gap_cols = ["model", "cv_train_fold_mae_mean", "cv_mae_mean", "train_resub_mae", "val_mae", "val_n_negative_predictions",
                "fit_time_s_median", "predict_time_s_median"]
    cx = res["cx"]
    dt = cx[cx.experiment == "decision_tree_max_depth"][["complexity_value", "train_mae_mean", "mae_mean", "mae_sd", "gap_mae_mean"]]
    po = cx[cx.experiment == "ols_polynomial_degree"][["complexity_value", "n_model_columns", "train_mae_mean", "mae_mean",
                                                       "mae_sd", "gap_mae_mean"]]
    ps = res["psums"]
    lasso_path = ps[(ps.model == "lasso") & (ps.representation == REG.COEF_REPRESENTATION) & ps.in_tuning_grid][
        ["alpha", "n_nonzero", "n_coefficients", "l1_norm", "train_mae", "n_convergence_warnings"]]
    ridge_path = ps[(ps.model == "ridge") & (ps.representation == REG.COEF_REPRESENTATION) & ps.in_tuning_grid][
        ["alpha", "l2_norm", "max_abs_coefficient", "train_mae"]]
    fd = res["fold_df"]
    lines = [
        "# Phase 6 — technical summary (factual)", "",
        "Generated by `python -m src.run_phase6`. Numbers copied from this run. No interpretation.", "",
        "## Data and protocol", "",
        f"- `{relpath(GYM_CSV)}` (SHA-256 `{GYM_SHA256}`): {audit['shape']['rows']:,} rows x {audit['shape']['columns']} "
        f"columns, {audit['missing_cells_total']} missing cells, 0 exact duplicate rows. Target `number_people`: integer count "
        f"{t['min']:g}–{t['max']:g}, mean {t['mean']:.4f}, median {t['median']:g}, SD {t['sd']:.4f}, {t['pct_zero']:.2f}% zeros.",
        f"- Predictors (9): {', '.join(PREDICTORS)}. `date` used only for ordering / splitting.",
        "- Chronological day-aligned split (D-030), frozen manifest `splits/regression_split_manifest.csv`:", "",
        _md(split[["partition", "n_rows", "pct_rows", "n_local_dates", "first_local_date", "last_local_date"]], "{:.2f}"), "",
        f"- CV: 5 expanding-window folds inside Train (`splits/cv_fold_summary.csv`). {len(fd.config_id.unique())} "
        f"configurations x 5 folds = {len(fd)} fits; failed: {int((fd.status != 'ok').sum())}; fits with warnings: "
        f"{int((fd.n_warnings > 0).sum())} (ConvergenceWarning: {int(fd.n_convergence_warnings.sum())}).",
        "- Test partition: not accessed.", "",
        "## Model comparison (CV = 5 expanding-window folds on Train, mean ± SD; val = validation, refit on all Train)", "",
        _md(comp[cmp_cols]), "",
        _md(comp[gap_cols]), "",
        "MAE and RMSE in people; R² dimensionless. Timing: median of 5 single-threaded repeats (fit on all Train rows / "
        "predict on validation).", "",
        "## Selected configurations", "",
        _md(sel[["family", "config_id", "mae_mean", "mae_sd", "n_tied_on_mean", "n_warnings_total"]]), "",
        "## Complexity (D-033)", "",
        "Decision tree, max_depth (training-fold vs held-out MAE, people):", "", _md(dt), "",
        "OLS on polynomial features:", "", _md(po), "",
        "## Regularization (D-034; representation linear_onehot, all Train rows)", "",
        _md(ridge_path), "", _md(lasso_path), "",
        f"- Design matrix ({REG.COEF_REPRESENTATION}): {json.dumps(res['cinfo'][REG.COEF_REPRESENTATION]['design'])}.", "",
        "## Validation residuals (D-035)", "",
        "Largest |residual| per model, distinct dates (first 5 per model; all in `residual_analysis/`):", "",
        _md(res["distinct"].groupby("family").head(5)[["family", "rank_distinct_dates", "row_id", "date", "y_true", "y_pred",
                                                        "residual", "hour", "day_of_week", "is_during_semester"]], "{:.2f}"), "",
        "Clipping at 0 (separate intervention, not used anywhere else):", "", _md(res["clip"].drop(columns=["note"])), "",
        "## Environment", "",
        f"- Python {run['python']}, {run['platform']}, {run['cpu_count']} CPUs",
        "- " + ", ".join(f"{k} {v}" for k, v in run["packages"].items()),
        f"- Runtime: total {run['total_s']:.1f} s, CV search {run['cv_search_s']:.1f} s", "",
        "## Figures", "",
    ]
    caps = json.loads((SUB["figures"] / "figure_captions.json").read_text(encoding="utf-8"))
    lines += [f"- `figures/{c['figure']}` (.png 300 dpi, .pdf): {c['caption']}" for c in caps]
    return "\n".join(lines) + "\n"


def validate_outputs(res: dict) -> list[str]:
    problems = []
    required = ["audit/dataset_audit.md", "audit/feature_dictionary.md", "splits/regression_split_manifest.csv",
                "splits/regression_split_config.json", "splits/cv_fold_summary.csv", "configs/regression_search_spaces.json",
                "tuning/regression_cv_results.csv", "regression_model_comparison.csv",
                "validation/regression_validation_metrics.csv", "configs/selected_regression_hyperparameters.json",
                "regularization/ridge_lasso_coefficient_analysis.csv", "complexity/complexity_curve_data.csv",
                "residual_analysis/large_validation_residuals.csv", "phase6_technical_summary.md",
                "q3_requirements_checklist.md"]
    problems += [f"missing {r}" for r in required if not (OUT / r).exists()]
    m = load_manifest()
    val_ids = set(m[m.partition == "validation"].row_id)
    test_ids = set(m[m.partition == "test"].row_id)
    if not set(res["preds"].row_id) <= val_ids:
        problems.append("validation predictions contain non-validation rows")
    if set(res["preds"].row_id) & test_ids:
        problems.append("test rows in predictions")
    if len(list(SUB["figures"].glob("*.png"))) != 15:
        problems.append(f"expected 15 figures, found {len(list(SUB['figures'].glob('*.png')))}")
    if res["comp"].isna().any().any():
        problems.append("NaN in model comparison")
    return problems


def output_hashes() -> dict[str, str]:
    return {relpath(p): sha256_file(p) for p in sorted(OUT.rglob("*"))
            if p.is_file() and p.suffix not in EXCLUDED_FROM_HASHES and p.name not in UNHASHED_NAMES}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["audit", "all"], default="all")
    args = ap.parse_args(argv)
    from src.regression.final_test import evaluation_started
    if evaluation_started():
        print("REFUSED: the Phase 8 regression test evaluation has run; Phase 6 models and evidence are frozen (D-050).",
              file=sys.stderr)
        return 2
    t_start = time.perf_counter()
    started = datetime.now(timezone.utc).isoformat(timespec="seconds")
    for d in SUB.values():
        d.mkdir(parents=True, exist_ok=True)
    captions: list = []

    print("[1/10] provenance")
    verify_raw()
    phishing = verify_provenance()
    protected_before = protected_hashes()
    print("[2-3/10] audit + chronological split (frozen)")
    a = stage_audit(captions)
    timings = {}
    res = None
    if args.stage == "all":
        res = stage_experiments(captions, timings)
    (SUB["figures"] / "figure_captions.json").write_text(json.dumps(captions, indent=2) + "\n", encoding="utf-8")

    protected_after = protected_hashes()
    changed = sorted(k for k in protected_before if protected_before[k] != protected_after.get(k))
    if changed:
        print("PROTECTED FILES CHANGED:", changed)
        return 1
    run = {"started_utc": started, "python": sys.version.split()[0], "platform": platform.platform(),
           "cpu_count": os.cpu_count(), "packages": {p: version(p) for p in PACKAGES},
           "total_s": time.perf_counter() - t_start, "cv_search_s": timings.get("cv_search_s", 0.0), "stage": args.stage,
           "split_status": a["split_status"], "random_state": 42, "timing_repeats": N_TIMING_REPEATS,
           "test_partition": "not accessed"}
    _json(SUB["configs"] / "run_config.json", run)
    if res is not None:
        (OUT / "q3_requirements_checklist.md").write_text(checklist(res), encoding="utf-8")
        (OUT / "phase6_technical_summary.md").write_text(technical_summary(a["audit"], res, run), encoding="utf-8")
        problems = validate_outputs(res)
    else:
        problems = []
    _json(OUT / "phase6_provenance.json", {
        "generated_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"), "generator": "python -m src.run_phase6",
        "stage": args.stage, "dataset": {**GYM_ORIGIN, "sha256": GYM_SHA256},
        "phishing_inputs_verified": bool(phishing), "packages": run["packages"],
        "environment": {k: run[k] for k in ("python", "platform", "cpu_count")},
        "inputs_read_only": protected_after, "outputs": output_hashes(),
        "note": "PNG/PDF figures, joblib models, run_config.json and the technical summary (timestamps, timings) are "
                "excluded from output hashes; timing columns in the CSVs vary between runs"})
    if problems:
        print("OUTPUT VALIDATION PROBLEMS:", problems)
        return 1
    print(f"done in {time.perf_counter() - t_start:.1f} s")
    if res is not None:
        print(res["comp"][["model", "cv_mae_mean", "cv_rmse_mean", "cv_r2_mean", "val_mae", "val_rmse", "val_r2"]]
              .round(4).to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
