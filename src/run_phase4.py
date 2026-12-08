"""Phase 4 entry point — Question 2 (classification, tuning, evaluation, error analysis).

    python -m src.run_phase4

Steps: (1) verify raw / processed / split provenance and hash every read-only input, (2) 5-fold CV of
all 37 configurations on the training partition, (3) select one configuration per family (D-017),
(4) refit on Train and evaluate once on validation, (5) class-weight intervention (D-018),
(6) threshold analysis on training OOF probabilities (D-020), (7) error analysis (D-019),
(8) figures, checklist, summary, provenance, output validation.

The test partition is never requested. Nothing from ``src.experiments`` (deliberately invalid Phase 3
demonstrations) is imported.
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

from src.classification import figures as F
from src.classification.error_analysis import build_error_tables, error_characteristics
from src.classification.evaluate import refit_and_validate
from src.classification.imbalance import FIXED_C, intervention_configs, run_intervention
from src.classification.models import FAMILIES, FAMILY_NAMES, all_configs, search_space_record
from src.classification.threshold import (CANDIDATES, DEFAULT_THRESHOLD, oof_threshold_table, select_threshold,
                                          validation_at)
from src.classification.tuning import SUMMARY_METRICS, best_overall, run_search, select_best, summarize
from src.data.load_arff import sha256_file
from src.data.paths import (AUDIT_DIR, PHASE3_DIR, PRIMARY_SPLIT_MANIFEST, PROCESSED_CSV, PROJECT_ROOT, PROTOCOL_DIR,
                            PROVENANCE_JSON, RAW_ARFF, RAW_DOCX, RAW_OLD_ARFF, RAW_SHA256, RESULTS_DIR,
                            SPLIT_CONFIG_JSON, SPLIT_PROVENANCE_JSON, STRATEGY_ASSIGNMENTS_CSV, relpath)
from src.protocol.config import POSITIVE_LABEL, RANDOM_STATE
from src.protocol.split_io import cv_splits, get_xy, load_split_manifest

OUT = RESULTS_DIR / "04_classification"
SUB = {k: OUT / k for k in ("configs", "tuning", "validation", "imbalance", "threshold", "error_analysis", "figures", "models")}
PACKAGES = ["numpy", "pandas", "scipy", "scikit-learn", "matplotlib", "joblib", "pytest"]


def protected_hashes() -> dict[str, str]:
    files = [RAW_ARFF, RAW_DOCX, RAW_OLD_ARFF, PROCESSED_CSV, PROVENANCE_JSON, PRIMARY_SPLIT_MANIFEST,
             STRATEGY_ASSIGNMENTS_CSV, SPLIT_CONFIG_JSON, SPLIT_PROVENANCE_JSON]
    for d in (AUDIT_DIR, PROTOCOL_DIR, PHASE3_DIR):
        files += sorted(p for p in d.rglob("*") if p.is_file())
    return {relpath(p): sha256_file(p) for p in files}


def verify_provenance() -> dict:
    for name, p in {"Training Dataset.arff": RAW_ARFF, "Phishing Websites Features.docx": RAW_DOCX,
                    ".old.arff": RAW_OLD_ARFF}.items():
        if sha256_file(p) != RAW_SHA256[name]:
            raise RuntimeError(f"raw file changed: {name}")
    p1 = json.loads(PROVENANCE_JSON.read_text(encoding="utf-8"))
    csv_hash = sha256_file(PROCESSED_CSV)
    if csv_hash != p1["processed_files"]["phishing_websites.csv"]["sha256"]:
        raise RuntimeError("processed CSV differs from Phase 1 provenance")
    sp = json.loads(SPLIT_PROVENANCE_JSON.read_text(encoding="utf-8"))
    for rel, h in sp["outputs"].items():
        if sha256_file(PROJECT_ROOT / rel) != h:
            raise RuntimeError(f"frozen split file changed: {rel}")
    return {"processed_csv_sha256": csv_hash, "split_outputs": sp["outputs"]}


def _md(df: pd.DataFrame, fmt="{:.4f}") -> str:
    cols = list(df.columns)
    out = ["| " + " | ".join(map(str, cols)) + " |", "|" + "---|" * len(cols)]
    for r in df.astype(object).itertuples(index=False):
        out.append("| " + " | ".join("" if (isinstance(x, float) and np.isnan(x)) else
                                     (fmt.format(x) if isinstance(x, float) else str(x)) for x in r) + " |")
    return "\n".join(out)


def _mean_sd_table(folds: pd.DataFrame, by: str, metrics: list[str]) -> pd.DataFrame:
    rows = []
    for key, g in folds.groupby(by, sort=False):
        rec = {by: key}
        for m in metrics:
            rec[f"{m}_mean"] = g[m].mean()
            rec[f"{m}_sd"] = g[m].std(ddof=1)
        rows.append(rec)
    return pd.DataFrame(rows)


def main() -> int:
    t_start = time.perf_counter()
    started = datetime.now(timezone.utc).isoformat(timespec="seconds")
    for d in SUB.values():
        d.mkdir(parents=True, exist_ok=True)

    print("[1/8] provenance")
    prov = verify_provenance()
    protected_before = protected_hashes()
    X, y = get_xy("train")
    folds = cv_splits()
    manifest = load_split_manifest()

    print("[2/8] 5-fold CV of all configurations (training partition only)")
    configs = all_configs()
    (SUB["configs"] / "model_search_spaces.json").write_text(json.dumps(search_space_record(), indent=2, default=str) + "\n", encoding="utf-8")
    t0 = time.perf_counter()
    fold_df, oofs = run_search(configs, X, y, folds,
                               progress=lambda i, n, c: print(f"   {i:>2}/{n} {c}") if i % 5 == 0 or i == n else None)
    search_seconds = time.perf_counter() - t0
    fold_df.to_csv(SUB["tuning"] / "cv_all_candidates.csv", index=False)
    summary = summarize(fold_df)
    summary.to_csv(SUB["tuning"] / "cv_model_summary.csv", index=False)

    print("[3/8] selection (D-017)")
    selected = select_best(summary)
    best = best_overall(selected)
    selected.to_csv(SUB["tuning"] / "cv_selected_summary.csv", index=False)
    sel_oof = pd.concat([oofs[c].assign(family=f, config_id=c) for f, c in zip(selected.family, selected.config_id)],
                        ignore_index=True)
    sel_oof.to_csv(SUB["tuning"] / "cv_selected_oof_predictions.csv", index=False)
    (SUB["configs"] / "selected_hyperparameters.json").write_text(json.dumps({
        "selection_rule": "highest mean 5-fold CV Macro-F1; ties (<1e-9) -> lower SD -> earlier grid order (D-017)",
        "selected": {r.family: {"config_id": r.config_id, "estimator": r.estimator, "representation": r.representation,
                                "params": json.loads(r.params), "cv_macro_f1_mean": r.macro_f1_mean,
                                "cv_macro_f1_sd": r.macro_f1_sd, "cv_accuracy_mean": r.accuracy_mean,
                                "selection_note": r.selection_note} for r in selected.itertuples()},
        "best_non_tree_classifier": {"family": best.family, "config_id": best.config_id,
                                     "cv_macro_f1_mean": best.macro_f1_mean,
                                     "note": "reference for Question 4 (all Q2 families are non-tree)"},
        "frozen": True, "selected_using": "training-partition CV only (validation and test not used)",
    }, indent=2, default=str) + "\n", encoding="utf-8")

    print("[4/8] refit on Train, evaluate once on validation")
    X_val, y_val = get_xy("val")
    val_m, val_c, conf, val_pred, curves, costs_final, fitted = refit_and_validate(selected, X, y, X_val, y_val, SUB["models"])
    val_m.to_csv(SUB["validation"] / "validation_model_metrics.csv", index=False)
    val_c.to_csv(SUB["validation"] / "validation_class_metrics.csv", index=False)
    conf.to_csv(SUB["validation"] / "confusion_matrices.csv", index=False)
    val_pred.to_csv(SUB["validation"] / "validation_predictions.csv", index=False)
    curves.to_csv(SUB["validation"] / "validation_roc_pr_curves.csv", index=False)

    print("[5/8] class-weight intervention (D-018)")
    imb_folds, imb_pooled, imb_oof = run_intervention(X, y, folds)
    imb_folds.to_csv(SUB["imbalance"] / "imbalance_experiment.csv", index=False)
    imb_pooled.to_csv(SUB["imbalance"] / "imbalance_class_metrics.csv", index=False)
    imb_metrics = ["accuracy", "macro_f1", "phishing_precision", "phishing_recall", "phishing_f1",
                   "legitimate_precision", "legitimate_recall", "legitimate_f1", "roc_auc", "average_precision"]
    imb_sum = _mean_sd_table(imb_folds, "condition", imb_metrics)
    a, b = imb_folds[imb_folds.condition == "A_class_weight_None"].set_index("fold"), imb_folds[imb_folds.condition == "B_class_weight_balanced"].set_index("fold")
    diff = {"condition": "B_minus_A"}
    for m in imb_metrics:
        d = b[m] - a[m]
        diff[f"{m}_mean"], diff[f"{m}_sd"] = d.mean(), d.std(ddof=1)
    imb_sum = pd.concat([imb_sum, pd.DataFrame([diff])], ignore_index=True)
    imb_sum.to_csv(SUB["imbalance"] / "imbalance_summary.csv", index=False)
    pooled_conf = (imb_oof.groupby(["condition", "y_true", "y_pred"]).size().rename("count").reset_index())
    pooled_conf.to_csv(SUB["imbalance"] / "imbalance_pooled_confusion.csv", index=False)
    grid_lr = summary[summary.family == "logistic_regression"][["config_id", "params", "macro_f1_mean", "macro_f1_sd",
                                                                "phishing_recall_mean", "phishing_precision_mean",
                                                                "legitimate_recall_mean"]]
    grid_lr.to_csv(SUB["imbalance"] / "imbalance_grid_context.csv", index=False)
    grid_check = summary.set_index("config_id")
    consistency = {}
    for cfg in intervention_configs():
        gid = f"logistic_regression|LogisticRegression|onehot_sparse|C={FIXED_C},class_weight={cfg['params']['class_weight']}"
        consistency[cfg["condition"]] = bool(np.isclose(imb_folds[imb_folds.condition == cfg["condition"]].macro_f1.mean(),
                                                        grid_check.loc[gid, "macro_f1_mean"], atol=1e-12))

    print("[6/8] threshold analysis (D-020)")
    best_oof = oofs[best.config_id]
    thr_tab = oof_threshold_table(best_oof)
    t_star = select_threshold(thr_tab)
    vp = val_pred[val_pred.family == best.family]
    thr_val = validation_at(vp.y_true, vp.p_phishing, {"default": DEFAULT_THRESHOLD, "oof_selected_t_star": t_star})
    thr_all = pd.concat([thr_tab.assign(threshold_role=np.where(np.isclose(thr_tab.threshold, t_star), "oof_selected_t_star",
                                                                np.where(np.isclose(thr_tab.threshold, 0.5), "default", "candidate"))),
                         thr_val], ignore_index=True)
    thr_all.insert(0, "model", FAMILY_NAMES[best.family])
    thr_all.to_csv(SUB["threshold"] / "threshold_analysis.csv", index=False)
    default_matches_predict = bool((np.where(vp.p_phishing >= 0.5, -1, 1) == vp.y_pred.to_numpy()).all())

    print("[7/8] error analysis (D-019)")
    df_err, all_err, review, long = build_error_tables(vp[["row_id", "y_true", "y_pred", "p_phishing"]], X_val, X, y,
                                                       manifest, FAMILY_NAMES[best.family])
    all_err.to_csv(SUB["error_analysis"] / "all_validation_errors.csv")
    review.to_csv(SUB["error_analysis"] / "misclassified_validation_examples.csv")
    long.to_csv(SUB["error_analysis"] / "review_examples_feature_context.csv", index=False)
    chars = error_characteristics(df_err)
    chars["feature_code_profile"].to_csv(SUB["error_analysis"] / "error_characteristics.csv", index=False)
    for k, v in chars.items():
        if k != "feature_code_profile":
            v.to_csv(SUB["error_analysis"] / f"{k}.csv", index=False)

    # computational cost
    cv_cost = (fold_df.groupby(["family", "config_id"], sort=False)
               .agg(fit_time_s_mean=("fit_time_s", "mean"), predict_time_s_mean=("predict_time_s", "mean"),
                    predict_proba_time_s_mean=("predict_proba_time_s", "mean"), n_fit_rows_mean=("n_fit_rows", "mean"),
                    n_heldout_rows_mean=("n_heldout_rows", "mean")).reset_index().assign(stage="cv_fold_mean"))
    cost = pd.concat([cv_cost, costs_final], ignore_index=True)
    cost.to_csv(OUT / "computational_cost.csv", index=False)

    print("[8/8] figures, documentation, validation")
    # figures from the SAVED tables
    rd = lambda p: pd.read_csv(p)  # noqa: E731
    captions = []
    fig = SUB["figures"]
    s_sel, s_val = rd(SUB["tuning"] / "cv_selected_summary.csv"), rd(SUB["validation"] / "validation_model_metrics.csv")
    F.model_comparison(s_sel, s_val, fig / "fig_model_comparison", captions)
    F.confusion_matrices(rd(SUB["validation"] / "confusion_matrices.csv"), fig / "fig_confusion_matrices", captions)
    prev = float((y_val == POSITIVE_LABEL).mean())
    F.curves(rd(SUB["validation"] / "validation_roc_pr_curves.csv"), s_val, prev, "roc", fig / "fig_roc_curves", captions)
    F.curves(rd(SUB["validation"] / "validation_roc_pr_curves.csv"), s_val, prev, "pr", fig / "fig_pr_curves", captions)
    F.tuning(rd(SUB["tuning"] / "cv_model_summary.csv"), fig / "fig_hyperparameter_tuning", captions)
    F.class_weighting(rd(SUB["imbalance"] / "imbalance_experiment.csv"), fig / "fig_class_weighting", captions)
    F.per_class(rd(SUB["validation"] / "validation_class_metrics.csv"), fig / "fig_per_class_metrics", captions)
    t_tab = rd(SUB["threshold"] / "threshold_analysis.csv")
    F.threshold(t_tab[t_tab.data == "training out-of-fold"], t_star, FAMILY_NAMES[best.family], fig / "fig_threshold_analysis", captions)
    (fig / "figure_captions.json").write_text(json.dumps(captions, indent=2) + "\n", encoding="utf-8")

    runtime = time.perf_counter() - t_start
    versions = {p: version(p) for p in PACKAGES}
    env = {"python": platform.python_version(), "platform": platform.platform(), "machine": platform.machine(),
           "processor": platform.processor(), "cpu_count": os.cpu_count()}
    run_cfg = {"generated_utc": started, "generator": "python -m src.run_phase4", "random_state": RANDOM_STATE,
               "positive_label": POSITIVE_LABEL, "partitions_used": {"train": len(X), "validation": len(X_val),
                                                                     "test": "not accessed"},
               "cv": "frozen manifest column cv_fold (5 folds, StratifiedGroupKFold, seed 42)",
               "n_configurations": len(configs), "n_cv_fits": len(fold_df), "packages": versions, "environment": env,
               "decision_log": ["D-016", "D-017", "D-018", "D-019", "D-020"], "input_provenance": prov,
               "search_runtime_s": search_seconds, "total_runtime_s": runtime}
    (SUB["configs"] / "run_config.json").write_text(json.dumps(run_cfg, indent=2, default=str) + "\n", encoding="utf-8")

    ctx = dict(summary=summary, selected=selected, best=best, val_m=val_m, val_c=val_c, conf=conf, imb_sum=imb_sum,
               imb_pooled=imb_pooled, thr_val=thr_val, t_star=t_star, all_err=all_err, review=review, chars=chars,
               fold_df=fold_df, runtime=runtime, search_seconds=search_seconds, versions=versions, env=env,
               consistency=consistency, default_matches_predict=default_matches_predict, captions=captions,
               n_val=len(X_val))
    write_checklist(ctx, OUT / "q2_requirements_checklist.md")
    write_summary(ctx, OUT / "phase4_technical_summary.md")

    problems = []
    if protected_hashes() != protected_before:
        problems.append("a raw / split / Phase 1-3 file changed during the run")
    if len(fold_df) != 37 * 5:
        problems.append("expected 185 CV fits")
    if (fold_df.status != "ok").any():
        problems.append(f"{int((fold_df.status != 'ok').sum())} CV fits failed (recorded in cv_all_candidates.csv)")
    if set(val_pred.row_id) != set(manifest.loc[manifest.partition == "val", "row_id"]):
        problems.append("validation predictions do not match validation rows")
    if not all(consistency.values()):
        problems.append("imbalance intervention differs from the identical grid configuration")
    outputs = sorted(p for p in OUT.rglob("*") if p.is_file() and p.suffix not in (".png", ".pdf", ".joblib")
                     and p.name not in ("phase4_provenance.json", "phase4_technical_summary.md", "run_config.json"))
    (OUT / "phase4_provenance.json").write_text(json.dumps({
        "generated_utc": started, "generator": "python -m src.run_phase4", "packages": versions, "environment": env,
        "inputs_read_only": protected_before, "outputs": {relpath(p): sha256_file(p) for p in outputs},
        "note": "PNG/PDF figures, joblib models, run_config.json and the technical summary (timestamps, timings) are "
                "excluded from output hashes; timing columns in the CSVs below vary between runs",
    }, indent=2) + "\n", encoding="utf-8")
    if problems:
        print("OUTPUT VALIDATION FAILED:\n  " + "\n  ".join(problems), file=sys.stderr)
        return 1
    print(f"done in {runtime:.1f} s (search {search_seconds:.1f} s). Best non-tree: {FAMILY_NAMES[best.family]} "
          f"{best.config_id} (CV Macro-F1 {best.macro_f1_mean:.4f})")
    print(val_m[["model", "accuracy", "macro_f1", "phishing_recall", "roc_auc", "average_precision"]].round(4).to_string(index=False))
    return 0


# --------------------------------------------------------------------------- #
def write_checklist(ctx, path):
    o = relpath(OUT)
    lines = [
        "# Question 2 — technical evidence checklist",
        "",
        "Generated by `python -m src.run_phase4`. Lists artifacts per Q2 sub-question. No interpretation.",
        "Wording checked against the local course PDF (Question 2 a–e and objective).",
        "",
        "| Part | Requirement | Status | Artifacts | Student must write |",
        "|---|---|---|---|---|",
        f"| Q2(a) | ≥3 classifiers: Logistic Regression, Naive Bayes (variant for representation), k-NN + majority-class dummy; compatible representation | Done | `{o}/configs/model_search_spaces.json`, `src/classification/models.py`, `{o}/models/` | Why each representation suits each model |",
        f"| Q2(b) | ≥2 hyperparameters per non-dummy model, same validation protocol | Done ({len(all_configs())} configurations x 5 frozen folds) | `{o}/tuning/cv_all_candidates.csv`, `cv_model_summary.csv`, `cv_selected_summary.csv`, `{o}/configs/selected_hyperparameters.json`, `{o}/figures/fig_hyperparameter_tuning.*` | Discussion of tuning results |",
        f"| Q2(c) | Accuracy, Macro-F1, per-class P/R/F1, confusion matrices, ROC-AUC, PR-AUC; most useful measure | Done (validation) | `{o}/validation/` (model metrics, class metrics, confusion matrices, predictions, curves), figures model comparison / confusion / ROC / PR / per-class | Which measure is most useful and why |",
        f"| Q2(d) | Class-wise errors + ≥1 controlled intervention; can accuracy conceal failures | Done (class_weight None vs balanced, C=1.0, training CV) | `{o}/imbalance/`, `{o}/figures/fig_class_weighting.*` | Effect of the intervention; whether accuracy conceals failures |",
        f"| Q2(e) | ≥10 misclassified validation examples, patterns, input characteristics, improvements; no test labels | Done ({len(ctx['review'])} review examples from distinct groups; {len(ctx['all_err'])} errors in total) | `{o}/error_analysis/` | Error categories, links to inputs, proposed improvements |",
        f"| Objective | Decision thresholds | Done (threshold chosen on training OOF only) | `{o}/threshold/threshold_analysis.csv`, `{o}/figures/fig_threshold_analysis.*` | Effect of the threshold |",
        "",
        "Test partition: not accessed. Phase 3 invalid demonstration code: not imported.",
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_summary(ctx, path):
    sel, vm, vc = ctx["selected"], ctx["val_m"], ctx["val_c"]
    st = sel[["family", "config_id", "macro_f1_mean", "macro_f1_sd", "accuracy_mean", "accuracy_sd", "roc_auc_mean",
              "n_tied_on_mean", "n_warnings_total"]]
    vt = vm[["model", "accuracy", "macro_f1", "phishing_precision", "phishing_recall", "phishing_f1", "legitimate_f1",
             "roc_auc", "average_precision", "pr_auc_trapezoid"]]
    ct = vc[["model", "class_name", "precision", "recall", "f1", "support", "n_errors", "error_rate"]]
    cf = ctx["conf"].pivot_table(index="model", columns=["true_label", "predicted_label"], values="count").reset_index()
    cf.columns = ["model", "true -1 / pred -1", "true -1 / pred 1", "true 1 / pred -1", "true 1 / pred 1"]
    im = ctx["imb_sum"][["condition", "accuracy_mean", "macro_f1_mean", "phishing_precision_mean", "phishing_recall_mean",
                         "phishing_f1_mean", "legitimate_recall_mean", "legitimate_f1_mean"]]
    ip = ctx["imb_pooled"][["condition", "class_name", "class_prevalence", "precision", "recall", "f1", "n_errors", "error_rate"]]
    tv = ctx["thr_val"][["threshold_role", "threshold", "accuracy", "macro_f1", "phishing_precision", "phishing_recall"]]
    warn = ctx["fold_df"][ctx["fold_df"].n_warnings > 0]
    lines = [
        "# Phase 4 — technical summary (factual)",
        "",
        "Generated by `python -m src.run_phase4`. Numbers copied from this run. No interpretation.",
        "",
        "## Protocol",
        "",
        f"- Training partition (7,731 rows), frozen 5-fold group-aware CV; {len(all_configs())} configurations, {len(ctx['fold_df'])} CV fits.",
        "- Selection: highest mean CV Macro-F1 per family (ties -> lower SD -> grid order; D-017). Refit on Train, "
        f"evaluated once on validation ({ctx['n_val']:,} rows). Test partition not accessed.",
        f"- CV fits with warnings: {len(warn)} (details in `tuning/cv_all_candidates.csv`, column `warnings`). Failed fits: "
        f"{int((ctx['fold_df'].status != 'ok').sum())}.",
        "",
        "## Selected configurations (training CV)",
        "",
        _md(st),
        "",
        f"Best non-tree classifier (D-017): **{FAMILY_NAMES[ctx['best'].family]}** `{ctx['best'].config_id}`.",
        "",
        "## Validation metrics (Phishing = -1 positive)",
        "",
        _md(vt),
        "",
        "Notes: `average_precision` = step-wise AP (sklearn); `pr_auc_trapezoid` = trapezoidal area under the "
        "precision-recall points, which include the end point (recall 0, precision 1) added by sklearn. For the "
        "constant-score Dummy the two differ strongly (single operating point). Precision of a class that is never "
        "predicted is reported as 0 (`zero_division=0`).",
        "",
        "### Per-class",
        "",
        _md(ct),
        "",
        "### Confusion matrices (validation)",
        "",
        _md(cf, fmt="{:.0f}"),
        "",
        f"## Class-weight intervention (LogisticRegression, C = {FIXED_C}, training CV; mean over folds)",
        "",
        _md(im),
        "",
        "Pooled out-of-fold class-level:",
        "",
        _md(ip),
        "",
        f"Intervention equals the identical grid configurations: {ctx['consistency']}.",
        "",
        f"## Threshold analysis ({FAMILY_NAMES[ctx['best'].family]})",
        "",
        f"- Candidates {CANDIDATES.min():.2f}–{CANDIDATES.max():.2f} (step 0.05) on training OOF; t* = {ctx['t_star']:.2f} (max OOF Macro-F1).",
        f"- Default threshold 0.5 reproduces `predict()` on validation: {ctx['default_matches_predict']}.",
        "",
        _md(tv),
        "",
        "## Error analysis (validation, best non-tree classifier)",
        "",
        f"- Errors: {len(ctx['all_err'])} rows; review set: {len(ctx['review'])} rows from distinct feature-vector groups.",
        "",
        _md(ctx["chars"]["errors_by_class"]),
        "",
        _md(ctx["chars"]["errors_by_conflicting_group"]),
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
