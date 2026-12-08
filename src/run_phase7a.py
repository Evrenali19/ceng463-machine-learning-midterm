"""Phase 7A entry point — Question 5(a-d) and the preparation of Q5(e). NO test evaluation.

    python -m src.run_phase7a                    # everything (comparison, timing, robustness, bootstrap, selection)
    python -m src.run_phase7a --stage selection  # re-score from the SAVED evidence after editing the selection config

Steps: (1) provenance + hashes of every read-only input (data, split, Phase 1-6 results); (2) test-free loading
of Train / Validation and the five frozen candidates; (3) CV comparison from the saved Phase 4/5 CV files
(re-verified); (4) validation comparison from the saved predictions (models must reproduce them) and a
standardized timing benchmark; (5) missing-feature robustness; (6) paired bootstrap GB vs LR; (7) multi-criteria
scoring + sensitivity analysis on the student-editable configuration; (8) pre-test freeze manifest (no selected
model without approval); (9) figures, checklist, summary, provenance.

The shared all-row loaders are blocked for the whole run (``forbid_test_access``). Settings: D-039 - D-045.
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
from src.data.paths import relpath
from src.protocol.config import POSITIVE_LABEL, RANDOM_STATE
from src.run_phase4 import _md, verify_provenance
from src.selection import bootstrap as BS
from src.selection import compare as CMP
from src.selection import figures as F
from src.selection import mcda as M
from src.selection import robustness as ROB
from src.selection.config_template import RUBRIC, default_config
from src.selection.data import (CANDIDATES, KEYS, NAMES, OUT, candidate_record, data_hashes, forbid_test_access,
                                load_candidate_models, load_train_val, protected_hashes)

SUB = {k: OUT / k for k in ("configurations", "cv_comparison", "validation_comparison", "robustness", "bootstrap",
                            "model_selection", "sensitivity", "figures", "provenance", "pretest_freeze")}
CONFIG_PATH = SUB["model_selection"] / "model_selection_config.json"
MANIFEST_PATH = SUB["pretest_freeze"] / "pretest_freeze_manifest.json"
PACKAGES = ["numpy", "pandas", "scipy", "scikit-learn", "matplotlib", "joblib", "threadpoolctl", "pytest"]
# timing-dependent or run-dependent files (excluded from the deterministic output hashes)
NONDETERMINISTIC = {"model_timing_comparison.csv", "model_timing_raw.csv", "integrated_model_comparison.csv",
                    "model_selection_evidence.csv", "model_selection_scores.csv", "sensitivity_analysis.csv",
                    "sensitivity_influence.csv", "sensitivity_dirichlet_summary.csv",
                    "sensitivity_dirichlet_conditional_weights.csv", "sensitivity_qualitative_pm1_summary.csv",
                    "pretest_freeze_manifest.json", "manifest_sha256.txt", "phase7a_provenance.json",
                    "phase7a_technical_summary.md", "q5_requirements_checklist.md", "figure_captions.json",
                    "run_config.json"}
EXCLUDED_SUFFIXES = (".png", ".pdf")


def _json(path, obj):
    path.write_text(json.dumps(obj, indent=2, default=str) + "\n", encoding="utf-8")


def _write_csv(df, path):
    df.to_csv(path, index=False)


# --------------------------------------------------------------------------- stages
def stage_evidence(ctx: dict) -> None:
    d, models = ctx["data"], ctx["models"]
    Xt, yt, Xv, yv = d["train"]["X"], d["train"]["y"], d["val"]["X"], d["val"]["y"]

    print("[3/9] CV comparison (saved Phase 4/5 CV files, re-verified)")
    cv, folds, cv_checks = CMP.cv_comparison()
    _write_csv(cv, SUB["cv_comparison"] / "cv_model_comparison.csv")
    _write_csv(folds, SUB["cv_comparison"] / "cv_fold_metrics.csv")
    _write_csv(cv_checks, SUB["cv_comparison"] / "cv_recomputation_checks.csv")

    print("[4/9] validation comparison + standardized timing")
    val, cls, cms, vchk, vpred = CMP.validation_comparison(models, Xv, yv)
    _write_csv(val, SUB["validation_comparison"] / "validation_model_comparison.csv")
    _write_csv(cls, SUB["validation_comparison"] / "validation_class_metrics.csv")
    _write_csv(cms, SUB["validation_comparison"] / "validation_confusion_matrices.csv")
    _write_csv(vchk, SUB["validation_comparison"] / "validation_prediction_checks.csv")
    _write_csv(vpred, SUB["validation_comparison"] / "validation_predictions_all_candidates.csv")
    t_raw, t_sum, t_chk = CMP.timing_benchmark(models, Xt, yt, Xv, vpred)
    _write_csv(t_raw, SUB["validation_comparison"] / "model_timing_raw.csv")
    _write_csv(t_sum, SUB["validation_comparison"] / "model_timing_comparison.csv")
    _write_csv(t_chk, SUB["validation_comparison"] / "timing_refit_checks.csv")
    comp = CMP.integrated_table(cv, val, t_sum)
    _write_csv(comp, SUB["validation_comparison"] / "integrated_model_comparison.csv")

    print("[5/9] missing-feature robustness (validation)")
    masks = ROB.all_masks(len(Xv), Xv.shape[1])
    _json(SUB["robustness"] / "corruption_protocol.json", ROB.PROTOCOL)
    np.savez_compressed(SUB["robustness"] / "corruption_masks.npz", row_id=Xv.index.to_numpy(),
                        feature_names=np.array(list(Xv.columns)),
                        **{ROB.mask_key(s, r): m for (s, r), m in masks.items()})
    msum, mfeat = ROB.mask_summary(masks, list(Xv.columns))
    _write_csv(msum, SUB["robustness"] / "corruption_mask_summary.csv")
    _write_csv(mfeat, SUB["robustness"] / "corruption_mask_per_feature.csv")
    imp = pd.DataFrame(ROB.imputation_check(models, Xv, masks[(0.20, 0)]))
    _write_csv(imp, SUB["robustness"] / "imputation_checks.csv")
    rep, rpred, unchanged = ROB.run(models, Xv, yv, masks)
    _write_csv(rep, SUB["robustness"] / "robustness_repetition_results.csv")
    rpred.to_csv(SUB["robustness"] / "robustness_predictions.csv.gz", index=False, compression={"method": "gzip", "mtime": 0})
    rsum = ROB.summarize(rep)
    _write_csv(rsum, SUB["robustness"] / "robustness_summary.csv")
    rsc = ROB.robustness_scores(rsum)
    _write_csv(rsc, SUB["robustness"] / "robustness_scores.csv")
    clean_eq = {k: bool(np.isclose(rep[(rep.key == k) & (rep.severity == 0)].macro_f1.iloc[0],
                                   val.set_index("key").loc[k, "val_macro_f1"], atol=1e-12)) for k in KEYS}
    _json(SUB["robustness"] / "robustness_integrity.json", {
        "pipelines_unchanged_joblib_hash": unchanged, "clean_baseline_equals_validation_macro_f1": clean_eq,
        "target_in_X": "Result" in Xv.columns, "metadata_in_X": sorted(set(Xv.columns) & {"row_id", "group_id",
                                                                                             "partition", "cv_fold"}),
        "realized_rates": msum.groupby("severity").realized_rate.agg(["min", "max"]).reset_index().to_dict("records")})

    print("[6/9] paired bootstrap: Gradient Boosting vs Logistic Regression (validation)")
    p = vpred.pivot(index="row_id", columns="key", values="y_pred").loc[Xv.index]
    groups = d["val"]["meta"].group_id.loc[Xv.index]
    binput = pd.DataFrame({"row_id": Xv.index, "group_id": groups.to_numpy(), "y_true": yv.to_numpy(),
                           "y_pred_gradient_boosting": p.gradient_boosting.to_numpy(),
                           "y_pred_logistic_regression": p.logistic_regression.to_numpy()})
    _write_csv(binput, SUB["bootstrap"] / "bootstrap_input_predictions.csv")
    from src.evaluation.metrics import classification_metrics
    ma, mb = (classification_metrics(yv, binput[c]) for c in ("y_pred_gradient_boosting", "y_pred_logistic_regression"))
    observed = {"macro_f1_diff": ma["macro_f1"] - mb["macro_f1"], "accuracy_diff": ma["accuracy"] - mb["accuracy"],
                "macro_f1_gradient_boosting": ma["macro_f1"], "macro_f1_logistic_regression": mb["macro_f1"],
                "accuracy_gradient_boosting": ma["accuracy"], "accuracy_logistic_regression": mb["accuracy"]}
    gs = BS.paired_bootstrap(yv, binput.y_pred_gradient_boosting, binput.y_pred_logistic_regression,
                             groups=binput.group_id, n_boot=BS.N_BOOT, seed=BS.SEED_GROUP)
    rs = BS.paired_bootstrap(yv, binput.y_pred_gradient_boosting, binput.y_pred_logistic_regression,
                             groups=None, n_boot=BS.N_BOOT, seed=BS.SEED_ROW)
    _write_csv(gs.rename(columns=lambda c: c.replace("_a", "_gradient_boosting").replace("_b", "_logistic_regression")
                         if c.endswith(("_a", "_b")) else c), SUB["bootstrap"] / "paired_bootstrap_samples.csv")
    _write_csv(rs.rename(columns=lambda c: c.replace("_a", "_gradient_boosting").replace("_b", "_logistic_regression")
                         if c.endswith(("_a", "_b")) else c), SUB["bootstrap"] / "paired_row_bootstrap_samples_SECONDARY.csv")
    gsize = groups.value_counts()
    agree = (binput.y_pred_gradient_boosting == binput.y_pred_logistic_regression)
    summary = {
        "comparison": "Gradient Boosting (A) minus Logistic Regression (B), validation partition",
        "predictions_used": "saved Phase 5 (GB) and Phase 4 (LR) validation predictions; identical rows and order",
        "observed": observed,
        "group_bootstrap": {"role": "PRIMARY", "sampling_unit": "feature-vector group (group_id, frozen Phase 2 manifest)",
                            "n_resamples": BS.N_BOOT, "seed": BS.SEED_GROUP, "rng": "numpy.random.default_rng",
                            "n_groups": int(groups.nunique()), "n_rows": int(len(binput)),
                            "n_singleton_groups": int((gsize == 1).sum()), "largest_group_rows": int(gsize.max()),
                            "n_conflicting_label_groups": int(d["val"]["meta"].groupby("group_id").group_is_conflicting.first().sum()),
                            "interval": "95% percentile (numpy.percentile, linear interpolation)",
                            **BS.summarize(gs, observed)},
        "row_bootstrap": {"role": "SECONDARY (separate independence assumption: rows treated as exchangeable units)",
                          "sampling_unit": "validation row", "n_resamples": BS.N_BOOT, "seed": BS.SEED_ROW,
                          "rng": "numpy.random.default_rng", "n_rows": int(len(binput)),
                          "interval": "95% percentile (numpy.percentile, linear interpolation)",
                          **BS.summarize(rs, observed)},
        "paired_prediction_agreement": {"rows_same_prediction": int(agree.sum()), "rows_different_prediction": int((~agree).sum()),
                                        "gb_correct_lr_wrong": int(((binput.y_pred_gradient_boosting == binput.y_true) & (binput.y_pred_logistic_regression != binput.y_true)).sum()),
                                        "lr_correct_gb_wrong": int(((binput.y_pred_logistic_regression == binput.y_true) & (binput.y_pred_gradient_boosting != binput.y_true)).sum())},
        "limitations_of_the_resampling_design": [
            "Groups are EXACT duplicate feature vectors only; rows that differ in one or a few codes remain separate units "
            "and may still be dependent.",
            "Within a group both deterministic models give the same prediction for every row, so the group resample keeps "
            "that dependence; resample size varies (number of rows per resample is reported).",
            "Validation is one fixed set of 1,660 rows (868 groups) drawn by the frozen split; the interval describes "
            "resampling variability of this set, not other data sources or time periods.",
            "Both models are fixed (trained once on Train); variability due to training data or random seeds is not included.",
            "The percentile interval is an approximation; with discrete metric values and 868 units it is not exact.",
            "Only one pre-specified comparison is reported; no multiplicity adjustment is involved.",
        ],
    }
    _json(SUB["bootstrap"] / "paired_bootstrap_summary.json", summary)
    ctx.update(cv=cv, val=val, comp=comp, timing=t_sum, rsum=rsum, rsc=rsc, rep=rep, msum=msum, imp=imp,
               unchanged=unchanged, cv_checks=cv_checks, vchk=vchk, t_chk=t_chk, boot=summary, gs=gs, rs=rs,
               clean_eq=clean_eq)


def size_proxies(models: dict) -> pd.DataFrame:
    rows = []
    for c in CANDIDATES:
        clf = models[c.key].named_steps["clf"]
        r = {"key": c.key, "model": c.name, "artifact_bytes": os.path.getsize(c.model_path), "n_trees": None,
             "total_leaves": None, "max_tree_depth": None, "n_coefficients": None, "stored_training_matrix": None}
        if hasattr(clf, "coef_"):
            r["n_coefficients"] = int(clf.coef_.size)
        if hasattr(clf, "tree_"):
            r.update(n_trees=1, total_leaves=int(clf.get_n_leaves()), max_tree_depth=int(clf.get_depth()))
        if hasattr(clf, "estimators_"):
            est = np.ravel(clf.estimators_)
            r.update(n_trees=len(est), total_leaves=int(sum(e.get_n_leaves() for e in est)),
                     max_tree_depth=int(max(e.get_depth() for e in est)))
        if hasattr(clf, "_fit_X"):
            r["stored_training_matrix"] = "x".join(map(str, clf._fit_X.shape))
        r["n_selected_hyperparameters"] = len(json.loads(c.json_path.read_text())["config"]["params"])
        rows.append(r)
    return pd.DataFrame(rows)


def load_or_create_config() -> tuple[dict, bool]:
    if CONFIG_PATH.exists():
        return json.loads(CONFIG_PATH.read_text(encoding="utf-8")), False
    cfg = default_config()
    _json(CONFIG_PATH, cfg)
    return cfg, True


def write_rubric(path, cfg):
    lines = ["# Multi-criteria rubric and scoring rules (Question 5(d))", "",
             "Generated by `python -m src.run_phase7a`. Decision record: D-043 / D-044. **The rubric levels, the scores and the "
             "weights are proposals for the student to review; they are not approved decisions.**", "",
             "## Scoring formula", ""]
    lines += [f"- **{k}**: {v}" for k, v in M.FORMULAS.items()]
    lines += ["", "## Criteria", "", "| criterion | direction | input | normalization |", "|---|---|---|---|",
              "| performance | higher is better | CV Macro-F1 mean, CV accuracy mean, validation Macro-F1, validation accuracy "
              "(sub-weights in config; phishing recall supplementary, sub-weight 0 by default) | minmax / ratio |",
              "| robustness | higher is better | RS_macro_f1 = mean Macro-F1 change at 5/10/20 % missing cells (D-041) | minmax / ratio |",
              "| interpretability | higher is better | rubric score 1–5 (below) | (s − 1)/4 |",
              "| training cost | lower is better | median fit time on the full training partition (s) | log10 then minmax / ratio |",
              "| inference cost | lower is better | median predict time on validation (s) | log10 then minmax / ratio |",
              "| implementation complexity | higher score is better (5 = simplest) | rubric score 1–5 (below) | (s − 1)/4 |",
              "", "Edge cases: if all candidates have the same value of a quantitative criterion, every candidate gets 1.0. "
              "Min-max normalization maps the best candidate to 1 and the worst to 0 even when the raw differences are small; "
              "the ratio alternative is reported in the sensitivity analysis.", ""]
    for q, r in RUBRIC.items():
        lines += [f"## Rubric: {q.replace('_', ' ')}", "", f"Direction: {r['direction']}.", "",
                  f"Assignment rule: {r['assignment_rule']}", "", "| level | descriptor |", "|---|---|"]
        lines += [f"| {lv} | {txt} |" for lv, txt in sorted(r["levels"].items(), reverse=True)]
        lines += ["", "Current values in the configuration file:", "", "| model | score | status | facts used |", "|---|---|---|---|"]
        lines += [f"| {NAMES[k]} | {cfg['qualitative_scores'][q][k]['score']} | {cfg['qualitative_scores'][q][k].get('status', '')} | "
                  f"{cfg['qualitative_scores'][q][k].get('facts_used', '')} |" for k in KEYS]
        lines.append("")
    lines += ["## Approval", "", "No model is selected until `approval.criteria_weights_approved`, "
              "`approval.qualitative_scores_approved`, `approval.normalization_and_rule_approved` are true and "
              "`approval.approved_by` is filled in `model_selection/model_selection_config.json` by the student. Weights "
              "must not be chosen or changed using test results."]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def stage_selection(ctx: dict) -> None:
    print("[7/9] multi-criteria scoring + sensitivity analysis")
    comp = pd.read_csv(SUB["validation_comparison"] / "integrated_model_comparison.csv")
    rsc = pd.read_csv(SUB["robustness"] / "robustness_scores.csv")
    sizes = size_proxies(ctx["models"])
    _write_csv(sizes, SUB["model_selection"] / "model_size_proxies.csv")
    cfg, created = load_or_create_config()
    ev = comp.merge(rsc[["key", "RS_macro_f1", "RS_accuracy", "mean_corrupted_macro_f1", "mean_corrupted_accuracy",
                         "retention_macro_f1"]], on="key")
    for q in M.QUALITATIVE:
        ev[f"{q}_score"] = [cfg["qualitative_scores"][q][k]["score"] for k in ev.key]
        ev[f"{q}_score_status"] = [cfg["qualitative_scores"][q][k].get("status", "") for k in ev.key]
    ev = ev.set_index("key").loc[KEYS].reset_index()
    _write_csv(ev, SUB["model_selection"] / "model_selection_evidence.csv")
    problems = M.validate_config(cfg, KEYS)
    approved = M.is_approved(cfg) and not problems
    write_rubric(SUB["model_selection"] / "multi_criteria_rubric.md", cfg)
    if problems:
        print("CONFIG PROBLEMS:\n  " + "\n  ".join(problems), file=sys.stderr)
        ctx.update(cfg=cfg, cfg_problems=problems, approved=False, evidence=ev, scores=None, sens=None)
        return
    st = M.score_table(ev, cfg)
    st.insert(1, "model", st.key.map(NAMES))
    st["configuration_status"] = M.approval_status(cfg)["label"] if not problems else "INVALID"
    _write_csv(st, SUB["model_selection"] / "model_selection_scores.csv")
    sens = M.sensitivity(ev, cfg)
    _write_csv(sens["scenarios"], SUB["sensitivity"] / "sensitivity_analysis.csv")
    _write_csv(sens["influence"], SUB["sensitivity"] / "sensitivity_influence.csv")
    _write_csv(sens["dirichlet_summary"], SUB["sensitivity"] / "sensitivity_dirichlet_summary.csv")
    _write_csv(sens["dirichlet_conditional_weights"], SUB["sensitivity"] / "sensitivity_dirichlet_conditional_weights.csv")
    _write_csv(sens["dirichlet_weights_sample_head"], SUB["sensitivity"] / "sensitivity_dirichlet_first50_weights.csv")
    _write_csv(sens["qualitative_pm1_summary"], SUB["sensitivity"] / "sensitivity_qualitative_pm1_summary.csv")
    _json(SUB["sensitivity"] / "sensitivity_design.json", {
        "configuration_status": st.configuration_status.iloc[0], "formulas": M.FORMULAS,
        "one_at_a_time_grid": M.OAT_GRID, "rescaling": "other weights multiplied by (1 - w_varied) / (sum of other base weights)",
        "dirichlet": {"n": M.N_DIRICHLET, "alpha": [1.0] * len(M.CRITERIA), "seed": M.SEED_DIRICHLET,
                      "ranking_ties": "first place uses the tie-break rule; mean ranks ignore exact ties (probability ~0)"},
        "qualitative_pm1": {"n_combinations": sens["n_qualitative_combinations"], "clip": [1, 5]},
        "normalization_alternatives": ["ratio", "minmax without log10 time transform"],
        "performance_definitions": ["CV only", "validation only", "Macro-F1 only", "incl. phishing recall"],
        "influence_definition": "share of one-at-a-time grid points whose top model differs from the base configuration",
        "base_top_model": sens["base_top"]})
    ctx.update(cfg=cfg, cfg_problems=problems, approved=approved, evidence=ev, scores=st, sens=sens, cfg_created=created)


def write_manifest(ctx: dict) -> None:
    print("[8/9] pre-test freeze manifest")
    cfg = ctx["cfg"]
    st = ctx.get("scores")
    selected = None
    if ctx["approved"] and st is not None:
        selected = st.sort_values("rank").key.iloc[0]
    from src.selection.data import BY_KEY
    man = {
        "manifest_version": 2, "generated_utc": ctx["started"], "generator": "python -m src.run_phase7a",
        "status": ("FROZEN AND APPROVED - Phase 7B may run once" if selected else
                   "NOT APPROVED - Phase 7B must not run (approval missing; no model selected)"),
        "test_partition_accessed_in_phase7a": False,
        "candidates": [{k: r[k] for k in ("key", "name", "question", "config_id", "estimator", "selected_params",
                                          "representation", "artifact", "artifact_sha256", "artifact_json_sha256",
                                          "preprocessing")} for r in ctx["cand_record"]],
        "data_and_split_hashes": data_hashes(),
        "positive_label": POSITIVE_LABEL,
        "metric_definitions": {
            "accuracy": "share of correctly classified rows",
            "macro_f1": "unweighted mean of the F1 of class -1 (Phishing) and class 1 (Legitimate); sklearn f1_score(average='macro', labels=[-1, 1])",
            "phishing_precision_recall_f1": "pos_label = -1 (src/evaluation/metrics.py)",
            "roc_auc_average_precision": "on P(Phishing) = predict_proba column of class -1 (never by position)",
            "confusion_matrix": "rows = true, columns = predicted, label order [-1, 1]"},
        "robustness_protocol": ROB.PROTOCOL,
        "bootstrap_design": {k: ctx["boot"][k] for k in ("comparison",)} | {
            "primary": {k: ctx["boot"]["group_bootstrap"][k] for k in ("sampling_unit", "n_resamples", "seed", "interval")},
            "secondary": {k: ctx["boot"]["row_bootstrap"][k] for k in ("sampling_unit", "n_resamples", "seed", "interval")}},
        "selection_criteria": M.CRITERIA, "criteria_definitions": cfg["criteria"],
        "criteria_weights": {c: cfg["criteria"][c]["weight"] for c in M.CRITERIA},
        "normalization": cfg["normalization"], "model_selection_formula": M.FORMULAS,
        "qualitative_scores": cfg["qualitative_scores"], "tie_breaking_rule": cfg["tie_break"],
        "approval": cfg["approval"], "approval_status": M.approval_status(cfg),
        "configuration_problems": ctx["cfg_problems"],
        "pretest_selected_model": selected,
        "pretest_selected_model_name": NAMES[selected] if selected else None,
        "pretest_selected_model_score": (float(st.set_index("key").loc[selected, "score"]) if selected else None),
        "selection_ranking": ([{"rank": int(r["rank"]), "key": r.key, "model": NAMES[r.key], "score": float(r.score)}
                               for _, r in st.sort_values("rank").iterrows()] if st is not None else None),
        "selection_frozen_utc": ctx["started"] if selected else None,
        "approval_metadata": {k: cfg["approval"].get(k) for k in ("approved_by", "approved_date", "notes")}
                             | {"final_approval": cfg.get("final_approval")},
        "rubric": RUBRIC,
        "classification_rule": "unchanged scikit-learn predict() of each saved pipeline (default decision rule, "
                               "equivalent to P(Phishing) >= 0.5 up to tie handling); the same rule produced every saved "
                               "validation prediction; the D-020 threshold t* = 0.45 is not used",
        "training_protocol": "saved pipelines fitted on the frozen training partition only (Phases 4/5); no refit, no "
                             "Train+Validation combination, no refit of preprocessing for Phase 7B",
        "selection_status": "SELECTED (approved configuration)" if selected else "NOT SELECTED - student approval missing",
        "file_hashes": {relpath(p): sha256_file(p) for p in (
            CONFIG_PATH, SUB["model_selection"] / "model_selection_evidence.csv",
            SUB["robustness"] / "robustness_scores.csv", SUB["validation_comparison"] / "integrated_model_comparison.csv",
            SUB["bootstrap"] / "paired_bootstrap_summary.json") if p.exists()},
        "phase7b": {"entry_point": "python -m src.run_phase7b --confirm-one-time-test-evaluation",
                    "output_dir": relpath(OUT / "final_test_phase7b"),
                    "environment_requirements": ["same package versions as recorded in phase7a_provenance.json",
                                                 "default threading (no threadpool limits): k-NN predictions on exact "
                                                 "distance ties depend on the OpenMP thread count (D-046)"],
                    "rules": ["evaluate all five frozen candidates once on the untouched test partition",
                              "no refit, no retuning, no threshold change",
                              "the pre-test selected model above is reported as the selected model regardless of test ranking",
                              "refuses to run unless approval is complete and every hash above matches"]},
    }
    _json(MANIFEST_PATH, man)
    (SUB["pretest_freeze"] / "manifest_sha256.txt").write_text(sha256_file(MANIFEST_PATH) + "\n", encoding="utf-8")
    ctx["manifest"] = man


def make_figures(ctx: dict, which: str) -> list:
    print("[9/9] figures")
    cap_path = SUB["figures"] / "figure_captions.json"
    captions = json.loads(cap_path.read_text()) if (which == "selection" and cap_path.exists()) else []
    fd = SUB["figures"]
    if which == "all":
        F.cv_validation(ctx["comp"], fd / "fig_q5_cv_validation_comparison", captions)
        F.timing(ctx["timing"], fd / "fig_q5_timing", captions)
        F.robustness(ctx["rsum"], "macro_f1", "Macro-F1", fd / "fig_q5_robustness_macro_f1", captions)
        F.robustness(ctx["rsum"], "accuracy", "Accuracy", fd / "fig_q5_robustness_accuracy", captions)
        F.robustness(ctx["rsum"], "phishing_recall", "Phishing recall", fd / "fig_q5_robustness_phishing_recall", captions)
        F.bootstrap(ctx["gs"], ctx["rs"], {"group_bootstrap": ctx["boot"]["group_bootstrap"],
                                           "row_bootstrap": ctx["boot"]["row_bootstrap"]},
                    fd / "fig_q5_bootstrap_gb_vs_lr", captions)
    captions = [c for c in captions if not c["figure"].startswith(("fig_q5_mcda", "fig_q5_sensitivity"))]
    if ctx.get("scores") is not None:
        prov = M.approval_status(ctx["cfg"])["tag"]
        F.mcda_scores(ctx["scores"], prov, fd / "fig_q5_mcda_scores", captions)
        bw = {c: ctx["cfg"]["criteria"][c]["weight"] for c in M.CRITERIA}
        F.sensitivity_oat(ctx["sens"]["scenarios"], bw, prov, fd / "fig_q5_sensitivity_one_at_a_time", captions)
        F.sensitivity_wins(ctx["sens"]["dirichlet_summary"], ctx["sens"]["qualitative_pm1_summary"],
                           ctx["sens"]["scenarios"], prov, fd / "fig_q5_sensitivity_rank_first_share", captions)
    _json(cap_path, captions)
    return captions


# --------------------------------------------------------------------------- reports
def write_checklist(ctx, path):
    o = relpath(OUT)
    st = M.approval_status(ctx["cfg"])["label"]
    lines = [
        "# Question 5 — technical evidence checklist (Phase 7A)", "",
        "Generated by `python -m src.run_phase7a`. Lists artifacts per Q5 sub-question. No interpretation. Wording checked "
        "against the local course PDF (Question 5 a–e).", "",
        "| Part | Requirement (PDF) | Status | Artifacts | Student must write / decide |", "|---|---|---|---|---|",
        f"| Q5(a) | ≥4 finalized candidates from Q2 and Q4 incl. ≥1 linear/probabilistic and ≥1 ensemble; CV mean and SD | Done "
        f"(LR, k-NN from Q2; DT, RF, GB from Q4; saved artifacts, not retuned; CV from saved fold files, re-verified) | "
        f"`{o}/configurations/finalized_candidates.json`, `{o}/cv_comparison/`, `{o}/validation_comparison/`, "
        "`figures/fig_q5_cv_validation_comparison.*`, `fig_q5_timing.*` | Comparison of CV scores and fold variation |",
        f"| Q5(b) | Controlled robustness study on validation, ≥3 severities, one realistic scenario, same perturbations and "
        f"examples for all models; Macro-F1 vs severity plot | Done (missing features, 5/10/20 % + clean, 10 masks each, "
        f"identical masks for all models) | `{o}/robustness/`, `figures/fig_q5_robustness_*.{{png,pdf}}` | Description of the "
        "measured changes |",
        f"| Q5(c) | Paired bootstrap CI for a difference between two models on validation/OOF predictions; state sampling unit "
        f"and number of resamples; discuss what it permits | Done (GB − LR Macro-F1 and accuracy; primary group bootstrap, "
        f"secondary row bootstrap; B = {BS.N_BOOT:,}) | `{o}/bootstrap/`, `figures/fig_q5_bootstrap_gb_vs_lr.*` | What the "
        "interval permits and does not permit to conclude |",
        f"| Q5(d) | Multi-criteria table (performance, robustness, interpretability, training/inference cost, implementation "
        f"complexity); justify weights; sensitivity analysis | Framework done; weights / qualitative scores **{st}** | "
        f"`{o}/model_selection/` (rubric, config, evidence, scores), `{o}/sensitivity/`, `figures/fig_q5_mcda_scores.*`, "
        "`fig_q5_sensitivity_*` | **Approve or change weights and qualitative scores; justify weights** |",
        f"| Q5(e) | Freeze hyperparameters and selection rules; one final test evaluation of all frozen candidates; report "
        f"metrics, selected model, limitations | **Prepared only** (freeze manifest, guarded `src/run_phase7b.py`); test NOT "
        f"accessed | `{o}/pretest_freeze/pretest_freeze_manifest.json` | Approval, then Phase 7B; limitations / threats to validity |",
        "", "Test partition: not accessed (shared all-row loaders blocked during the run; test rows skipped at CSV parse time). "
        "Phase 1–6 files hashed before and after the run.",
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_summary(ctx, path):
    comp = ctx["comp"]
    a = comp[["model", "cv_accuracy_mean", "cv_accuracy_sd", "cv_macro_f1_mean", "cv_macro_f1_sd", "val_accuracy",
              "val_macro_f1"]]
    b = comp[["model", "val_phishing_precision", "val_phishing_recall", "val_phishing_f1", "val_roc_auc",
              "val_average_precision", "fit_time_s_median", "predict_time_s_median"]]
    cm = comp[["model", "val_tp_true-1_pred-1", "val_fn_true-1_pred1", "val_fp_true1_pred-1", "val_tn_true1_pred1"]]
    r = ctx["rsum"]
    rt = r.pivot(index="model", columns="severity", values="macro_f1_mean").loc[[NAMES[k] for k in KEYS]]
    rs_ = r.pivot(index="model", columns="severity", values="macro_f1_sd").loc[[NAMES[k] for k in KEYS]]
    ra = r.pivot(index="model", columns="severity", values="accuracy_mean").loc[[NAMES[k] for k in KEYS]]
    rr = r.pivot(index="model", columns="severity", values="phishing_recall_mean").loc[[NAMES[k] for k in KEYS]]

    def sev_table(mean, sd=None):
        t = pd.DataFrame({"model": mean.index})
        for s in mean.columns:
            t[f"{100 * s:g}%"] = [f"{mean.loc[m, s]:.4f}" + (f" ± {sd.loc[m, s]:.4f}" if sd is not None and s > 0 else "")
                                  for m in mean.index]
        return t
    g, rb = ctx["boot"]["group_bootstrap"], ctx["boot"]["row_bootstrap"]
    lines = ["# Phase 7A — technical summary (factual)", "",
             "Generated by `python -m src.run_phase7a`. Numbers copied from this run. No interpretation. Test partition NOT accessed.", "",
             "## Q5(a) Candidates (frozen; CV = saved 5-fold training CV, SD ddof = 1; validation = saved predictions)", "",
             _md(a), "", _md(b, fmt="{:.4g}"), "",
             "Timing: median of 7 sequential refits of a clone of each saved pipeline (1 warm-up, one thread); predict on validation.", "",
             _md(cm, fmt="{:.0f}"), "",
             "## Q5(b) Missing-feature robustness (validation; mean ± SD over 10 masks)", "",
             "Macro-F1:", "", _md(sev_table(rt, rs_)), "", "Accuracy:", "", _md(sev_table(ra)), "",
             "Phishing recall:", "", _md(sev_table(rr)), "",
             _md(ctx["rsc"][["model", "clean_macro_f1", "RS_macro_f1", "RS_accuracy", "mean_corrupted_macro_f1",
                             "retention_macro_f1"]], fmt="{:.4f}"), "",
             f"Pipelines unchanged by the experiment (joblib hash): {all(ctx['unchanged'].values())}. Clean baseline equals "
             f"validation Macro-F1: {all(ctx['clean_eq'].values())}. NaN handled by the training-fitted mode imputer "
             f"(transform equals Train-mode fill: {bool(ctx['imp'].transform_equals_train_mode_fill.all())}).", "",
             "## Q5(c) Paired bootstrap, GB − LR (validation)", "",
             f"- Observed Macro-F1 difference {ctx['boot']['observed']['macro_f1_diff']:+.4f}; accuracy difference "
             f"{ctx['boot']['observed']['accuracy_diff']:+.4f}.",
             f"- PRIMARY group bootstrap ({g['n_groups']} groups, {g['n_rows']} rows, B = {g['n_resamples']:,}, seed {g['seed']}): "
             f"Macro-F1 mean {g['macro_f1_diff']['bootstrap_mean']:+.4f}, 95% percentile interval "
             f"[{g['macro_f1_diff']['percentile_2.5']:+.4f}, {g['macro_f1_diff']['percentile_97.5']:+.4f}]; accuracy "
             f"[{g['accuracy_diff']['percentile_2.5']:+.4f}, {g['accuracy_diff']['percentile_97.5']:+.4f}].",
             f"- SECONDARY row bootstrap (B = {rb['n_resamples']:,}, seed {rb['seed']}): Macro-F1 "
             f"[{rb['macro_f1_diff']['percentile_2.5']:+.4f}, {rb['macro_f1_diff']['percentile_97.5']:+.4f}].", "",
             "## Q5(d) Multi-criteria scoring", "",
             f"- Configuration status: **{M.approval_status(ctx['cfg'])['label']}**. "
             f"Problems: {ctx['cfg_problems'] or 'none'}.",
             "- Weights: " + ", ".join(f"{c} {ctx['cfg']['criteria'][c]['weight']:.4f}" for c in M.CRITERIA)]
    if ctx.get("scores") is not None:
        st = ctx["scores"].sort_values("rank")
        lines += ["", _md(st[["model", "performance", "robustness", "interpretability", "training_cost", "inference_cost",
                              "implementation_complexity", "score", "rank"]], fmt="{:.3f}"), "",
                  f"- Sensitivity (same configuration): top model under the configured weights = {NAMES[ctx['sens']['base_top']]}; "
                  "rank-first shares (Dirichlet, 20,000 weight vectors): " +
                  ", ".join(f"{NAMES[k]} {v:.3f}" for k, v in ctx["sens"]["dirichlet_summary"].set_index("key").share_ranked_first.items()), ""]
    lines += [f"- Pre-test selected model: **{ctx['manifest']['pretest_selected_model'] or 'NONE (approval missing)'}**.", "",
              "## Environment", "", f"- Python {ctx['env']['python']}, {ctx['env']['platform']}, {ctx['env']['cpu_count']} CPUs",
              "- " + ", ".join(f"{k} {v}" for k, v in ctx["versions"].items()), f"- Runtime {ctx['runtime']:.1f} s", "",
              "## Figures", ""] + [f"- `figures/{c['figure']}` (.png 300 dpi, .pdf): {c['caption']}" for c in ctx["captions"]]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


# --------------------------------------------------------------------------- main
def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=("all", "selection"), default="all")
    args = ap.parse_args(argv)
    final_dir = OUT / "final_test_phase7b"
    if final_dir.exists() and any(final_dir.iterdir()):
        print(f"REFUSED: Phase 7B output exists ({relpath(final_dir)}). The pre-test selection and all Phase 7A outputs are "
              "frozen; re-running Phase 7A after test access could reselect or overwrite frozen evidence (D-048).",
              file=sys.stderr)
        return 2
    t0 = time.perf_counter()
    started = datetime.now(timezone.utc).isoformat(timespec="seconds")
    for d in SUB.values():
        d.mkdir(parents=True, exist_ok=True)
    print("[1/9] provenance")
    prov = verify_provenance()
    protected_before = protected_hashes()
    versions = {p: version(p) for p in PACKAGES}
    env = {"python": sys.version.split()[0], "platform": platform.platform(), "cpu_count": os.cpu_count()}
    ctx = {"started": started, "versions": versions, "env": env}
    with forbid_test_access():
        print("[2/9] test-free loading of Train / Validation and the five frozen candidates")
        ctx["data"] = load_train_val()
        ctx["models"] = load_candidate_models()
        ctx["cand_record"] = candidate_record(ctx["models"])
        if args.stage == "all":
            _json(SUB["configurations"] / "finalized_candidates.json", {
                "candidates": ctx["cand_record"], "train_rows": len(ctx["data"]["train"]["X"]),
                "validation_rows": len(ctx["data"]["val"]["X"]), "test_rows_skipped_unread": ctx["data"]["n_test_rows_skipped"],
                "class_definition": {"-1": "Phishing (positive)", "1": "Legitimate"}, "retuned": False, "refitted_for_predictions": False})
            _json(SUB["configurations"] / "phase7a_protocol.json", {
                "decisions": "D-039 - D-045 (docs/experimental_decisions.md), recorded before running",
                "random_state_global": RANDOM_STATE, "timing": {"repeats": CMP.N_TIMING_REPEATS, "warmup": 1, "threads": 1},
                "robustness": ROB.PROTOCOL,
                "bootstrap": {"n_resamples": BS.N_BOOT, "seed_group": BS.SEED_GROUP, "seed_row": BS.SEED_ROW, "ci_level": BS.CI_LEVEL},
                "sensitivity": {"oat_grid": M.OAT_GRID, "n_dirichlet": M.N_DIRICHLET, "seed_dirichlet": M.SEED_DIRICHLET}})
            stage_evidence(ctx)
        else:
            for name, sub, f in (("comp", "validation_comparison", "integrated_model_comparison.csv"),
                                 ("timing", "validation_comparison", "model_timing_comparison.csv"),
                                 ("rsum", "robustness", "robustness_summary.csv"), ("rsc", "robustness", "robustness_scores.csv"),
                                 ("imp", "robustness", "imputation_checks.csv")):
                ctx[name] = pd.read_csv(SUB[sub] / f)
            ctx["boot"] = json.loads((SUB["bootstrap"] / "paired_bootstrap_summary.json").read_text())
            integ = json.loads((SUB["robustness"] / "robustness_integrity.json").read_text())
            ctx["unchanged"], ctx["clean_eq"] = integ["pipelines_unchanged_joblib_hash"], integ["clean_baseline_equals_validation_macro_f1"]
        stage_selection(ctx)
        write_manifest(ctx)
        ctx["captions"] = make_figures(ctx, args.stage)
    ctx["runtime"] = time.perf_counter() - t0
    write_checklist(ctx, OUT / "q5_requirements_checklist.md")
    write_summary(ctx, OUT / "phase7a_technical_summary.md")

    protected_after = protected_hashes()
    changed = sorted(k for k in protected_before if protected_after.get(k) != protected_before[k])
    problems = []
    if changed:
        problems.append(f"protected files changed: {changed}")
    if args.stage == "all":
        if not (ctx["cv_checks"].max_abs_diff < 1e-12).all():
            problems.append("CV recomputation mismatch")
        if not (ctx["vchk"].y_pred_equal_saved.all() and ctx["vchk"].y_true_equal.all() and (ctx["vchk"].p_phishing_max_abs_diff < 1e-12).all()):
            problems.append("saved models do not reproduce saved validation predictions")
        if not ctx["t_chk"].refit_predictions_equal_saved.all():
            problems.append("timing refit predictions differ from saved predictions")
        if not all(ctx["unchanged"].values()) or not all(ctx["clean_eq"].values()):
            problems.append("robustness integrity check failed")
        if not ctx["imp"].transform_equals_train_mode_fill.all() or ctx["imp"].nan_in_transformed_output.any():
            problems.append("NaN handling check failed")
    outputs = sorted(p for p in OUT.rglob("*") if p.is_file() and not p.name.endswith(EXCLUDED_SUFFIXES)
                     and p.name not in NONDETERMINISTIC and "final_test_phase7b" not in p.parts
                     and "selection_review" not in p.parts)
    _json(SUB["provenance"] / "phase7a_provenance.json", {
        "generated_utc": started, "generator": f"python -m src.run_phase7a --stage {args.stage}",
        "prompt": "docs/prompts/phase7a_prompt.md", "packages": versions, "environment": env,
        "processed_csv_sha256": prov["processed_csv_sha256"], "test_partition_accessed": False,
        "test_rows_skipped_unread": ctx["data"]["n_test_rows_skipped"],
        "guard": "shared all-row loaders patched to raise during the whole run (src.selection.data.forbid_test_access)",
        "inputs_read_only": protected_before, "protected_files_changed": changed,
        "deterministic_outputs": {relpath(p): sha256_file(p) for p in outputs},
        "note": "timing tables, files derived from them, figures, summaries and the manifest are excluded from the "
                "deterministic output hashes (wall times vary between runs); selection_review/ has its own provenance "
                "(python -m src.run_phase7a_review)", "problems": problems})
    _json(SUB["configurations"] / "run_config.json", {"stage": args.stage, "started_utc": started,
                                                      "runtime_s": ctx["runtime"], "config_created_this_run": ctx.get("cfg_created")})
    if problems:
        print("VALIDATION FAILED:\n  " + "\n  ".join(problems), file=sys.stderr)
        return 1
    print(f"done in {ctx['runtime']:.1f} s | approved: {ctx['approved']} | selected: {ctx['manifest']['pretest_selected_model']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
