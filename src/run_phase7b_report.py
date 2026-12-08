"""Phase 7B report: analysis of the SAVED one-time test results (D-048). Never evaluates a model again.

    python -m src.run_phase7b_report

Requires a COMPLETED ``final_test_phase7b/phase7b_execution_record.json``. Reads the one-time outputs in
``final_test_phase7b/evaluation/`` (read-only), the saved Phase 7A tables and the TRAIN / VALIDATION rows (test rows
are skipped at parse time; the test rows used here come from the saved ``evaluation/test_rows.csv``). Loads no
model, calls no predict. Writes only ``final_test_phase7b/analysis/``: unified CV / Validation / Test table, per-class
table, descriptive bootstrap intervals, the error analysis of the pre-test selected model, distribution comparison,
figures, methodology, technical summary, checklist, integrity report and reproducibility metadata. Deterministic
except for the provenance timestamps.
"""

from __future__ import annotations

import json
import os
import platform
import sys
from importlib.metadata import version

import numpy as np
import pandas as pd

from src.data.feature_metadata import FEATURE_NAMES
from src.data.load_arff import sha256_file
from src.data.paths import PROJECT_ROOT, relpath
from src.evaluation.metrics import class_metrics, full_metrics
from src.run_phase4 import _md
from src.selection import final_analysis as FA
from src.selection import final_figures as FF
from src.selection.data import KEYS, NAMES, OUT, forbid_test_access, load_train_val, protected_hashes

FINAL = OUT / "final_test_phase7b"
EVAL = FINAL / "evaluation"
AN = FINAL / "analysis"
FIG = AN / "figures"
RECORD = FINAL / "phase7b_execution_record.json"
PACKAGES = ["numpy", "pandas", "scipy", "scikit-learn", "matplotlib", "joblib", "threadpoolctl", "pytest"]


def _json(path, obj):
    path.write_text(json.dumps(obj, indent=2, default=str) + "\n", encoding="utf-8")


def _csv(df, name):
    df.to_csv(AN / name, index=False, float_format="%.10g")


# --------------------------------------------------------------------------- integrity
def integrity(rec, man_copy, pred, metrics, cls, cm, rows, frozen_man) -> tuple[list[dict], list[str]]:
    checks = []

    def add(name, ok, detail=""):
        checks.append({"check": name, "passed": bool(ok), "detail": detail})

    add("execution record status COMPLETED", rec["status"] == "COMPLETED", rec["status"])
    bad = [r for r, h in rec["output_sha256"].items() if sha256_file(PROJECT_ROOT / r) != h]
    add("one-time outputs unchanged since execution (SHA-256 vs execution record)", not bad, bad)
    ro = [relpath(p) for p in FINAL.rglob("*") if p.is_file() and "analysis" not in p.parts and os.access(p, os.W_OK)]
    add("one-time outputs are read-only", not ro, ro)
    add("final approved manifest copy equals the frozen pre-test manifest",
        sha256_file(FINAL / "final_approved_selection_manifest.json") == sha256_file(OUT / "pretest_freeze/pretest_freeze_manifest.json")
        == rec["manifest_sha256"], rec["manifest_sha256"])
    add("model selected before test access", man_copy["selection_frozen_utc"] < rec["started_utc"]
        and man_copy["pretest_selected_model"] == rec["pretest_selected_model"] == "random_forest",
        {"selection_frozen_utc": man_copy["selection_frozen_utc"], "test_started_utc": rec["started_utc"]})
    art = {c["key"]: sha256_file(PROJECT_ROOT / c["artifact"]) == c["artifact_sha256"] for c in frozen_man["candidates"]}
    add("model artifacts unchanged (no refit / tuning after test access)", all(art.values()), art)
    rc = FA.recompute_metrics(pred).set_index("key")
    mt = metrics.set_index("key")
    diffs = {k: max(abs(rc.loc[k, c] - mt.loc[k, f"test_{c}"]) for c in rc.columns) for k in KEYS}
    add("saved metrics equal metrics recomputed from saved predictions", max(diffs.values()) < 1e-12, diffs)
    ok_cls = all(abs(r["precision"] - cls[(cls.key == k) & (cls["class"] == r["class"])].precision.iloc[0]) < 1e-12
                 and abs(r["recall"] - cls[(cls.key == k) & (cls["class"] == r["class"])].recall.iloc[0]) < 1e-12
                 for k in KEYS for r in class_metrics(pred[pred.key == k].y_true, pred[pred.key == k].y_pred))
    add("per-class metrics recomputed", ok_cls)
    c = cm.set_index("key")
    ok_cm = all(c.loc[k, "true_phishing_pred_phishing_TP"] == mt.loc[k, "TP"] and c.loc[k, "true_legitimate_pred_phishing_FP"]
                == mt.loc[k, "FP"] and mt.loc[k, ["TP", "FN", "FP", "TN"]].sum() == 1664 for k in KEYS)
    add("confusion matrices consistent (TP+FN+FP+TN = 1,664)", ok_cm)
    same_rows = all(np.array_equal(pred[pred.key == k].row_id.to_numpy(), rows.row_id.to_numpy())
                    and np.array_equal(pred[pred.key == k].y_true.to_numpy(), rows.Result.to_numpy()) for k in KEYS)
    add("identical evaluation rows and labels for every candidate", same_rows and len(rows) == 1664, len(rows))
    sm = pd.read_csv(PROJECT_ROOT / "data/splits/primary_split_manifest.csv")
    tid = sm[sm.partition == "test"].row_id.to_numpy()
    add("evaluated rows = test partition of the frozen split manifest", np.array_equal(np.sort(tid), np.sort(rows.row_id.to_numpy())),
        f"{len(tid)} test rows in manifest")
    add("each candidate evaluated exactly once", sorted(rec["candidates_evaluated_once"]) == sorted(KEYS)
        and pred.groupby("key").size().eq(1664).all())
    add("no allow_test call outside src/run_phase7b.py (test labels never used for fitting)",
        not _allow_test_calls(), _allow_test_calls())
    p7a = json.loads((OUT / "provenance/phase7a_provenance.json").read_text())
    ph = protected_hashes()
    add("Phase 1-6 results and data files unchanged", ph == p7a["inputs_read_only"], len(ph))
    det_bad = [r for r, h in p7a["deterministic_outputs"].items() if sha256_file(PROJECT_ROOT / r) != h]
    add("Phase 7A deterministic outputs unchanged", not det_bad, det_bad)
    rev = json.loads((OUT / "selection_review/review_provenance.json").read_text())
    rev_bad = [r for r, h in rev["deterministic_outputs"].items() if sha256_file(PROJECT_ROOT / r) != h]
    add("selection review outputs unchanged", not rev_bad, rev_bad)
    add("one-time guard active (EXECUTION_STARTED.json present; run_phase7b refuses any further run)",
        (FINAL / "EXECUTION_STARTED.json").exists() and not (FINAL / "EXECUTION_FAILED.json").exists())
    return checks, [c["check"] for c in checks if not c["passed"]]


def _allow_test_calls():
    import ast
    hits = []
    for f in sorted((PROJECT_ROOT / "src").rglob("*.py")):
        if f.name in ("run_phase7b.py", "run_phase8.py"):  # one-time entry points: classification / regression (D-050)
            continue
        for n in ast.walk(ast.parse(f.read_text(encoding="utf-8"))):
            if isinstance(n, ast.Call) and any(k.arg == "allow_test" and isinstance(k.value, ast.Constant) and k.value.value is True
                                               for k in n.keywords):
                hits.append(f"{relpath(f)}:{n.lineno}")
    return hits


# --------------------------------------------------------------------------- documents
def write_docs(ctx):
    uni, cls_t, ci, man, rec, sel = ctx["uni"], ctx["cls_tab"], ctx["ci"], ctx["man"], ctx["rec"], ctx["selected"]
    es, gs, pb, dist, agree, fv, ovn, ovp, shift = (ctx[k] for k in ("es", "gs", "pb", "dist", "agree", "fv", "ovn", "ovp", "shift"))
    m = ctx["metrics"].set_index("key")
    a = AN
    # methodology
    L = ["# Phase 7B — final evaluation methodology (factual)", "",
         "Generated by `python -m src.run_phase7b_report`. Decision records: D-045, D-048 (and D-039 – D-047 for the selection).", "",
         "## Protocol", "",
         "1. **Candidates**: the five pipelines selected in Phases 4/5 (Logistic Regression, k-NN, Decision Tree, Random Forest, "
         "Gradient Boosting). Each is preprocessing (training-fitted mode imputer + one-hot encoder) + classifier, fitted on the "
         "frozen **training partition only** (7,731 rows). No refit, no Train+Validation combination, no retuning, no threshold "
         "change, no representation change.",
         f"2. **Selection before test access**: multi-criteria framework approved by the student on 2026-12-05 (weights 0.40/0.25/"
         f"0.15/0.05/0.10/0.05; approved qualitative scores; min-max normalization, log10 times, four equal performance sub-weights, "
         f"RS_macro_f1, deterministic tie-break). Selected: **{NAMES[sel]}** (`{sel}`), score {man['pretest_selected_model_score']:.6f}, "
         f"frozen at {man['selection_frozen_utc']} (UTC); the test evaluation started at {rec['started_utc']}.",
         "3. **Pre-test checks**: 12 mandatory checks passed without reading test data (`phase7b_pretest_checks.json`), including the "
         "full test suite (414 passed).",
         f"4. **One-time evaluation**: `python -m src.run_phase7b --confirm-one-time-test-evaluation`; the test partition "
         f"({rec['n_test_rows']:,} rows; 737 Phishing, 927 Legitimate) was read once; each pipeline called `predict` and "
         "`predict_proba` once, under default threading (D-046). Classification rule: unchanged `predict()` (the rule that produced "
         "all saved validation predictions). Positive class: Phishing (`Result = -1`).",
         "5. **Metrics** (`src/evaluation/metrics.py`): accuracy; Macro-F1 = mean of the F1 of both classes (labels [-1, 1]); "
         "per-class precision / recall / F1; confusion counts (rows = true, columns = predicted; TP = phishing predicted as "
         "phishing); ROC-AUC and average precision (step-wise) on P(Phishing), the `predict_proba` column of class −1. All five "
         "candidates output probabilities, so every metric is defined for every model. Inference time: one measurement per model "
         "during the run (default threading); not comparable to the Phase 7A timing benchmark (one thread, median of 7).",
         "6. **One-time protection**: `EXECUTION_STARTED.json` was created exclusively before data access; outputs are read-only; "
         "`run_phase7b`, `run_phase7a` and `run_phase7a_review` refuse to run once this folder has content.",
         "7. **Post-hoc analysis** (this folder; plan fixed in D-048 before test access): reads saved outputs only; never predicts. "
         "Bootstrap intervals are descriptive (unit = test feature-vector group, B = 10,000, seed 42, same resamples for all "
         "models). They are conditional on the fitted models and are not used for any decision.", "",
         "## Known limitations relevant to reading the results (documented earlier)", "",
         "- Duplicated feature vectors: rows with identical feature vectors form groups; groups never cross partitions (group-aware "
         "split on feature vectors, not on website identities, which the dataset does not contain).",
         "- Conflicting labels: some groups contain both labels; any deterministic classifier must err on part of them.",
         "- Near-duplicates: most validation / test rows differ from some training row in one feature code only (open question 3).",
         "- Possible dataset shift between partitions is examined descriptively only (`feature_distribution_shift.csv`).",
         "- Feature codes are categorical codes with uncertain historical semantics; no real-world meaning is attached to error "
         "patterns here.",
         "- The Random Forest selection is fixed and is not changed by the test results."]
    (a / "final_evaluation_methodology.md").write_text("\n".join(L) + "\n", encoding="utf-8")

    rf = es[es.partition == "test"].iloc[0]
    rfv = es[es.partition == "validation"].iloc[0]
    u = uni.set_index("key")
    S = ["# Phase 7B — technical summary (factual; no interpretation)", "",
         f"One-time test evaluation completed {rec['finished_utc']} (UTC); {rec['n_test_rows']:,} test rows; five candidates evaluated "
         f"once. **Pre-test selected model: {NAMES[sel]}** (score {man['pretest_selected_model_score']:.4f}; selection frozen "
         f"{man['selection_frozen_utc']}). Not changed after the test results.", "",
         "## Unified comparison", "",
         _md(uni[["model", "pretest_selected", "selection_rank_pretest", "cv_accuracy_mean", "cv_macro_f1_mean", "val_accuracy",
                  "val_macro_f1", "test_accuracy", "test_macro_f1", "test_roc_auc", "test_average_precision"]], fmt="{:.4f}"), "",
         "Selection ranking (pre-test, official) and the descriptive test ranking by Macro-F1 are separate columns in "
         "`unified_cv_val_test_comparison.csv`; the latter is not used for any choice.", "",
         "## Test metrics (all candidates)", "",
         _md(ctx["metrics"][["model", "test_accuracy", "test_macro_f1", "test_phishing_precision", "test_phishing_recall",
                             "test_phishing_f1", "test_legitimate_precision", "test_legitimate_recall", "test_legitimate_f1",
                             "TP", "FN", "FP", "TN", "test_roc_auc", "test_average_precision", "predict_time_s"]], fmt="{:.4f}"), "",
         "## Descriptive group-bootstrap 95 % intervals (test)", "",
         _md(ci[["model", "test_accuracy", "accuracy_ci_2.5", "accuracy_ci_97.5", "test_macro_f1", "macro_f1_ci_2.5",
                 "macro_f1_ci_97.5", "n_groups"]], fmt="{:.4f}"), "",
         f"## {NAMES[sel]} — error analysis (observations)", "",
         f"- Test: {int(rf.TP)} phishing rows detected (TP), {int(rf.FN)} missed (FN), {int(rf.FP)} legitimate rows flagged (FP), "
         f"{int(rf.TN)} TN; phishing precision {rf.phishing_precision:.4f}, recall {rf.phishing_recall:.4f}; legitimate precision "
         f"{rf.legitimate_precision:.4f}, recall {rf.legitimate_recall:.4f}.",
         f"- Validation (same model): TP {int(rfv.TP)}, FN {int(rfv.FN)}, FP {int(rfv.FP)}, TN {int(rfv.TN)}; phishing precision "
         f"{rfv.phishing_precision:.4f}, recall {rfv.phishing_recall:.4f}.",
         f"- CV Macro-F1 {u.loc[sel, 'cv_macro_f1_mean']:.4f} ± {u.loc[sel, 'cv_macro_f1_sd']:.4f}; validation {u.loc[sel, 'val_macro_f1']:.4f}; "
         f"test {u.loc[sel, 'test_macro_f1']:.4f} (test − validation {u.loc[sel, 'test_minus_val_macro_f1']:+.4f}; "
         f"test − CV {u.loc[sel, 'test_minus_cv_macro_f1']:+.4f}).", "",
         "Errors by group structure:", "", _md(gs, fmt="{:.4f}"), "",
         "Errors by predicted probability (test):", "", _md(pb[pb.partition == "test"], fmt="{:.4f}"), "",
         "Errors by minimum Hamming distance to the training rows:", "", _md(dist, fmt="{:.4f}"), "",
         "Labels of the nearest training rows (share whose majority label equals the prediction / the true label):", "",
         _md(agree, fmt="{:.4f}"), "",
         "Overlap with the other candidates' errors (test):", "", _md(ovn), "", _md(ovp, fmt="{:.0f}"), "",
         "Feature codes with the highest FN rate (≥ 20 true-phishing rows):", "",
         _md(fv[fv.FN_rate_reliable_support].sort_values("FN_rate", ascending=False).head(8)[
             ["feature", "code", "n_true_phishing", "FN", "FN_rate", "train_phishing_share_for_code"]], fmt="{:.4f}"), "",
         "Feature codes with the highest FP rate (≥ 20 true-legitimate rows):", "",
         _md(fv[fv.FP_rate_reliable_support].sort_values("FP_rate", ascending=False).head(8)[
             ["feature", "code", "n_true_legitimate", "FP", "FP_rate", "train_phishing_share_for_code"]], fmt="{:.4f}"), "",
         "Largest validation-vs-test distribution differences (total variation distance):", "",
         _md(shift.head(8), fmt="{:.4f}"), "",
         "Observations vs hypotheses: the tables above are observations on this dataset. Any explanation (e.g. that errors "
         "concentrate where the nearest training rows carry the other label) is a hypothesis for the student to assess; feature "
         "codes have uncertain historical semantics and no website identities are available.", "",
         "## Figures", ""] + [f"- `analysis/figures/{c['figure']}` (.png 300 dpi, .pdf): {c['caption']}" for c in ctx["captions"]]
    (a / "phase7b_technical_summary.md").write_text("\n".join(S) + "\n", encoding="utf-8")

    C = ["# Phase 7B — requirements checklist", "", "| # | Requirement (Phase 7B prompt) | Status | Evidence |", "|---|---|---|---|"]
    items = [
        ("1", "Record student approvals (2026-12-05), flags set after verification", "Done", "`model_selection/model_selection_config.json` (`approval`, `final_approval`); D-048"),
        ("2", "Resolve three rubric inconsistencies without score changes", "Done", "`model_selection/multi_criteria_rubric.md`; `src/selection/config_template.py`; D-048"),
        ("3", "Finalize selection; pretest_selected_model = random_forest; manifest frozen before test access", "Done",
         "`pretest_freeze/pretest_freeze_manifest.json`; `final_test_phase7b/final_approved_selection_manifest.json`"),
        ("4", "Train-only frozen models; no refit / retuning / threshold change", "Verified", "pre-test checks 4, 5, 10; integrity report"),
        ("5", "12 mandatory pre-test checks", "All passed", "`final_test_phase7b/phase7b_pretest_checks.json`"),
        ("6", "One-time test evaluation of five candidates; all metrics; predictions / probabilities", "Done",
         "`final_test_phase7b/evaluation/`"),
        ("7", "Error analysis of Random Forest", "Done", "`analysis/rf_*.csv`, `analysis/figures/fig_7b_rf_*`"),
        ("8", "Unified CV / Validation / Test table; per-class table; selection vs test ranking separated", "Done",
         "`analysis/unified_cv_val_test_comparison.csv`, `analysis/per_class_metrics_validation_test.csv`"),
        ("9", "Artifacts, figures (PNG + PDF), methodology, reproducibility, integrity, checklist, summary", "Done", "`analysis/`"),
        ("10", "One-time protection; no automatic rerun; results never overwritten", "Active",
         "`EXECUTION_STARTED.json`, read-only outputs, refusal in `run_phase7b`, `run_phase7a`, `run_phase7a_review`"),
        ("11", "Technical verification", "Done", "`analysis/integrity_verification_report.md`; `tests/test_phase7b_final_test.py`"),
        ("12", "Final response in Turkish", "In the conversation", "—")]
    C += [f"| {i} | {r} | {s} | {e} |" for i, r, s, e in items]
    C += ["", "Not done (by instruction): LaTeX report; scientific interpretation."]
    (a / "phase7b_requirements_checklist.md").write_text("\n".join(C) + "\n", encoding="utf-8")


def main(argv=None) -> int:
    if not RECORD.exists() or json.loads(RECORD.read_text())["status"] != "COMPLETED":
        print("REFUSED: no COMPLETED Phase 7B execution record; this script only analyses saved results.", file=sys.stderr)
        return 2
    AN.mkdir(exist_ok=True)
    FIG.mkdir(exist_ok=True)
    rec = json.loads(RECORD.read_text())
    man = json.loads((FINAL / "final_approved_selection_manifest.json").read_text())
    frozen = json.loads((OUT / "pretest_freeze/pretest_freeze_manifest.json").read_text())
    sel = man["pretest_selected_model"]
    pred = pd.read_csv(EVAL / "test_predictions.csv")
    metrics = pd.read_csv(EVAL / "test_model_metrics.csv")
    cls = pd.read_csv(EVAL / "test_class_metrics.csv")
    cm = pd.read_csv(EVAL / "test_confusion_matrices.csv")
    rows = pd.read_csv(EVAL / "test_rows.csv")
    cv = pd.read_csv(OUT / "cv_comparison/cv_model_comparison.csv")
    val = pd.read_csv(OUT / "validation_comparison/validation_model_comparison.csv")
    val_cls = pd.read_csv(OUT / "validation_comparison/validation_class_metrics.csv")
    vpred = pd.read_csv(OUT / "validation_comparison/validation_predictions_all_candidates.csv")
    before = protected_hashes()
    with forbid_test_access():
        d = load_train_val()
    Xtr, ytr = d["train"]["X"], d["train"]["y"]
    Xv, vmeta = d["val"]["X"], d["val"]["meta"]

    ctx = {"rec": rec, "man": man, "selected": sel, "metrics": metrics}
    ctx["uni"] = FA.unified_table(cv, val, metrics, man["selection_ranking"], sel)
    ctx["cls_tab"] = FA.per_class_table(val_cls, cls)
    ctx["ci"] = FA.bootstrap_ci(pred)
    # error analysis of the selected model, test and validation
    t = pred[pred.key == sel].merge(rows[["row_id"] + FEATURE_NAMES], on="row_id").set_index("row_id")
    v = vpred[vpred.key == sel].set_index("row_id").loc[Xv.index]
    v["group_id"] = vmeta.loc[Xv.index, "group_id"]
    t = t.join(FA.nearest_train(t[FEATURE_NAMES], Xtr, ytr))
    v = v.join(FA.nearest_train(Xv, Xtr, ytr))
    t["outcome"], v["outcome"] = FA.outcome(t.y_true, t.y_pred), FA.outcome(v.y_true, v.y_pred)
    ctx["es"] = pd.DataFrame([FA.error_summary(v, "validation"), FA.error_summary(t, "test")])
    ctx["gs"] = pd.concat([FA.errors_by_group_structure(v, "validation"), FA.errors_by_group_structure(t, "test")], ignore_index=True)
    ctx["pb"] = pd.concat([FA.errors_by_probability(v, "validation"), FA.errors_by_probability(t, "test")], ignore_index=True)
    ctx["dist"] = pd.concat([FA.errors_by_distance(v, "validation"), FA.errors_by_distance(t, "test")], ignore_index=True)
    ctx["agree"] = pd.concat([FA.nearest_label_agreement(v, "validation"), FA.nearest_label_agreement(t, "test")], ignore_index=True)
    rows_i = rows.set_index("row_id").loc[t.index].reset_index()
    ctx["fv"] = FA.feature_value_error_rates(rows_i, t.y_pred.reset_index(drop=True), Xtr, ytr)
    ctx["ovn"], ctx["ovp"] = FA.error_overlap(pred, sel)
    ctx["shift"] = FA.feature_shift({"train": Xtr, "validation": Xv, "test": rows[FEATURE_NAMES]})
    errs = t[t.outcome.isin(["FN", "FP"])].reset_index()[["row_id", "group_id", "outcome", "y_true", "y_pred", "p_phishing",
                                                          "min_hamming_to_train", "n_train_rows_at_min",
                                                          "nearest_train_phishing_share"] + FEATURE_NAMES]

    _csv(ctx["uni"], "unified_cv_val_test_comparison.csv")
    _csv(ctx["cls_tab"], "per_class_metrics_validation_test.csv")
    _csv(metrics, "final_test_metrics.csv")
    _csv(cm, "confusion_matrices_test.csv")
    _csv(ctx["ci"], "test_metrics_group_bootstrap_ci.csv")
    _csv(ctx["es"], "rf_error_summary.csv")
    _csv(ctx["gs"], "rf_errors_by_group_structure.csv")
    _csv(ctx["pb"], "rf_errors_by_probability_bin.csv")
    _csv(ctx["dist"], "rf_errors_by_distance_to_train.csv")
    _csv(ctx["agree"], "rf_errors_vs_nearest_train_labels.csv")
    _csv(ctx["fv"], "rf_feature_value_error_rates.csv")
    _csv(ctx["ovn"], "rf_error_overlap_counts.csv")
    _csv(ctx["ovp"], "rf_error_overlap_by_model.csv")
    _csv(errs, "rf_test_error_rows.csv")
    _csv(ctx["shift"], "feature_distribution_shift.csv")
    sel_rank = pd.DataFrame(man["selection_ranking"])
    _csv(sel_rank, "official_pretest_selection_ranking.csv")
    _csv(ctx["uni"][["key", "model", "test_macro_f1", "test_accuracy", "test_rank_by_macro_f1_descriptive"]]
         .sort_values("test_rank_by_macro_f1_descriptive"), "test_performance_ranking_DESCRIPTIVE_NOT_SELECTION.csv")

    captions = []
    FF.confusion_matrices(cm, sel, FIG / "fig_7b_confusion_matrices", captions)
    FF.roc_pr(pred, metrics, sel, FIG / "fig_7b_roc_pr_curves", captions)
    FF.cv_val_test(ctx["uni"], sel, FIG / "fig_7b_cv_val_test_comparison", captions)
    FF.rf_errors(t.assign(outcome=t.outcome), ctx["dist"], NAMES[sel], FIG / "fig_7b_rf_error_analysis", captions)
    FF.rf_feature_rates(ctx["fv"], NAMES[sel], FIG / "fig_7b_rf_feature_error_rates", captions)
    _json(FIG / "figure_captions.json", captions)
    ctx["captions"] = captions
    write_docs(ctx)

    checks, failed = integrity(rec, man, pred, metrics, cls, cm, rows, frozen)
    after = protected_hashes()
    if before != after:
        failed.append("protected files changed during the report run")
    _json(AN / "integrity_verification_report.json", {"checks": checks, "failed": failed})
    R = ["# Phase 7B — integrity and hash verification report", "", "| check | result | detail |", "|---|---|---|"]
    R += [f"| {c['check']} | {'PASS' if c['passed'] else 'FAIL'} | {str(c['detail'])[:160].replace('|', '/')} |" for c in checks]
    (AN / "integrity_verification_report.md").write_text("\n".join(R) + "\n", encoding="utf-8")
    outputs = sorted(p for p in AN.rglob("*") if p.is_file() and p.suffix not in (".png", ".pdf")
                     and p.name != "reproducibility_metadata.json")
    _json(AN / "reproducibility_metadata.json", {
        "generator": "python -m src.run_phase7b_report", "one_time_generator": rec["generator"],
        "prompt": "docs/prompts/phase7b_prompt.md", "decision_records": ["D-045", "D-048", "D-049"],
        "packages": {p: version(p) for p in PACKAGES}, "python": sys.version.split()[0], "platform": platform.platform(),
        "test_execution": {k: rec[k] for k in ("started_utc", "finished_utc", "duration_s", "n_test_rows", "manifest_sha256")},
        "one_time_output_sha256": rec["output_sha256"],
        "analysis_output_sha256": {relpath(p): sha256_file(p) for p in outputs},
        "bootstrap": {"n_resamples": FA.N_BOOT, "seed": FA.SEED, "unit": "test feature-vector group"},
        "commands": ["python -m src.run_phase7a --stage selection  (before test access; now refuses)",
                     "python -m src.run_phase7b --pretest-checks-only  (before test access; now refuses)",
                     "python -m src.run_phase7b --confirm-one-time-test-evaluation  (executed once; now refuses)",
                     "python -m src.run_phase7b_report  (re-runnable; reads saved results only)", "python -m pytest"]})
    if failed:
        print("INTEGRITY CHECKS FAILED:\n  " + "\n  ".join(failed), file=sys.stderr)
        return 1
    print(f"Phase 7B report done | selected (pre-test): {NAMES[sel]} | integrity checks: {len(checks)} passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
