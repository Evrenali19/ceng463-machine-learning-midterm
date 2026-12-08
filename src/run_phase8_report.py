"""Phase 8 report: analysis of the SAVED one-time regression test results (D-050). Never evaluates a model again.

    python -m src.run_phase8_report

Requires a COMPLETED ``results/06_gym_regression/final_test/phase8_execution_record.json``. Reads the read-only
one-time outputs in ``final_test/evaluation/``, the saved Phase 6 tables / validation predictions and the TRAIN /
VALIDATION rows (test rows skipped at parse time; the test rows used here come from the saved ``test_rows.csv``).
Loads no model, calls no predict. Writes only ``final_test/analysis/``. Deterministic except provenance timestamps.
"""

from __future__ import annotations

import ast
import json
import os
import platform
import sys
from importlib.metadata import version

import numpy as np
import pandas as pd

from src.data.load_arff import sha256_file
from src.data.paths import PROJECT_ROOT, RESULTS_DIR, relpath
from src.regression import final_analysis as FA
from src.regression import final_figures as FF
from src.regression import final_test as FT
from src.regression.data import OUT
from src.regression.models import FAMILIES, FAMILY_NAMES
from src.run_phase4 import _md

AN = FT.ANALYSIS
FIG = AN / "figures"
P7B_RECORD = RESULTS_DIR / "07_robustness_model_selection" / "final_test_phase7b" / "phase7b_execution_record.json"
P7A_PROV = RESULTS_DIR / "07_robustness_model_selection" / "provenance" / "phase7a_provenance.json"
PACKAGES = ["numpy", "pandas", "scipy", "scikit-learn", "matplotlib", "joblib", "threadpoolctl", "pytest"]
ENTRY_POINTS = {"src/run_phase7b.py", "src/run_phase8.py"}


def _csv(df, name):
    df.to_csv(AN / name, index=False, float_format="%.10g")


def _json(path, obj):
    path.write_text(json.dumps(obj, indent=2, default=str) + "\n", encoding="utf-8")


def _allow_test_calls():
    hits = []
    for f in sorted((PROJECT_ROOT / "src").rglob("*.py")):
        if relpath(f) in ENTRY_POINTS:
            continue
        for n in ast.walk(ast.parse(f.read_text(encoding="utf-8"))):
            if isinstance(n, ast.Call) and any(k.arg == "allow_test" and not (isinstance(k.value, ast.Constant) and
                                                                              k.value.value is False) for k in n.keywords):
                hits.append(f"{relpath(f)}:{n.lineno}")
    return hits


# --------------------------------------------------------------------------- integrity
def integrity(rec, man, pred, metrics, rows) -> tuple[list, list]:
    from src.selection.data import protected_hashes
    checks = []

    def add(name, ok, detail=""):
        checks.append({"check": name, "passed": bool(ok), "detail": detail})

    add("execution record status COMPLETED, no failure record", rec["status"] == "COMPLETED" and not FT.FAILED.exists())
    bad = [r for r, h in rec["output_sha256"].items() if sha256_file(PROJECT_ROOT / r) != h]
    add("one-time outputs unchanged since execution (SHA-256 vs execution record)", not bad, bad)
    rw = [relpath(p) for p in FT.FINAL.rglob("*") if p.is_file() and "analysis" not in p.parts and os.access(p, os.W_OK)]
    add("one-time outputs are read-only", not rw, rw)
    add("manifest copy = frozen pre-test manifest = execution record",
        sha256_file(FT.FINAL / "final_regression_selection_manifest.json") == sha256_file(FT.MANIFEST) == rec["manifest_sha256"],
        rec["manifest_sha256"])
    add("selection frozen before test access; official model Random Forest",
        man["selection_frozen_utc"] < rec["started_utc"] and man["official_pretest_selected_model"] == "random_forest"
        == rec["official_pretest_selected_model"], {"frozen": man["selection_frozen_utc"], "test_started": rec["started_utc"]})
    art = {c["family"]: sha256_file(PROJECT_ROOT / c["artifact"]) == c["artifact_sha256"] for c in man["candidates"]}
    add("model artifacts unchanged (no refit / retuning after test access)", all(art.values()), art)
    mt = metrics.set_index("family")
    diffs = {}
    for f in FAMILIES:
        g = pred[pred.family == f]
        m = FT.final_metrics(g.y_true, g.y_pred)
        diffs[f] = max(abs(m[k] - mt.loc[f, k]) for k in ("mae", "rmse", "r2", "mean_error_actual_minus_predicted",
                                                           "median_absolute_error", "pct_within_5_people",
                                                           "pct_within_10_people"))
    add("saved metrics equal metrics recomputed from saved predictions", max(diffs.values()) < 1e-9, diffs)
    from sklearn.metrics import mean_absolute_error, r2_score
    sk = {f: abs(mean_absolute_error(pred[pred.family == f].y_true, pred[pred.family == f].y_pred) - mt.loc[f, "mae"]) +
          abs(r2_score(pred[pred.family == f].y_true, pred[pred.family == f].y_pred) - mt.loc[f, "r2"]) for f in FAMILIES}
    add("independent sklearn recomputation of MAE and R²", max(sk.values()) < 1e-9, sk)
    m = pd.read_csv(FT.MANIFEST_CSV)
    tid = m[m.partition == "test"].sort_values("chron_order").row_id.to_numpy()
    add("evaluated rows = test partition of the frozen split manifest, chronological",
        len(tid) == 9304 and np.array_equal(rows.row_id.to_numpy(), tid), len(rows))
    same = all(np.array_equal(pred[pred.family == f].row_id.to_numpy(), tid) and pred[pred.family == f].row_id.is_unique
               for f in FAMILIES)
    add("every test row evaluated exactly once per model; identical rows for all six models", same)
    al = all(np.array_equal(pred[pred.family == f].y_true.to_numpy(), rows.number_people.to_numpy(float)) for f in FAMILIES)
    al = al and bool(np.allclose(pred.residual, pred.y_true - pred.y_pred, atol=1e-9))
    add("predictions aligned with the correct target values; residual = actual - predicted", al)
    add("each model evaluated exactly once", sorted(rec["models_evaluated_once"]) == sorted(FAMILIES))
    add("no allow_test call outside the one-time entry points", not _allow_test_calls(), _allow_test_calls())
    p6 = FT.read_json(OUT / "phase6_provenance.json")["outputs"]
    p6bad = [r for r, h in p6.items() if sha256_file(PROJECT_ROOT / r) != h]
    add("Phase 6 outputs unchanged (phase6_provenance)", not p6bad, p6bad)
    aud = FT.read_json(OUT / "independent_audit" / "audit_provenance.json")["audit_outputs"]
    abad = [r for r, h in aud.items() if sha256_file(PROJECT_ROOT / r) != h]
    add("independent audit outputs unchanged", not abad, abad)
    r7 = FT.read_json(P7B_RECORD)
    b7 = [r for r, h in r7["output_sha256"].items() if sha256_file(PROJECT_ROOT / r) != h]
    add("classification Phase 7B one-time outputs unchanged", not b7, b7)
    add("Phase 1-6 files equal the Phase 7A record", protected_hashes() == FT.read_json(P7A_PROV)["inputs_read_only"])
    add("one-time guard active (EXECUTION_STARTED.json present)", FT.STARTED.exists())
    return checks, [c["check"] for c in checks if not c["passed"]]


# --------------------------------------------------------------------------- documents
def write_docs(ctx):
    rec, man, uni, met = ctx["rec"], ctx["man"], ctx["uni"], ctx["metrics"].set_index("family")
    rs, r2d, boot, bdiff, over = ctx["rs"], ctx["r2d"], ctx["boot"], ctx["bdiff"], ctx["over"]
    ts, grp, top, topd, unseen = ctx["tstats"], ctx["grp"], ctx["top"], ctx["topd"], ctx["unseen"]
    u = uni.set_index("family")
    rf = met.loc["random_forest"]
    M = ["# Phase 8 — final regression evaluation methodology (factual)", "",
         "Generated by `python -m src.run_phase8_report`. Decision records: D-029 – D-038 (Phase 6 protocol and audit), "
         "D-050 (Phase 8).", "",
         "## Protocol", "",
         "1. **Data and split** (unchanged): Gym Crowdedness, 62,184 rows; target `number_people` (count, unchanged); 9 "
         "predictors (D-029). Chronological, day-aligned split frozen in Phase 6 (D-030): Train 43,555 rows (2015-08-14 – "
         "2016-09-10), Validation 9,325 (2016-09-11 – 2016-11-17), Test 9,304 (2016-11-18 – 2017-03-18).",
         "2. **Models** (unchanged): the six Phase 6 pipelines, each with its configuration selected by mean expanding-window "
         "CV MAE (D-032) and refitted once on all Train rows. No refit, no Train+Validation fit, no retuning, no change of "
         "features, preprocessing or scaling; preprocessing statistics come from Train only.",
         f"3. **Official selection before test access**: lowest mean Train CV MAE (D-032 primary metric, applied across "
         f"models per the Phase 8 instruction): **Random Forest** (n_estimators 50, max_depth 10, min_samples_leaf 20, "
         f"max_features 1.0, bootstrap, random_state 42). Frozen {man['selection_frozen_utc']} (UTC); test evaluation "
         f"started {rec['started_utc']}. Best by Validation MAE: Dummy (not a criterion). The other five models are "
         "predefined descriptive comparisons.",
         "4. **Pre-test checks**: 12 mandatory checks + 1 (classification Phase 7B and Phase 1–7A evidence) passed without "
         "test data (`phase8_pretest_checks.json`), including reproduction of the saved CV and Validation predictions and "
         "the full test suite.",
         f"5. **One-time evaluation**: `python -m src.run_phase8 --confirm-one-time-test-evaluation`; {rec['n_test_rows']:,} "
         "test rows read once with `get_xy('test', allow_test=True)`; each model predicted once. Predictions neither rounded "
         "nor clipped (negative predictions counted).",
         "6. **Metrics**: residual = actual − predicted (people). MAE, RMSE (people); R² = 1 − SSE/SST with SST around the "
         "mean of the evaluated test targets (sklearn `r2_score`); mean error (= mean residual; negative = overprediction on "
         "average); median absolute error; % of rows with |residual| ≤ 5 and ≤ 10 people (supplementary, descriptive; not "
         "classification accuracy).",
         "7. **One-time protection**: `EXECUTION_STARTED.json` created exclusively before data access; outputs read-only; "
         "`run_phase8` (all modes), `run_phase6` and `run_phase6_audit` refuse afterwards.",
         "8. **Post-hoc analysis** (plan fixed in D-050 before test access; reads saved outputs only, never predicts): unified "
         "table, R² decomposition, date-block bootstrap (unit = local date, B = 10,000, seed 42; descriptive, conditional on "
         "the fitted models), Random Forest residual analysis, Train / Validation / Test distribution comparison.", "",
         "## Reading the tables", "",
         "All CSV tables in this folder contain **measurements only**. No column is an interpretation. Statements about "
         "causes (sensor or counting changes, academic calendar, holidays, real-world gym use) are not verified by the data "
         "and are left to the student as hypotheses.", "",
         "## Known limitations (documented earlier)", "",
         "- Train → Validation level change and sampling change (D-037, D-038); integer count target used as a continuous "
         "response (open question 19); `is_holiday` constant 0 in Train (open question 18); grid edges (open question 17); "
         "RF predictions depend on Train row order under a fixed seed (audit §5).",
         "- One test period (≈ 4 months, one winter); results are conditional on the frozen models and this period."]
    (AN / "final_evaluation_methodology.md").write_text("\n".join(M) + "\n", encoding="utf-8")

    sel_r2 = r2d[(r2d.partition == "test") & (r2d.family == "random_forest")].iloc[0]
    dm = r2d[(r2d.partition == "test") & (r2d.family == "dummy")].iloc[0]
    tr_, va_, te_ = (ts.set_index("partition").loc[p] for p in ("train", "validation", "test"))
    S = ["# Phase 8 — technical summary (measurements; no interpretation)", "",
         f"One-time regression test evaluation completed {rec['finished_utc']} (UTC): {rec['n_test_rows']:,} rows, six "
         f"models evaluated once. **Official pre-test model: Random Forest** (selected by Train CV MAE before test access; "
         "unchanged).", "",
         "## Unified CV / Validation / Test comparison (people; R² dimensionless)", "",
         _md(uni[["model", "official_pretest_selected", "selection_rank_by_cv_mae", "cv_mae", "cv_rmse", "cv_r2", "val_mae",
                  "val_rmse", "val_r2", "test_mae", "test_rmse", "test_r2"]], fmt="{:.4f}"), "",
         "Official selection ranking = `selection_rank_by_cv_mae`. `test_rank_by_mae_DESCRIPTIVE` and "
         "`validation_rank_by_mae_DESCRIPTIVE` in the CSV are descriptive and not used for any choice.", "",
         "## Supplementary test metrics", "",
         _md(ctx["metrics"][["model", "mae", "rmse", "r2", "mean_error_actual_minus_predicted", "median_absolute_error",
                             "pct_within_5_people", "pct_within_10_people", "pct_overpredicted", "n_negative_predictions",
                             "min_prediction", "mean_predicted", "mean_actual"]], fmt="{:.4f}"), "",
         "## Random Forest (official selection) — measurements", "",
         f"- Test MAE {rf.mae:.4f}, RMSE {rf.rmse:.4f}, R² {rf.r2:.4f}; mean error (actual − predicted) "
         f"{rf.mean_error_actual_minus_predicted:.4f}; median absolute error {rf.median_absolute_error:.4f}; "
         f"{rf.pct_within_5_people:.2f} % within ±5, {rf.pct_within_10_people:.2f} % within ±10 people; "
         f"{rf.pct_overpredicted:.2f} % of rows overpredicted; negative predictions {int(rf.n_negative_predictions)}.",
         f"- MAE: CV {u.loc['random_forest', 'cv_mae']:.4f} → Validation {u.loc['random_forest', 'val_mae']:.4f} "
         f"(+{u.loc['random_forest', 'val_minus_cv_mae']:.4f}) → Test {u.loc['random_forest', 'test_mae']:.4f} "
         f"({u.loc['random_forest', 'test_minus_val_mae']:+.4f} vs Validation).",
         f"- R² arithmetic (test): SSE {sel_r2.sse:.1f}, SST {sel_r2.sst:.1f}, SSE/SST {sel_r2.sse_over_sst:.4f} → R² = 1 − "
         f"{sel_r2.sse_over_sst:.4f} = {sel_r2.r2:.4f}. MSE {sel_r2.mse:.2f} = mean error² {sel_r2.bias_squared:.2f} + "
         f"residual variance {sel_r2.residual_variance:.2f} (mean-error share {100 * sel_r2.bias_share_of_mse:.1f} %). "
         f"R² with the mean error removed would be {sel_r2.r2_if_mean_error_removed:.4f} (arithmetic only; no model was changed).",
         f"- Dummy (constant {dm.target_mean - dm.mean_error + 0:.4f} = Train mean): R² {dm.r2:.4f} = −(ȳ_test − c)² / Var(y_test).",
         f"- Overprediction accounts for {100 * over['share_of_total_absolute_error_from_overprediction']:.1f} % of the "
         f"total absolute error and {100 * over['share_of_sse_from_overprediction']:.1f} % of the SSE.", "",
         "R² decomposition (Validation and Test):", "", _md(r2d, fmt="{:.4f}"), "",
         "Date-block bootstrap (descriptive, unit = local date):", "", _md(boot, fmt="{:.4f}"), "", _md(bdiff, fmt="{:.4f}"), "",
         "Residual summary (Random Forest):", "", _md(rs[["partition", "mae", "rmse", "r2", "mean_error_actual_minus_predicted",
                                                         "median_absolute_error", "pct_within_5_people", "pct_within_10_people",
                                                         "residual_q05", "residual_median", "residual_q95", "abs_error_q90"]],
                                                     fmt="{:.4f}"), "",
         "Errors by subgroup (test):", ""]
    for by in ("hour", "weekday_weekend", "day_name", "year_month", "actual_range", "is_during_semester", "is_holiday"):
        S += [f"*by {by}*", "", _md(grp[(grp.partition == "test") & (grp.group_by == by)].drop(columns=["partition", "group_by"]),
                                    fmt="{:.3f}"), ""]
    S += ["Largest absolute errors (test, top 20 rows):", "", _md(top, fmt="{:.2f}"), "",
          "Largest absolute error per distinct date (test, top 10):", "", _md(topd, fmt="{:.2f}"), "",
          "## Train / Validation / Test distributions (measured)", "",
          _md(ts[["partition", "n_rows", "n_dates", "mean", "median", "sd", "pct_zero", "q90", "hour_balanced_mean_hours_6_22",
                  "comparable_subset_mean_weekday_semester_hours_6_22", "rows_per_date_mean", "hours_covered_per_date_mean",
                  "temperature_mean", "pct_during_semester", "pct_holiday_flag"]], fmt="{:.3f}"), "",
          f"- Mean number of people: Train {tr_['mean']:.2f}, Validation {va_['mean']:.2f}, Test {te_['mean']:.2f}; median "
          f"{tr_['median']:.0f} / {va_['median']:.0f} / {te_['median']:.0f}; SD {tr_['sd']:.2f} / {va_['sd']:.2f} / {te_['sd']:.2f}; "
          f"zero share {tr_['pct_zero']:.2f} % / {va_['pct_zero']:.2f} % / {te_['pct_zero']:.2f} %.",
          "", "Feature values not seen in Train:", "", _md(unseen), "",
          "Observations vs hypotheses: every number above is a measurement. Whether the level changes reflect sensor or "
          "counting changes, the academic calendar, holidays, weather or real use of the gym is not verifiable from these "
          "data and is left to the student.", "", "## Figures", ""]
    S += [f"- `analysis/figures/{c['figure']}` (.png 300 dpi, .pdf): {c['caption']}" for c in ctx["captions"]]
    (AN / "phase8_technical_summary.md").write_text("\n".join(S) + "\n", encoding="utf-8")

    C = ["# Phase 8 — requirements checklist", "", "| # | Requirement (Phase 8 prompt) | Status | Evidence |", "|---|---|---|---|"]
    items = [
        ("1", "Review Phase 6, audit, configurations, artifacts, split, CV, preprocessing, validation, logs", "Done",
         "pre-test checks 3–10; D-050"),
        ("2", "Established facts verified (62,184 rows; split sizes / dates; CV and Validation MAE)", "Verified",
         "pre-test checks 5, 8"),
        ("3", "Official pre-test model by lowest Train CV MAE = Random Forest; best-CV vs best-Validation vs official documented",
         "Done", "`final_test/final_regression_selection_manifest.json`; D-050"),
        ("4", "Frozen preprocessing / training policy; Train-only artifacts; no refit / search / feature change", "Verified",
         "pre-test checks 3, 4, 7; manifest `training_protocol`"),
        ("5", "12 mandatory pre-test checks (+ Phase 7B immutability)", "All passed", "`final_test/phase8_pretest_checks.json`"),
        ("6", "One-time test evaluation of six models; MAE, RMSE, R², mean error, median AE, ±5 / ±10 %; unrounded, unclipped",
         "Done", "`final_test/evaluation/`"),
        ("7", "Unified CV / Validation / Test table; RF CV→Val→Test; R² sign and arithmetic; Dummy comparison; bias", "Done",
         "`analysis/unified_cv_val_test_comparison.csv`, `r2_decomposition.csv`, `test_mae_date_block_bootstrap*.csv`"),
        ("8", "Distribution-shift analysis Train / Validation / Test", "Done", "`analysis/target_*.csv`, `feature_*.csv`"),
        ("9", "RF residual and error analysis; largest errors", "Done", "`analysis/rf_*.csv`, `analysis/figures/fig_8_rf_*`"),
        ("10", "Report assets: tables, figures (PNG 300 dpi + PDF), methodology, summary, metadata, integrity, checklist",
         "Done", "`analysis/`"),
        ("11", "One-time protection; no rerun; no overwrite; no reranking", "Active",
         "`EXECUTION_STARTED.json`, read-only outputs, refusals in `run_phase8`, `run_phase6`, `run_phase6_audit`"),
        ("12", "Technical verification; prompt saved; logs / README updated", "Done",
         "`analysis/integrity_verification_report.md`; `tests/test_phase8_gym_final_test.py`; "
         "`docs/prompts/phase8_gym_final_test_prompt.md`"),
        ("13", "Final response in Turkish", "In the conversation", "—")]
    C += [f"| {i} | {r} | {s} | {e} |" for i, r, s, e in items]
    C += ["", "Not done (by instruction): LaTeX report; scientific interpretation; any model change after test access."]
    (AN / "phase8_requirements_checklist.md").write_text("\n".join(C) + "\n", encoding="utf-8")


def main(argv=None) -> int:
    if not FT.RECORD.exists() or FT.read_json(FT.RECORD)["status"] != "COMPLETED":
        print("REFUSED: no COMPLETED Phase 8 execution record; this script only analyses saved results.", file=sys.stderr)
        return 2
    AN.mkdir(exist_ok=True)
    FIG.mkdir(exist_ok=True)
    rec = FT.read_json(FT.RECORD)
    man = FT.read_json(FT.FINAL / "final_regression_selection_manifest.json")
    sel = man["official_pretest_selected_model"]
    pred = pd.read_csv(FT.EVAL / "test_predictions.csv")
    metrics = pd.read_csv(FT.EVAL / "test_metrics.csv")
    rows = pd.read_csv(FT.EVAL / "test_rows.csv")
    comp = FT.phase6_selection_table()
    vpred = pd.read_csv(OUT / "validation" / "validation_predictions.csv")
    d = FT.load_train_val()
    parts = {}
    for p in ("train", "validation"):
        df = d[p]["raw"].copy()
        df["local_date"] = d[p]["meta"].local_date.to_numpy()
        df["row_id"] = df.index
        parts[p] = df.reset_index(drop=True)
    parts["test"] = rows.copy()
    for df in parts.values():
        df["year_month"] = df.local_date.str[:7]

    ctx = {"rec": rec, "man": man, "metrics": metrics}
    ctx["uni"] = FA.unified_table(comp, metrics, man["selection_ranking"], sel)
    ctx["r2d"] = FA.r2_decomposition({"validation": vpred, "test": pred})
    ctx["boot"], ctx["bdiff"] = FA.date_block_bootstrap(pred, sel)
    t = FA.attach(pred[pred.family == sel].copy(), rows)
    v = FA.attach(vpred[vpred.family == sel].copy(), parts["validation"])
    ctx["rs"] = FA.residual_summary({"validation": v, "test": t})
    ctx["over"] = FA.overprediction_share_of_error(t)
    groups = []
    for part, dd in (("validation", v), ("test", t)):
        for by, order in (("hour", None), ("weekday_weekend", None), ("day_name", ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]),
                          ("year_month", None), ("actual_range", [b[2] for b in FA.ACTUAL_BINS]),
                          ("is_during_semester", None), ("is_start_of_semester", None), ("is_holiday", None)):
            groups.append(FA.group_errors(dd, by, part, order))
    ctx["grp"] = pd.concat(groups, ignore_index=True)
    daily = pd.concat([FA.daily_trend(v, "validation"), FA.daily_trend(t, "test")], ignore_index=True)
    ctx["top"], ctx["topd"] = FA.largest_errors(t)
    ctx["tstats"] = FA.target_stats(parts)
    by_hour, by_dow = FA.target_by(parts, "hour"), FA.target_by(parts, "day_of_week")
    by_month = FA.target_by(parts, "year_month")
    ctx["unseen"] = FA.unseen_values(parts)

    _csv(metrics, "final_test_metrics.csv")
    _csv(ctx["uni"], "unified_cv_val_test_comparison.csv")
    _csv(pd.DataFrame(man["selection_ranking"]), "official_pretest_selection_ranking.csv")
    _csv(ctx["uni"][["family", "model", "test_mae", "test_rank_by_mae_DESCRIPTIVE", "val_mae",
                     "validation_rank_by_mae_DESCRIPTIVE"]].sort_values("test_rank_by_mae_DESCRIPTIVE"),
         "test_mae_ranking_DESCRIPTIVE_NOT_SELECTION.csv")
    _csv(ctx["r2d"], "r2_decomposition.csv")
    _csv(ctx["boot"], "test_mae_date_block_bootstrap.csv")
    _csv(ctx["bdiff"], "test_mae_difference_date_block_bootstrap.csv")
    _csv(ctx["rs"], "rf_residual_summary.csv")
    _csv(pd.DataFrame([ctx["over"]]), "rf_overprediction_share.csv")
    g = ctx["grp"]
    for by, name in (("hour", "rf_errors_by_hour.csv"), ("weekday_weekend", "rf_errors_by_weekday_weekend.csv"),
                     ("day_name", "rf_errors_by_day_of_week.csv"), ("year_month", "rf_errors_by_month.csv"),
                     ("actual_range", "rf_errors_by_actual_range.csv"),
                     ("is_during_semester", "rf_errors_by_semester_flag.csv"), ("is_holiday", "rf_errors_by_holiday_flag.csv"),
                     ("is_start_of_semester", "rf_errors_by_start_of_semester_flag.csv")):
        _csv(g[g.group_by == by], name)
    _csv(daily, "rf_daily_residual_trend.csv")
    _csv(ctx["top"], "rf_largest_errors.csv")
    _csv(ctx["topd"], "rf_largest_errors_distinct_dates.csv")
    _csv(ctx["tstats"], "target_distribution_comparison.csv")
    _csv(by_hour, "target_by_hour.csv")
    _csv(by_dow, "target_by_day_of_week.csv")
    _csv(by_month, "target_by_month.csv")
    _csv(FA.feature_distribution(parts), "feature_distribution_comparison.csv")
    _csv(FA.temperature_distribution(parts), "temperature_distribution_comparison.csv")
    _csv(ctx["unseen"], "feature_values_unseen_in_train.csv")

    captions = []
    name = FAMILY_NAMES[sel]
    FF.model_comparison(ctx["uni"], sel, FIG / "fig_8_cv_val_test_comparison", captions)
    FF.all_models_test(pred, metrics, sel, FIG / "fig_8_all_models_actual_vs_predicted", captions)
    FF.rf_scatter(t, name, FIG / "fig_8_rf_actual_vs_predicted_residuals", captions)
    FF.rf_distributions(t, v, name, FIG / "fig_8_rf_residual_distributions", captions)
    FF.temporal(daily, name, FIG / "fig_8_rf_temporal_residuals", captions)
    FF.subgroups(g, name, FIG / "fig_8_rf_error_subgroups", captions)
    FF.distribution_shift(parts, by_hour, by_dow, by_month, FIG / "fig_8_target_distribution_shift", captions)
    _json(FIG / "figure_captions.json", captions)
    ctx["captions"] = captions
    write_docs(ctx)

    checks, failed = integrity(rec, man, pred, metrics, rows)
    _json(AN / "integrity_verification_report.json", {"checks": checks, "failed": failed})
    R = ["# Phase 8 — integrity and hash verification report", "", "| check | result | detail |", "|---|---|---|"]
    R += [f"| {c['check']} | {'PASS' if c['passed'] else 'FAIL'} | {str(c['detail'])[:160].replace('|', '/')} |" for c in checks]
    (AN / "integrity_verification_report.md").write_text("\n".join(R) + "\n", encoding="utf-8")
    outs = sorted(p for p in AN.rglob("*") if p.is_file() and p.suffix not in (".png", ".pdf")
                  and p.name != "reproducibility_metadata.json")
    _json(AN / "reproducibility_metadata.json", {
        "generator": "python -m src.run_phase8_report", "one_time_generator": rec["generator"],
        "prompt": "docs/prompts/phase8_gym_final_test_prompt.md", "decision_records": ["D-029 – D-038", "D-050", "D-051"],
        "packages": {p: version(p) for p in PACKAGES}, "python": sys.version.split()[0], "platform": platform.platform(),
        "test_execution": {k: rec[k] for k in ("started_utc", "finished_utc", "duration_s", "n_test_rows", "manifest_sha256")},
        "one_time_output_sha256": rec["output_sha256"],
        "analysis_output_sha256": {relpath(p): sha256_file(p) for p in outs},
        "bootstrap": {"n_resamples": FA.N_BOOT, "seed": FA.SEED, "unit": "local calendar date of the test period"},
        "commands": ["python -m src.run_phase8 --freeze-selection  (before test access; now refuses)",
                     "python -m src.run_phase8 --pretest-checks-only  (before test access; now refuses)",
                     "python -m src.run_phase8 --confirm-one-time-test-evaluation  (executed once; now refuses)",
                     "python -m src.run_phase8_report  (re-runnable; saved results only)", "python -m pytest"]})
    if failed:
        print("INTEGRITY CHECKS FAILED:\n  " + "\n  ".join(failed), file=sys.stderr)
        return 1
    print(f"Phase 8 report done | official model: {name} | integrity checks: {len(checks)} passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
