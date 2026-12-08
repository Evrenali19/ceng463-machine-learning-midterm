# Phase 7B — requirements checklist

| # | Requirement (Phase 7B prompt) | Status | Evidence |
|---|---|---|---|
| 1 | Record student approvals (2026-12-05), flags set after verification | Done | `model_selection/model_selection_config.json` (`approval`, `final_approval`); D-048 |
| 2 | Resolve three rubric inconsistencies without score changes | Done | `model_selection/multi_criteria_rubric.md`; `src/selection/config_template.py`; D-048 |
| 3 | Finalize selection; pretest_selected_model = random_forest; manifest frozen before test access | Done | `pretest_freeze/pretest_freeze_manifest.json`; `final_test_phase7b/final_approved_selection_manifest.json` |
| 4 | Train-only frozen models; no refit / retuning / threshold change | Verified | pre-test checks 4, 5, 10; integrity report |
| 5 | 12 mandatory pre-test checks | All passed | `final_test_phase7b/phase7b_pretest_checks.json` |
| 6 | One-time test evaluation of five candidates; all metrics; predictions / probabilities | Done | `final_test_phase7b/evaluation/` |
| 7 | Error analysis of Random Forest | Done | `analysis/rf_*.csv`, `analysis/figures/fig_7b_rf_*` |
| 8 | Unified CV / Validation / Test table; per-class table; selection vs test ranking separated | Done | `analysis/unified_cv_val_test_comparison.csv`, `analysis/per_class_metrics_validation_test.csv` |
| 9 | Artifacts, figures (PNG + PDF), methodology, reproducibility, integrity, checklist, summary | Done | `analysis/` |
| 10 | One-time protection; no automatic rerun; results never overwritten | Active | `EXECUTION_STARTED.json`, read-only outputs, refusal in `run_phase7b`, `run_phase7a`, `run_phase7a_review` |
| 11 | Technical verification | Done | `analysis/integrity_verification_report.md`; `tests/test_phase7b_final_test.py` |
| 12 | Final response in Turkish | In the conversation | — |

Not done (by instruction): LaTeX report; scientific interpretation.
