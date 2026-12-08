# Phase 8 — requirements checklist

| # | Requirement (Phase 8 prompt) | Status | Evidence |
|---|---|---|---|
| 1 | Review Phase 6, audit, configurations, artifacts, split, CV, preprocessing, validation, logs | Done | pre-test checks 3–10; D-050 |
| 2 | Established facts verified (62,184 rows; split sizes / dates; CV and Validation MAE) | Verified | pre-test checks 5, 8 |
| 3 | Official pre-test model by lowest Train CV MAE = Random Forest; best-CV vs best-Validation vs official documented | Done | `final_test/final_regression_selection_manifest.json`; D-050 |
| 4 | Frozen preprocessing / training policy; Train-only artifacts; no refit / search / feature change | Verified | pre-test checks 3, 4, 7; manifest `training_protocol` |
| 5 | 12 mandatory pre-test checks (+ Phase 7B immutability) | All passed | `final_test/phase8_pretest_checks.json` |
| 6 | One-time test evaluation of six models; MAE, RMSE, R², mean error, median AE, ±5 / ±10 %; unrounded, unclipped | Done | `final_test/evaluation/` |
| 7 | Unified CV / Validation / Test table; RF CV→Val→Test; R² sign and arithmetic; Dummy comparison; bias | Done | `analysis/unified_cv_val_test_comparison.csv`, `r2_decomposition.csv`, `test_mae_date_block_bootstrap*.csv` |
| 8 | Distribution-shift analysis Train / Validation / Test | Done | `analysis/target_*.csv`, `feature_*.csv` |
| 9 | RF residual and error analysis; largest errors | Done | `analysis/rf_*.csv`, `analysis/figures/fig_8_rf_*` |
| 10 | Report assets: tables, figures (PNG 300 dpi + PDF), methodology, summary, metadata, integrity, checklist | Done | `analysis/` |
| 11 | One-time protection; no rerun; no overwrite; no reranking | Active | `EXECUTION_STARTED.json`, read-only outputs, refusals in `run_phase8`, `run_phase6`, `run_phase6_audit` |
| 12 | Technical verification; prompt saved; logs / README updated | Done | `analysis/integrity_verification_report.md`; `tests/test_phase8_gym_final_test.py`; `docs/prompts/phase8_gym_final_test_prompt.md` |
| 13 | Final response in Turkish | In the conversation | — |

Not done (by instruction): LaTeX report; scientific interpretation; any model change after test access.
