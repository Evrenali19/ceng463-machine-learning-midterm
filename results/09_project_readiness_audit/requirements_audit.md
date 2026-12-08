# Phase 9 — assignment requirements audit (Q1–Q5, 25 sub-questions)

**Source.** Official PDF `docs/assignment/CENG463_Fall_2026_27_TakeHome.pdf`. Copied byte-identically from
`~/Downloads/` (SHA-256 `e2a2ca81…cad09b95`). All 5 pages were read in Phase 9 before the audit.

**Method.**
- Every row of `requirements_matrix_q1_q5.csv` was written after opening the cited output files. README claims were
  not accepted as evidence.
- `python -m src.run_phase9_audit --evidence` checks that all 303 cited paths exist (0 missing).
- Status meanings:
  - **COMPLETE**: the required experiment / table / figure exists and was verified in the saved outputs.
  - **PARTIAL**: evidence exists, but a literal element of the wording is not met or depends on a judgment the
    auditor must not make.
  - **MISSING**: no evidence.
  - **UNVERIFIED**: could not be checked.
- In every row, the explanations, discussion and interpretation the PDF asks for remain **student-authored**
  (column `student_authored`). COMPLETE refers to technical evidence only.

## Summary

| Question | COMPLETE | PARTIAL | MISSING | UNVERIFIED | Critical concerns |
|---|---:|---:|---:|---:|---|
| Q1 | 5 | 0 | 0 | 0 | Target / code semantics not stated in the DOCX or on the UCI page (D-003, student-supplied) |
| Q2 | 5 | 0 | 0 | 0 | — (k-NN tie note D-021 / D-046) |
| Q3 | 3 | 2 | 0 | 0 | Q3(a) integer-count target vs "continuous response"; Q3(c) curves use CV held-out folds, not the Validation partition; upstream dataset source / licence undocumented |
| Q4 | 5 | 0 | 0 | 0 | — (grid-edge selections, open question 11) |
| Q5 | 5 | 0 | 0 | 0 | GB test Macro-F1 0.0001 above the official RF (recorded, selection unchanged) |
| **Total** | **23** | **2** | **0** | **0** | |

Unresolved sub-questions: **Q3(a)** (PARTIAL) and **Q3(c)** (PARTIAL). Details are in the matrix and below.

## General protocol requirements (PDF, "Academic Integrity and Experimental Protocol")

| Requirement | Evidence | Status |
|---|---|---|
| Partitions created before fitting transformations; fixed seed; exact sizes | `data/splits/` (seed 42; 7,731 / 1,660 / 1,664); `results/06_gym_regression/splits/` (43,555 / 9,325 / 9,304) | verified |
| Imputation / scaling / encoding fitted on training data only (per CV fold) | sklearn Pipelines; `preprocessing_validation.json`; independent audit `preprocessing_integrity_checks.csv` | verified |
| Hyperparameters chosen by validation / CV; test untouched during development | Selection by CV (D-017, D-023, D-032); test guarded until Phases 7B / 8 | verified |
| All finalized candidates evaluated on test **once**, at the end; never select by test | Phase 7B: 5 candidates, 1,664 rows; Phase 8: 6 models, 9,304 rows. Selections frozen before access (20:06:49Z < 20:10:41Z; 07:16:58Z < 07:19:17Z) | verified |
| Search spaces, selection metric, preprocessing, compute resources stated | `configs/*search_spaces*.json`, `run_config.json` files, decision log | verified (report must state them) |
| LLM use limited to coding / debugging / environment; disclosure section | `docs/llm_usage_log.md` (Sessions 1–13), `docs/prompts/` | log complete for the sessions it records; the report section is student-authored |
| Acknowledge all data / code / references | UCI metadata recorded; Gym upstream source **not documented** | **gap** (see `source_and_citation_audit.md`) |

**Submission timing (factual observation, no judgment).** The PDF states *Deadline: December 1, 2026, 23:59*.
The project's recorded sessions are dated 2026-12-02 to 2026-12-08. The student should confirm which deadline
or extension applies.

## Specific classification checks (prompt §5)

### Q1
| Check | Result |
|---|---|
| Exact size and class distribution | 11,055 rows; Result -1: 4,898 (44.31 %), 1: 6,157 (55.69 %) (`class_distribution.csv`) |
| Original UCI sources and DOCX preserved | `phishing+websites/` (ARFF, DOCX, `.old.arff`); SHA-256 equal to `data/processed/provenance.json` (Phase 9 check) |
| ARFF-to-CSV conversion and provenance | `src/data/convert.py`; `data/processed/provenance.json` (CSV `685e9fbd…0d72`; `csv_equals_arff_loader: true`) |
| Missing values, duplicates, contradictory labels | 0 missing; 5,206 exact duplicate rows beyond first; 64 feature vectors with both labels |
| Feature dictionary completeness | `docs/dataset_feature_dictionary.md`: 30 features, evidence-tagged [DOCX]/[ARFF]/[INFERRED]/[UNKNOWN] |
| Target-label semantics sourced | **Flag:** not stated in the DOCX or on the UCI page. -1 = Phishing is the student's interpretation (D-003), not independently verified. The report must name its source |
| Random vs stratified comparison | `split_comparison.csv`, `split_class_distributions.csv`, 50-seed `split_seed_sensitivity.csv` |
| Group-aware split reasoning | `group_overlap_analysis.csv`, D-005 (feature-vector-disjoint, not website-disjoint) |
| Fixed splits and CV folds | `primary_split_manifest.csv` (partition + cv_fold), frozen; reproduction tested |
| Leakage-safe preprocessing; unknown categories | Pipelines; `handle_unknown='ignore'` / ordinal unknown → 3; 11 runtime checks |
| 68-column one-hot | `feature_encoding_summary.csv`: 68 one-hot columns over 30 features (recounted in Phase 9) |
| Deliberately invalid demonstration; valid/invalid comparison | Demo 1 (difference 0); demo 2 (+0.0623 Macro-F1, post hoc, D-015) |
| Dataset audit table; protocol diagram | `q1_dataset_audit_table.csv`; `experimental_protocol_diagram.png` (viewed in Phase 9: legible; PNG only) |
| ≥ 3 validity threats | `validity_threats.csv`: 11 rows (4 CONFIRMED, 2 DEMONSTRATED, 5 HYPOTHETICAL) |

### Q2
| Check | Result |
|---|---|
| Dummy, LR, NB variants, k-NN | all four families saved (`results/04_classification/models/`) |
| Preprocessing per model | one-hot (LR, Bernoulli/Multinomial NB, k-NN dense), ordinal (CategoricalNB) |
| ≥ 2 tuning dimensions per non-dummy family | LR C × class_weight; NB smoothing × variant; k-NN n_neighbors × weights × metric (37 configurations) |
| Accuracy, Macro-F1, per-class P/R/F1, confusion matrices | `validation_model_metrics.csv`, `validation_class_metrics.csv`, `confusion_matrices.csv` |
| ROC-AUC and PR-AUC | `roc_auc`, `average_precision` and `pr_auc_trapezoid`; ROC / PR figures |
| AP vs trapezoidal PR-AUC naming | consistent: separate columns with distinct names in Phases 4, 5 and 7B. For the Dummy the two values differ (0.443 vs 0.722); the report must name the summary it uses |
| Controlled imbalance experiment | class_weight None vs balanced (D-018); threshold analysis on training OOF probabilities (D-020) |
| ≥ 10 validation misclassifications + example-level evidence | 10 review examples (distinct groups) + all 131 errors with feature context |

### Q4
| Check | Result |
|---|---|
| DT, RF, AdaBoost, GB | saved, tuned on the frozen folds |
| Strongest non-tree reference and justification | k-NN, highest mean CV Macro-F1 among the Q2 families (0.9399, D-017); reproduces Phase 4 exactly |
| Gini vs entropy; depth, min_samples_leaf, + ccp_alpha | 400 DT configurations; paired criterion comparison; `criterion_alias_check.json` |
| Small tree; ≥ 3 decision paths | depth-3 tree figure; 7 leaf paths documented |
| RF trees / depth / max_features | 100 configurations + sub-forest curves 1–400 + diversity |
| Ensemble complexity curves; boosting learning rates | staged curves 1–400; AdaBoost / GB n_estimators × learning_rate |
| Training and inference timings | `timing/timing_benchmark_summary.csv` (single-threaded medians) |
| Built-in importance; permutation on validation | both present; permutation 30 repeats, seed 42, not used for tuning |
| ≥ 2 misleading-importance examples | evidence exists (associated-pair grouped permutation, Cramér's V, rank comparison); the explanation is student-authored |

### Q5
| Check | Result |
|---|---|
| ≥ 4 candidates (≥ 1 linear/probabilistic, ≥ 1 ensemble) | 5: LR, k-NN, DT, RF, GB |
| CV mean and SD | `cv_model_comparison.csv` (recomputed from saved fold files) |
| 3 nonzero corruption severities; same examples / masks | MCAR missing cells 5 / 10 / 20 %, 10 masks each, identical for all models (`corruption_masks.npz`) |
| Macro-F1 vs severity plot | `fig_q5_robustness_macro_f1.png` |
| Paired bootstrap: unit, seed, B, CI | feature-vector group (868), seed 42, B = 10,000, 95 % percentile; secondary row bootstrap |
| Multi-criteria formula and weights; qualitative justifications; sensitivity | formula in `sensitivity_design.json`; weights 0.40/0.25/0.15/0.05/0.10/0.05 approved; `qualitative_scoring_justifications.md`; one-at-a-time, Dirichlet, ±1 scenarios |
| Pre-test freeze; one-time test; final comparison | freeze manifest; Phase 7B record COMPLETED; unified CV / validation / test table |
| Validation / bootstrap evidence not used to change the frozen selection afterwards | Freeze 2026-12-05T20:06:49Z, before test access at 20:10:41Z. The manifest SHA-256 (`ed4de79a…`) is identical in `pretest_freeze/`, the Phase 7B copy and the execution record. Artifacts equal the manifest hashes. D-049 records that GB scored higher on test without changing the selection |

**Factual note for Q5(d).** The global Dirichlet summary (`sensitivity/sensitivity_dirichlet_summary.csv`) gives
Logistic Regression a share_ranked_first of 0.823 and Random Forest 0.118, over random weight vectors. The
approved weights rank Random Forest first. Both are recorded evidence; the report must present them.

## Specific regression checks (prompt §6)

| Check | Result |
|---|---|
| Dataset provenance and attribution | **Gap.** Copied from a local notebook collection (`~/Desktop/MachineLearningNotebooks-main/15-gym_crowdedness.csv`). Upstream publisher and licence not recorded (D-029) |
| Rows and features | 62,184 rows; 11 columns (target, `date`, 9 predictors) |
| Target type and distribution | `number_people` int64, 128 distinct values, 0–145, mean 29.07, median 28, 14.1 % zeros (`audit_summary.json`) |
| Missing values | 0 missing cells |
| Highly correlated predictors | timestamp–hour r = 0.999; day_of_week–is_weekend r = 0.791; VIF on Train |
| Outliers | `outlier_summary.csv` (IQR, robust z per hour, daytime zeros, temperature) |
| Chronological split; expanding-window CV | day-aligned 70 / 15 / 15; 5 expanding folds inside Train (`fig_cv_scheme.png`) |
| Training-only preprocessing; scaling | Pipelines (StandardScaler for linear models); independent audit preprocessing checks |
| Dummy, OLS, Ridge, Lasso, DT, RF | six saved pipelines (`results/06_gym_regression/models/`) |
| Regularization grids | Ridge 7 × 3, Lasso 7 × 3 (alpha × representation) |
| Ridge shrinkage; Lasso sparsity | coefficient paths, non-zero counts, `ridge_lasso_coefficient_analysis.csv` |
| Correlated-feature evidence | `correlated_predictors_train.csv`, `vif_train.csv`, design-rank information |
| Train-vs-validation curves | **PARTIAL.** Curves are training fold vs held-out CV fold; there is no curve against the Validation partition |
| Polynomial degree; tree depth | degree 1–4; max_depth 1–25 + None |
| MAE, RMSE, R²; units | present; units (people / dimensionless) in figure titles and captions; CSV headers carry no units |
| Actual-vs-predicted; residual-vs-predicted | `fig_actual_vs_predicted`, `fig_residuals_vs_predicted` (+ Phase 8 test versions) |
| ≥ 5 large validation residuals | 20 per model + 10 distinct dates |
| Final test metrics and predictions | `final_test/evaluation/test_metrics.csv`, `test_predictions.csv` (9,304 rows × 6 models) |
| Reproducibility and integrity records | `phase6_provenance.json`, independent audit, Phase 8 execution record and integrity report |

### Compliance concern 1 — integer count target vs "continuous response" (Q3(a))
The PDF asks to "Select a real dataset with a continuous response". `number_people` is an integer count with
128 distinct values. This audit does **not** assume the count satisfies the literal wording.
- Status: PARTIAL.
- Decision log: open question 19 records it as a student / instructor decision.
- No dataset, target or experiment was changed.

### Compliance concern 2 — Q3(c) "training-versus-validation" curves
The figures `fig_complexity_dt_depth` and `fig_complexity_polynomial` plot the **training fold** against the
**held-out CV fold** (mean ± SD over 5 expanding folds inside Train). The legend reads "held-out CV fold". No
curve uses the separate Validation partition (independent audit, recommended action 4; open question 20). The
literal match depends on whether CV held-out folds count as "validation".
- Status: PARTIAL.
- Missing evidence: either an explicit description of the curves as CV-validation curves in the report, or a
  student-authorized, descriptive Train-vs-Validation-partition curve (Train fit, Validation evaluation, no test
  access, not used for selection).
- Nothing was run in Phase 9.

## Scientific integrity of saved results (prompt §7)

All checks were recomputed from the **saved** predictions and records. No loader, model or test-evaluation function
was called. Details: `post_cleanup_integrity_report.md`.

| Expected | Recomputed from saved files | Result |
|---|---|---|
| RF test Accuracy ≈ 0.9621 | 0.962139 | match |
| RF test Macro-F1 ≈ 0.9616 | 0.961623 | match |
| RF confusion TP 704, FN 33, FP 30, TN 897 | 704 / 33 / 30 / 897 | match |
| GB test Macro-F1 ≈ 0.9617 | 0.961726 | match |
| RF selection before test | frozen 20:06:49Z < access 20:10:41Z | match |
| Regression RF test MAE ≈ 12.38 people | 12.3769 | match |
| RMSE ≈ 17.79 | 17.7866 | match |
| R² ≈ −0.552 | −0.5515 | match (authentic negative value, unchanged) |
| Dummy test MAE ≈ 18.66 | 18.6621 | match |
| Regression selection before test | frozen 07:16:58Z < access 07:19:17Z | match |

No difference between the saved artifacts and the historical records was found for any final-test output.

## Hash-record audit (all JSON records in `data/` and `results/`)

`hash_record_check.csv`: 1,701 (record, path, SHA-256) pairs.
- 1,685 MATCH.
- 6 bare-name keys whose hash is also recorded under the full path (MATCH).
- 7 SUPERSEDED: pre-approval Phase 7A records of the selection files, for which a later record matches.
- 3 DIFFERENT with no matching record. All three were written before the final approval (D-047 review,
  2026-12-05; approval D-048):
  - `pretest_freeze_manifest.json`: equals `manifest_sha256.txt` and the Phase 7B execution record's manifest hash;
  - `model_selection_scores.csv`: modified 20:06 UTC (freeze time, before test access). Its five composite scores
    equal the frozen manifest's `selection_ranking` exactly (checked in Phase 9). Its current hash is not
    recorded in any JSON file (minor provenance gap; no integrity failure).

## Documentation inconsistencies found (historical files left unchanged)

1. README status lines were stale ("Phase 5 complete", "Q3 dataset not added yet", "run_phase7b PREPARED, NOT RUN",
   "10 threats"). Corrected in Phase 9 (objective edits only).
2. D-040 cites `src/selection/timing.py`, which does not exist; the timing code is `timing_benchmark` in
   `src/selection/compare.py`. Not edited (historical record); the student may add an erratum.
3. `independent_audit/audit_findings.md` refers to `oof_predictions.csv`; the file is
   `tuning/cv_selected_oof_predictions.csv`. Not edited.
4. `q3_requirements_checklist.md` and `q5_requirements_checklist.md` (Q5(e) "Prepared only") predate Phases 8
   and 7B. They are superseded by `final_test/analysis/phase8_requirements_checklist.md` and
   `final_test_phase7b/analysis/phase7b_requirements_checklist.md`. Not edited (hash-recorded).
5. The archived Phase 7A summary refers to figures that remain in the parent `figures/` directory (expected for an archive).
