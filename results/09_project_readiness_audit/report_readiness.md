# Phase 9 — report readiness (technical evidence only)

This file maps existing evidence to the nine report sections required by the PDF. **It contains no scientific
narrative.** Every interpretation, justification and conclusion must be written by the student.
- Machine-readable version: `report_evidence_manifest.csv` (77 rows; paths checked by `--evidence`).
- Figure checks: `figure_asset_checks.csv`.

## Figure and table asset checks

| Check | Result |
|---|---|
| PNG figures in `results/` (Phases 1–8) | 76 |
| Resolution | all 76 carry 300 dpi metadata (`figure_asset_checks.csv`) |
| PDF / vector variant | 68 of 76. Missing for the 8 Phase 1–3 figures (`class_distribution`, `feature_value_distributions`, `class_proportion_comparison`, `experimental_protocol_diagram`, `split_comparison`, `leakage_comparison`, `preprocessing_leakage_diagram`, `target_leakage_comparison`) |
| Captions (`figure_captions.json`) | 68 of 76; the same 8 Phase 1–3 figures have no captions file (descriptions exist in `dataset_audit.md`, `experimental_protocol.md` and the Phase 3 methodology files) |
| Readable labels / units (visual) | Phase 9 viewed `fig_complexity_dt_depth.png` (units: "MAE (people)", "R² (dimensionless)") and `experimental_protocol_diagram.png`; both legible. All Phase 7B / 8 figures were viewed and fixed in their sessions. **The other figures were not re-inspected visually in Phase 9** |
| Accuracy and Macro-F1 in classification tables | present in `04_classification/validation/validation_model_metrics.csv`, `05_trees_and_ensembles/model_comparison.csv`, `07_.../cv_comparison/cv_model_comparison.csv`, `final_test_phase7b/evaluation/test_model_metrics.csv` |
| MAE, RMSE, R² in regression tables | present in `regression_model_comparison.csv`, `validation/regression_validation_metrics.csv`, `final_test/evaluation/test_metrics.csv`. CSV headers have no unit suffix; units appear in captions and methodology files. **Report tables must state "people" for MAE / RMSE and "dimensionless" for R²** |
| Mandatory models present | Q2: Dummy, LR, NB, k-NN ✓ · Q3: Dummy, OLS, Ridge, Lasso, DT, RF ✓ · Q4: DT, RF, AdaBoost, GB + k-NN reference ✓ · Q5: 5 candidates incl. LR (linear/probabilistic) and RF / GB (ensembles) ✓ |

## Section-by-section manifest

### 1. Introduction, research questions and datasets
- **Evidence:** `docs/assignment/CENG463_Fall_2026_27_TakeHome.pdf`; `data/processed/provenance.json`;
  `results/01_dataset_audit/dataset_audit.md`; `results/06_gym_regression/audit/dataset_audit.md`.
- **Tables:** `results/03_preprocessing_and_leakage/q1_dataset_audit_table.csv`; `results/06_gym_regression/audit/column_profile.csv`.
- **Citations required:**
  - UCI Phishing Websites (Mohammad & McCluskey; DOI 10.24432/C51W2X; CC BY 4.0);
  - the Gym Crowdedness upstream source and licence (**missing**; see `source_and_citation_audit.md`).
- **Missing technical evidence:** Gym dataset source / licence record.
- **Student-authored:** research questions; motivation and description of both datasets; label-semantics source (D-003).

### 2. Data audit, preprocessing and leakage controls
- **Evidence:** `results/01_dataset_audit/`; `results/02_experimental_protocol/`;
  `results/03_preprocessing_and_leakage/` (incl. `target_leakage_demo/`); `results/06_gym_regression/audit/`;
  `results/06_gym_regression/independent_audit/`.
- **Figures:**
  - `class_distribution.png`, `feature_value_distributions.png`, `class_proportion_comparison.png`,
    `split_comparison.png`, `preprocessing_leakage_diagram.png`, `leakage_comparison.png`,
    `target_leakage_comparison.png` (PNG only);
  - Q3: `fig_target_distribution`, `fig_correlation_heatmap`, `fig_temporal_coverage`.
- **Tables:** `duplicate_summary.csv`, `missing_values.csv`, `split_comparison.csv`, `split_class_distributions.csv`,
  `feature_encoding_summary.csv`, `q1d_demonstrations_comparison.csv`, Q3 `outlier_summary.csv`, `predictor_correlation_pairs.csv`.
- **Code / configuration:** `src/data/`, `src/protocol/`, `src/preprocessing/`, `src/experiments/` (invalid code,
  isolated), `src/regression/audit.py`, `preprocessing_config.json` (both studies).
- **Missing technical evidence:** none.
- **Student-authored:**
  - Which predictors are problematic, and why?
  - Why is each split justified, and when would random or stratified sampling fail?
  - Why is the apparent leakage gain untrustworthy? Disclose that Q1(d) demo 2 was added after demo 1 (D-015).
  - Why can the count target be used for Q3?

### 3. Methods and experimental design (Q1–Q5)
- **Evidence:** `docs/experimental_decisions.md` (D-001 … D-051, with alternatives and rationale); search-space files
  (`04_classification/configs/model_search_spaces.json`, `05_trees_and_ensembles/configs/model_search_spaces.json`,
  `06_gym_regression/configs/regression_search_spaces.json`); `07_.../configurations/phase7a_protocol.json`.
- **Figures:** `experimental_protocol_diagram.png` (classification); `06_gym_regression/figures/fig_cv_scheme.png` (regression).
- **Missing technical evidence:** none (Q3(c) see section 5).
- **Student-authored:** design rationale for every experiment; which decisions were the student's (the decision log
  marks technical defaults that still say "Student to confirm").

### 4. Validation scheme, tuning grids, random seeds and computing environment
- **Evidence:** `data/splits/split_config.json`; `06_gym_regression/splits/regression_split_config.json`; the
  `cv_fold_summary.csv` files; every `run_config.json`; `requirements.txt`; `reproducibility_audit.md`.
- **Facts:**
  - Seeds: 42 (splits, CV, estimators, bootstraps, Dirichlet); robustness masks 7000 + 100·s + r.
  - Environment: Python 3.12.4, macOS 27 (arm64, Apple M4, 10 cores, 16 GB).
- **Missing technical evidence:** none. Three direct imports are not pinned (see `reproducibility_audit.md`).
- **Student-authored:** compact hardware / software summary in the report.

### 5. Results (labelled tables and plots)
- **Figures (PNG 300 dpi + PDF + captions):**
  - `04_classification/figures/` (8);
  - `05_trees_and_ensembles/figures/` (14);
  - `06_gym_regression/figures/` (15);
  - `07_robustness_model_selection/figures/` (9) and `selection_review/figures/` (4).
- **Tables:** `validation_model_metrics.csv`; `validation_class_metrics.csv`; `model_comparison.csv`;
  `regression_model_comparison.csv`; `complexity_curve_data.csv`; `ridge_lasso_coefficient_analysis.csv`;
  `integrated_model_comparison.csv`; `robustness_summary.csv`; `model_selection_scores.csv`.
- **Missing technical evidence:**
  - **Q3(c):** no training-vs-*Validation-partition* curve; the existing curves use CV held-out folds (PARTIAL;
    student decision);
  - units must be added to regression table headers in the report.
- **Student-authored:** interpretation of every table and figure (bias–variance, shrinkage vs sparsity, variance and
  tree correlation, sequential vs bagged learners, most useful classification measure).

### 6. Error analysis, robustness, uncertainty and limitations
- **Evidence:**
  - Q2(e): `04_classification/error_analysis/`;
  - Q3(e): `06_gym_regression/residual_analysis/`;
  - Q5(b): `07_.../robustness/`;
  - Q5(c): `07_.../bootstrap/`;
  - validity threats: `validity_threats.csv` (11);
  - `06_gym_regression/independent_audit/` (shift tables, recommended actions);
  - Phase 8 residual subgroups and distribution comparison: `final_test/analysis/`.
- **Figures:** `fig_residual_patterns`, `fig_q5_robustness_*`, `fig_q5_bootstrap_gb_vs_lr`, `fig_8_rf_error_subgroups`,
  `fig_8_target_distribution_shift`, `fig_8_rf_temporal_residuals`.
- **Missing technical evidence:** none.
- **Student-authored:**
  - What error categories exist, and which improvements would address them?
  - What do the residual patterns suggest?
  - What does the bootstrap interval permit and not permit?
  - How should the regression Train / Validation / Test distribution differences be discussed? Phase 8 recorded
    them as observations only; explanations were not verified.
  - What are the limitations, e.g. near-duplicates and website-disjointness?

### 7. Final model-selection rationale and test-set evaluation
- **Evidence:**
  - Classification: `07_.../pretest_freeze/pretest_freeze_manifest.json`, `final_test_phase7b/`;
  - Regression: `06_gym_regression/final_test/` (pre-test freeze, execution record, evaluation, analysis);
  - integrity reports in both `analysis/` directories.
- **Figures:** `final_test_phase7b/analysis/figures/` (5); `final_test/analysis/figures/` (7).
- **Tables:** both `unified_cv_val_test_comparison.csv`; both `official_pretest_selection_ranking.csv`; the
  descriptive (non-selection) test rankings.
- **Missing technical evidence:** none.
- **Student-authored:**
  - What is the selection rationale?
  - What do the final results mean?
  - How should the GB vs RF test Macro-F1 difference of 0.0001 be reported (selection unchanged)?
  - How should the negative regression test R² values be presented (authentic; must not be hidden or altered)?

### 8. LLM Usage Disclosure
- **Evidence:** `docs/llm_usage_log.md` (Sessions 1–13); `docs/prompts/` (13 verbatim prompts, Phases 1–9);
  `llm_disclosure_completeness.md`.
- **Missing technical evidence:**
  - the template field "Student review / changes" is not filled for Sessions 4–13;
  - follow-up conversational messages are summarized in the log, not saved verbatim (see `llm_disclosure_completeness.md`).
- **Student-authored:** the disclosure section itself (permitted assistance, tools, prompts).

### 9. References and reproducibility appendix
- **Evidence:** `README.md` (commands per phase); `reproducibility_audit.md`; `source_and_citation_audit.md`;
  `submission_package_dry_run.md`.
- **Missing technical evidence:**
  - GitHub / Colab repository link (project not published; not a git repository);
  - Gym dataset citation;
  - software citations (scikit-learn, NumPy, pandas, SciPy, matplotlib).
- **Student-authored:** references and acknowledgments.
