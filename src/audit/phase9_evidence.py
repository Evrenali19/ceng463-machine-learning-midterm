"""Phase 9 evidence maps: the 25-row requirements matrix (Q1-Q5 a-e) and the report-evidence manifest.

Every row was written by the auditor after opening the cited files (Phase 9 session, 2026-12-08). The facts
quoted here are copied from saved outputs; ``run_phase9_audit --evidence`` checks that every cited path exists.
Nothing here is scientific interpretation: the column ``student_authored`` lists what the student must write.
Paths are separated by "; ". Requirement texts paraphrase docs/assignment/CENG463_Fall_2026_27_TakeHome.pdf.
"""

from __future__ import annotations

R1 = "results/01_dataset_audit/"
R2 = "results/02_experimental_protocol/"
R3 = "results/03_preprocessing_and_leakage/"
R4 = "results/04_classification/"
R5 = "results/05_trees_and_ensembles/"
R6 = "results/06_gym_regression/"
R7 = "results/07_robustness_model_selection/"
F7B = R7 + "final_test_phase7b/"
F8 = R6 + "final_test/"

MATRIX_COLUMNS = ["id", "official_requirement", "required_evidence", "existing_implementation",
                  "relevant_configuration", "result_files", "figures_tables", "verified_facts",
                  "reproducibility_status", "limitations_concerns", "status", "missing_action", "student_authored"]

REQUIREMENTS = [
    # ------------------------------------------------------------------ Q1
    dict(id="Q1(a)",
         official_requirement="Select a real, labelled classification dataset (>= 2 classes); describe domain, target, "
                              "feature types, sample size, class distribution; identify missing values, duplicates, "
                              "anomalous values and potentially problematic predictors.",
         required_evidence="Dataset description, class distribution, missing/duplicate/anomaly audit, flagged predictors.",
         existing_implementation="src/data/convert.py; src/data/audit.py; src/data/docx_extract.py; src/data/feature_dictionary.py",
         relevant_configuration="data/processed/provenance.json",
         result_files=R1 + "dataset_audit.md; " + R1 + "class_distribution.csv; " + R1 + "missing_values.csv; " + R1 +
                      "duplicate_summary.csv; " + R1 + "conflicting_label_groups.csv; " + R1 + "domain_violations.csv; " +
                      R1 + "feature_profile.csv; " + R1 + "feature_target_association.csv; docs/dataset_feature_dictionary.md; "
                      "docs/source_extracts/docx_full_extraction.md",
         figures_tables=R1 + "class_distribution.png; " + R1 + "feature_value_distributions.png; " + R3 + "q1_dataset_audit_table.csv",
         verified_facts="11,055 rows; 30 categorical predictors (codes -1/0/1); Result -1: 4,898 (44.31 %), 1: 6,157 "
                        "(55.69 %); 0 missing cells; 5,206 exact duplicate rows beyond the first; 5,785 distinct feature "
                        "vectors; 64 feature vectors with conflicting labels; 0 domain violations.",
         reproducibility_status="Deterministic (python -m src.run_phase1); CSV SHA-256 recorded in data/processed/provenance.json.",
         limitations_concerns="The meaning of Result -1/1 and of the feature codes is NOT stated in the DOCX or on the UCI "
                              "page; -1 = Phishing is a student-supplied interpretation (D-003), not independently verified. "
                              "`.old.arff` is documented but unused (D-001, technical default, student to confirm).",
         status="COMPLETE",
         missing_action="None technical. Student must state the label-semantics source (D-003) in the report.",
         student_authored="Domain description; which predictors are problematic and why."),
    dict(id="Q1(b)",
         official_requirement="Create justified train/validation/test partitions (or train/test + CV); compare stratified "
                              "and ordinary random sampling by quantifying class-proportion deviations; discuss when either "
                              "approach may fail.",
         required_evidence="Frozen partitions with sizes and seed; random vs stratified class-proportion deviations.",
         existing_implementation="src/protocol/splitting.py; src/protocol/groups.py; src/protocol/run_phase2.py; src/protocol/split_io.py",
         relevant_configuration="data/splits/split_config.json; data/splits/split_provenance.json",
         result_files="data/splits/primary_split_manifest.csv; data/splits/strategy_comparison_assignments.csv; " + R2 +
                      "split_comparison.csv; " + R2 + "split_class_distributions.csv; " + R2 + "group_overlap_analysis.csv; " +
                      R2 + "split_seed_sensitivity.csv; " + R2 + "cv_fold_summary.csv; " + R2 + "experimental_protocol.md",
         figures_tables=R2 + "split_comparison.png; " + R2 + "class_proportion_comparison.png",
         verified_facts="Strategies A random, B stratified, C group-aware stratified (primary), D group shuffle; primary "
                        "7,731 / 1,660 / 1,664 rows (69.93 / 15.02 / 15.05 %), seed 42; 5-fold group-aware CV inside Train; "
                        "50-seed sensitivity table.",
         reproducibility_status="Deterministic (python -m src.protocol.run_phase2); re-run reproduces the frozen manifest (tested).",
         limitations_concerns="Evaluation is feature-vector-disjoint, not website-disjoint; many validation/test rows are at "
                              "Hamming distance 1 from a training vector (open question 3). A model-based random-vs-"
                              "stratified comparison was not run (open question 7; not literally required).",
         status="COMPLETE",
         missing_action="None technical.",
         student_authored="Justification of the split; when random / stratified sampling may fail (incl. duplicate groups)."),
    dict(id="Q1(c)",
         official_requirement="Construct a leakage-safe preprocessing pipeline: numeric missingness and scaling; categorical "
                              "encoding and unknown categories; training-only text vectorization if text; explain which "
                              "transformations are relevant per model family.",
         required_evidence="Pipeline code fitted on training folds only; unknown-category handling; per-family mapping.",
         existing_implementation="src/preprocessing/schema.py; src/preprocessing/pipelines.py; src/preprocessing/validation.py",
         relevant_configuration=R3 + "preprocessing_config.json",
         result_files=R3 + "feature_encoding_summary.csv; " + R3 + "preprocessing_validation.json; tests/test_phase3_preprocessing.py",
         figures_tables=R3 + "preprocessing_leakage_diagram.png",
         verified_facts="One-hot: 68 columns, train-fold mode imputation, handle_unknown='ignore' (unknown -> all-zero block); "
                        "ordinal indices for CategoricalNB (unknown -> 3, min_categories=4); numeric branch (median + "
                        "StandardScaler) implemented but inactive (no genuine numeric predictors); no text features; all "
                        "transformers inside sklearn Pipelines fitted on fit-fold / Train rows.",
         reproducibility_status="Deterministic (python -m src.run_phase3); 11 runtime checks in preprocessing_validation.json.",
         limitations_concerns="Numeric missingness/scaling is addressed only by an inactive branch because all 30 predictors "
                              "are categorical codes; the report should say so. No unknown category occurs in the data "
                              "(handling is a safeguard, checked synthetically).",
         status="COMPLETE",
         missing_action="None technical.",
         student_authored="Which transformations matter for each model family and why (e.g., no scaling for code features)."),
    dict(id="Q1(d)",
         official_requirement="Controlled leakage demonstration: valid pipeline vs one explicitly labelled, deliberately "
                              "invalid procedure; report the effect on CV/validation results; explain why any apparent "
                              "improvement is untrustworthy.",
         required_evidence="Valid vs invalid metrics on CV/validation; invalid procedure labelled and isolated.",
         existing_implementation="src/experiments/q1d_leakage.py; src/experiments/q1d_target_leakage.py; src/run_phase3.py",
         relevant_configuration=R3 + "preprocessing_config.json; " + R3 + "target_leakage_demo/target_leakage_config.json",
         result_files=R3 + "leakage_cv_results.csv; " + R3 + "leakage_comparison_summary.csv; " + R3 +
                      "leakage_selection_margin.csv; " + R3 + "target_leakage_demo/target_leakage_summary.csv; " + R3 +
                      "target_leakage_demo/q1d_demonstrations_comparison.md",
         figures_tables=R3 + "leakage_comparison.png; " + R3 + "target_leakage_demo/target_leakage_comparison.png",
         verified_facts="Demo 1 (pre-registered; global chi2 selection, k = 10): invalid - valid = 0 in every fold and "
                        "metric. Demo 2 (target-derived feature, D-015): CV Macro-F1 valid 0.9377 vs invalid 1.0000 "
                        "(+0.0623). Training CV only; invalid condition labelled in tables and figures.",
         reproducibility_status="Deterministic (python -m src.run_phase3); invalid code isolated from production (test-enforced).",
         limitations_concerns="Demo 2 was added AFTER demo 1 showed a zero difference (D-015); this chronology must be "
                              "disclosed in the report.",
         status="COMPLETE",
         missing_action="None technical.",
         student_authored="Why the apparent improvement is untrustworthy; discussion of the null effect of demo 1."),
    dict(id="Q1(e)",
         official_requirement="Produce a dataset audit table and an experimental-protocol diagram; explain at least three "
                              "failure modes that could invalidate results even if the code runs.",
         required_evidence="Audit table; protocol diagram; >= 3 documented failure modes.",
         existing_implementation="src/reporting/q1_evidence.py; src/protocol/figures.py; src/experiments/phase3_figures.py",
         relevant_configuration=R3 + "phase3_provenance.json",
         result_files=R3 + "q1_dataset_audit_table.csv; " + R3 + "validity_threats.csv; " + R3 + "q1_requirements_checklist.md",
         figures_tables=R2 + "experimental_protocol_diagram.png; " + R3 + "preprocessing_leakage_diagram.png",
         verified_facts="Audit table present; protocol diagram (classification) present; validity_threats.csv lists 11 "
                        "threats (4 CONFIRMED, 2 DEMONSTRATED, 5 HYPOTHETICAL).",
         reproducibility_status="Deterministic (python -m src.run_phase3).",
         limitations_concerns="The protocol diagram covers the classification study; the Q3 protocol is shown separately in "
                              "results/06_gym_regression/figures/fig_cv_scheme.png. Phase 1-3 figures are PNG only (300 dpi; "
                              "no PDF variant, no captions JSON).",
         status="COMPLETE",
         missing_action="Optional: student may want a single diagram covering both datasets (not required).",
         student_authored="Explanation of at least three failure modes."),
    # ------------------------------------------------------------------ Q2
    dict(id="Q2(a)",
         official_requirement="On the Q1 dataset train at least Logistic Regression, Naive Bayes (variant suited to the "
                              "representation) and k-NN, plus a majority-class dummy; justify/implement compatible representations.",
         required_evidence="Trained Dummy, LR, NB, k-NN pipelines with representations.",
         existing_implementation="src/classification/models.py; src/classification/evaluate.py; src/run_phase4.py",
         relevant_configuration=R4 + "configs/model_search_spaces.json; " + R4 + "configs/selected_hyperparameters.json",
         result_files=R4 + "models/dummy.joblib; " + R4 + "models/logistic_regression.joblib; " + R4 +
                      "models/naive_bayes.joblib; " + R4 + "models/knn.joblib; " + R4 + "validation/validation_model_metrics.csv",
         figures_tables=R4 + "figures/fig_model_comparison.png",
         verified_facts="Dummy(most_frequent); LR on one-hot; NB variants Bernoulli / Multinomial (one-hot) and "
                        "Categorical (ordinal) as a tuned dimension; k-NN on dense one-hot.",
         reproducibility_status="Deterministic except timing columns (python -m src.run_phase4).",
         limitations_concerns="k-NN neighbour ties (D-021) and one thread-dependent validation prediction (D-046).",
         status="COMPLETE", missing_action="None technical.",
         student_authored="Why each representation suits each model."),
    dict(id="Q2(b)",
         official_requirement="Tune at least two hyperparameters per non-dummy model (second may be a controlled "
                              "representation choice); same validation protocol for all candidates.",
         required_evidence="Search spaces, CV results per configuration, selection rule.",
         existing_implementation="src/classification/tuning.py",
         relevant_configuration=R4 + "configs/model_search_spaces.json",
         result_files=R4 + "tuning/cv_all_candidates.csv; " + R4 + "tuning/cv_model_summary.csv; " + R4 + "tuning/cv_selected_summary.csv",
         figures_tables=R4 + "figures/fig_hyperparameter_tuning.png",
         verified_facts="37 configurations x 5 frozen group-aware folds; LR: C x class_weight; NB: smoothing x variant; "
                        "k-NN: n_neighbors x weights x metric; selection = highest mean CV Macro-F1 (D-017).",
         reproducibility_status="Deterministic (python -m src.run_phase4).",
         limitations_concerns="None found.",
         status="COMPLETE", missing_action="None technical.",
         student_authored="Discussion of the tuning results."),
    dict(id="Q2(c)",
         official_requirement="Report Accuracy, Macro-F1, per-class Precision/Recall/F1, confusion matrices; for binary "
                              "data ROC-AUC and PR-AUC when scores exist; identify the most useful measure.",
         required_evidence="Validation metric tables, per-class table, confusion matrices, ROC/PR curves.",
         existing_implementation="src/evaluation/metrics.py; src/classification/evaluate.py; src/classification/figures.py",
         relevant_configuration=R4 + "configs/run_config.json",
         result_files=R4 + "validation/validation_model_metrics.csv; " + R4 + "validation/validation_class_metrics.csv; " +
                      R4 + "validation/confusion_matrices.csv; " + R4 + "validation/validation_roc_pr_curves.csv",
         figures_tables=R4 + "figures/fig_confusion_matrices.png; " + R4 + "figures/fig_roc_curves.png; " + R4 +
                        "figures/fig_pr_curves.png; " + R4 + "figures/fig_per_class_metrics.png",
         verified_facts="Columns accuracy, macro_f1, per-class precision/recall/F1, confusion counts, roc_auc, "
                        "average_precision and pr_auc_trapezoid (named distinctly; same names in Phases 5 and 7B); "
                        "positive class -1 (Phishing).",
         reproducibility_status="Deterministic (python -m src.run_phase4).",
         limitations_concerns="Dummy: Phishing precision 0 via zero_division=0 (open question 10); Dummy average "
                              "precision 0.443 vs trapezoidal PR-AUC 0.722 - the report must state which PR summary it uses.",
         status="COMPLETE", missing_action="None technical.",
         student_authored="Which measure is most useful for this dataset and why."),
    dict(id="Q2(d)",
         official_requirement="Evaluate class imbalance with class-wise errors and at least one controlled intervention; "
                              "discuss whether aggregate accuracy can conceal failures.",
         required_evidence="Class-wise errors; controlled intervention results.",
         existing_implementation="src/classification/imbalance.py; src/classification/threshold.py",
         relevant_configuration="docs/experimental_decisions.md",
         result_files=R4 + "imbalance/imbalance_experiment.csv; " + R4 + "imbalance/imbalance_summary.csv; " + R4 +
                      "imbalance/imbalance_class_metrics.csv; " + R4 + "imbalance/imbalance_pooled_confusion.csv; " + R4 +
                      "threshold/threshold_analysis.csv",
         figures_tables=R4 + "figures/fig_class_weighting.png; " + R4 + "figures/fig_threshold_analysis.png",
         verified_facts="class_weight None vs balanced (LR, C = 1.0, training CV, D-018): Macro-F1 difference -0.0012 "
                        "(SD 0.0047); class ratio 44.3 / 55.7 %.",
         reproducibility_status="Deterministic (python -m src.run_phase4).",
         limitations_concerns="Imbalance is mild; only one intervention type (class weights) plus a threshold analysis.",
         status="COMPLETE", missing_action="None technical.",
         student_authored="Effect of the intervention; whether accuracy conceals failures."),
    dict(id="Q2(e)",
         official_requirement="Study at least ten validation examples misclassified by a finalized candidate: categorize "
                              "error patterns, link to input characteristics, propose improvements without test labels.",
         required_evidence=">= 10 documented validation misclassifications with input context.",
         existing_implementation="src/classification/error_analysis.py",
         relevant_configuration="docs/experimental_decisions.md",
         result_files=R4 + "error_analysis/misclassified_validation_examples.csv; " + R4 + "error_analysis/all_validation_errors.csv; " +
                      R4 + "error_analysis/review_examples_feature_context.csv; " + R4 + "error_analysis/error_characteristics.csv; " +
                      R4 + "error_analysis/errors_by_min_hamming_to_train.csv; " + R4 + "error_analysis/errors_by_conflicting_group.csv",
         figures_tables=R4 + "error_analysis/errors_vs_correct_summary.csv",
         verified_facts="Model = best non-tree classifier (k-NN, D-019); 131 validation errors; 10 review examples from "
                        "distinct feature-vector groups; produced in Phase 4, before any test access.",
         reproducibility_status="Deterministic (python -m src.run_phase4).",
         limitations_concerns="Feature-code meanings are undocumented, so links to input characteristics rely on codes and "
                              "DOCX rule text only.",
         status="COMPLETE", missing_action="None technical.",
         student_authored="Error categories, links to inputs, concrete improvements."),
    # ------------------------------------------------------------------ Q3
    dict(id="Q3(a)",
         official_requirement="Select a real dataset with a continuous response; audit missing data, target distribution, "
                              "high-correlation predictors and possible outliers; establish leakage-safe partitions and preprocessing.",
         required_evidence="Regression dataset with continuous target; audit tables; frozen leakage-safe split.",
         existing_implementation="src/regression/audit.py; src/regression/data.py; src/regression/protocol.py; src/regression/preprocessing.py",
         relevant_configuration=R6 + "splits/regression_split_config.json; " + R6 + "preprocessing/preprocessing_config.json",
         result_files=R6 + "audit/dataset_audit.md; " + R6 + "audit/audit_summary.json; " + R6 + "audit/missing_values.csv; " +
                      R6 + "audit/predictor_correlation_pairs.csv; " + R6 + "audit/outlier_summary.csv; " + R6 +
                      "audit/leakage_risk_summary.csv; " + R6 + "splits/regression_split_manifest.csv; " + R6 + "splits/split_summary.csv",
         figures_tables=R6 + "figures/fig_target_distribution.png; " + R6 + "figures/fig_correlation_heatmap.png; " + R6 +
                        "figures/fig_temporal_coverage.png; " + R6 + "figures/fig_cv_scheme.png",
         verified_facts="62,184 rows; 9 predictors + date; target number_people int64, 128 distinct values, range 0-145, "
                        "mean 29.07, 14.1 % zeros; 0 missing cells; |r| >= 0.7: timestamp-hour 0.999, day_of_week-"
                        "is_weekend 0.791; chronological day-aligned split 43,555 / 9,325 / 9,304 rows; expanding-window CV.",
         reproducibility_status="Deterministic (python -m src.run_phase6 --stage audit); now refuses (Phase 8 guard); "
                                "raw CSV SHA-256 checked on every load.",
         limitations_concerns="COMPLIANCE RISK: the PDF asks for a 'continuous response'; number_people is an integer count "
                              "(D-029, open question 19). Not assumed to satisfy the literal wording. Upstream publisher and "
                              "licence of the CSV are not documented (D-029).",
         status="PARTIAL",
         missing_action="Student/instructor judgment on the count target; if kept, the report must state and justify it. "
                        "Identify and cite the upstream dataset source and licence. No data or target change in Phase 9.",
         student_authored="Justification of the target choice; audit discussion; leakage controls."),
    dict(id="Q3(b)",
         official_requirement="Fit Dummy Regressor, OLS, Ridge, Lasso and at least one nonlinear regressor; apply "
                              "appropriate scaling inside model pipelines.",
         required_evidence="Six fitted pipelines with scaling inside pipelines where relevant.",
         existing_implementation="src/regression/models.py; src/regression/tuning.py; src/regression/evaluate.py; src/run_phase6.py",
         relevant_configuration=R6 + "configs/regression_search_spaces.json; " + R6 + "configs/selected_regression_hyperparameters.json",
         result_files=R6 + "tuning/regression_cv_results.csv; " + R6 + "tuning/regression_cv_summary.csv; " + R6 +
                      "regression_model_comparison.csv; " + R6 + "validation/regression_validation_metrics.csv; " + R6 +
                      "models/dummy.joblib; " + R6 + "models/ols.joblib; " + R6 + "models/ridge.joblib; " + R6 +
                      "models/lasso.joblib; " + R6 + "models/decision_tree.joblib; " + R6 + "models/random_forest.joblib",
         figures_tables=R6 + "figures/fig_model_comparison.png",
         verified_facts="Dummy, OLS, Ridge, Lasso, Decision Tree, Random Forest; 273 configurations x 5 expanding folds; "
                        "StandardScaler inside linear pipelines; no scaling for trees.",
         reproducibility_status="Deterministic except timing and <= 3e-14 RF CV noise; run_phase6 now refuses (Phase 8 guard).",
         limitations_concerns="Grid edges: Ridge alpha = 1000 (upper), RF n_estimators = 50 (lower) (open question 17).",
         status="COMPLETE", missing_action="None technical.",
         student_authored="Role of scaling per model family."),
    dict(id="Q3(c)",
         official_requirement="Investigate under/overfitting by varying model complexity and draw training-versus-validation "
                              "learning or complexity curves; explain with the bias-variance framework.",
         required_evidence="Complexity curves showing training and validation error vs a complexity parameter.",
         existing_implementation="src/regression/complexity.py; src/regression/figures.py",
         relevant_configuration="docs/experimental_decisions.md",
         result_files=R6 + "complexity/complexity_curve_data.csv; " + R6 + "complexity/complexity_curve_folds.csv; " + R6 +
                      "complexity/decision_tree_grid_summary.csv; " + R6 + "complexity/random_forest_grid_summary.csv",
         figures_tables=R6 + "figures/fig_complexity_dt_depth.png; " + R6 + "figures/fig_complexity_polynomial.png",
         verified_facts="Decision-tree max_depth 1-25 and None; OLS polynomial degree 1-4; each with training-fold and "
                        "held-out CV-fold MAE / RMSE / R2 (mean +/- SD over the 5 expanding folds inside Train). Figure "
                        "legends read 'held-out CV fold' and 'training fold'.",
         reproducibility_status="Deterministic (part of run_phase6; now refuses).",
         limitations_concerns="The curves compare training folds with held-out CV folds inside Train; no curve uses the "
                              "separate Validation partition (independent audit item 4; open question 20). Whether CV "
                              "held-out folds satisfy the literal 'training-versus-validation' wording is not assumed.",
         status="PARTIAL",
         missing_action="Student decision: (a) describe the curves explicitly as training-fold vs CV validation-fold curves, "
                        "or (b) authorize a separately documented, descriptive Train-vs-Validation-partition curve (Train "
                        "fit, Validation evaluation only, no Test access, not used for selection). Not executed in Phase 9.",
         student_authored="Bias-variance explanation of the measured curves."),
    dict(id="Q3(d)",
         official_requirement="Tune Ridge and Lasso regularization by CV; discuss coefficient shrinkage vs sparsity; explain "
                              "the effect of highly correlated predictors.",
         required_evidence="CV over alpha; coefficient paths; sparsity counts; correlated-predictor evidence.",
         existing_implementation="src/regression/regularization.py; src/regression/tuning.py",
         relevant_configuration=R6 + "configs/regression_search_spaces.json",
         result_files=R6 + "regularization/linear_models_cv_summary.csv; " + R6 + "regularization/ridge_lasso_coefficient_paths.csv; " +
                      R6 + "regularization/coefficient_path_summary.csv; " + R6 + "regularization/ridge_lasso_coefficient_analysis.csv; " +
                      R6 + "regularization/correlated_predictors_train.csv; " + R6 + "regularization/vif_train.csv",
         figures_tables=R6 + "figures/fig_ridge_lasso_cv.png; " + R6 + "figures/fig_coefficient_paths.png; " + R6 +
                        "figures/fig_coefficient_comparison.png",
         verified_facts="Ridge alpha 1e-3 ... 1e3 and Lasso alpha 1e-4 ... 1e2, each x 3 representations, selected by "
                        "mean CV MAE; coefficient paths on Train (linear_onehot); Lasso non-zero counts; VIF and Train "
                        "correlations.",
         reproducibility_status="Deterministic (part of run_phase6; now refuses).",
         limitations_concerns="Ridge selected at the upper grid edge (alpha = 1000; open question 17).",
         status="COMPLETE", missing_action="None technical.",
         student_authored="Shrinkage vs sparsity discussion; effect of correlated predictors."),
    dict(id="Q3(e)",
         official_requirement="Report MAE, RMSE and R2 with consistent units and careful interpretation; plot predictions vs "
                              "actual and residuals vs predictions; investigate at least five large validation residuals.",
         required_evidence="Metric table with units; two plot types; >= 5 large validation residuals.",
         existing_implementation="src/regression/metrics.py; src/regression/residuals.py; src/regression/figures.py",
         relevant_configuration=R6 + "configs/run_config.json",
         result_files=R6 + "regression_model_comparison.csv; " + R6 + "validation/regression_validation_metrics.csv; " + R6 +
                      "validation/validation_predictions.csv; " + R6 + "residual_analysis/large_validation_residuals.csv; " +
                      R6 + "residual_analysis/large_validation_residuals_distinct_dates.csv; " + R6 +
                      "residual_analysis/residual_patterns.csv; " + R6 + "residual_analysis/clipping_intervention_validation.csv; " +
                      F8 + "evaluation/test_metrics.csv",
         figures_tables=R6 + "figures/fig_actual_vs_predicted.png; " + R6 + "figures/fig_residuals_vs_predicted.png; " + R6 +
                        "figures/fig_residual_distribution.png; " + R6 + "figures/fig_residual_patterns.png",
         verified_facts="MAE and RMSE in people, R2 dimensionless (units in figure titles and captions); 20 largest "
                        "|residuals| per model + 10 distinct dates; residual = actual - predicted. Validation: every "
                        "fitted model has negative R2 and the Dummy has the lowest MAE (D-037). Test (Phase 8): all six R2 "
                        "negative; RF MAE 12.38.",
         reproducibility_status="Deterministic (part of run_phase6; now refuses).",
         limitations_concerns="CSV column headers carry no unit suffix (units are in captions / methodology): report tables "
                              "must add units. Negative R2 values are authentic and must not be altered.",
         status="COMPLETE", missing_action="None technical (add units in report tables).",
         student_authored="Careful interpretation of the metrics; what the residual patterns suggest."),
    # ------------------------------------------------------------------ Q4
    dict(id="Q4(a)",
         official_requirement="Train Decision Tree, Random Forest, AdaBoost and Gradient Boosting on the Q1-Q2 task; include "
                              "the strongest non-tree Q2 classifier as reference; consistent protocol.",
         required_evidence="Four tree models + reference under the same folds and selection rule.",
         existing_implementation="src/trees/models.py; src/trees/tuning.py; src/trees/evaluate.py; src/run_phase5.py",
         relevant_configuration=R5 + "configs/model_search_spaces.json; " + R5 + "configs/selected_hyperparameters.json; " +
                                R4 + "configs/selected_hyperparameters.json",
         result_files=R5 + "model_comparison.csv; " + R5 + "tuning/cv_model_summary.csv; " + R5 +
                      "validation/train_and_validation_metrics.csv; " + R5 + "models/decision_tree.joblib; " + R5 +
                      "models/random_forest.joblib; " + R5 + "models/adaboost.joblib; " + R5 + "models/gradient_boosting.joblib; " +
                      R5 + "models/knn_reference.joblib",
         figures_tables=R5 + "figures/fig_model_comparison.png; " + R5 + "figures/fig_confusion_matrices.png; " + R5 +
                        "figures/fig_roc_pr_curves.png",
         verified_facts="DT 400, RF 100, AdaBoost 20, GB 20 configurations + k-NN reference (best Q2 non-tree by mean CV "
                        "Macro-F1 0.9399, D-017); same frozen folds and rule; k-NN reproduces Phase 4 CV and validation.",
         reproducibility_status="Deterministic except timing (python -m src.run_phase5, ~11-13 min).",
         limitations_concerns="None found beyond grid edges (Q4(c), Q4(d)).",
         status="COMPLETE", missing_action="None technical.",
         student_authored="Comparison of the models."),
    dict(id="Q4(b)",
         official_requirement="Single tree: compare Gini vs entropy/log loss; tune max_depth, min_samples_leaf and one further "
                              "complexity control; visualize a small tree and interpret at least three decision paths.",
         required_evidence="Criterion comparison; tuning tables; small-tree figure; >= 3 paths.",
         existing_implementation="src/trees/interpret.py; src/trees/tuning.py",
         relevant_configuration=R5 + "configs/criterion_alias_check.json",
         result_files=R5 + "decision_tree/dt_criterion_paired_comparison.csv; " + R5 + "decision_tree/dt_hyperparameter_comparison.csv; " +
                      R5 + "decision_tree/dt_depth_best_per_depth.csv; " + R5 + "decision_tree/dt_parameter_marginals.csv; " +
                      R5 + "decision_tree/small_tree_decision_paths.csv; " + R5 + "decision_tree/small_tree_export_text.txt; " +
                      R5 + "decision_tree/selected_tree_largest_leaves_paths.csv",
         figures_tables=R5 + "figures/fig_dt_small_tree.png; " + R5 + "figures/fig_dt_depth_curves.png; " + R5 +
                        "figures/fig_dt_hyperparameters.png",
         verified_facts="gini vs entropy (log_loss = entropy checked); max_depth, min_samples_leaf, ccp_alpha; depth-3 tree "
                        "with 7 documented leaf paths.",
         reproducibility_status="Deterministic (python -m src.run_phase5).",
         limitations_concerns="ccp_alpha prunes gini and entropy trees to different sizes (open question 13); "
                              "min_samples_leaf 1 vs 5 tie (open question 12).",
         status="COMPLETE", missing_action="None technical.",
         student_authored="Interpretation of >= 3 decision paths; criterion and complexity discussion."),
    dict(id="Q4(c)",
         official_requirement="Random Forest: study number of trees, maximum depth and maximum features; report training and "
                              "validation behaviour; explain bagging / random feature selection vs variance and tree correlation.",
         required_evidence="RF tables/curves over the three parameters with training and validation metrics; diversity evidence.",
         existing_implementation="src/trees/curves.py; src/trees/tuning.py",
         relevant_configuration=R5 + "configs/model_search_spaces.json",
         result_files=R5 + "random_forest/rf_hyperparameter_comparison.csv; " + R5 + "random_forest/rf_n_estimators_slice_at_selected.csv; " +
                      R5 + "random_forest/rf_depth_by_max_features_at_selected_n.csv; " + R5 + "random_forest/rf_max_features_at_selected.csv; " +
                      R5 + "random_forest/rf_diversity_summary.csv; " + R5 + "curves/cv_complexity_curves_summary.csv",
         figures_tables=R5 + "figures/fig_rf_n_estimators.png; " + R5 + "figures/fig_rf_depth.png; " + R5 +
                        "figures/fig_rf_max_features_diversity.png",
         verified_facts="n_estimators 25-400 (+ sub-forest curves 1-400), max_depth 5/10/15/20/None, max_features "
                        "sqrt/log2/0.5/None; training-fold vs CV metrics; validation of the selected RF; tree correlation "
                        "and disagreement per (depth, max_features).",
         reproducibility_status="Deterministic (python -m src.run_phase5).",
         limitations_concerns="Selected max_features = log2 is a grid edge (open question 11).",
         status="COMPLETE", missing_action="None technical.",
         student_authored="Explanation of variance reduction and tree correlation."),
    dict(id="Q4(d)",
         official_requirement="Boosting: examine number of estimators and learning rate; explain sequential error correction vs "
                              "independent bagged learners; at least one plot vs an ensemble complexity parameter.",
         required_evidence="AdaBoost/GB grids over n_estimators x learning_rate; complexity plot.",
         existing_implementation="src/trees/curves.py; src/trees/tuning.py",
         relevant_configuration=R5 + "configs/model_search_spaces.json",
         result_files=R5 + "boosting/boosting_hyperparameter_comparison.csv; " + R5 + "curves/cv_complexity_curves_summary.csv; " +
                      R5 + "curves/curve_vs_grid_consistency.csv",
         figures_tables=R5 + "figures/fig_boosting_complexity.png; " + R5 + "figures/fig_boosting_cost.png",
         verified_facts="AdaBoost and GB: 20 configurations each (n_estimators 25-400 x learning_rate); staged curves 1-400.",
         reproducibility_status="Deterministic (python -m src.run_phase5).",
         limitations_concerns="AdaBoost (400, 1.0) and GB (400) selected at grid edges (open question 11).",
         status="COMPLETE", missing_action="None technical.",
         student_authored="Sequential error correction vs independent bagged learners."),
    dict(id="Q4(e)",
         official_requirement="Compare Macro-F1, Accuracy, training time, inference time and feature importance; cross-check "
                              "built-in importance with permutation importance on held-out validation; explain >= 2 cases where "
                              "importance misleads; no test influence on tuning.",
         required_evidence="Comparison table with timing; built-in and validation permutation importance; misleading-case evidence.",
         existing_implementation="src/trees/importance.py; src/trees/timing.py",
         relevant_configuration=R5 + "feature_importance/permutation_procedure.json; " + R5 + "configs/run_config.json",
         result_files=R5 + "model_comparison.csv; " + R5 + "timing/timing_benchmark_summary.csv; " + R5 +
                      "feature_importance/builtin_importance_original_features.csv; " + R5 +
                      "feature_importance/permutation_importance_validation.csv; " + R5 +
                      "feature_importance/importance_rank_comparison.csv; " + R5 +
                      "feature_importance/grouped_permutation_associated_pairs.csv; " + R5 +
                      "feature_importance/feature_pair_cramers_v_train.csv",
         figures_tables=R5 + "figures/fig_timing.png; " + R5 + "figures/fig_feature_importance.png; " + R5 +
                        "figures/fig_importance_rank_comparison.png",
         verified_facts="Permutation importance on validation (30 repeats, seed 42; Macro-F1 and accuracy), not used for "
                        "tuning; single-threaded median timings; Phase 5 predates all test access.",
         reproducibility_status="Deterministic except timing (python -m src.run_phase5).",
         limitations_concerns="Timing values are machine-dependent (Apple M4).",
         status="COMPLETE", missing_action="None technical.",
         student_authored=">= 2 cases where importance can mislead, using the evidence files."),
    # ------------------------------------------------------------------ Q5
    dict(id="Q5(a)",
         official_requirement="Choose >= 4 finalized classification candidates from Q2 and Q4 incl. >= 1 linear/probabilistic "
                              "and >= 1 ensemble; compare CV scores and fold variation (mean, SD).",
         required_evidence="Candidate list; CV mean and SD per candidate.",
         existing_implementation="src/selection/data.py; src/selection/compare.py; src/run_phase7a.py",
         relevant_configuration=R7 + "configurations/finalized_candidates.json",
         result_files=R7 + "cv_comparison/cv_model_comparison.csv; " + R7 + "cv_comparison/cv_fold_metrics.csv; " + R7 +
                      "validation_comparison/integrated_model_comparison.csv",
         figures_tables=R7 + "figures/fig_q5_cv_validation_comparison.png; " + R7 + "figures/fig_q5_timing.png",
         verified_facts="5 candidates: Logistic Regression and k-NN (Q2), Decision Tree, Random Forest, Gradient Boosting "
                        "(Q4); saved pipelines, not refitted; CV mean and SD from saved fold files (recomputed).",
         reproducibility_status="run_phase7a now refuses (Phase 7B guard); outputs hash-recorded.",
         limitations_concerns="None found.",
         status="COMPLETE", missing_action="None technical.",
         student_authored="Comparison of CV scores and fold variation."),
    dict(id="Q5(b)",
         official_requirement="Controlled robustness study on validation: >= 3 corruption severities in one realistic scenario; "
                              "same perturbations and examples for all models; plot Macro-F1 vs severity.",
         required_evidence="Corruption protocol; per-severity results; identical masks; Macro-F1 vs severity plot.",
         existing_implementation="src/selection/robustness.py",
         relevant_configuration=R7 + "robustness/corruption_protocol.json",
         result_files=R7 + "robustness/robustness_summary.csv; " + R7 + "robustness/robustness_repetition_results.csv; " +
                      R7 + "robustness/robustness_scores.csv; " + R7 + "robustness/corruption_masks.npz; " + R7 +
                      "robustness/robustness_integrity.json",
         figures_tables=R7 + "figures/fig_q5_robustness_macro_f1.png; " + R7 + "figures/fig_q5_robustness_accuracy.png",
         verified_facts="Missing predictor values (MCAR cells), severities 0 / 5 / 10 / 20 %, 10 masks per nonzero "
                        "severity, same masks for all models, seeds 7000 + 100 x severity% + repetition.",
         reproducibility_status="Masks saved (corruption_masks.npz); run_phase7a now refuses.",
         limitations_concerns="One scenario (as required); MCAR may not reflect real extraction failures (student to discuss).",
         status="COMPLETE", missing_action="None technical.",
         student_authored="Description and discussion of the measured changes."),
    dict(id="Q5(c)",
         official_requirement="Paired bootstrap CI for a difference between two models on validation/out-of-fold predictions; "
                              "state sampling unit and number of resamples; discuss what it permits and does not permit.",
         required_evidence="Bootstrap design, CI, sampling unit, B, seed.",
         existing_implementation="src/selection/bootstrap.py",
         relevant_configuration=R7 + "configurations/phase7a_protocol.json",
         result_files=R7 + "bootstrap/paired_bootstrap_summary.json; " + R7 + "bootstrap/paired_bootstrap_samples.csv; " +
                      R7 + "bootstrap/paired_row_bootstrap_samples_SECONDARY.csv; " + R7 + "bootstrap/bootstrap_input_predictions.csv",
         figures_tables=R7 + "figures/fig_q5_bootstrap_gb_vs_lr.png",
         verified_facts="Gradient Boosting - Logistic Regression on the 1,660 validation predictions; unit = feature-vector "
                        "group (868 groups); B = 10,000; seed 42; 95 % percentile interval; secondary row bootstrap.",
         reproducibility_status="Seeded; samples saved.",
         limitations_concerns="None found.",
         status="COMPLETE", missing_action="None technical.",
         student_authored="What the interval permits and does not permit to conclude."),
    dict(id="Q5(d)",
         official_requirement="Multi-criteria selection table (performance, robustness, interpretability, training/inference "
                              "cost, implementation complexity); justify weights; sensitivity analysis on weights.",
         required_evidence="Scoring table, weights, qualitative scores, sensitivity results.",
         existing_implementation="src/selection/mcda.py; src/selection/config_template.py; src/selection/review.py",
         relevant_configuration=R7 + "model_selection/model_selection_config.json; " + R7 + "selection_review/approved_weights.json",
         result_files=R7 + "model_selection/model_selection_scores.csv; " + R7 + "model_selection/model_selection_evidence.csv; " +
                      R7 + "model_selection/multi_criteria_rubric.md; " + R7 + "sensitivity/sensitivity_analysis.csv; " + R7 +
                      "sensitivity/sensitivity_dirichlet_summary.csv; " + R7 + "selection_review/revised_model_ranking.csv; " +
                      R7 + "selection_review/qualitative_scoring_justifications.md; " + R7 +
                      "selection_review/local_dirichlet_summary.csv; " + R7 + "selection_review/min_weight_change_to_flip.csv",
         figures_tables=R7 + "figures/fig_q5_mcda_scores.png; " + R7 + "figures/fig_q5_sensitivity_one_at_a_time.png; " + R7 +
                        "figures/fig_q5_sensitivity_rank_first_share.png",
         verified_facts="6 criteria; weights 0.40 / 0.25 / 0.15 / 0.05 / 0.10 / 0.05 and qualitative scores approved by the "
                        "student (D-047, D-048; approval flags set in model_selection_config.json); one-at-a-time, "
                        "Dirichlet and +/-1 qualitative scenarios.",
         reproducibility_status="Re-scoring from saved evidence was possible until Phase 7B; now refuses (guard).",
         limitations_concerns="Qualitative scores are judgments; the sensitivity outputs show other candidates ranked first "
                              "under some weight vectors - the report must present this evidence.",
         status="COMPLETE", missing_action="None technical.",
         student_authored="Justification of the weights and qualitative scores; sensitivity discussion."),
    dict(id="Q5(e)",
         official_requirement="Freeze hyperparameters and selection rules; one final evaluation of all frozen candidates on the "
                              "untouched test set; report final metrics, the selected model and limitations/threats to validity.",
         required_evidence="Pre-test freeze manifest; one-time test outputs; integrity record.",
         existing_implementation="src/run_phase7b.py; src/run_phase7b_report.py; src/selection/final_analysis.py",
         relevant_configuration=R7 + "pretest_freeze/pretest_freeze_manifest.json; " + F7B + "final_approved_selection_manifest.json",
         result_files=F7B + "phase7b_execution_record.json; " + F7B + "evaluation/test_model_metrics.csv; " + F7B +
                      "evaluation/test_confusion_matrices.csv; " + F7B + "evaluation/test_predictions.csv; " + F7B +
                      "analysis/unified_cv_val_test_comparison.csv; " + F7B + "analysis/integrity_verification_report.md",
         figures_tables=F7B + "analysis/figures/; " + F7B + "analysis/final_test_metrics.csv",
         verified_facts="Selection frozen 2026-12-05T20:06:49Z, test access 20:10:41Z; all 5 candidates evaluated once on "
                        "1,664 rows; RF (official) Accuracy 0.9621, Macro-F1 0.9616, TP 704 / FN 33 / FP 30 / TN 897; GB "
                        "Macro-F1 0.9617 (descriptively 0.0001 higher; selection unchanged, D-049).",
         reproducibility_status="One-time; outputs read-only and hash-recorded; report script re-runnable on saved outputs.",
         limitations_concerns="The descriptive test ranking differs from the official selection at the 4th decimal; "
                              "this must be reported, not changed.",
         status="COMPLETE", missing_action="None technical.",
         student_authored="Limitations and threats to validity of the full study."),
]

# ------------------------------------------------------------------ report-evidence manifest
MANIFEST_COLUMNS = ["section", "section_title", "item_type", "path_or_item", "questions", "note"]

SECTIONS = {
    1: "Introduction, research questions and datasets",
    2: "Data audit, preprocessing and leakage controls",
    3: "Methods and experimental design (Q1-Q5)",
    4: "Validation scheme, tuning grids, random seeds and computing environment",
    5: "Results (labelled tables and plots)",
    6: "Error analysis, robustness, uncertainty and limitations",
    7: "Final model-selection rationale and test-set evaluation",
    8: "LLM Usage Disclosure",
    9: "References and reproducibility appendix",
}


def _m(section, item_type, path, questions, note=""):
    return dict(section=section, section_title=SECTIONS[section], item_type=item_type, path_or_item=path,
                questions=questions, note=note)


REPORT_MANIFEST = [
    # 1
    _m(1, "evidence", "docs/assignment/CENG463_Fall_2026_27_TakeHome.pdf", "all", "official requirements"),
    _m(1, "evidence", "data/processed/provenance.json", "Q1", "UCI source, DOI, licence, hashes"),
    _m(1, "evidence", R6 + "audit/dataset_audit.md", "Q3", "Gym dataset description; source NOT documented"),
    _m(1, "table", R3 + "q1_dataset_audit_table.csv", "Q1"),
    _m(1, "citation_required", "UCI Phishing Websites (Mohammad & McCluskey, DOI 10.24432/C51W2X, CC BY 4.0)", "Q1-Q2, Q4-Q5",
       "metadata recorded in data/processed/provenance.json and checked on the UCI page (Phase 9)"),
    _m(1, "citation_required", "Gym Crowdedness upstream source and licence", "Q3", "MISSING: see source_and_citation_audit.md"),
    _m(1, "student_question", "Research questions and motivation for both datasets", "all", "student-authored"),
    # 2
    _m(2, "evidence", R1 + "dataset_audit.md", "Q1(a)"),
    _m(2, "table", R1 + "duplicate_summary.csv", "Q1(a)"),
    _m(2, "table", R1 + "missing_values.csv", "Q1(a)"),
    _m(2, "figure", R1 + "class_distribution.png", "Q1(a)", "PNG only"),
    _m(2, "table", R2 + "split_comparison.csv", "Q1(b)"),
    _m(2, "figure", R2 + "class_proportion_comparison.png", "Q1(b)", "PNG only"),
    _m(2, "evidence", R3 + "preprocessing_config.json", "Q1(c)"),
    _m(2, "figure", R3 + "preprocessing_leakage_diagram.png", "Q1(c), Q1(d)", "PNG only"),
    _m(2, "table", R3 + "target_leakage_demo/q1d_demonstrations_comparison.csv", "Q1(d)"),
    _m(2, "figure", R3 + "leakage_comparison.png", "Q1(d)", "PNG only"),
    _m(2, "figure", R3 + "target_leakage_demo/target_leakage_comparison.png", "Q1(d)", "PNG only"),
    _m(2, "evidence", R6 + "audit/", "Q3(a)"),
    _m(2, "evidence", R6 + "independent_audit/audit_findings.md", "Q3(a), Q3(e)"),
    _m(2, "student_question", "Which predictors are problematic; why the split and preprocessing are leakage-safe", "Q1, Q3"),
    # 3
    _m(3, "evidence", "docs/experimental_decisions.md", "all", "D-001 ... D-051 with alternatives and rationale"),
    _m(3, "figure", R2 + "experimental_protocol_diagram.png", "Q1(e)", "PNG only"),
    _m(3, "figure", R6 + "figures/fig_cv_scheme.png", "Q3(a)"),
    _m(3, "evidence", R4 + "configs/model_search_spaces.json", "Q2"),
    _m(3, "evidence", R5 + "configs/model_search_spaces.json", "Q4"),
    _m(3, "evidence", R6 + "configs/regression_search_spaces.json", "Q3"),
    _m(3, "evidence", R7 + "configurations/phase7a_protocol.json", "Q5"),
    _m(3, "student_question", "Design rationale for each experiment (student's own words)", "all"),
    # 4
    _m(4, "evidence", "data/splits/split_config.json", "Q1(b)", "seed 42, ratios, CV"),
    _m(4, "evidence", R6 + "splits/regression_split_config.json", "Q3(a)"),
    _m(4, "table", R2 + "cv_fold_summary.csv", "Q1(b)"),
    _m(4, "table", R6 + "splits/cv_fold_summary.csv", "Q3"),
    _m(4, "evidence", R4 + "configs/run_config.json", "Q2", "versions, hardware"),
    _m(4, "evidence", R5 + "configs/run_config.json", "Q4"),
    _m(4, "evidence", R6 + "configs/run_config.json", "Q3"),
    _m(4, "evidence", R7 + "configurations/run_config.json", "Q5"),
    _m(4, "evidence", "requirements.txt", "all"),
    _m(4, "evidence", "results/09_project_readiness_audit/reproducibility_audit.md", "all", "Phase 9 environment summary"),
    _m(4, "student_question", "Compact hardware/software summary in the report", "all"),
    # 5
    _m(5, "figure", R4 + "figures/", "Q2", "8 figures, PNG + PDF + captions"),
    _m(5, "table", R4 + "validation/validation_model_metrics.csv", "Q2(c)", "Accuracy and Macro-F1 present"),
    _m(5, "figure", R5 + "figures/", "Q4", "14 figures, PNG + PDF + captions"),
    _m(5, "table", R5 + "model_comparison.csv", "Q4(a), Q4(e)", "Accuracy and Macro-F1 present"),
    _m(5, "figure", R6 + "figures/", "Q3", "15 figures, PNG + PDF + captions"),
    _m(5, "table", R6 + "regression_model_comparison.csv", "Q3(b), Q3(e)", "MAE / RMSE (people), R2; add units in report"),
    _m(5, "figure", R7 + "figures/", "Q5", "9 figures, PNG + PDF + captions"),
    _m(5, "table", R7 + "validation_comparison/integrated_model_comparison.csv", "Q5(a)"),
    _m(5, "student_question", "Interpretation of every table and plot", "all", "student-authored"),
    # 6
    _m(6, "table", R4 + "error_analysis/misclassified_validation_examples.csv", "Q2(e)"),
    _m(6, "table", R6 + "residual_analysis/large_validation_residuals.csv", "Q3(e)"),
    _m(6, "table", R7 + "robustness/robustness_summary.csv", "Q5(b)"),
    _m(6, "evidence", R7 + "bootstrap/paired_bootstrap_summary.json", "Q5(c)"),
    _m(6, "table", R3 + "validity_threats.csv", "Q1(e), Q5(e)", "11 threats"),
    _m(6, "evidence", R6 + "independent_audit/recommended_actions.md", "Q3"),
    _m(6, "table", F8 + "analysis/rf_errors_by_hour.csv", "Q3", "Phase 8 test residual subgroups (post hoc)"),
    _m(6, "table", F8 + "analysis/target_distribution_comparison.csv", "Q3", "Train / Validation / Test shift (observations only)"),
    _m(6, "student_question", "Error patterns, robustness, uncertainty and limitations (incl. regression shift)", "Q2, Q3, Q5"),
    # 7
    _m(7, "evidence", R7 + "pretest_freeze/pretest_freeze_manifest.json", "Q5(e)"),
    _m(7, "table", F7B + "analysis/unified_cv_val_test_comparison.csv", "Q5(e)", "official vs descriptive test ranking"),
    _m(7, "figure", F7B + "analysis/figures/", "Q5(e)", "5 figures, PNG + PDF"),
    _m(7, "evidence", F7B + "analysis/integrity_verification_report.md", "Q5(e)"),
    _m(7, "evidence", F8 + "pretest_freeze/final_regression_selection_manifest.json", "Q3"),
    _m(7, "table", F8 + "analysis/unified_cv_val_test_comparison.csv", "Q3"),
    _m(7, "figure", F8 + "analysis/figures/", "Q3", "7 figures, PNG + PDF"),
    _m(7, "evidence", F8 + "analysis/integrity_verification_report.md", "Q3"),
    _m(7, "student_question", "Selection rationale; meaning of the final test results; GB vs RF 0.0001 difference; negative R2", "Q3, Q5(e)"),
    # 8
    _m(8, "evidence", "docs/llm_usage_log.md", "all", "Sessions 1-13"),
    _m(8, "evidence", "docs/prompts/", "all", "verbatim prompts, Phases 1-9"),
    _m(8, "evidence", "results/09_project_readiness_audit/llm_disclosure_completeness.md", "all"),
    _m(8, "student_question", "Disclosure text: permitted assistance, tools and prompts (student-authored)", "all"),
    # 9
    _m(9, "evidence", "README.md", "all", "reproduction commands per phase"),
    _m(9, "evidence", "results/09_project_readiness_audit/source_and_citation_audit.md", "all"),
    _m(9, "evidence", "results/09_project_readiness_audit/submission_package_dry_run.md", "all"),
    _m(9, "citation_required", "scikit-learn, NumPy, pandas, SciPy, matplotlib (software citations)", "all", "student to add"),
    _m(9, "citation_required", "GitHub / Colab repository link", "all", "MISSING: project not published; no git repository"),
    _m(9, "student_question", "References and acknowledgments", "all"),
]
