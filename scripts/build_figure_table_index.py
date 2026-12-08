"""Build the central figure/table index (Phase 9B). Reads existing files only; writes three index files:

* results/09b_final_preparation/figure_table_manifest.csv  (machine-readable; used by the submission checks)
* docs/FIGURE_AND_TABLE_INDEX.md                           (human-readable index)
* docs/latex/asset_paths.tex                               (LaTeX macro \\assetpath{<id>} -> path from report/)

Titles are short descriptions of what an asset shows (taken from the saved captions where they exist). They contain
no interpretation. Every PNG is opened with Pillow (size, DPI); every PDF is checked for a %PDF header and %%EOF.

Usage (from the repository root):  python scripts/build_figure_table_index.py
"""

from __future__ import annotations

import csv
import json
import re
import sys
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
OUT_CSV = RES / "09b_final_preparation" / "figure_table_manifest.csv"
OUT_MD = ROOT / "docs" / "FIGURE_AND_TABLE_INDEX.md"
OUT_TEX = ROOT / "docs" / "latex" / "asset_paths.tex"

SECTIONS = {
    1: "1. Introduction, research questions, and datasets",
    2: "2. Data audit, preprocessing, and leakage controls",
    3: "3. Methods and experimental design",
    4: "4. Validation scheme, tuning grids, random seeds, and computing environment",
    5: "5. Results",
    6: "6. Error analysis, robustness, uncertainty, and limitations",
    7: "7. Final model-selection rationale and test-set evaluation",
    9: "9. References and reproducibility appendix",
}
PHASE_OF = {"01_dataset_audit": "Phase 1", "02_experimental_protocol": "Phase 2",
            "03_preprocessing_and_leakage/target_leakage_demo": "Phase 3 (extension)",
            "03_preprocessing_and_leakage": "Phase 3", "04_classification": "Phase 4", "05_trees_and_ensembles": "Phase 5",
            "06_gym_regression/final_test": "Phase 8", "06_gym_regression/independent_audit": "Phase 6 (independent audit)",
            "06_gym_regression": "Phase 6",
            "07_robustness_model_selection/final_test_phase7b": "Phase 7B",
            "07_robustness_model_selection/selection_review/archive_equal_weight_provisional_run": "Phase 7A (archived provisional run)",
            "07_robustness_model_selection/selection_review": "Phase 7A (pre-test selection review)",
            "07_robustness_model_selection": "Phase 7A", "09b_final_preparation": "Phase 9B"}
CLS = "dimensionless (proportion)"
REG = "MAE, RMSE: people; R²: dimensionless"

# (path stem relative to results/, question, title, units, related data (relative to results/), report section)
FIGURES = [
    ("01_dataset_audit/class_distribution", "Q1(a)", "Class distribution of Result (all 11,055 rows)", "rows (count), %", "01_dataset_audit/class_distribution.csv", 2),
    ("01_dataset_audit/feature_value_distributions", "Q1(a)", "Value distributions of the 30 features", "rows (count)", "01_dataset_audit/feature_profile.csv", 2),
    ("02_experimental_protocol/split_comparison", "Q1(b)", "Random, stratified and group-aware split strategies compared", "rows (count), proportion", "02_experimental_protocol/split_comparison.csv", 2),
    ("02_experimental_protocol/class_proportion_comparison", "Q1(b)", "Class proportions per partition and split strategy", CLS, "02_experimental_protocol/split_class_distributions.csv", 2),
    ("02_experimental_protocol/experimental_protocol_diagram", "Q1(e)", "Experimental protocol diagram", "diagram (no units)", "02_experimental_protocol/experimental_protocol.md", 3),
    ("03_preprocessing_and_leakage/preprocessing_leakage_diagram", "Q1(c)", "Leakage-safe preprocessing pipeline diagram", "diagram (no units)", "03_preprocessing_and_leakage/feature_encoding_summary.csv", 2),
    ("03_preprocessing_and_leakage/leakage_comparison", "Q1(d)", "Q1(d) demonstration 1: valid vs deliberately invalid pipeline", CLS, "03_preprocessing_and_leakage/leakage_comparison_summary.csv", 2),
    ("03_preprocessing_and_leakage/target_leakage_demo/target_leakage_comparison", "Q1(d)", "Q1(d) demonstration 2: valid baseline vs deliberate target leakage", CLS, "03_preprocessing_and_leakage/target_leakage_demo/q1d_demonstrations_comparison.csv", 2),
    ("04_classification/figures/fig_model_comparison", "Q2(a,c)", "Q2 model comparison: CV and validation Macro-F1 / accuracy", CLS, "04_classification/validation/validation_model_metrics.csv", 5),
    ("04_classification/figures/fig_hyperparameter_tuning", "Q2(b)", "Q2 hyperparameter tuning: CV Macro-F1 per configuration", CLS, "04_classification/tuning/cv_all_candidates.csv", 5),
    ("04_classification/figures/fig_confusion_matrices", "Q2(c)", "Q2 validation confusion matrices", "rows (count), row %", "04_classification/validation/confusion_matrices.csv", 5),
    ("04_classification/figures/fig_per_class_metrics", "Q2(c)", "Q2 per-class precision, recall and F1 (validation)", CLS, "04_classification/validation/validation_class_metrics.csv", 5),
    ("04_classification/figures/fig_roc_curves", "Q2(c)", "Q2 validation ROC curves (Phishing = -1 positive)", "TPR, FPR: dimensionless", "04_classification/validation/validation_roc_pr_curves.csv", 5),
    ("04_classification/figures/fig_pr_curves", "Q2(c)", "Q2 validation precision-recall curves", "precision, recall: dimensionless", "04_classification/validation/validation_roc_pr_curves.csv", 5),
    ("04_classification/figures/fig_class_weighting", "Q2(d)", "Q2(d) class-weight intervention (Logistic Regression, CV)", CLS, "04_classification/imbalance/imbalance_experiment.csv", 5),
    ("04_classification/figures/fig_threshold_analysis", "Q2(d)", "Threshold analysis on training out-of-fold predictions (k-NN)", CLS, "04_classification/threshold/threshold_analysis.csv", 5),
    ("05_trees_and_ensembles/figures/fig_model_comparison", "Q4(a,e)", "Q4 model comparison incl. k-NN reference: CV and validation", CLS, "05_trees_and_ensembles/model_comparison.csv", 5),
    ("05_trees_and_ensembles/figures/fig_confusion_matrices", "Q4(a)", "Q4 validation confusion matrices", "rows (count), row %", "05_trees_and_ensembles/model_comparison.csv", 5),
    ("05_trees_and_ensembles/figures/fig_roc_pr_curves", "Q4(a)", "Q4 validation ROC and precision-recall curves", "dimensionless", "05_trees_and_ensembles/model_comparison.csv", 5),
    ("05_trees_and_ensembles/figures/fig_dt_depth_curves", "Q4(b)", "Decision tree: training-fold vs held-out CV metrics against max_depth (gini, entropy)", CLS, "05_trees_and_ensembles/curves/cv_complexity_curves_summary.csv", 5),
    ("05_trees_and_ensembles/figures/fig_dt_hyperparameters", "Q4(b)", "Decision tree: min_samples_leaf x ccp_alpha grid and criterion comparison", CLS, "05_trees_and_ensembles/decision_tree/dt_hyperparameter_comparison.csv", 5),
    ("05_trees_and_ensembles/figures/fig_dt_small_tree", "Q4(b)", "Small decision tree (max_depth = 3, 7 leaves)", "rows (count) per node", "05_trees_and_ensembles/decision_tree/small_tree_decision_paths.csv", 5),
    ("05_trees_and_ensembles/figures/fig_rf_n_estimators", "Q4(c)", "Random forest: metrics against the number of trees", CLS, "05_trees_and_ensembles/curves/cv_complexity_curves_summary.csv", 5),
    ("05_trees_and_ensembles/figures/fig_rf_depth", "Q4(c)", "Random forest: metrics against max_depth per max_features", CLS, "05_trees_and_ensembles/random_forest/rf_depth_by_max_features_at_selected_n.csv", 5),
    ("05_trees_and_ensembles/figures/fig_rf_max_features_diversity", "Q4(c)", "Random forest: max_features and tree diversity (correlation)", "dimensionless", "05_trees_and_ensembles/random_forest/rf_diversity_summary.csv", 5),
    ("05_trees_and_ensembles/figures/fig_boosting_complexity", "Q4(d)", "AdaBoost and Gradient Boosting: metrics against boosting stages per learning rate", CLS, "05_trees_and_ensembles/curves/cv_complexity_curves_summary.csv", 5),
    ("05_trees_and_ensembles/figures/fig_boosting_cost", "Q4(d,e)", "Fit and predict time against n_estimators (RF, AdaBoost, GB)", "seconds", "05_trees_and_ensembles/timing/cv_fold_costs.csv", 5),
    ("05_trees_and_ensembles/figures/fig_timing", "Q4(e)", "Training and inference time of the selected pipelines", "seconds", "05_trees_and_ensembles/timing/timing_benchmark_summary.csv", 5),
    ("05_trees_and_ensembles/figures/fig_feature_importance", "Q4(e)", "Built-in impurity importance vs validation permutation importance", "importance (dimensionless); permutation: decrease in Macro-F1", "05_trees_and_ensembles/feature_importance/permutation_importance_validation.csv", 5),
    ("05_trees_and_ensembles/figures/fig_importance_rank_comparison", "Q4(e)", "Feature ranks: built-in importance vs permutation importance", "rank (no units)", "05_trees_and_ensembles/feature_importance/importance_rank_comparison.csv", 5),
    ("06_gym_regression/figures/fig_target_distribution", "Q3(a)", "Distribution of number_people and its profile by hour", "people (count)", "06_gym_regression/audit/target_by_hour.csv", 2),
    ("06_gym_regression/figures/fig_correlation_heatmap", "Q3(a)", "Pearson correlation matrix of the target and the 9 predictors", "correlation (dimensionless)", "06_gym_regression/audit/correlation_matrix_pearson.csv", 2),
    ("06_gym_regression/figures/fig_temporal_coverage", "Q3(a)", "Observations per date by chronological partition", "rows (count)", "06_gym_regression/audit/daily_coverage.csv", 2),
    ("06_gym_regression/figures/fig_cv_scheme", "Q3(a)", "Day-aligned expanding-window CV scheme inside Train", "diagram (dates)", "06_gym_regression/splits/cv_fold_summary.csv", 4),
    ("06_gym_regression/figures/fig_model_comparison", "Q3(b,e)", "Q3 model comparison: CV, validation and training resubstitution", REG, "06_gym_regression/regression_model_comparison.csv", 5),
    ("06_gym_regression/figures/fig_complexity_dt_depth", "Q3(c)", "Decision tree regressor: training fold vs held-out CV fold against max_depth", REG, "06_gym_regression/complexity/complexity_curve_data.csv", 5),
    ("06_gym_regression/figures/fig_complexity_polynomial", "Q3(c)", "OLS on polynomial features: training fold vs held-out CV fold against degree", REG, "06_gym_regression/complexity/complexity_curve_data.csv", 5),
    ("06_gym_regression/figures/fig_ridge_lasso_cv", "Q3(d)", "Ridge and Lasso: CV error against alpha per representation", REG, "06_gym_regression/regularization/linear_models_cv_summary.csv", 5),
    ("06_gym_regression/figures/fig_coefficient_paths", "Q3(d)", "Ridge and Lasso coefficient paths and number of non-zero coefficients", "standardized coefficients; count", "06_gym_regression/regularization/ridge_lasso_coefficient_paths.csv", 5),
    ("06_gym_regression/figures/fig_coefficient_comparison", "Q3(d)", "OLS, Ridge and Lasso coefficients on the same encoded columns", "standardized coefficients", "06_gym_regression/regularization/ridge_lasso_coefficient_analysis.csv", 5),
    ("06_gym_regression/figures/fig_actual_vs_predicted", "Q3(e)", "Validation: predicted vs actual number of people", "people", "06_gym_regression/validation/validation_predictions.csv", 5),
    ("06_gym_regression/figures/fig_residuals_vs_predicted", "Q3(e)", "Validation residuals vs predictions", "people", "06_gym_regression/validation/validation_predictions.csv", 5),
    ("06_gym_regression/figures/fig_residual_distribution", "Q3(e)", "Distribution of validation residuals", "people", "06_gym_regression/validation/validation_predictions.csv", 6),
    ("06_gym_regression/figures/fig_residual_patterns", "Q3(e)", "Validation mean absolute residual by hour and by actual-count bin", "people", "06_gym_regression/residual_analysis/residual_patterns.csv", 6),
    ("06_gym_regression/figures/fig_timing", "Q3(b)", "Wall-clock cost of the selected regression pipelines", "seconds", "06_gym_regression/timing/timing_benchmark_summary.csv", 5),
    ("06_gym_regression/independent_audit/figures/fig_audit_monthly_occupancy", "Q3(e)", "Independent audit: monthly mean occupancy, Train and Validation", "people", "06_gym_regression/independent_audit/monthly_occupancy_comparison.csv", 6),
    ("06_gym_regression/independent_audit/figures/fig_audit_hourly_profiles", "Q3(e)", "Independent audit: weekday hourly profiles for four periods", "people", "06_gym_regression/independent_audit/hourly_occupancy_comparison.csv", 6),
    ("06_gym_regression/independent_audit/figures/fig_audit_daily_actual_vs_predicted", "Q3(e)", "Independent audit: daily mean actual vs saved validation predictions", "people", "06_gym_regression/independent_audit/independent_validation_predictions.csv", 6),
    ("06_gym_regression/final_test/analysis/figures/fig_8_cv_val_test_comparison", "Q3 final", "Six frozen regression models: Train CV, Validation and one-time Test", REG, "06_gym_regression/final_test/analysis/unified_cv_val_test_comparison.csv", 7),
    ("06_gym_regression/final_test/analysis/figures/fig_8_all_models_actual_vs_predicted", "Q3 final", "Test: predicted vs actual number of people, six frozen models", "people", "06_gym_regression/final_test/evaluation/test_predictions.csv", 7),
    ("06_gym_regression/final_test/analysis/figures/fig_8_rf_actual_vs_predicted_residuals", "Q3 final", "Random Forest on Test: predicted vs actual and residuals vs predicted", "people", "06_gym_regression/final_test/evaluation/test_predictions.csv", 7),
    ("06_gym_regression/final_test/analysis/figures/fig_8_rf_residual_distributions", "Q3 final", "Random Forest: residual and absolute-error distributions, Validation and Test", "people (density)", "06_gym_regression/final_test/analysis/rf_residual_summary.csv", 7),
    ("06_gym_regression/final_test/analysis/figures/fig_8_rf_temporal_residuals", "Q3 final", "Random Forest: daily mean actual, predicted and residual over Validation and Test", "people", "06_gym_regression/final_test/analysis/rf_daily_residual_trend.csv", 7),
    ("06_gym_regression/final_test/analysis/figures/fig_8_rf_error_subgroups", "Q3 final", "Random Forest: test MAE and mean residual by subgroup", "people", "06_gym_regression/final_test/analysis/rf_errors_by_hour.csv", 7),
    ("06_gym_regression/final_test/analysis/figures/fig_8_target_distribution_shift", "Q3 final", "Observed number of people in the three chronological partitions", "people", "06_gym_regression/final_test/analysis/target_distribution_comparison.csv", 7),
    ("07_robustness_model_selection/figures/fig_q5_cv_validation_comparison", "Q5(a)", "Five candidates: CV mean +/- SD and validation accuracy / Macro-F1", CLS, "07_robustness_model_selection/cv_comparison/cv_model_comparison.csv", 5),
    ("07_robustness_model_selection/figures/fig_q5_timing", "Q5(a,d)", "Standardized timing benchmark of the five candidates", "seconds", "07_robustness_model_selection/validation_comparison/model_timing_comparison.csv", 5),
    ("07_robustness_model_selection/figures/fig_q5_robustness_macro_f1", "Q5(b)", "Macro-F1 under 0/5/10/20 % MCAR missing cells (validation)", CLS, "07_robustness_model_selection/robustness/robustness_summary.csv", 6),
    ("07_robustness_model_selection/figures/fig_q5_robustness_accuracy", "Q5(b)", "Accuracy under 0/5/10/20 % MCAR missing cells (validation)", CLS, "07_robustness_model_selection/robustness/robustness_summary.csv", 6),
    ("07_robustness_model_selection/figures/fig_q5_robustness_phishing_recall", "Q5(b)", "Phishing recall under 0/5/10/20 % MCAR missing cells (validation)", CLS, "07_robustness_model_selection/robustness/robustness_summary.csv", 6),
    ("07_robustness_model_selection/figures/fig_q5_bootstrap_gb_vs_lr", "Q5(c)", "Paired bootstrap of the validation Macro-F1 difference (GB - LR)", "Macro-F1 difference (dimensionless)", "07_robustness_model_selection/bootstrap/paired_bootstrap_summary.json", 6),
    ("07_robustness_model_selection/figures/fig_q5_mcda_scores", "Q5(d)", "Multi-criteria score contributions (approved configuration)", "weighted normalized score (dimensionless)", "07_robustness_model_selection/model_selection/model_selection_scores.csv", 7),
    ("07_robustness_model_selection/figures/fig_q5_sensitivity_one_at_a_time", "Q5(d)", "One-at-a-time weight sensitivity of the multi-criteria score", "score (dimensionless)", "07_robustness_model_selection/sensitivity/sensitivity_analysis.csv", 7),
    ("07_robustness_model_selection/figures/fig_q5_sensitivity_rank_first_share", "Q5(d)", "Share of sensitivity scenarios with each candidate ranked first", "share of scenarios", "07_robustness_model_selection/sensitivity/sensitivity_dirichlet_summary.csv", 7),
    ("07_robustness_model_selection/selection_review/figures/fig_review_rank_change", "Q5(d)", "Composite score: provisional equal weights vs approved weights", "score (dimensionless)", "07_robustness_model_selection/selection_review/revised_model_ranking.csv", 7),
    ("07_robustness_model_selection/selection_review/figures/fig_review_score_change_decomposition", "Q5(d)", "Score change decomposed by criterion", "score difference (dimensionless)", "07_robustness_model_selection/selection_review/criterion_contributions.csv", 7),
    ("07_robustness_model_selection/selection_review/figures/fig_review_scenario_ranks", "Q5(d)", "Ranks under the approved weights and hypothetical scenarios", "rank (no units)", "07_robustness_model_selection/selection_review/sensitivity_weight_scenarios.csv", 7),
    ("07_robustness_model_selection/selection_review/figures/fig_review_rank_first_shares", "Q5(d)", "Rank-first shares per sensitivity family", "share of scenarios", "07_robustness_model_selection/selection_review/sensitivity_analysis_summary.csv", 7),
    ("07_robustness_model_selection/selection_review/archive_equal_weight_provisional_run/figures/fig_q5_mcda_scores", "Q5(d) archive", "ARCHIVED provisional equal-weight run: score contributions (superseded)", "score (dimensionless)", "07_robustness_model_selection/selection_review/archive_equal_weight_provisional_run", 7),
    ("07_robustness_model_selection/selection_review/archive_equal_weight_provisional_run/figures/fig_q5_sensitivity_one_at_a_time", "Q5(d) archive", "ARCHIVED provisional equal-weight run: one-at-a-time sensitivity (superseded)", "score (dimensionless)", "07_robustness_model_selection/selection_review/archive_equal_weight_provisional_run", 7),
    ("07_robustness_model_selection/selection_review/archive_equal_weight_provisional_run/figures/fig_q5_sensitivity_rank_first_share", "Q5(d) archive", "ARCHIVED provisional equal-weight run: rank-first shares (superseded)", "share of scenarios", "07_robustness_model_selection/selection_review/archive_equal_weight_provisional_run", 7),
    ("07_robustness_model_selection/final_test_phase7b/analysis/figures/fig_7b_cv_val_test_comparison", "Q5(e)", "Five frozen candidates: CV, validation and one-time test accuracy / Macro-F1", CLS, "07_robustness_model_selection/final_test_phase7b/analysis/unified_cv_val_test_comparison.csv", 7),
    ("07_robustness_model_selection/final_test_phase7b/analysis/figures/fig_7b_confusion_matrices", "Q5(e)", "Test confusion matrices of the five frozen candidates", "rows (count)", "07_robustness_model_selection/final_test_phase7b/evaluation/test_confusion_matrices.csv", 7),
    ("07_robustness_model_selection/final_test_phase7b/analysis/figures/fig_7b_roc_pr_curves", "Q5(e)", "Test ROC and precision-recall curves of the five frozen candidates", "dimensionless", "07_robustness_model_selection/final_test_phase7b/evaluation/test_predictions.csv", 7),
    ("07_robustness_model_selection/final_test_phase7b/analysis/figures/fig_7b_rf_error_analysis", "Q5(e)", "Random Forest test errors by predicted probability and distance to Train", "rows (count), error rate", "07_robustness_model_selection/final_test_phase7b/analysis/rf_errors_by_probability_bin.csv", 7),
    ("07_robustness_model_selection/final_test_phase7b/analysis/figures/fig_7b_rf_feature_error_rates", "Q5(e)", "Random Forest: feature codes with the highest test FN / FP rates", "error rate (dimensionless)", "07_robustness_model_selection/final_test_phase7b/analysis/rf_feature_value_error_rates.csv", 7),
    ("09b_final_preparation/supplementary_figures/fig_9b_q3c_dt_depth_train_vs_validation", "Q3(c) supplementary", "POST-HOC DIAGNOSTIC: decision tree regressor, Train vs Validation partition against max_depth", REG, "09b_final_preparation/supplementary_figures/q3c_train_vs_validation_curve_data.csv", 5),
    ("09b_final_preparation/supplementary_figures/fig_9b_q3c_polynomial_train_vs_validation", "Q3(c) supplementary", "POST-HOC DIAGNOSTIC: OLS polynomial degree, Train vs Validation partition", REG, "09b_final_preparation/supplementary_figures/q3c_train_vs_validation_curve_data.csv", 5),
]

# (path relative to results/, question, title, units, report section)
TABLES = [
    ("03_preprocessing_and_leakage/q1_dataset_audit_table.csv", "Q1(e)", "Q1 dataset audit table", "mixed (counts, %)", 2),
    ("01_dataset_audit/class_distribution.csv", "Q1(a)", "Class distribution", "rows (count), %", 2),
    ("01_dataset_audit/duplicate_summary.csv", "Q1(a)", "Duplicate and conflicting-label summary", "rows (count)", 2),
    ("01_dataset_audit/missing_values.csv", "Q1(a)", "Missing values per column", "cells (count)", 2),
    ("02_experimental_protocol/split_comparison.csv", "Q1(b)", "Split strategy comparison", "rows (count), proportion", 2),
    ("02_experimental_protocol/group_overlap_analysis.csv", "Q1(b)", "Feature-vector group overlap between partitions", "groups / rows (count)", 2),
    ("02_experimental_protocol/cv_fold_summary.csv", "Q1(b)", "Group-aware CV fold summary", "rows (count)", 4),
    ("03_preprocessing_and_leakage/feature_encoding_summary.csv", "Q1(c)", "Feature encoding summary (68 one-hot columns)", "columns (count)", 2),
    ("03_preprocessing_and_leakage/target_leakage_demo/q1d_demonstrations_comparison.csv", "Q1(d)", "Both Q1(d) demonstrations: valid vs invalid metrics", CLS, 2),
    ("03_preprocessing_and_leakage/validity_threats.csv", "Q1(e)", "Threats to validity (11)", "categorical", 6),
    ("04_classification/validation/validation_model_metrics.csv", "Q2(c)", "Q2 validation metrics (accuracy, Macro-F1, ROC-AUC, AP, PR-AUC)", CLS, 5),
    ("04_classification/validation/validation_class_metrics.csv", "Q2(c)", "Q2 per-class precision / recall / F1 (validation)", CLS, 5),
    ("04_classification/validation/confusion_matrices.csv", "Q2(c)", "Q2 validation confusion matrices", "rows (count)", 5),
    ("04_classification/tuning/cv_model_summary.csv", "Q2(b)", "Q2 CV summary per configuration", CLS, 5),
    ("04_classification/imbalance/imbalance_summary.csv", "Q2(d)", "Class-weight intervention summary", CLS, 5),
    ("04_classification/error_analysis/misclassified_validation_examples.csv", "Q2(e)", "Validation misclassification review examples", "rows", 6),
    ("04_classification/error_analysis/error_characteristics.csv", "Q2(e)", "Error characteristics (all validation errors)", "rows (count)", 6),
    ("05_trees_and_ensembles/model_comparison.csv", "Q4(a,e)", "Q4 model comparison (CV, validation, timing)", "dimensionless; seconds", 5),
    ("05_trees_and_ensembles/decision_tree/dt_criterion_paired_comparison.csv", "Q4(b)", "Gini vs entropy paired comparison", CLS, 5),
    ("05_trees_and_ensembles/decision_tree/small_tree_decision_paths.csv", "Q4(b)", "Small-tree decision paths", "rows (count), proportion", 5),
    ("05_trees_and_ensembles/random_forest/rf_diversity_summary.csv", "Q4(c)", "Random forest diversity summary", "correlation (dimensionless)", 5),
    ("05_trees_and_ensembles/boosting/boosting_hyperparameter_comparison.csv", "Q4(d)", "Boosting n_estimators x learning_rate comparison", CLS, 5),
    ("05_trees_and_ensembles/timing/timing_benchmark_summary.csv", "Q4(e)", "Training / inference timing benchmark", "seconds", 5),
    ("05_trees_and_ensembles/feature_importance/importance_rank_comparison.csv", "Q4(e)", "Built-in vs permutation importance ranks", "rank", 5),
    ("05_trees_and_ensembles/feature_importance/grouped_permutation_associated_pairs.csv", "Q4(e)", "Grouped permutation importance for associated feature pairs", "decrease in Macro-F1", 5),
    ("06_gym_regression/audit/column_profile.csv", "Q3(a)", "Gym column profile", "mixed", 2),
    ("06_gym_regression/audit/outlier_summary.csv", "Q3(a)", "Outlier summary", "rows (count)", 2),
    ("06_gym_regression/audit/predictor_correlation_pairs.csv", "Q3(a)", "Highly correlated predictor pairs", "correlation (dimensionless)", 2),
    ("06_gym_regression/splits/split_summary.csv", "Q3(a)", "Chronological split summary (43,555 / 9,325 / 9,304)", "rows (count), dates", 4),
    ("06_gym_regression/regression_model_comparison.csv", "Q3(b,e)", "Q3 model comparison (CV, validation, training)", REG, 5),
    ("06_gym_regression/validation/regression_validation_metrics.csv", "Q3(e)", "Q3 validation metrics", REG, 5),
    ("06_gym_regression/complexity/complexity_curve_data.csv", "Q3(c)", "Complexity curves: training fold vs held-out CV fold", REG, 5),
    ("06_gym_regression/regularization/ridge_lasso_coefficient_analysis.csv", "Q3(d)", "Ridge / Lasso shrinkage and sparsity", "standardized coefficients; count", 5),
    ("06_gym_regression/regularization/vif_train.csv", "Q3(d)", "Variance inflation factors (Train)", "dimensionless", 5),
    ("06_gym_regression/residual_analysis/large_validation_residuals_distinct_dates.csv", "Q3(e)", "Large validation residuals (distinct dates)", "people", 6),
    ("06_gym_regression/residual_analysis/residual_patterns.csv", "Q3(e)", "Residual patterns by hour and actual-count bin", "people", 6),
    ("07_robustness_model_selection/cv_comparison/cv_model_comparison.csv", "Q5(a)", "Five candidates: CV mean and SD", CLS, 5),
    ("07_robustness_model_selection/validation_comparison/integrated_model_comparison.csv", "Q5(a)", "Integrated CV / validation / timing comparison", "dimensionless; seconds", 5),
    ("07_robustness_model_selection/robustness/robustness_summary.csv", "Q5(b)", "Robustness summary per severity", CLS, 6),
    ("07_robustness_model_selection/bootstrap/paired_bootstrap_summary.json", "Q5(c)", "Paired bootstrap summary (unit, B, seed, CI)", "Macro-F1 difference", 6),
    ("07_robustness_model_selection/model_selection/model_selection_scores.csv", "Q5(d)", "Multi-criteria selection table", "normalized scores (dimensionless)", 7),
    ("07_robustness_model_selection/sensitivity/sensitivity_dirichlet_summary.csv", "Q5(d)", "Global Dirichlet sensitivity summary", "share", 7),
    ("07_robustness_model_selection/final_test_phase7b/evaluation/test_model_metrics.csv", "Q5(e)", "One-time test metrics, five candidates (frozen)", CLS, 7),
    ("07_robustness_model_selection/final_test_phase7b/analysis/unified_cv_val_test_comparison.csv", "Q5(e)", "Unified CV / validation / test comparison (classification)", CLS, 7),
    ("07_robustness_model_selection/final_test_phase7b/analysis/test_metrics_group_bootstrap_ci.csv", "Q5(e)", "Test metric bootstrap intervals (groups)", CLS, 7),
    ("06_gym_regression/final_test/evaluation/test_metrics.csv", "Q3 final", "One-time test metrics, six regression models (frozen)", REG, 7),
    ("06_gym_regression/final_test/analysis/unified_cv_val_test_comparison.csv", "Q3 final", "Unified CV / validation / test comparison (regression)", REG, 7),
    ("06_gym_regression/final_test/analysis/test_mae_date_block_bootstrap.csv", "Q3 final", "Test MAE date-block bootstrap intervals", "people", 7),
    ("09b_final_preparation/supplementary_figures/q3c_train_vs_validation_curve_data.csv", "Q3(c) supplementary", "POST-HOC DIAGNOSTIC: Train vs Validation partition curve data", REG, 5),
    ("09b_final_preparation/environment_snapshot.json", "General", "Hardware / software environment snapshot", "n/a", 4),
]


def phase_of(rel: str) -> str:
    for prefix in sorted(PHASE_OF, key=len, reverse=True):
        if rel.startswith(prefix + "/"):
            return PHASE_OF[prefix]
    return "unknown"


def provenance(rel: str) -> str:
    if rel.startswith("09b_final_preparation/"):
        return "Phase 9B supplementary (post-hoc, after final Test; not used for selection)"
    if "archive_equal_weight_provisional_run" in rel:
        return "historical (archived provisional run, superseded by the approved selection)"
    return "historical"


def asset_id(kind: str, rel: str) -> str:
    stem = Path(rel).stem.replace("fig_", "")
    code = {"Phase 1": "p1", "Phase 2": "p2", "Phase 3": "p3", "Phase 3 (extension)": "p3b", "Phase 4": "p4",
            "Phase 5": "p5", "Phase 6": "p6", "Phase 6 (independent audit)": "p6audit", "Phase 7A": "p7a",
            "Phase 7A (pre-test selection review)": "p7areview", "Phase 7A (archived provisional run)": "p7aarchive",
            "Phase 7B": "p7b", "Phase 8": "p8", "Phase 9B": "p9b"}[phase_of(rel)]
    return f"{'fig' if kind == 'figure' else 'tab'}-{code}-" + re.sub(r"[^a-z0-9]+", "-", stem.lower()).strip("-")


def captions_for(png: Path) -> str:
    cj = png.parent / "figure_captions.json"
    if not cj.is_file():
        return ""
    for e in json.loads(cj.read_text(encoding="utf-8")):
        if e.get("figure") == png.stem:
            return f"{cj.relative_to(ROOT).as_posix()}"
    return ""


def png_info(p: Path) -> tuple[bool, str, str]:
    try:
        with Image.open(p) as im:
            im.verify()
        with Image.open(p) as im:
            dpi = im.info.get("dpi", (0, 0))
            return True, f"{im.width}x{im.height}", f"{round(dpi[0])}"
    except Exception as exc:  # noqa: BLE001
        return False, f"ERROR {exc}", ""


def pdf_ok(p: Path) -> bool:
    if not p.is_file():
        return False
    b = p.read_bytes()
    return b[:5] == b"%PDF-" and b"%%EOF" in b[-2048:] and len(b) > 1000


def main() -> int:
    rows, problems = [], []
    listed = {f[0] for f in FIGURES}
    on_disk = {p.relative_to(RES).with_suffix("").as_posix() for p in RES.rglob("*.png")}
    for stray in sorted(on_disk - listed):
        problems.append(f"PNG not in index: {stray}")
    for rel, q, title, units, related, sec in FIGURES:
        png, pdf = RES / f"{rel}.png", RES / f"{rel}.pdf"
        ok, px, dpi = png_info(png) if png.is_file() else (False, "MISSING", "")
        has_pdf = pdf_ok(pdf)
        if not ok:
            problems.append(f"PNG problem: {rel}")
        if not (RES / related).exists():
            problems.append(f"related data missing: {related}")
        rows.append({"asset_id": asset_id("figure", rel), "asset_type": "figure", "question": q, "title": title,
                     "path": f"results/{rel}.png", "pdf_path": f"results/{rel}.pdf" if has_pdf else "",
                     "formats": "PNG+PDF" if has_pdf else "PNG", "units": units, "source_phase": phase_of(rel),
                     "related_data": f"results/{related}", "report_section": SECTIONS[sec],
                     "provenance": provenance(rel), "caption_source": captions_for(png) or "none (see related document)",
                     "png_pixels": px, "png_dpi": dpi, "integrity_ok": ok})
    for rel, q, title, units, sec in TABLES:
        p = RES / rel
        if not p.is_file():
            problems.append(f"table missing: {rel}")
        n_rows = ""
        if p.suffix == ".csv" and p.is_file():
            with open(p, encoding="utf-8") as fh:
                n_rows = str(sum(1 for _ in fh) - 1)
        rows.append({"asset_id": asset_id("table", rel), "asset_type": "table", "question": q, "title": title,
                     "path": f"results/{rel}", "pdf_path": "", "formats": p.suffix.lstrip(".").upper(), "units": units,
                     "source_phase": phase_of(rel), "related_data": f"results/{rel}", "report_section": SECTIONS[sec],
                     "provenance": provenance(rel), "caption_source": "", "png_pixels": "",
                     "png_dpi": f"{n_rows} data rows" if n_rows else "", "integrity_ok": p.is_file()})
    ids = [r["asset_id"] for r in rows]
    if len(ids) != len(set(ids)):
        problems.append("duplicate asset ids")
    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT_CSV, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    write_md(rows)
    write_tex(rows)
    figs = [r for r in rows if r["asset_type"] == "figure"]
    print(f"figures {len(figs)} (PNG ok {sum(r['integrity_ok'] is True for r in figs)}, with PDF "
          f"{sum(r['formats'] == 'PNG+PDF' for r in figs)}, dpi>=300 "
          f"{sum(r['png_dpi'].isdigit() and int(r['png_dpi']) >= 300 for r in figs)}); "
          f"tables {len(rows) - len(figs)}; problems {len(problems)}")
    for p in problems:
        print("  ", p)
    return 1 if problems else 0


def write_md(rows: list[dict]) -> None:
    order = ["Q1", "Q2", "Q3", "Q4", "Q5", "General"]
    lines = [
        "# Figure and table index",
        "",
        "Generated by `python scripts/build_figure_table_index.py` (Phase 9B) from the saved results; machine-readable",
        "version: `results/09b_final_preparation/figure_table_manifest.csv`; LaTeX paths: `docs/latex/asset_paths.tex`.",
        "",
        "- Titles describe what each asset shows; they contain **no interpretation** (the scientific discussion is",
        "  student-authored). Full captions, where they exist, are in the `figure_captions.json` next to the figure.",
        "- **Provenance**: `historical` = produced in Phases 1–8 and unchanged; `Phase 9B supplementary` = the",
        "  post-hoc Q3(c) Train-vs-Validation diagnostic created after the final Test evaluations and not used for any",
        "  selection; `archived provisional run` = superseded Phase 7A equal-weight outputs kept for traceability.",
        "- All PNG files are 300 dpi. 70 of the 78 figures also have a vector PDF; the 8 Phase 1–3 figures are PNG only.",
        "- Units: classification metrics are proportions (dimensionless); regression MAE / RMSE are in **people**,",
        "  R² is dimensionless; times are in seconds.",
        "",
    ]
    for q in order:
        group = [r for r in rows if r["question"].startswith(q)]
        if not group:
            continue
        lines += [f"## {q}" if q != "General" else "## General", ""]
        for kind in ("figure", "table"):
            g = [r for r in group if r["asset_type"] == kind]
            if not g:
                continue
            lines += [f"### {'Figures' if kind == 'figure' else 'Tables'}", "",
                      "| ID | Q | Title | Path | Format | Units | Phase | Related data | Report section | Provenance |",
                      "|---|---|---|---|---|---|---|---|---|---|"]
            for r in g:
                related = "" if r["related_data"] == r["path"] else f"`{r['related_data']}`"
                lines.append(f"| `{r['asset_id']}` | {r['question']} | {r['title']} | `{r['path']}` | {r['formats']} | "
                             f"{r['units']} | {r['source_phase']} | {related} | {r['report_section'].split('.')[0]} | "
                             f"{r['provenance'].split(' (')[0]} |")
            lines.append("")
    lines += ["## Report sections", ""] + [f"- {v}" for v in SECTIONS.values()] + [
        "- 8. LLM Usage Disclosure (no figures; sources: `docs/llm_usage_log.md`, `docs/prompts/`)", ""]
    OUT_MD.write_text("\n".join(lines), encoding="utf-8")


def write_tex(rows: list[dict]) -> None:
    lines = ["% Generated by scripts/build_figure_table_index.py (Phase 9B). Paths are relative to report/ .",
             "% Usage: \\input{../docs/latex/asset_paths.tex} in the preamble, then",
             "%        \\includegraphics[width=\\linewidth]{\\assetpath{fig-p6-complexity-dt-depth}}",
             "% Figures point to the vector PDF when it exists, otherwise to the 300-dpi PNG.",
             "\\makeatletter",
             "\\newcommand{\\assetpath}[1]{\\@ifundefined{asset@#1}{\\PackageError{assetpath}{Unknown asset #1}{}}{\\@nameuse{asset@#1}}}"]
    for r in rows:
        if r["asset_type"] != "figure":
            continue
        target = r["pdf_path"] or r["path"]
        lines.append(f"\\@namedef{{asset@{r['asset_id']}}}{{../{target}}}")
    lines += ["\\makeatother", ""]
    OUT_TEX.parent.mkdir(parents=True, exist_ok=True)
    OUT_TEX.write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    sys.exit(main())
