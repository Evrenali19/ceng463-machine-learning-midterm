# Phase 7A prompt — Question 5: robustness, statistical comparison and pre-test model selection (verbatim, 2026-12-03)

# PHASE 7A — Question 5: Robustness, Statistical Comparison and Pre-Test Model Selection

We are continuing the existing CENG463 Machine Learning Take-Home Midterm project.

Phases 1–6 and the independent Phase 6 regression audit have been completed.

The current automated test suite contains 379 passing tests.

Your task is to implement and execute **Phase 7A: Question 5(a–d), including all technical preparation for Question 5(e)**.

CRITICAL: This phase has a mandatory checkpoint before final test evaluation. Do not access the held-out Test set during Phase 7A. We will authorize the one-time final Test evaluation separately after reviewing the results and freezing the selection protocol.

Do not begin the final LaTeX report.

## 1. Inspect the existing project

Before making changes, inspect:

- Original CENG463 Take-Home Midterm PDF, particularly Question 5 and the academic-integrity instructions
- README and existing project architecture
- Phase 1–6 technical results
- Frozen phishing dataset partitions and CV folds
- Finalized models and hyperparameters from Questions 2 and 4
- Existing classification prediction files
- Existing preprocessing pipelines and model artifacts
- Experimental decision log
- LLM usage log
- Reproducibility and testing infrastructure

Use the existing project's conventions.

Do not duplicate functionality that already exists.

Record the Phase 7A experimental protocol and settings before executing new experiments.

## 2. Non-negotiable safeguards

- Preserve all Phase 1–6 artifacts and results.
- Preserve the Gym Crowdedness regression results, including negative Validation R² values.
- Do not perform any additional regression experiments.
- Do not change the original classification dataset.
- Do not modify frozen Train/Validation/Test assignments.
- Do not change the 5-fold group-aware CV protocol.
- Do not perform new hyperparameter tuning.
- Do not select models using Test results.
- Do not read Test rows, labels, or predictions during Phase 7A.
- Fit all preprocessing transformations only on training data.
- Use existing finalized model configurations.
- Keep the phishing positive class as `Result = -1`.
- Use reproducible random seeds.
- Save all actual numerical results and underlying predictions.
- Do not generate scientific interpretations for the student.
- Do not fabricate metrics, results, or conclusions.

The purpose is to compare already-finalized classifiers, not optimize them further.

## 3. Finalized candidates — Q5(a)

Compare the following five models:

1. Logistic Regression — Question 2
2. k-Nearest Neighbors — Question 2
3. Decision Tree — Question 4
4. Random Forest — Question 4
5. Gradient Boosting — Question 4

Retrieve exact selected hyperparameters, preprocessing settings, and model-selection provenance from the saved artifacts.

Do not rely on manually reconstructed assumptions.

The candidates must use:

- The original frozen 7,731-row Train partition
- The original frozen 5-fold CV assignments
- The original 1,660-row Validation partition

Use the same example ordering and class definitions across all candidates.

### Required comparison metrics

For every model, include:

- CV Macro-F1 mean ± standard deviation
- CV Accuracy mean ± standard deviation
- Validation Macro-F1
- Validation Accuracy
- Phishing Precision
- Phishing Recall
- Phishing F1
- ROC-AUC and Average Precision where available
- Training time
- Inference time
- Confusion matrix

Accuracy and Macro-F1 must appear side by side in all main result tables.

Use existing Phase 2 and Phase 4 CV results if they are compatible.

If standardized timing is necessary, benchmark frozen configurations on the same hardware, using consistent timing conditions. Do not change hyperparameters.

Generate an integrated model comparison table with both CV and Validation results.

## 4. Controlled robustness experiment — Q5(b)

We want to understand how sensitive the classifiers are to missing feature values.

All 30 original phishing predictors represent categorical codes rather than naturally continuous measurements.

Therefore, do not apply arbitrary Gaussian noise to the category codes.

### Primary corruption scenario: feature extraction failure

Simulate incomplete URL/website feature extraction by randomly replacing selected original input-feature values with actual missing values (NaN).

Use the following corruption severities:

- 0% missing-feature rate (clean baseline)
- 5%
- 10%
- 20%

Use at least five deterministic corruption repetitions per nonzero severity, with predefined seeds.

Requirements:

1. Apply corruption only to the original predictor columns.
2. Never corrupt the target.
3. Never corrupt row IDs or group identifiers.
4. The exact same rows and feature-missingness masks must be used for every model at each repetition.
5. Use the same original Validation examples for every model.
6. Preserve the frozen trained preprocessing and model parameters.
7. Do not fit the imputer or encoder on corrupted Validation data.
8. Do not treat categorical value 0 as missing; it is a valid documented category code.
9. Do not silently change category mappings.
10. Save the actual missingness masks and realized corruption rates.

Verify that the existing pipelines can safely handle NaN values using training-fitted preprocessing.

If not, report the technical incompatibility. Do not silently change the model or retrain it with new preprocessing.

For every model and corruption severity, calculate:

- Macro-F1 mean ± standard deviation across corruption repetitions
- Accuracy mean ± standard deviation
- Phishing Recall
- Phishing Precision
- Change in Macro-F1 relative to clean Validation

Generate:

- Macro-F1 versus corruption severity plot
- Accuracy versus corruption severity plot
- Phishing Recall versus corruption severity plot
- Robustness comparison table
- Repetition-level raw metrics

For the later multi-criteria decision, define a transparent numeric robustness summary based on these measured results.

Document the formula before calculating the summary.

Do not write scientific conclusions about which model is most robust; report the measurements.

## 5. Paired bootstrap confidence intervals — Q5(c)

Estimate uncertainty in the difference between two finalized classifiers.

Primary comparison:

**Gradient Boosting versus Logistic Regression**

Use their previously finalized predictions on the exact same Validation examples.

Primary statistic:

`Macro-F1(GradientBoosting) - Macro-F1(LogisticRegression)`

Also report the observed Accuracy difference.

### Bootstrap design

Because the phishing dataset contains many repeated feature vectors, avoid treating all duplicate observations as completely independent without considering the consequences.

Use a paired group bootstrap as the primary analysis.

Group observations using the existing feature-vector group identifiers where available.

At every bootstrap repetition:

1. Resample validation groups with replacement.
2. Include the associated observations from each sampled group.
3. Preserve actual labels and paired model predictions.
4. Recalculate both models' Macro-F1 using the same resampled observations.
5. Calculate the difference.

Use at least 2,000 bootstrap repetitions and a fixed random seed.

Calculate a 95% percentile confidence interval for the Macro-F1 difference.

Report:

- Observed Macro-F1 difference
- Bootstrap mean difference
- 2.5th percentile
- 97.5th percentile
- Number of bootstrap repetitions
- Sampling unit
- Number of unique groups
- Number of validation rows
- Effective limitations of group-based resampling

Optional secondary analysis: ordinary paired row bootstrap, clearly labeled separately.

Do not present the two methods as equivalent independence assumptions.

Create a bootstrap distribution figure showing the observed difference, zero reference line, and confidence interval.

Do not claim a universal performance advantage or formal statistical significance merely because the interval excludes zero.

Preserve enough evidence for the student's independent interpretation.

## 6. Multi-criteria model selection — Q5(d)

The final model must not be selected by Macro-F1 or Accuracy alone.

Implement a transparent, configurable multi-criteria selection system comparing:

1. Predictive performance
2. Robustness
3. Interpretability
4. Training cost
5. Inference cost
6. Implementation complexity

Within predictive performance, include both:

- Macro-F1
- Accuracy

Also provide phishing recall as an explicit supplementary metric.

### Quantitative criteria

Use measured CV and Validation values.

Normalize performance and cost metrics consistently.

Clearly distinguish criteria where higher is better from criteria where lower is better.

Record normalization formulas and any edge-case handling.

For training and inference costs, use comparable benchmark results.

### Qualitative criteria

Interpretability and implementation complexity involve human judgment.

Create a clearly documented scoring rubric, but do not fabricate an objective score or scientific justification.

If subjective scores or weights are required, make them student-reviewable configuration values.

Do not treat provisional placeholder values as approved final decisions.

### Criteria weights

Create an editable configuration for the student to review and approve.

Require all weights to be nonnegative and sum to 1.0.

Record the exact approved criteria weights before any Test evaluation.

Do not choose or adjust weights based on Test results.

### Sensitivity analysis

After a valid candidate weight configuration is supplied, implement sensitivity analysis.

Vary weights within a documented range while preserving their total.

Show:

- Whether the highest-ranked candidate changes
- Which criteria have the greatest influence on rankings
- How frequently each model ranks first under the tested weight configurations
- A model-ranking sensitivity figure
- The exact scoring formula and tested weight scenarios

Avoid automatically declaring a final selected model if subjective ratings or selection weights have not been approved.

The output of Phase 7A must make the eventual decision understandable and reproducible.

## 7. Prepare the final Test evaluation — Q5(e)

IMPORTANT: Do not execute the final Test evaluation in Phase 7A.

Instead, prepare an isolated, one-time evaluation entry point for Phase 7B.

The final evaluation must eventually:

- Use the frozen candidate set.
- Use frozen preprocessing and hyperparameters.
- Use the preapproved model-selection rules.
- Evaluate all finalized candidates on the untouched Test partition exactly once.
- Report Test Accuracy, Macro-F1, per-class metrics, confusion matrices, ROC-AUC and AP where applicable.
- Preserve exact predictions and reproducibility metadata.
- Never retune after seeing Test metrics.
- Never change the selected winner because another model scored higher on Test.

Prepare the technical implementation without accessing Test data.

Create explicit access guards to prevent accidental Test loading during Phase 7A.

Before Phase 7B, the project must contain a frozen, reviewable selection manifest recording:

- Candidate model list
- Candidate hyperparameters
- Preprocessing configurations
- Model artifact hashes
- Data and split hashes
- Metric definitions
- Selected robustness protocol
- Bootstrap design
- Selection criteria
- Criteria weights
- Qualitative criterion scores and their student approval status
- Model-selection formula
- Tie-breaking rule
- Pre-test selected model, when approved

Do not invent approval.

If approval is missing, stop before the Test evaluation.

## 8. Results and figures

Create:

`results/07_robustness_model_selection/`

Use organized subdirectories such as:

- configurations/
- cv_comparison/
- validation_comparison/
- robustness/
- bootstrap/
- model_selection/
- sensitivity/
- figures/
- provenance/
- pretest_freeze/

Required outputs should include equivalents of:

- finalized_candidates.json
- cv_model_comparison.csv
- validation_model_comparison.csv
- model_timing_comparison.csv
- corruption_protocol.json
- corruption_masks / reproducible mask seeds
- robustness_repetition_results.csv
- robustness_summary.csv
- paired_bootstrap_samples.csv
- paired_bootstrap_summary.json
- multi_criteria_rubric.md
- model_selection_config.json
- model_selection_evidence.csv
- sensitivity_analysis.csv
- pretest_freeze_manifest.json
- q5_requirements_checklist.md
- phase7a_technical_summary.md

Save relevant figures as:

- 300-dpi PNG
- Vector PDF, where appropriate

Figures should include readable titles, units, legends, and captions.

Do not produce the student's scientific discussion.

## 9. Tests and reproducibility

Add automated tests verifying:

- Frozen dataset integrity
- Frozen model configurations
- Consistent candidate predictions
- Identical corruption masks across models
- Correct missingness rates
- No target corruption
- No corruption of metadata
- No validation-time preprocessing fitting
- Correct accuracy and Macro-F1 computation
- Correct paired-bootstrap sampling
- Correct group preservation
- Reproducible confidence intervals
- Valid multi-criteria normalization
- Criteria weights sum to one
- Correct sensitivity-analysis calculations
- No Test access during Phase 7A
- Reproducibility and previous-phase artifact preservation

Run the complete automated test suite.

Do not overwrite Phase 1–6 results.

Create an entry point consistent with project architecture, such as:

`python -m src.run_phase7a`

Do not modify previous results to make them match expected outcomes.

Update the README, experimental decisions log, and LLM usage log.

Save this prompt under:

`docs/prompts/phase7a_prompt.md`

## 10. Final response — Turkish

After completing the work, provide a clear technical summary.

### A. Candidate model comparison

Show a table containing:

- Model
- CV Accuracy ± std
- CV Macro-F1 ± std
- Validation Accuracy
- Validation Macro-F1
- Phishing Precision and Recall
- Training time
- Inference time

### B. Robustness experiment

Report the performance of all five candidates at:

0%, 5%, 10%, and 20% missingness.

Provide numerical results and generated figure paths.

### C. Bootstrap

Report:

- Observed Gradient Boosting versus Logistic Regression Macro-F1 difference
- 95% bootstrap confidence interval
- Sampling unit
- Number of repetitions
- Reproducibility seed

### D. Multi-criteria selection

Describe the implemented scoring framework, normalization, criteria, and required student approvals.

If weights have not been approved, clearly state that the final model is NOT selected yet.

### E. Sensitivity analysis

Present measurable outputs when a valid weight configuration is available.

If student input is required, explicitly state the remaining decision without inventing approval.

### F. Final Test preparation

Confirm that the Phase 7B evaluation code and safeguards are prepared.

**Confirm explicitly that the Test set has NOT been accessed.**

### G. Technical verification

Report:

- Complete test suite results
- Reproducibility commands
- Artifact paths
- Integrity and hash checks
- Confirmation that Phase 1–6 files remain unchanged

### H. Open decisions

List only decisions that need student judgment before the final Test evaluation.

Do not write the student's scientific interpretations.

Do not start Phase 7B or the LaTeX reporting phase.

Stop after Phase 7A and its technical verification.
