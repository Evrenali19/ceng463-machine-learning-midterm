# PHASE 8 — GYM CROWDEDNESS REGRESSION: FINAL TEST EVALUATION

We are continuing the CENG463 Machine Learning Take-Home Midterm project.

Phases 1–7B have been completed. The Phishing Websites classification task has already undergone its final one-time Test evaluation. The officially selected classification model remains Random Forest.

Our remaining experimental task is the final Test evaluation of **Question 3: Gym Crowdedness Numerical Regression**.

Phase 6 and its subsequent independent audit are complete.

Your objective is to finalize the previously established regression evaluation protocol, freeze the selected model and configurations, evaluate the untouched chronological Test partition exactly once, analyze the results, and produce reproducible academic-report assets.

**Do not start the LaTeX report. Do not modify the previously completed classification experiments.**

## 1. Review Phase 6 and its independent audit

First inspect the existing project architecture and all relevant materials:

- `results/06_gym_regression/`
- `results/06_gym_regression/independent_audit/`
- Phase 6 model configurations
- Phase 6 saved model artifacts
- Frozen regression split manifest
- Regression CV configuration and fold assignments
- Existing regression preprocessing pipelines
- Validation results and predictions
- Experimental decisions log
- Phase 6 requirements checklist
- Reproducibility and provenance records
- The original CENG463 take-home assignment PDF, if available locally

Verify the existing experiment design before modifying anything.

Preserve all prior results.

## 2. Important established facts

The Gym Crowdedness dataset contains:

- 62,184 rows
- 11 columns
- Target variable: `number_people`
- A numerical count target
- No missing values in the original dataset
- No exact duplicate rows

The previously frozen chronological split is:

| Partition | Rows | Date range |
|---|---:|---|
| Train | 43,555 | 2015-08-14 to 2016-09-10 |
| Validation | 9,325 | 2016-09-11 to 2016-11-17 |
| Test | 9,304 | 2016-11-18 to 2017-03-18 |

The Train partition uses five-fold expanding-window time-series cross-validation.

These partitions must remain unchanged.

No new random split or reshuffling is allowed.

The regression models previously evaluated were:

1. DummyRegressor
2. Ordinary Least Squares
3. Ridge Regression
4. Lasso Regression
5. Decision Tree Regressor
6. Random Forest Regressor

Previously measured CV MAE values:

| Model | CV MAE |
|---|---:|
| Dummy | 20.09 |
| OLS | 12.05 |
| Ridge | 11.60 |
| Lasso | 11.28 |
| Decision Tree | 11.23 |
| Random Forest | 10.98 |

The lowest CV MAE belongs to Random Forest.

Previously measured Validation MAE values:

| Model | Validation MAE |
|---|---:|
| Dummy | 14.92 |
| OLS | 20.06 |
| Ridge | 19.96 |
| Lasso | 19.76 |
| Decision Tree | 16.88 |
| Random Forest | 16.91 |

All Validation R² values were negative.

The subsequent independent audit verified:

- MAE, RMSE and R² computations
- Feature and target alignment
- Time-related feature construction
- Preprocessing integrity
- Absence of confirmed evaluation implementation errors
- Significant measured Train–Validation distribution shift

The models must not be changed merely because Validation performance was disappointing.

## 3. Establish the official pre-test regression model

Review the Phase 6 experimental decision log and original selection protocol.

The previously established model-selection criterion was the lowest mean CV MAE.

Under that criterion, the expected selected model is:

**Random Forest Regressor**

Previously selected hyperparameters:

- `n_estimators=50`
- `max_depth=10`
- `min_samples_leaf=20`

Inspect the actual saved configuration and verify all remaining estimator parameters.

Do not infer undocumented hyperparameters.

Use the exact previously selected configuration.

Confirm that the selection was determined using Train CV results and not the unseen Test set.

Do not change the official selection to Dummy because Dummy achieved the lowest Validation MAE.

Clearly document the distinction between:

- Best model according to Train CV
- Best model on Validation
- Official pre-test selected model

If the original decision log contains a conflicting or ambiguous selection or refitting rule, STOP before accessing Test data and present the discrepancy for student review.

If no contradiction exists, record and freeze Random Forest as the official regression selection.

## 4. Freeze preprocessing and training policy

Inspect the existing Phase 6 model training procedure.

Our intended evaluation policy is:

- Preserve the existing feature set.
- Preserve the preprocessing transformations.
- Preserve existing hyperparameters.
- Preserve the frozen chronological split.
- Preserve the existing trained models whenever possible.
- Use models fitted on the original Train partition only.
- Do not combine Train and Validation for retraining unless this was explicitly prescribed by the already frozen protocol.

If saved model artifacts are available and valid, use them.

If artifacts must be reconstructed, reproduce the original Train-only fit using the frozen configuration, and verify equivalence as far as the available records allow.

If reconstruction cannot be verified or requires a methodological change, stop before Test access.

No new hyperparameter search is permitted.

No feature engineering changes are permitted.

No new normalization or scaling strategy is permitted.

Do not use Test data to fit any preprocessing component.

Freeze all decisions before the first Test evaluation.

## 5. Mandatory pre-test verification

Before reading Test data, verify:

1. The selected regression model is frozen.
2. The selection rule is documented.
3. All six model configurations are unchanged.
4. The preprocessing pipelines are unchanged.
5. The Train, Validation and Test partitions match the frozen manifest.
6. The chronological order is preserved.
7. No future information is used during training.
8. Existing Phase 6 CV and Validation results can be reproduced.
9. Model artifacts and dataset hashes are verified.
10. The earlier independent audit findings are preserved.
11. Test data has not previously been evaluated.
12. The full automated test suite passes.

Also ensure that the Phishing classification Phase 7B artifacts remain immutable.

If any required safeguard fails, do not access the regression Test set.

## 6. Execute the final regression Test evaluation

After all checks pass, evaluate the six frozen regression models on the original Test partition.

The official selected model is Random Forest.

The other five models should be included as predefined descriptive comparisons, not as candidates for post-test reselection.

Expected Test rows: 9,304.

Calculate:

- MAE
- RMSE
- R²
- Mean Error / Mean Residual
- Median Absolute Error
- Percentage of predictions within ±5 people
- Percentage of predictions within ±10 people

Define residual consistently as:

`residual = actual - predicted`

These tolerance percentages are supplementary descriptive metrics, not classification accuracy.

Evaluate all models on the same Test rows.

Do not round predictions before calculating metrics.

Do not modify the target.

Do not clip predictions to zero unless that exact postprocessing rule was previously frozen. Instead, report negative predictions when they occur.

**Do not retrain, retune, change model selection, or modify the pipeline after seeing Test results.**

## 7. Compare CV, Validation and Test

Create a comprehensive comparison table:

| Model | CV MAE | CV RMSE | CV R² | Validation MAE | Validation RMSE | Validation R² | Test MAE | Test RMSE | Test R² |

Use saved historical results rather than recomputing them under different conditions.

For Random Forest specifically, analyze:

- CV-to-Validation performance difference
- Validation-to-Test performance difference
- Whether Test R² is positive or negative
- Whether Test MAE is better or worse than the Dummy baseline
- Whether Test predictions systematically overestimate or underestimate crowdness

Do not assume Test performance will improve.

If R² remains negative, explain the arithmetic meaning accurately:

`R² = 1 - SSE / SST`

A negative R² means that the model's squared prediction error is greater than the squared error of predicting the mean of the evaluated Test targets.

R² is not classification accuracy and must not be interpreted as a percentage of correct predictions.

If the selected Random Forest performs worse than Dummy, report the result clearly and preserve Random Forest as the officially selected model.

## 8. Distribution shift analysis

The independent audit established an important Train–Validation distribution shift.

Previously observed:

- Train mean target approximately 33.12
- Validation mean target approximately 23.27
- A substantial change in occupancy patterns and sampling coverage
- Potential temporal instability in the dataset

Analyze the previously untouched Test period after the one-time evaluation.

Compare:

- Train target distribution
- Validation target distribution
- Test target distribution
- Mean and median gym attendance
- Target standard deviation
- Zero-attendance proportion
- Attendance by hour
- Attendance by day of week
- Attendance by month
- Relevant feature distributions

Evaluate whether the previously identified shift persists or changes in Test.

Distinguish observed statistical changes from unverified explanations about sensors, data collection, holidays or real-world gym usage.

Do not use these analyses to redesign models after testing.

## 9. Error and residual analysis

Analyze Random Forest predictions on Test.

Produce:

- Actual vs predicted scatter plot
- Residual vs predicted plot
- Residual distribution
- Absolute error distribution
- Temporal residual trend
- Error by hour of day
- Error by weekday/weekend
- Error by month
- Error by observed attendance range
- Largest absolute errors table

Explain the difference between:

- Random variation
- Systematic bias
- Overprediction
- Underprediction
- Distribution shift
- Underfitting and overfitting indicators

Do not invent explanations not supported by the evidence.

For the largest-error examples, include:

- Row identifier
- Date/time
- Actual attendance
- Predicted attendance
- Residual
- Absolute error
- Relevant original features

Avoid changing or cleaning Test examples based on their errors.

## 10. Academic reporting assets

Generate high-quality report-ready tables and figures.

Save outputs under:

`results/06_gym_regression/final_test/`

Use the existing reporting conventions and avoid overwriting previous results.

Required artifacts should include:

- Final regression selection manifest
- Final Test metrics table
- Unified CV/Validation/Test comparison
- Per-model Test predictions
- Random Forest residual analysis
- Train/Validation/Test distribution comparison
- Error subgroup tables
- Largest-error examples
- Reproducibility metadata
- Integrity verification report
- Final evaluation methodology
- Requirement checklist
- Technical summary

Generate figures in PNG at 300 dpi and vector PDF.

Include clear labels, units and captions suitable for an academic LaTeX report.

All tables should explicitly distinguish measurements from interpretation.

## 11. One-time Test evaluation protection

The final regression Test evaluation must be performed exactly once.

Before evaluation:

- Save and verify the frozen model-selection manifest.
- Record the frozen configuration and artifact hashes.
- Verify the evaluation has not already occurred.

After evaluation:

- Record completion.
- Preserve predictions and results.
- Record result hashes.
- Prevent accidental reruns.
- Do not overwrite final results.
- Do not rerank models to change the official final selection.

If execution fails after Test access, do not automatically restart. Preserve the audit trail and report the failure.

Any verification after execution must operate on saved outputs, not rerun inference on Test.

## 12. Technical verification

Run the project's appropriate automated tests.

Verify:

- Saved metrics agree with independently calculated metrics from saved predictions.
- Test row counts match the frozen manifest.
- Every Test row is evaluated exactly once.
- Model predictions align with the correct target values.
- Preprocessing fits only on the prescribed training data.
- All six models use the same Test rows.
- No model tuning occurs after Test access.
- Classification Phase 7B results remain unchanged.
- Phase 1–7A evidence is preserved.
- The one-time execution guard works.

Save this prompt verbatim as:

`docs/prompts/phase8_gym_final_test_prompt.md`

Update:

- Experimental decisions log
- LLM Usage Disclosure log
- README
- Relevant reproducibility documentation

Do not modify the established historical experimental evidence.

## 13. Final response — IN TURKISH

Provide the following sections.

### A. Pre-test model selection

Explain the selection rule, selected model and frozen hyperparameters.

### B. Final Test model comparison

Present all six models with CV, Validation and Test MAE, RMSE and R².

### C. Random Forest Test performance

Explain its Test MAE, RMSE, R², residual bias and tolerance metrics.

### D. Generalization and distribution shift

Explain whether Test results support or differ from the previous Validation findings.

### E. Dummy baseline comparison

State clearly whether Random Forest outperformed the Dummy baseline on Test.

### F. Error analysis

Summarize the major measured patterns and the most important error examples.

### G. Generated reporting assets

List figures, tables and supporting files available for the LaTeX report.

### H. Technical verification

Report test results, preserved artifacts, hash controls and one-time Test guard status.

### I. Remaining work

Describe the remaining scientific discussion, LaTeX report, LLM Usage Disclosure and final submission package.

**Important:**
- Do not begin the LaTeX report.
- Do not change the official model after Test evaluation.
- Do not attempt to improve or conceal negative R² results.
- Do not modify completed classification results.
- Stop after the completed regression final Test evaluation.
