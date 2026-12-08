# Phase 6 audit prompt — independent regression audit before Phase 7 (verbatim, 2026-12-03)

# PHASE 6 — INDEPENDENT REGRESSION AUDIT BEFORE PHASE 7

We have completed Phase 6 (Gym Crowdedness regression), but the results require a rigorous independent verification before proceeding.

**This is an audit and debugging task, NOT a model optimization task.**

Do not start Phase 7, modify model configurations, or replace the current experimental results.

## 1. Background

Dataset: Gym Crowdedness

Target: `number_people`

Dataset size: 62,184 rows.

Current split:

- Train: 43,555 rows (2015-08-14 to 2016-09-10)
- Validation: 9,325 rows (2016-09-11 to 2016-11-17)
- Test: 9,304 rows (2016-11-18 to 2017-03-18)

Current results:

| Model | CV MAE | CV R² | Validation MAE | Validation R² |
|---|---:|---:|---:|---:|
| Dummy | 20.09 | -0.584 | 14.92 | -0.361 |
| OLS | 12.05 | 0.358 | 20.06 | -0.800 |
| Ridge | 11.60 | 0.412 | 19.96 | -0.782 |
| Lasso | 11.28 | 0.439 | 19.76 | -0.752 |
| Decision Tree | 11.23 | 0.365 | 16.88 | -0.789 |
| Random Forest | 10.98 | 0.377 | 16.91 | -0.819 |

Observed dataset shift:

- Train mean occupancy: 33.12
- Validation mean occupancy: 23.27

All Validation R² values are negative, and the Dummy baseline has the lowest Validation MAE.

We need to establish whether these results arise from:

1. A programming or preprocessing mistake
2. Incorrect temporal transformations
3. Incorrect splitting or row alignment
4. Incorrect metric calculations
5. Missing or inappropriate feature engineering
6. Distribution shift, temporal drift, or a change in data collection

Do not assume any explanation is correct before testing it.

## 2. Audit principles

- Read the original assignment PDF and Phase 6 implementation.
- Examine the raw CSV and frozen regression split.
- Keep all existing model configurations unchanged.
- Do not access Test labels or evaluate Test predictions.
- Do not change the original CSV.
- Do not replace the existing chronological split.
- Do not tune hyperparameters using Validation.
- Do not overwrite original Phase 6 experimental outputs.
- Use independent calculations where possible, rather than simply calling the same evaluation functions again.
- Clearly distinguish confirmed bugs, verified observations, and hypotheses.
- Record all diagnostics and evidence.

## 3. Verify regression metric calculations

Independently recompute MAE, RMSE, and R² from saved Validation predictions and actual labels.

Verify:

- Prediction-to-target row alignment
- Index preservation
- Correct ordering after sorting and preprocessing
- Correct inverse transformations, if any
- Correct target column
- Correct R² denominator
- Correct treatment of negative predictions
- Consistent units
- No unintended rounding before evaluation

Manually calculate metrics using NumPy rather than relying exclusively on the existing metrics module.

For R², calculate and report:

- Residual sum of squares (SSE)
- Total sum of squares (SST)
- SSE / SST
- R² = 1 − SSE / SST

Explicitly demonstrate why each model produces its reported R².

Check whether the Dummy baseline is predicting the training mean and whether its saved predictions agree with the actual fitted baseline.

Explain the distinction between R², accuracy, and MAE using the measured results.

## 4. Verify dataset preparation and temporal features

Inspect all 11 original columns.

Verify:

- Actual feature names and types
- Target identification
- Datetime parsing
- Timestamp interpretation
- Sorting stability
- Date boundaries
- Timezone assumptions
- Day-of-week encoding
- Hour extraction
- Month encoding
- Weekend flags
- Holiday indicators
- Semester indicators
- Temperature values
- Treatment of duplicate or near-duplicate timestamps

Check several raw records manually against their transformed versions.

The `timestamp` column is believed to represent seconds since local midnight rather than Unix time. Verify this from the data and source documentation.

Investigate whether highly correlated columns, especially `timestamp` and `hour`, introduce numerical instability or problematic extrapolation in linear regression.

Check whether the categorical encodings and feature transformations are mathematically consistent between Train and Validation.

Inspect whether categories that occur only in Validation are handled as intended.

Check whether polynomial features or feature scaling introduce numerical instability.

Do not automatically remove any features. Report findings and recommendations separately.

## 5. Verify leakage-safe preprocessing

For every model family, verify that:

- The preprocessing pipeline is fitted only on the appropriate training partition.
- CV preprocessing is fitted only on each training fold.
- Validation rows do not influence fitted imputers, scalers, or encoders.
- The target is excluded from model input features.
- No derived feature accidentally uses `number_people` or future measurements.
- No index, sorting, or row-joining issue mixes targets with unrelated observations.
- The same feature order and transformations are used during fit and predict.
- Frozen splits and temporal CV boundaries remain correct.

Include tests that would fail if row alignment or feature ordering were intentionally corrupted.

## 6. Investigate temporal distribution shift

Compare Train and Validation using:

- Target mean, median, standard deviation, and quantiles
- Monthly occupancy distributions
- Hour-of-day occupancy patterns
- Day-of-week patterns
- Weekend versus weekday behavior
- Temperature distributions
- Academic-semester indicators
- Time coverage and missing observation intervals

Specifically investigate:

- Whether occupancy levels change across years
- Whether May 2016 corresponds to a change in recording frequency
- Whether new nighttime observations are introduced
- Whether different daily sampling frequencies distort the target distribution
- Whether missing intervals are systematic
- Whether calendar features generalize from Train to Validation
- Whether the distribution change remains visible when comparing comparable hours, weekdays, and months

Compute relevant comparisons using observed data, without inventing explanations.

Do not conclude that distribution shift is the only cause until other explanations have been checked.

## 7. Independent model verification

Using the frozen configurations already selected in Phase 6:

- Independently reconstruct the Dummy baseline.
- Independently reconstruct at least Ridge and Random Forest.
- Fit them only on the original Train partition.
- Predict only on the existing Validation partition.
- Compare predictions and metrics against the saved Phase 6 results.

If predictions differ, identify exactly which transformation, data ordering, or model setting causes the discrepancy.

Do not retune models.

Do not choose new hyperparameters.

Do not change the reference results without identifying a confirmed implementation error and obtaining student approval.

## 8. Diagnostic baselines

Calculate additional diagnostic statistics that help interpret the results, without treating them as newly selected final models.

At minimum compare:

- Constant training-mean predictions
- Constant training-median predictions
- Constant Validation-mean reference used by the R² definition

Clearly label the Validation-mean reference as **diagnostic only and not a deployable prediction model**, because it uses Validation target information.

If evaluating any additional time-aware baseline, use only information available at prediction time and distinguish it from the original frozen experiments.

Do not use these diagnostics to select or tune final models.

## 9. Additional tests

Create regression-specific audit tests covering:

- Prediction/target row correspondence
- Stable sorting and timestamps
- Correct metric computations
- Train/Validation feature consistency
- No accidental feature leakage
- No test access
- Correct inverse transformations, if applicable
- Reproducibility of the independently reconstructed models
- Integrity of previous phase files

Run the complete existing test suite.

## 10. Outputs

Create a new directory:

`results/06_gym_regression/independent_audit/`

Suggested outputs:

- independent_metric_verification.csv
- r2_sse_sst_breakdown.csv
- row_alignment_checks.csv
- temporal_feature_validation.csv
- train_validation_distribution_comparison.csv
- monthly_occupancy_comparison.csv
- sampling_frequency_analysis.csv
- preprocessing_integrity_checks.csv
- independently_retrained_models.csv
- audit_findings.md
- recommended_actions.md
- audit_provenance.json

Generate figures only where they materially help diagnose temporal shift or preprocessing issues.

Do not overwrite the original experimental outputs.

Update the LLM usage log and audit documentation.

## 11. Final response in Turkish

Provide a clear audit summary with the following sections.

### A. Metric verification

Were MAE, RMSE, and R² calculated correctly?

Provide actual SSE, SST, and R² examples.

### B. Data integrity

Were input rows, targets, and features correctly aligned?

Were timestamps and temporal features correctly processed?

### C. Distribution shift

What measurable changes occurred between Train and Validation?

Which findings are confirmed, and which remain hypotheses?

### D. Independent model verification

Did independently reconstructed models reproduce saved predictions and metrics?

### E. Problems discovered

List confirmed bugs separately from methodological limitations.

### F. Recommendations

Rank recommended actions by importance.

Explain which require changes to the experimental protocol and which are documentation-only.

Do not execute methodological changes without approval.

### G. Technical verification

Report test results, artifact locations, reproducibility commands, and confirmation that Test data was not accessed.

**Important: Do not start Phase 7 or modify the original Phase 6 results. Stop after completing this independent audit.**
