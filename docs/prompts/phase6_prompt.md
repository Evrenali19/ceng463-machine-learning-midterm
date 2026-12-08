# Phase 6 prompt — Question 3 (verbatim, 2026-12-03)

# PHASE 6 — Question 3: Numerical Regression, Regularization and Generalization

We are continuing the existing CENG463 Machine Learning Take-Home Midterm project.

Phases 1–5 have been completed successfully. The previous project test suite contains 313 passing tests.

**Your task is to implement, execute, validate, and document Question 3 using the Gym Crowdedness dataset.**

Follow the existing project architecture and experimental standards.

Do not begin Question 5 or the final LaTeX report.

## 1. Inspect the project and assignment

Before implementation, inspect:

- The original CENG463 take-home midterm PDF
- Existing README and project architecture
- Existing regression-compatible utilities
- Experimental decisions log
- LLM usage log
- Existing tests and dependency files
- Existing result-generation and visualization conventions

Locate the new dataset:

`data/raw/gym_crowdedness/data.csv`

Verify that it exists and inspect its actual contents.

The expected regression target is `number_people`, representing the number of people present in a gym.

Do not assume the row count, column types, timestamp conventions, date range, or missing-value rates without examining the actual CSV.

The original dataset must remain unchanged.

## 2. Important academic consideration

Question 3 requests a continuous response.

The proposed `number_people` target is a nonnegative integer count rather than a strictly continuous variable.

Explicitly document this distinction as a possible assignment-compliance limitation.

Do not artificially transform, interpolate, or add noise to the target to make it appear continuous.

We intend to use numerical regression to predict gym occupancy counts.

Report this methodological limitation accurately and retain the original target values.

## 3. Phase 6A — Dataset understanding and audit

Before training any model, perform a complete dataset inspection.

Identify:

- Actual number of observations and columns
- All feature names and data types
- Target distribution
- Target minimum, maximum, mean, median, and standard deviation
- Missing values
- Exact duplicates
- Potentially duplicated timestamps
- Temporal ordering
- Date range and timezone information
- Irregular sampling intervals
- Potential outliers
- Invalid or suspicious values
- High-correlation predictors
- Redundant or highly dependent features
- Potential target leakage or future-information leakage

Determine whether `date`, `timestamp`, `hour`, `day_of_week`, and other time-related features are mutually consistent.

Do not assume that `timestamp` is a Unix timestamp. Inspect its actual meaning first.

Inspect whether features such as temperature and academic-semester indicators would be available at the intended prediction time.

Define the intended prediction task precisely: predicting gym occupancy from information realistically available at prediction time.

Avoid using future occupancy measurements, future rolling statistics, or target-derived features.

Produce:

- Dataset audit report
- Feature dictionary
- Target distribution chart
- Missing-value summary
- Correlation matrix/heatmap
- Temporal coverage analysis
- Data-quality and leakage-risk summary

Record all findings before proceeding to model experiments.

## 4. Train/Validation/Test protocol

Because this dataset contains observations over time, evaluate its temporal structure before deciding how to split it.

Our proposed primary strategy is chronological splitting:

- Approximately 70% Train
- Approximately 15% Validation
- Approximately 15% Test

Sort by verified observation datetime.

Earlier observations must not be evaluated using models fitted on later observations.

Use deterministic boundaries and document exact dates and sample counts.

Investigate whether an embargo/gap is needed between partitions due to sampling frequency and temporal dependence.

For hyperparameter tuning, use expanding-window or otherwise appropriate time-series cross-validation within Train.

Do not blindly reuse the group-aware classification CV strategy from the phishing dataset.

Once established, freeze and save regression split and CV assignments.

The Test partition must remain untouched until the final evaluation stage.

Do not select preprocessing, features, or hyperparameters using Test information.

## 5. Leakage-safe preprocessing and feature engineering

Create a regression-specific preprocessing pipeline using scikit-learn Pipeline and ColumnTransformer.

For numerical features:

- Impute missing values if necessary
- Apply StandardScaler where appropriate
- Fit learned transformations only on training data and separately inside each training CV fold

For categorical features:

- Use suitable encoding
- Handle unknown categories safely

For temporal features:

- Consider hour-of-day, day-of-week, month, holiday/weekend flags, and semester indicators
- Consider cyclical encoding (sin/cos) for periodic variables if justified
- Preserve correct chronological semantics
- Avoid redundant time features when necessary, but do not remove predictors solely because they appear correlated

Use deterministic, reproducible transformations.

Create controlled feature representations for linear and nonlinear models when appropriate.

Document exactly which features are supplied to each model.

Do not implement target encoding or target-derived features that expose validation information.

## 6. Models — Q3(b)

Train and compare the required models:

1. DummyRegressor(strategy="mean")
2. Ordinary Least Squares — LinearRegression
3. Ridge Regression
4. Lasso Regression
5. DecisionTreeRegressor
6. RandomForestRegressor (optional additional nonlinear comparison, recommended if computationally feasible)

All models must use the same frozen regression data partitions and an appropriate consistent evaluation scheme.

Use suitable preprocessing per model family.

Do not assume scaling is equally important for tree-based models and linear models.

Include the dummy model as a meaningful baseline.

## 7. Hyperparameter tuning — Q3(d)

Perform cross-validation using training data only.

### Ridge

Suggested alpha grid:

[0.001, 0.01, 0.1, 1, 10, 100, 1000]

### Lasso

Suggested alpha grid:

[0.0001, 0.001, 0.01, 0.1, 1, 10, 100]

Use a suitable convergence tolerance and maximum iteration count.

Document warnings and convergence behavior.

### Decision Tree

Tune:

- max_depth
- min_samples_leaf
- At least one additional meaningful complexity parameter if appropriate

### Random Forest

If included, tune a compact grid for:

- n_estimators
- max_depth
- min_samples_leaf

Do not create unnecessarily huge search spaces.

Use one predefined primary selection metric, preferably MAE, with RMSE and R² as secondary metrics.

Keep hyperparameter selection consistent and record each tested configuration.

Do not modify grids after observing Validation results.

## 8. Underfitting and overfitting — Q3(c)

Investigate model complexity systematically.

At minimum, perform a controlled experiment by varying Decision Tree maximum depth.

Calculate both:

- Training error
- Cross-validation error

Generate a learning/complexity curve showing how performance changes with model complexity.

Optionally investigate polynomial feature degree if computationally reasonable.

Keep polynomial preprocessing inside the training-fold pipelines.

Save the actual values used for every plot.

Provide factual measurements of train–CV gaps.

Do not automatically conclude that all train–CV gaps are caused by overfitting. Preserve sufficient evidence for the student's independent bias–variance interpretation.

## 9. Regularization analysis

Compare OLS, Ridge, and Lasso.

Generate:

- Ridge alpha versus CV performance
- Lasso alpha versus CV performance
- Coefficient magnitudes across alpha values
- Number of nonzero coefficients for Lasso
- Summary of correlated predictors
- Coefficient comparison table

Remember that coefficients must be compared on compatible feature scales.

Record how Ridge and Lasso behave as regularization strength increases.

Do not generate the scientific interpretation of why coefficients shrink or why sparsity occurs. Save technical evidence for the student's own discussion.

## 10. Regression metrics — Q3(e)

For each finalized model, calculate:

- MAE
- RMSE
- R²

Provide both:

- Training CV mean and standard deviation
- Independent Validation results

Use consistent units:

- MAE: people
- RMSE: people
- R²: dimensionless

Report actual numerical results without rounding away important differences.

Keep CV and Validation results in clearly separate columns.

Do not use classification metrics such as Accuracy, Precision, Recall, or F1 for the regression task.

## 11. Prediction and residual analysis

Generate for the finalized models:

- Actual versus predicted scatter plots
- Residual versus predicted plots
- Residual distribution plots
- Model comparison bar charts
- Model complexity curves
- Regularization curves

Use residual definition:

`residual = actual - predicted`

Analyze at least five actual large absolute residuals from the Validation partition.

Export for each case:

- Original row ID
- Observation date/time
- Actual number of people
- Predicted number of people
- Signed residual
- Absolute residual
- Relevant feature values

Prefer different time periods and independent cases where possible.

Identify factual patterns such as whether errors cluster around certain hours or occupancy levels.

Do not invent explanations or write the student's scientific interpretation.

Do not silently clip negative regression predictions; if clipping is evaluated, treat it as a separate documented intervention.

## 12. Output organization

Create:

`results/06_gym_regression/`

Suggested structure:

- audit/
- splits/
- preprocessing/
- tuning/
- validation/
- regularization/
- complexity/
- residual_analysis/
- figures/
- models/
- configs/

Generate machine-readable artifacts including:

- dataset_audit.md
- feature_dictionary.md
- regression_split_manifest.csv
- regression_split_config.json
- cv_fold_summary.csv
- regression_search_spaces.json
- regression_cv_results.csv
- regression_model_comparison.csv
- regression_validation_metrics.csv
- selected_regression_hyperparameters.json
- ridge_lasso_coefficient_analysis.csv
- complexity_curve_data.csv
- large_validation_residuals.csv
- phase6_technical_summary.md
- q3_requirements_checklist.md

Use publication-quality plots with clear labels and units.

Save graphs as 300-dpi PNG and vector PDF where practical.

Ensure all figures and tables can later be included in the LaTeX report.

Maintain the existing project reporting and provenance conventions.

## 13. Reproducibility

Create a Phase 6 entry point consistent with the existing project, for example:

`python -m src.run_phase6`

The implementation must be modular and reusable.

Record:

- Dataset origin and SHA-256
- Exact split boundaries
- CV strategy
- Preprocessing
- Hyperparameter grids
- Random seeds
- Package versions
- Hardware/software environment
- Training and inference times
- Final selected configurations

Update:

- README.md
- docs/experimental_decisions.md
- docs/llm_usage_log.md

Save this prompt in:

`docs/prompts/phase6_prompt.md`

Do not overwrite previous-phase artifacts.

## 14. Automated testing

Add tests for:

1. Dataset integrity
2. Correct target identification
3. Valid chronological ordering
4. No future observations in training folds
5. No shared row IDs across partitions
6. No Test access during development
7. Training-only imputation and scaling
8. Correct categorical and temporal transformations
9. Deterministic CV and model selection
10. Correct MAE, RMSE, and R² computation
11. Correct coefficient extraction
12. Correct residual calculations
13. Preservation of raw data
14. Preservation of Phase 1–5 files
15. Reproducible figures and exported results

Run the complete test suite, including the existing tests.

Execute the entire required regression experiment pipeline rather than only writing code.

If the dataset has important quality problems, record them transparently.

If an experiment is computationally expensive, use a justified, reproducible adjustment rather than omitting mandatory models.

## 15. Scope restrictions

Do not:

- Modify the original Gym CSV
- Alter the phishing classification dataset
- Alter Phase 1–5 splits or results
- Access regression Test labels for development or tuning
- Reopen Question 2 or Question 4 experiments
- Start Question 5
- Perform final Test evaluation
- Write the academic report's scientific interpretations
- Fabricate results
- Silently remove outliers or duplicates
- Use a random split merely because it produces higher scores

This phase must produce the technical evidence needed for Question 3(a–e).

## 16. Final response in Turkish

After completing Phase 6, provide a clear technical summary.

**A. Dataset audit**

- Actual size, columns, target statistics
- Missing values, duplicates, outliers
- Temporal structure and data-quality concerns
- Whether the target satisfies the assignment's continuous-response wording

**B. Splitting protocol**

- Actual Train/Validation/Test counts
- Exact chronological boundaries
- CV method and leakage checks

**C. Model comparison**

Present a table including:

- Model
- Best hyperparameters
- CV MAE ± std
- CV RMSE
- CV R²
- Validation MAE
- Validation RMSE
- Validation R²

**D. Regularization**

- Ridge and Lasso selected alpha values
- Coefficient magnitudes and sparsity results
- Generated supporting tables

**E. Underfitting/overfitting**

- Observed train/CV performance by model complexity
- Saved learning/complexity figures

**F. Residual analysis**

- At least five actual large Validation residuals
- Relevant input characteristics
- Paths to complete analysis

**G. Reporting assets**

- Generated figures
- Generated CSV/JSON files
- LaTeX-compatible outputs

**H. Technical verification**

- Test count
- Reproducibility commands
- Dataset and split integrity
- Confirmation that Phase 1–5 artifacts are unchanged
- Confirmation that the Test partition was not evaluated

**I. Open decisions**

List any issues requiring student review before moving to Question 5.

Do not generate the student's scientific interpretations.

Do not start the next phase automatically.

Start by inspecting the dataset and completing its audit, establish and freeze the leakage-safe temporal protocol, then implement the required regression experiments and verify all outputs.
