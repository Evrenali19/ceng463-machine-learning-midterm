# Phase 4 prompt — Question 2 (verbatim, 2026-12-02)

We are continuing our CENG463 Machine Learning Take-Home Midterm project.

**TASK: PHASE 4 — Question 2: Classification Algorithms, Hyperparameter Tuning, Evaluation, and Error Analysis.**

Phases 1–3 have been completed successfully, including the additional Q1(d) target-leakage demonstration. The project currently has 195 passing automated tests.

Your task is to implement, execute, validate, and document all technical experiments required for Question 2(a–e).

Do not begin Questions 3, 4, or 5.

## 1. Review the assignment and existing project

Before implementing anything, inspect:

- The original CENG463 take-home midterm PDF, if accessible
- README.md
- docs/experimental_decisions.md
- docs/dataset_feature_dictionary.md
- Existing preprocessing factories
- Existing model evaluation utilities
- Frozen split manifests and CV assignments
- Results and code from Phases 1–3
- Test suite and package versions

Do not recreate components that already exist.

Preserve all previous results and artifacts.

Follow the existing project conventions and avoid unnecessary complexity.

## 2. Dataset and evaluation protocol

Dataset: UCI Phishing Websites.

- 11,055 observations
- 30 original categorical features
- `Result = -1`: Phishing
- `Result = 1`: Legitimate
- Positive class: -1
- Training: 7,731
- Validation: 1,660
- Test: 1,664

Use the frozen primary split and the existing five-fold StratifiedGroupKFold assignments.

**Do not recreate or modify the split.**

All hyperparameter tuning must be performed using the training partition and its frozen CV folds.

Validation data may be used only after candidate configurations have been selected using training CV. Do not repeatedly tune configurations based on validation outcomes.

The test partition must remain completely inaccessible during this phase.

All identical feature-vector groups must remain together in their assigned partitions/folds.

Never include row IDs, group IDs, target values, split labels, or CV fold metadata as predictive features.

Do not import the deliberately invalid leakage pipelines from Phase 3.

## 3. Models to implement — Q2(a)

Train and evaluate these four required model families.

### Model A: DummyClassifier

Use the majority-class baseline:

`DummyClassifier(strategy="most_frequent")`

No hyperparameter tuning is required.

Evaluate using the same protocol as the other models.

### Model B: LogisticRegression

Use the existing valid one-hot preprocessing pipeline.

Suggested hyperparameter search:

- C: [0.01, 0.1, 1.0, 10.0]
- class_weight: [None, "balanced"]

Use a suitable solver, document convergence settings, and handle convergence warnings transparently.

Do not silently suppress failures.

### Model C: Naive Bayes

Evaluate appropriate variants for the feature representation.

At minimum, consider:

- BernoulliNB using one-hot encoded binary indicators
- CategoricalNB using safe nonnegative ordinal category indices

Suggested smoothing values:

- alpha: [0.01, 0.1, 1.0, 10.0]

Treat the NB variant/representation as a documented second comparison dimension.

Reuse the existing Phase 3 CategoricalNB preprocessing safeguards.

Ensure negative raw category codes are never passed directly to CategoricalNB.

If MultinomialNB is also appropriate for the nonnegative representation, it may be evaluated as an additional option, but keep the search manageable.

Clearly distinguish which preprocessing pipeline belongs to each Naive Bayes variant.

### Model D: KNeighborsClassifier

Use the existing compatible preprocessing architecture.

Suggested search dimensions:

- n_neighbors: [3, 5, 11, 21]
- weights: ["uniform", "distance"]
- metric: ["euclidean", "manhattan"] if computationally feasible

Treat the distance metric as an additional controlled comparison.

Note that Hamming-like distance on one-hot indicators is not identical to counting mismatches in original categorical features. Document the representation used.

Avoid unnecessarily expensive hyperparameter searches.

### Important

These grids are starting recommendations. Adjust them only for documented technical reasons, preferably before evaluating results.

Record every tested parameter combination.

Do not omit any mandatory model.

Do not train an MLP in this phase.

## 4. Hyperparameter tuning — Q2(b)

Use exactly the existing five frozen group-aware CV folds for every candidate.

Primary model-selection metric:

**Macro-F1**

Secondary metrics:

- Accuracy
- Phishing Recall
- Phishing Precision
- Per-class F1
- ROC-AUC
- PR-AUC / Average Precision, clearly distinguished where necessary

Select the best configuration within each model family using mean CV Macro-F1.

Use a deterministic, documented tie-breaking rule decided before examining results.

Do not choose the best model based on test performance.

For each configuration, record:

- Model family
- Preprocessing representation
- Hyperparameter values
- Fold number
- Fold metrics
- Mean and standard deviation
- Fit time
- Prediction time
- Warnings or failures

Keep fold-level information, not just averages.

If a configuration fails, record why. Do not silently discard it.

## 5. Finalized Q2 candidates and validation evaluation

After tuning:

1. Select one configuration per required model family using training CV.
2. Freeze the selected hyperparameters.
3. Refit each selected complete pipeline on the full training partition.
4. Evaluate each finalized model on the frozen validation partition.
5. Save prediction outputs and class probabilities.
6. Preserve the trained pipelines for later reuse in Questions 4 and 5.

Do not merge training and validation yet.

Do not inspect or evaluate the test set.

Save selected hyperparameters and model-selection provenance in machine-readable form.

Identify the strongest non-tree classifier based on the predefined CV selection criterion. This model will later serve as a reference in Question 4.

## 6. Metrics and confusion matrices — Q2(c)

Report for every model:

- Accuracy
- Macro-F1
- Per-class Precision
- Per-class Recall
- Per-class F1
- Support for each class
- Confusion matrix
- ROC-AUC
- PR-AUC when score/probability output is available

For probability-based metrics, explicitly select the probability column corresponding to class `-1` using `estimator.classes_`.

Never rely on an assumed positive-class column ordering.

For ROC/PR evaluation, explicitly binarize ground truth as:

`is_phishing = (y_true == -1)`

Differentiate average precision from trapezoidal PR-AUC if reporting both.

Use unambiguous class names:

- Phishing (-1)
- Legitimate (1)

For confusion matrices, label true and predicted axes clearly.

Save actual class-level counts and metrics.

## 7. Controlled class imbalance experiment — Q2(d)

The dataset has moderate class proportions rather than extreme imbalance.

Nevertheless, Q2(d) requires at least one controlled intervention.

Implement a class-weighting comparison using LogisticRegression:

- Condition A: class_weight=None
- Condition B: class_weight="balanced"

Hold other model settings fixed within this controlled comparison.

Use the existing training CV folds.

Compare:

- Accuracy
- Macro-F1
- Phishing Precision
- Phishing Recall
- Phishing F1
- Legitimate-class metrics
- Confusion matrices where appropriate

Do not assume weighting must improve performance.

Also record class prevalence and per-class error rates.

Keep this intervention separate from the full hyperparameter search so its effect can be inspected clearly.

If a controlled preprocessing or resampling intervention is considered instead, it must occur exclusively within the training folds and be explicitly justified.

## 8. Error analysis — Q2(e)

Using a finalized candidate chosen based on training CV, analyze validation predictions.

Identify at least 10 misclassified validation observations.

Prefer distinct feature-vector groups where possible to avoid examining duplicate cases as if they were independent patterns.

For each selected example, export:

- Original validation row identifier
- Feature-vector group ID as metadata
- True class
- Predicted class
- Probability assigned to Phishing
- Probability assigned to the true class, when available
- Error type: missed phishing or false phishing alarm
- Original feature values
- Decoded feature descriptions where supported by the documented mappings

Flag ambiguous feature-code meanings instead of inventing explanations.

Also provide data-driven summaries that could help the student investigate patterns, such as:

- Most frequent feature values among errors
- Error counts by class
- Conflicting-label group membership
- Confidence distribution among mistakes
- Comparison with correct validation predictions

Do not automatically claim causes for individual errors.

Do not write scientific interpretation, explanations of failure mechanisms, or proposed improvements for the academic report. These are for the student to develop using the outputs.

If fewer than 10 errors exist, report the actual number instead of inventing cases.

## 9. Decision threshold investigation

The assignment's Question 2 objective also mentions decision thresholds.

For a suitable probabilistic candidate, provide a small controlled threshold analysis showing the effect on Phishing Precision and Recall.

Use training-only out-of-fold predictions for any threshold selection.

Preserve the default decision threshold as the main baseline.

Do not select thresholds by repeatedly optimizing validation performance.

Report the candidate thresholds, actual resulting metrics, and selection policy transparently.

Keep this analysis separate from primary model-family comparisons.

## 10. Reporting-ready figures

The final academic report requires saved, correctly labeled tables and figures.

Generate publication-quality visualizations suitable for LaTeX inclusion.

Required Phase 4 figures:

1. Model comparison: Macro-F1 and Accuracy
2. Confusion matrices for all finalized Q2 models
3. ROC curves
4. Precision–Recall curves
5. Hyperparameter tuning performance plots
6. Class-weighting intervention comparison
7. Per-class Precision/Recall/F1 comparison

Use readable titles, axis labels, legends, and class names.

Export high-resolution PNG files and vector PDF files wherever practical.

Never invent values to make charts look better.

Figures must be generated programmatically from saved experimental results.

Provide concise factual captions or caption metadata without writing scientific interpretations.

## 11. Artifacts and directory structure

Create:

`results/04_classification/`

Organize artifacts into sensible subdirectories such as:

- tuning/
- validation/
- error_analysis/
- imbalance/
- figures/
- models/
- configs/

Expected machine-readable outputs include:

- model_search_spaces.json
- cv_all_candidates.csv
- cv_model_summary.csv
- selected_hyperparameters.json
- validation_model_metrics.csv
- validation_class_metrics.csv
- confusion_matrices.csv or JSON
- validation_predictions.csv
- imbalance_experiment.csv
- misclassified_validation_examples.csv
- error_characteristics.csv
- threshold_analysis.csv
- computational_cost.csv
- q2_requirements_checklist.md
- phase4_technical_summary.md

You may adjust filenames to maintain project consistency.

Do not produce redundant duplicates of previous-phase files.

Save a reproducible record of all hyperparameters, seeds, data partitions, software versions, and model configurations.

Generated files should be directly usable when we later assemble the LaTeX report.

## 12. Reproducibility and integration

Implement a Phase 4 entry point consistent with previous phases, for example:

`python -m src.run_phase4`

Reuse existing data loaders, preprocessing factories, frozen fold assignments, and evaluation utilities.

Do not implement a disconnected standalone notebook that duplicates existing infrastructure.

Document:

- Exact reproduction commands
- Python/package versions
- Training/inference environment
- Total runtime
- Model search spaces
- Best configurations
- Saved artifact paths

Update:

- README.md
- docs/experimental_decisions.md
- docs/llm_usage_log.md

Save this prompt under:

`docs/prompts/phase4_prompt.md`

Do not write or generate the scientific interpretation of the academic report.

## 13. Tests and integrity checks

Add tests for:

1. Correct frozen split reuse
2. Identical five CV folds across model families
3. No test-set access
4. No target-derived predictor leakage
5. Correct positive-class probability extraction
6. Correct class-wise Precision/Recall/F1
7. Correct confusion-matrix label ordering
8. Correct ROC-AUC and PR-AUC computation
9. Training-fold-only preprocessing
10. Compatibility of each Naive Bayes variant with its representation
11. Correct hyperparameter selection
12. Reproducible tuning
13. Imbalance intervention isolation
14. Correct association of error-analysis rows with validation records
15. No modification of previous-phase artifacts
16. No import or use of invalid Phase 3 demonstration code

Run the complete previous and new test suite.

Actually execute all required model experiments.

If any experiment fails or is prohibitively expensive, record the problem transparently and use a documented, consistent computational adjustment.

Do not fabricate results.

## 14. Scope restrictions

DO NOT:

- Modify the original dataset
- Change the frozen split
- Remove duplicate or conflicting-label records
- Drop original predictive features based on global exploratory analysis
- Run or tune Decision Tree/Random Forest/AdaBoost/Gradient Boosting as Question 4 experiments
- Start Question 3 regression
- Start Question 5 robustness/model selection
- Train optional Neural Networks
- Reuse the invalid target-leakage feature
- Use test data for tuning or model comparison
- Write the academic report's scientific interpretation

The purpose of this phase is to complete Question 2's technical experiments.

## 15. Final response in Turkish

When implementation and execution are complete, provide a structured but readable summary.

Include:

**A. Training overview**
- Models trained
- Exact CV protocol
- Number of tested hyperparameter combinations
- Preprocessing variants

**B. Cross-validation**
- Best configuration per model
- Mean and standard deviation of Macro-F1 and Accuracy
- Best non-tree classifier according to the predefined selection metric

**C. Validation results**
- Model comparison table
- Per-class Precision/Recall/F1
- ROC-AUC and PR-AUC
- Confusion matrices
- Most important measured differences

**D. Class imbalance**
- Actual result of the class-weight intervention
- Class-wise error comparisons

**E. Error analysis**
- At least 10 actual misclassified validation examples
- Factual patterns observed in the feature values
- Paths to complete error-analysis tables

**F. Report artifacts**
- Saved tables
- Saved figures
- Figure formats and locations

**G. Technical verification**
- Test results
- Runtime
- Reproduction commands
- Confirmation of dataset/split integrity and zero test access

**H. Open decisions**
- Any concerns before Question 4
- Any remaining scientific interpretations the student must independently write

Do not begin Phase 5 or any subsequent phase automatically.

We will review all findings before continuing.

Start by inspecting the existing project and assignment, then complete and verify Phase 4.
