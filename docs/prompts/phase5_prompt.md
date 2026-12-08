# Phase 5 prompt — Question 4 (verbatim, 2026-12-03)

# PHASE 5 — Question 4: Decision Trees, Bagging and Boosting

We are continuing the existing CENG463 Take-Home Midterm project. Phases 1–4 have been completed. Your task is to implement, execute, test, and document Phase 5, corresponding to Question 4 of the assignment.

**First inspect the existing project, the original assignment PDF, all relevant source code, configurations, frozen data splits, experiment decisions, and Phase 4 outputs. Do not assume paths or interfaces without inspecting them.**

Do not start modifying the project until you understand its existing architecture.

## 1. Non-negotiable requirements

- Preserve all Phase 1–4 artifacts, frozen partitions, original data, and previous results.
- Use the existing 7,731-row Train partition and frozen 5-fold StratifiedGroupKFold assignments.
- Use the existing 1,660-row Validation partition only for the planned final validation comparisons.
- Never access the Test partition or its labels.
- Preserve group separation and prevent preprocessing leakage.
- Use `random_state=42` where applicable.
- All hyperparameter choices must be made using training CV, not validation performance.
- Record experimental configurations and selection rules before executing the corresponding experiments.
- Use the existing preprocessing infrastructure and feature schema. Fit transformations only on each training fold.
- Preserve the original categorical meaning of features; do not treat arbitrary category codes as continuous measurements.
- Keep all experiments reproducible, with saved numerical outputs and figures.
- Do not fabricate results or generate scientific interpretations for the student's report. Generate factual technical summaries, metrics, and evidence for independent student analysis.
- Follow the assignment's LLM usage restrictions and update the usage log.

## 2. Models — Q4(a)

Implement and compare:

1. DecisionTreeClassifier
2. RandomForestClassifier
3. AdaBoostClassifier
4. GradientBoostingClassifier
5. The strongest non-tree reference model from Phase 4: k-NN, selected according to the previously frozen training-CV Macro-F1 rule.

Reuse the finalized k-NN configuration from Phase 4 without retuning it.

For every model, report at least:

- Cross-validation Macro-F1: mean and standard deviation
- Cross-validation Accuracy: mean and standard deviation
- Training Macro-F1 and Accuracy
- Held-out Validation Macro-F1 and Accuracy
- Phishing precision, recall, and F1
- Confusion matrix
- ROC-AUC and Average Precision where supported
- Training time and inference time

Positive class: `Result = -1` (Phishing).

Maintain consistent class ordering and metric definitions.

## 3. Decision Tree experiments — Q4(b)

Compare:

- `criterion`: gini vs entropy (optionally log_loss)
- `max_depth`
- `min_samples_leaf`
- An additional complexity parameter such as `min_samples_split` or `ccp_alpha`

Design a manageable, meaningful tuning grid.

Generate:

- Hyperparameter comparison table
- Training versus CV performance by depth
- Overfitting/generalization gap data
- Visualization of a small interpretable Decision Tree
- At least three actual decision paths, including the feature conditions and predicted classes

Save the raw decision paths and supporting information so the student can independently interpret them.

## 4. Random Forest experiments — Q4(c)

Study:

- `n_estimators`
- `max_depth`
- `max_features`

Use a controlled grid with reasonable computational cost.

Generate:

- Training and CV performance comparisons
- Number-of-trees versus performance plot
- Tree-depth versus performance plot
- Maximum-features comparison
- Generalization-gap data
- Reproducible evidence relevant to tree diversity and correlation, where computationally practical

Do not make unsupported causal claims from observational comparisons.

## 5. Boosting experiments — Q4(d)

For both AdaBoost and Gradient Boosting, study:

- `n_estimators`
- `learning_rate`

Use compatible scikit-learn APIs for the installed version.

Generate:

- Hyperparameter search results
- Ensemble complexity versus CV Macro-F1
- Ensemble complexity versus CV Accuracy
- Training versus CV performance
- Training and inference costs

Preserve evidence needed to compare independently trained bagged trees against sequential boosting methods.

## 6. Feature importance — Q4(e)

For the finalized tree-based candidates:

- Extract built-in feature importance where available.
- Compute permutation importance on the held-out Validation partition.
- Compare built-in importance with permutation importance.
- Save rankings and figures.

Important:

- Handle the one-hot encoded representation carefully.
- Prefer reporting importance at the original 30-feature level where feasible.
- If transformed-column importance is also provided, label it separately.
- Document the exact permutation procedure, scoring metric, random seed, and number of repeats.
- Do not use validation feature importance to retune models.

Provide factual evidence for investigating at least two potentially misleading importance patterns, without writing the student's scientific interpretation.

## 7. Model selection and validation

For each model family:

1. Perform hyperparameter tuning using frozen Train CV folds.
2. Select the winning configuration according to the previously established Macro-F1 rule.
3. Refit the selected configuration on the entire Train partition.
4. Evaluate it on the independent Validation partition.
5. Save predictions, probabilities where available, confusion matrices, and metrics.

Never choose a different configuration simply because it performs better on Validation.

Keep CV and Validation results clearly separated in every output.

Include Accuracy and Macro-F1 together in all main comparison tables and plots.

## 8. Outputs and reporting integration

Create an organized directory under `results/05_trees_and_ensembles/`, following existing project conventions.

Save:

- Experiment configurations
- Complete tuning results
- Fold-level CV metrics
- Selected hyperparameters
- Training/Validation comparison tables
- Confusion matrices
- Complexity and learning curves
- Decision Tree visualization and paths
- Built-in and permutation feature importance
- Timing benchmarks
- Figure captions describing what is plotted, without scientific conclusions
- Machine-readable provenance and reproducibility metadata
- Q4(a–e) requirements checklist

Save figures as publication-ready PNG (300 dpi) and PDF when appropriate, with readable labels and no clipping.

Maintain the existing report integration workflow, but do not write the student's scientific discussion.

## 9. Testing and safeguards

Add automated tests covering:

- Frozen split integrity
- Group-aware CV separation
- No Test access
- No preprocessing leakage
- Deterministic outputs where expected
- Correct metric definitions and positive-class handling
- Reproducible model selection
- Correct feature importance mapping
- Preservation of previous phase artifacts

Run the complete test suite.

Check that Phase 1–4 files and frozen datasets have not been modified.

Do not silently change previous experimental decisions. If a technical issue requires a methodological change, document it and ask for approval before proceeding.

## 10. Final response

After completion, provide a concise Turkish technical summary containing:

A. Models and hyperparameter grids actually evaluated.

B. A comparison table with CV Macro-F1, CV Accuracy, Validation Macro-F1, Validation Accuracy, training time, and inference time.

C. Best configuration for each model family.

D. Main factual results from Decision Tree, Random Forest, AdaBoost, and Gradient Boosting experiments.

E. Generated figures and evidence files.

F. Test results and reproducibility commands.

G. Unexpected findings, limitations, and unresolved decisions requiring student review.

H. Confirmation that Test data was never accessed and Phase 1–4 artifacts remain unchanged.

Stop after Phase 5. Do not start Phase 6 or perform final Test evaluation.

Do not invent any metric or result. Report only measurements actually obtained from executed experiments.
