# Phase 2 prompt given to Claude Code (verbatim)

Session date: 2026-12-02. Tool: Claude Code (model: Claude Opus 5.5). The text below is the
complete instruction the student gave for Phase 2, kept here for the LLM-usage disclosure.

---

We are continuing our CENG463 Machine Learning Take-Home Midterm project.

**Your task is Phase 2: Experimental Protocol, Duplicate-Aware Data Splitting, and Validation Design.**

Phase 1 is already completed, with 71 passing tests. Read and reuse the existing architecture, code, documentation, and audit artifacts. Do not recreate Phase 1 or overwrite its outputs unnecessarily.

We are building a rigorous, reproducible ML project, not simply maximizing accuracy.

## 1. Review the existing project

Before making changes, inspect:

- `README.md`
- `docs/dataset_feature_dictionary.md`
- `docs/experimental_decisions.md`
- `results/01_dataset_audit/`
- `data/processed/phishing_websites.csv`
- Existing data loaders, tests, and project structure

Understand how Phase 1 handled feature definitions, duplicated records, conflicting labels, and data integrity.

Use the existing `.venv` and dependencies wherever possible.

## 2. Dataset facts and important decisions

The dataset contains:

- 11,055 observations
- 30 features
- Binary target: `Result`
- 6,157 records with `Result = 1`
- 4,898 records with `Result = -1`
- 5,206 exact duplicate rows
- 5,849 unique complete rows
- 64 feature vectors associated with conflicting labels, involving 357 rows
- No documented missing values

The intended class interpretation is:

- `Result = -1`: Phishing
- `Result = 1`: Legitimate

This mapping was supplied after a separate documentation review. Record its provenance accurately and distinguish user-provided information from independently verified source documentation.

**Important decisions:**

1. Preserve all 11,055 original records.
2. Do not automatically delete duplicates.
3. Do not delete or resolve conflicting labels.
4. Do not drop features.
5. Keep original feature and target values unchanged.
6. Use identical feature vectors to construct groups for leakage-safe splitting.
7. Keep all records sharing the same 30-dimensional feature vector in the same partition, even if their target labels disagree.

Note that matching feature vectors do not necessarily represent the same real-world website. We are implementing feature-vector-disjoint evaluation, not claiming website-identity-disjoint evaluation.

## 3. Analyze duplicate and conflicting-label groups

Create stable group identifiers based on the complete original 30-feature vector, excluding the target.

Requirements:

- Identical feature vectors must receive the same group ID.
- Group construction must be deterministic.
- Conflicting-label rows must remain in the same group.
- Group IDs must be metadata only, never predictive input features.
- Do not use the target to define group identity.

Generate descriptive statistics for:

- Number of unique feature-vector groups
- Group-size distribution
- Number of repeated groups
- Number of conflicting-label groups
- Class composition within conflicting groups
- Proportion of samples affected by duplicates
- Proportion of samples affected by conflicting labels

Avoid assuming these records are necessarily errors.

## 4. Compare splitting strategies

We need to satisfy Question 1's requirement to compare ordinary random sampling with stratified sampling, while designing a more rigorous primary evaluation protocol.

Implement and compare:

**Strategy A — Ordinary random split**

Use standard randomized sampling without stratification or group constraints.

**Strategy B — Stratified random split**

Preserve class proportions as closely as possible, without group constraints.

**Strategy C — Group-aware split (PRIMARY STRATEGY)**

Keep identical feature vectors together.

Attempt to preserve class proportions approximately without violating group separation.

Use an appropriate deterministic group-aware method. You may use `StratifiedGroupKFold`, `GroupShuffleSplit`, or a carefully justified implementation.

Do not claim group stratification is exact if it is only approximate.

For each strategy, calculate:

- Train, validation, and test sample counts
- Class counts and proportions in each partition
- Absolute class-proportion deviations from the original dataset
- Number of shared feature-vector groups between partitions
- Number and percentage of rows affected by cross-partition group overlap
- Relevant duplicate and conflicting-label statistics for each partition

Make the distinction clear between exact-row duplicates and duplicate feature vectors with different labels.

These comparisons are descriptive only. Do not train any predictive model.

## 5. Establish the primary split

Our proposed primary split is:

- Training: approximately 70%
- Validation: approximately 15%
- Test: approximately 15%

Use `random_state = 42`, unless there is a clearly documented technical reason to change it.

The group-aware strategy is our preferred choice.

Requirements:

- No feature-vector group may appear in more than one partition.
- No rows may be lost.
- Preserve original row identifiers.
- Preserve all target values.
- Record actual achieved partition sizes and class distributions.
- Clearly document deviations from the requested ratios.
- Do not silently change the partitioning method to obtain better class balance.

If achieving reasonable class balance proves difficult, report the issue and compare deterministic alternatives. Never sacrifice group separation simply to obtain exact ratios.

Freeze and save the chosen partition assignments so later phases reuse precisely the same split.

Save row-level split manifests and provenance information under an appropriate directory such as `data/splits/`.

Do not modify the original dataset or CSV.

## 6. Design cross-validation

We will perform hyperparameter tuning during Questions 2 and 4 and model comparison during Question 5.

Design a consistent validation protocol.

Preferred approach:

- Fixed group-aware train/validation/test partitions
- Five-fold group-aware cross-validation within the training partition for hyperparameter tuning
- Validation partition for diagnostics, error analysis, robustness testing, and model comparison
- Test partition reserved for final evaluation only

Use `StratifiedGroupKFold` for training CV if suitable.

Verify:

- No training/validation fold group overlap
- Every intended training row is covered properly
- Reasonable class balance across folds
- Deterministic fold assignments
- Compatibility with conflicting-label groups

Save or reproducibly reconstruct CV fold assignments.

Document how the protocol will remain consistent across Questions 1, 2, 4, and 5.

**Important: Do not evaluate model performance on the test set. Do not train any model during Phase 2.**

## 7. Prepare safeguards for future preprocessing

We are not implementing feature engineering or model preprocessing yet.

However, document and, where sensible, test safeguards ensuring:

- Imputation is fitted on training data only
- Scaling is fitted on training data only
- Encoding is fitted on training data only
- Feature selection is fitted on training data only
- Cross-validation transformations are fitted within each training fold
- Validation/test information cannot affect fitted preprocessing parameters

Do not mistake categorical codes such as `-1`, `0`, and `1` for continuous measurements without justification.

Do not use group IDs as model features.

Do not perform any feature selection based on the entire dataset.

## 8. Future Neural Network experiment

We are considering adding a small Scikit-learn `MLPClassifier` later as an additional experimental classifier.

This is optional and must not replace required algorithms.

Document it as a future possibility, but do not implement or train it.

Also note that no deterministic classifier, including an MLP, can assign different predictions to rows with identical feature vectors.

## 9. Generate reproducible outputs

Create an organized Phase 2 output directory, for example:

`results/02_experimental_protocol/`

Generate:

- `split_comparison.csv`
- `split_class_distributions.csv`
- `group_overlap_analysis.csv`
- `duplicate_group_summary.csv`
- `conflicting_label_group_summary.csv`
- `cv_fold_summary.csv`
- `experimental_protocol.md`
- `split_comparison.png`
- `class_proportion_comparison.png`
- `experimental_protocol_diagram.png`

Also save:

- Frozen train/validation/test row assignments
- Reproducible CV configuration or fold assignments
- JSON configuration describing methods, seeds, and split ratios

Use clear filenames and actual computed values.

For every figure and table, ensure it can be regenerated using a documented command.

Update:

- `README.md`
- `docs/experimental_decisions.md`
- `docs/llm_usage_log.md`

Preserve a copy of this prompt under `docs/prompts/`.

Only record factual results and technical methodology. Do not generate the scientific interpretation of the academic report.

## 10. Testing and validation

Implement automated tests for:

1. Deterministic group IDs
2. Identical feature vectors always receiving the same group ID
3. Conflicting-label groups remaining intact
4. No missing or duplicated row assignments
5. No shared groups across primary train/validation/test partitions
6. No shared groups between training CV folds
7. Preservation of all 11,055 records
8. Preservation of original feature and target values
9. Deterministic reruns
10. Valid class and partition counts
11. Correctly computed stratification deviations
12. No modification of Phase 1 source data

Run the full project test suite after implementation.

Do not assume success merely because code executes.

## 11. Scope restrictions

Do NOT:

- Train ML models
- Calculate model accuracy, F1, or other predictive metrics
- Perform feature engineering
- Fit preprocessing transformations
- Delete duplicates
- Resolve conflicting labels automatically
- Drop or select predictive features
- Start the controlled preprocessing leakage experiment from Question 1(d)
- Implement Questions 2–5
- Use test-set performance to guide decisions
- Write the academic report's scientific analysis

The purpose of Phase 2 is to establish a reliable and reusable experimental protocol.

## 12. Final response in Turkish

After completing the task, provide a clear, structured summary in Turkish that we can review together.

Include:

**A. Splitting strategies**

Compare ordinary random, stratified random, and group-aware splitting using actual results.

**B. Primary split**

Provide exact train/validation/test sizes, class distributions, and group counts.

**C. Duplicate handling**

Explain how duplicated feature vectors and conflicting labels were handled, and whether any information was discarded.

**D. Cross-validation**

Explain the chosen fold strategy and confirm that groups do not overlap.

**E. Leakage verification**

Clearly show the overlap statistics for each strategy and summarize the achieved safeguards.

**F. Technical implementation**

List created/updated files, reproducibility commands, and test results.

**G. Open decisions**

Identify any concerns that require our review before Phase 3.

Do not claim a group-aware strategy is perfect simply because its group overlap is zero.

Do not start Phase 3 automatically.

**Important:** We will discuss your findings and verify the experimental design before any model training begins.

Start by inspecting the existing Phase 1 outputs, then implement Phase 2 completely and run its validation checks.
