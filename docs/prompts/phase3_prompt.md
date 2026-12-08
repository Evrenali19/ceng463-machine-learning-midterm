# Phase 3 prompt (verbatim, 2026-12-02)

We are continuing our CENG463 Machine Learning Take-Home Midterm project.

**Your task is PHASE 3: Leakage-Safe Preprocessing, Controlled Data Leakage Demonstration, and Completion of Question 1.**

Phases 1 and 2 have been completed successfully. The project currently has 120 passing tests.

You must inspect and reuse the existing project architecture, dataset audit, frozen splitting protocol, configuration files, and experiment utilities.

**Do not proceed to Phase 4 or start the full classification model comparison.**

## 1. Project context and assignment requirements

We are using the original UCI Phishing Websites dataset.

Dataset:
- 11,055 records
- 30 categorical features
- Target: `Result`
- `-1` = Phishing (positive class)
- `1` = Legitimate
- No missing values in the original dataset
- Many repeated feature vectors and some conflicting-label groups

Phase 2 established a frozen, feature-vector-disjoint split:

- Training: 7,731 rows
- Validation: 1,660 rows
- Test: 1,664 rows
- Random seed: 42
- Five-fold StratifiedGroupKFold within training

The frozen split and CV assignments must be reused exactly.

The assignment's Question 1 requires:

**Q1(c):** Construct a leakage-safe preprocessing pipeline. Address numerical missingness/scaling, categorical encoding and unknown categories, and justify relevant transformations for model families.

**Q1(d):** Run a controlled comparison between a valid pipeline and a deliberately invalid procedure involving leakage. Report actual cross-validation or validation effects.

**Q1(e):** Provide the dataset audit table, experimental protocol diagram, and identify at least three ways an experiment can produce invalid results even when code executes successfully.

Read the assignment PDF if it is available locally. Do not assume additional requirements that have not been verified.

LLM assistance is restricted to coding, debugging, and environment setup. Generate technical artifacts, factual measurements and reproducibility documentation. Do not write the student's scientific interpretations or academic conclusions.

## 2. Inspect previous phases first

Review:

- `README.md`
- `docs/dataset_feature_dictionary.md`
- `docs/experimental_decisions.md`
- `results/01_dataset_audit/`
- `results/02_experimental_protocol/`
- `data/processed/phishing_websites.csv`
- `data/splits/`
- Existing source code, tests, and dependencies

Find the official interfaces for loading the dataset, retrieving partition assignments, and accessing CV folds.

Do not independently resplit the dataset.

Verify the original data hashes and frozen split provenance before beginning.

## 3. Design the preprocessing architecture

Build reusable, scikit-learn-compatible preprocessing components that we can use in Questions 2, 4, and 5.

The architecture should be simple, modular, and reusable.

### Categorical features

All 30 current phishing predictors are encoded categorical variables.

Values such as `-1`, `0`, and `1` must not automatically be treated as continuous measurements.

Implement an appropriate categorical pipeline with:

- Safe categorical imputation where relevant
- OneHotEncoder
- `handle_unknown="ignore"` or a justified equivalent
- Preservation of feature names when possible
- Compatibility with scikit-learn Pipeline and ColumnTransformer

Zero is a valid category in some dataset features, NOT a missing-value marker.

Do not silently transform it into NaN.

Do not assume the category order represents meaningful numerical distances.

### Numerical features

Our current dataset has no verified continuous numerical predictors.

Nevertheless, design the architecture so that future genuine numerical features can use:

- Training-only imputation, where applicable
- Training-only scaling, where appropriate

Do not artificially invent continuous features to justify scaling.

Explain factually why numerical scaling is not currently needed for the original 30 encoded categorical features.

### Model-family compatibility

Prepare or document preprocessing choices for:

- Logistic Regression
- KNN
- Naive Bayes
- Decision Tree
- Random Forest
- AdaBoost
- Gradient Boosting
- Optional future MLPClassifier

Important:

One-hot encoding is our proposed main representation, but do not force one identical representation on all models if a model requires or benefits from a different representation.

For Naive Bayes, distinguish MultinomialNB, BernoulliNB, and CategoricalNB requirements.

For CategoricalNB, do not pass negative raw category codes without correct nonnegative categorical encoding.

We are NOT training these full model families in Phase 3. We are preparing reliable preprocessing interfaces for later experiments.

## 4. Leakage-safe pipeline implementation

Implement reusable preprocessing factory functions.

Critical requirements:

- Fit every learned preprocessing transformation only on the corresponding training partition.
- During cross-validation, fit transformations independently inside each training fold.
- Do not fit any preprocessing on the validation or test partitions.
- Keep the original data unchanged.
- Do not use target information when fitting ordinary preprocessing steps.
- Never include `Result`, row IDs, group IDs, or CV fold IDs as predictors.
- Preserve the frozen partition assignments.
- Ensure sparse/dense outputs are compatible with the intended estimators.
- Avoid unnecessary densification and excessive memory usage.

Use scikit-learn Pipeline and ColumnTransformer where appropriate.

Provide useful unit tests for:

- Correct column selection
- Unknown-category behavior
- Preservation of valid zero categories
- No target or metadata leakage
- Deterministic transformations
- Correct fit/transform boundaries
- Correct output shapes
- Compatibility with future model families

Do not manually preprocess the entire dataset before model splitting.

## 5. Controlled leakage demonstration — Q1(d)

We now need our first actual model-based experiment.

It should demonstrate the effect of an invalid preprocessing procedure.

**Use only the TRAINING partition and its frozen five-fold cross-validation assignments.**

Do not use the frozen validation or test partitions for this demonstration.

### Fixed reference estimator

Use a simple LogisticRegression classifier with fixed, explicitly documented parameters.

This is a diagnostic estimator for Q1(d), NOT the final or tuned Logistic Regression experiment for Question 2.

Use fixed preprocessing and feature-selection settings in both conditions.

Do not optimize the estimator based on results.

### Experiment A — VALID pipeline

For every CV fold:

1. Obtain training-fold and held-out-fold rows from the frozen fold assignments.
2. Fit categorical encoding on the training fold only.
3. Fit a supervised feature selector on the training fold only.
4. Fit LogisticRegression on that fold's transformed training data.
5. Predict on the held-out fold using transformations learned exclusively from the training fold.
6. Record the actual evaluation metrics.

Use a predefined feature-selection method such as SelectKBest with chi-squared statistics on nonnegative one-hot encoded features.

Fix the number of selected encoded features before running the experiment.

Do not tune the number of selected features based on the leakage results.

### Experiment B — DELIBERATELY INVALID pipeline

Use the same model, same CV folds, and same feature-selection configuration.

The deliberate error is:

**Fit supervised feature selection using the entire training partition BEFORE dividing it into CV training/held-out folds.**

This exposes each CV held-out fold's labels to the feature-selection process and violates cross-validation isolation.

Then evaluate the classifier using those globally selected features across the same frozen CV folds.

Where possible, keep encoding schema and other modeling choices identical between the two conditions, so that the principal experimental difference is the supervised feature-selection leakage.

The invalid procedure must NEVER access the external validation or test set.

### Important experimental safeguards

- Clearly label this condition `DELIBERATELY INVALID — DATA LEAKAGE`.
- Keep invalid experiment code isolated from production preprocessing utilities.
- Do not let any later experiment accidentally import or reuse the invalid transformation.
- Compare exactly the same CV folds and row samples.
- Use the same model parameters, scoring definitions, and seed.
- Do not change the experimental setup after observing results to manufacture a larger performance difference.
- If the invalid method does not improve performance, report that result accurately. Leakage creates an invalid evaluation protocol; it does not guarantee higher measured performance in every finite experiment.

Calculate at least:

- Accuracy
- Macro-F1
- Per-fold results
- Mean and standard deviation across folds
- Difference between valid and invalid results
- Phishing-class Precision, Recall, and F1 where useful

Explicitly configure `pos_label=-1` for metrics requiring a positive-class designation.

Generate a clear comparison visualization with the invalid condition prominently labeled.

Save individual fold predictions and row IDs for reproducibility, but only for this internal training-CV experiment.

Do not evaluate the official held-out validation or test partitions.

## 6. Complete Question 1 evidence

Combine the findings of Phases 1, 2, and 3 into an organized technical evidence inventory.

Check that we have technical outputs supporting all of Q1(a–e):

**Q1(a): Dataset audit**

Reuse Phase 1 data-quality tables and feature documentation.

**Q1(b): Experimental design**

Reuse Phase 2 random, stratified, and group-aware splitting comparisons.

**Q1(c): Preprocessing**

Provide actual pipeline implementations, configuration, feature-category handling, and automated verification.

**Q1(d): Leakage demonstration**

Provide empirical valid-versus-invalid CV comparisons.

**Q1(e): Audit table, diagram, failure-mode evidence**

Reuse the existing dataset audit table and experimental protocol diagram where possible.

Check whether they contain all required information. If anything is missing, generate the necessary factual artifact.

Create a technical inventory of at least three concrete threats to evaluation validity, for example:

- Repeated feature vectors crossing train/test boundaries
- Feature selection fitted using CV validation labels
- Scaling or encoding improperly fitted outside training folds
- Test-set reuse for tuning
- Unknown categories handled inconsistently
- Potential target-related information in predictors

Distinguish confirmed failures from hypothetical risks.

Do not write final academic discussion paragraphs. The student will write the scientific interpretation using the generated evidence.

## 7. Output structure

Create:

`results/03_preprocessing_and_leakage/`

Expected outputs:

- `preprocessing_config.json`
- `feature_encoding_summary.csv`
- `preprocessing_validation.json`
- `leakage_cv_results.csv`
- `leakage_comparison_summary.csv`
- `leakage_comparison.png`
- `q1_requirements_checklist.md`
- `phase3_technical_summary.md`

Also generate an appropriate diagram or update the existing experimental protocol diagram if needed.

For all generated results:

- Include reproducible configuration details
- Use clear labels
- Store exact metrics from actual code execution
- Keep figures publication-ready
- Avoid fabricated interpretations
- Avoid redundant files when previous-phase artifacts can be reused

Update:

- `README.md`
- `docs/experimental_decisions.md`
- `docs/llm_usage_log.md`

Save this prompt in `docs/prompts/phase3_prompt.md`.

## 8. Reproducibility

Implement a single Phase 3 entry point, following the existing architecture.

For example:

`python -m src.preprocessing.run_phase3`

This is only a suggested path. Adapt it to existing project conventions.

The command must:

1. Validate dataset and frozen split provenance.
2. Build and verify preprocessing components.
3. Execute the controlled leakage demonstration.
4. Save all experiment results and figures.
5. Generate the Q1 evidence inventory.
6. Validate outputs.

Use deterministic seeds and record package versions.

Do not modify Phase 1 or Phase 2 results.

Do not regenerate the frozen split.

## 9. Tests

Add automated tests covering:

1. Reuse of the frozen partitions
2. Reuse of the correct five CV folds
3. No group overlap between CV training and held-out folds
4. No test-set access
5. No external validation-set access during the leakage experiment
6. Safe preprocessing fit boundaries
7. Correct unknown-category handling
8. Correct treatment of `0` as a category
9. Correct predictor-column isolation
10. Correct positive-class scoring
11. Valid and invalid experiment reproducibility
12. Clear separation of intentionally invalid code from reusable valid pipelines
13. Accurate result serialization
14. No modifications to the original data

Run the entire test suite, including all 120 previously passing tests.

Actually execute the Phase 3 pipeline. Do not merely generate untested code.

## 10. Scope restrictions

DO NOT:

- Modify or resplit the frozen train/validation/test partitions
- Delete duplicates or conflicting labels
- Drop features because of exploratory correlations
- Perform automatic feature engineering
- Train all Question 2 classifiers
- Perform full hyperparameter tuning
- Start Random Forest or boosting comparisons
- Train an MLP
- Start the regression task
- Run robustness experiments for Question 5
- Inspect held-out test labels or model performance
- Select a final classifier
- Write scientific interpretations for the academic report

The only predictive training permitted here is the fixed controlled diagnostic experiment required by Q1(d).

## 11. Final output in Turkish

Once Phase 3 is completed, provide a clear but informative summary for student review.

Organize it as:

**A. Preprocessing architecture**
- What was implemented?
- How are the 30 categorical features represented?
- How are unknown categories and missing values handled?
- What will be reused in later model experiments?

**B. Leakage demonstration**
- Which procedure was valid?
- Which procedure was deliberately invalid?
- Which information leaked and why?
- Actual per-fold and mean Accuracy/Macro-F1
- Observed difference (without inventing a causal interpretation)

**C. Question 1 completion**
- Checklist for Q1(a–e)
- Which outputs support each requirement?
- Which scientific discussion points must the student write independently?

**D. Reproducibility**
- New and updated files
- Execution commands
- Test count and results
- Confirmation that previous artifacts were preserved

**E. Open questions before Phase 4**
- Any preprocessing ambiguities
- Naive Bayes representation considerations
- Any technical risks relevant to subsequent model comparisons

Do not start Phase 4 automatically.

We will review the Phase 3 findings together before continuing.

Start by inspecting the completed Phase 1 and Phase 2 implementation, then implement and execute Phase 3 fully.
