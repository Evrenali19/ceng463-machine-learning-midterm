# Phase 3 extension prompt — second Q1(d) demonstration (verbatim, 2026-12-02)

We are continuing the CENG463 Machine Learning Take-Home Midterm project.

**Task: Extend Phase 3 with a second, controlled target-leakage demonstration for Question 1(d).**

Do NOT start Phase 4.

### 1. Context

Phases 1–3 are complete. All 176 tests pass.

The original Q1(d) experiment compared:

- VALID: One-hot encoding + SelectKBest(chi2, k=10) + LogisticRegression, with feature selection fitted separately inside each CV training fold.
- DELIBERATELY INVALID: Supervised feature selection fitted globally on the entire training partition before cross-validation.

Both approaches selected the same features and produced identical results:

- Mean Accuracy: 0.9176
- Mean Macro-F1: 0.9162
- Observed difference: 0

This experiment is valid as a demonstration of an invalid evaluation procedure, but the measured performance difference was zero.

**Preserve this original experiment completely. Do not change its configuration, predictions, outputs, or conclusions.**

We now want an additional, clearly identified experiment demonstrating direct target-derived feature leakage.

### 2. Read the existing implementation

Inspect:

- Frozen train/validation/test manifest
- Frozen five-fold CV assignments
- Existing preprocessing factories
- Existing Q1(d) experiment code
- Evaluation metrics
- Phase 3 outputs
- Experimental decisions log

Reuse the existing components rather than duplicating infrastructure.

### 3. New controlled experiment

Use ONLY the 7,731-row training partition and its existing five CV folds.

Use a fixed LogisticRegression configuration, preferably the same one as the original Q1(d) experiment.

Compare:

**Condition A — VALID BASELINE**

Use the original feature-only preprocessing and LogisticRegression pipeline.

No target-derived feature is included.

All learned transformations must be fitted only on the corresponding training fold.

**Condition B — DELIBERATELY INVALID: TARGET LEAKAGE**

Use the identical CV folds, ordinary predictors, preprocessing settings, estimator, and hyperparameters.

Additionally, introduce exactly one artificial predictor:

`leaked_target_is_phishing = (Result == -1).astype(int)`

This variable directly encodes the ground-truth class.

Construct it for both the training fold and the CV held-out fold using their actual labels.

This intentionally violates evaluation isolation because the predictor for a held-out example already contains its answer.

Treat this as an artificial educational demonstration, never as a deployable classifier.

Requirements:

- Do not add the artificial column to the original CSV.
- Do not modify the raw dataset or feature dictionary.
- Do not include the artificial column in any production preprocessing factory.
- Isolate the intentionally invalid implementation from normal modeling code.
- Ensure the only intentional change between conditions is the addition of the target-derived predictor.
- Use the exact same row IDs and CV folds.
- Do not tune anything based on the outcome.
- Do not promise or fabricate 100% accuracy; report actual results.
- Never access the official external validation or test sets.
- Clearly distinguish this direct label leakage experiment from the original global feature-selection leakage experiment.

The valid pipeline should not have access to held-out labels during fitting or preprocessing. Held-out labels are used for scoring only.

The invalid pipeline must explicitly document its forbidden use of held-out labels to create the artificial predictor.

### 4. Metrics and outputs

Compute actual five-fold results for both conditions:

- Accuracy
- Macro-F1
- Phishing Precision, Recall, and F1
- Confusion matrices
- Mean and standard deviation
- Differences between valid and invalid conditions

Save under:

`results/03_preprocessing_and_leakage/target_leakage_demo/`

Produce:

- Per-fold metrics CSV
- Summary comparison CSV
- Clear comparison figure
- Experiment configuration JSON
- Technical methodology documentation
- Reproducibility/provenance information

Create one concise comparison table presenting BOTH Q1(d) demonstrations:

1. Global supervised feature-selection leakage — observed difference zero.
2. Artificial target-derived feature leakage — actual measured difference.

Label every invalid condition prominently.

Explicitly record that the second demonstration was added after reviewing the first experiment's zero difference. Do not conceal this chronology.

### 5. Testing and safeguards

Add tests confirming:

- Frozen partitions and CV folds are unchanged.
- No external validation or test rows are used.
- The original Q1(d) experiment remains reproducible.
- Only the invalid condition receives the target-derived predictor.
- The valid condition uses labels only for training and scoring, never as predictors.
- The invalid feature truly encodes the label.
- The artificial feature cannot enter future Q2, Q4, or Q5 pipelines.
- No original data or previous artifacts are modified.
- All saved results reflect actual computations.

Run the new experiment and the full pytest suite.

### 6. Documentation

Update:

- Q1 requirements checklist
- Experimental decisions log
- LLM usage log
- README reproduction instructions

Save this prompt under `docs/prompts/`.

Do not generate the final academic report or scientific interpretation. The student will independently interpret the results and discuss their limitations.

### 7. Final response in Turkish

Provide a concise summary explaining:

1. What the original Q1(d) experiment demonstrated.
2. What the new invalid procedure did differently.
3. Actual valid versus invalid Accuracy and Macro-F1.
4. Whether the direct target leak changed predictions.
5. Exact result file locations.
6. Test results and reproducibility commands.
7. Confirmation that official validation/test data remained untouched.
8. Whether Q1(d) now has all required technical evidence.

Do not begin Phase 4.

Carry out the implementation, execute it, verify the results, and report only actual findings.
