<!-- Verbatim Phase 7B prompt (pasted by the student, 2026-12-05). -->

# PHASE 7B — FINAL MODEL FREEZE & ONE-TIME TEST EVALUATION

We are continuing the CENG463 Machine Learning Take-Home Midterm project.

Phase 7A and the pre-test model selection review have been completed. The latest test suite passed 414 tests.

The student has now explicitly approved the final selection criteria, qualitative scores, preserved normalization rules and the Random Forest selection under the approved multi-criteria framework.

**You are authorized to finalize the pre-test selection and execute Phase 7B exactly once, provided all pre-test safeguards pass.**

Do not begin the LaTeX report.

## 1. Record student approvals

Record the explicit student approval dated December 5, 2026.

Approved criterion weights:

| Criterion | Weight |
|---|---:|
| Predictive performance | 0.40 |
| Robustness | 0.25 |
| Interpretability | 0.15 |
| Training cost | 0.05 |
| Inference cost | 0.10 |
| Implementation complexity | 0.05 |

Approved qualitative scores:

| Model | Interpretability | Implementation simplicity |
|---|---:|---:|
| Logistic Regression | 4 | 5 |
| k-NN | 3 | 4 |
| Decision Tree | 4 | 5 |
| Random Forest | 2 | 3 |
| Gradient Boosting | 2 | 3 |

The student also approved preserving:

- Existing min-max normalization
- Existing log10 time transformation
- Four equally weighted predictive-performance subcriteria
- Phishing recall as a supplementary metric with no additional selection weight
- Existing RS_macro_f1 robustness definition
- Existing deterministic tie-breaking rules

Set the corresponding approval flags to true only after recording and verifying these exact decisions.

Record the approval source as an explicit student confirmation in the conversation. Do not invent a personal identity, signature, or additional approval.

## 2. Resolve three rubric inconsistencies

The pre-test review identified three inconsistencies between the qualitative scoring rubric and its descriptions.

Resolve them before freezing the selected model:

1. Gradient Boosting implementation complexity description
2. Decision Tree interpretability description
3. k-NN interpretability description

The approved scores must remain unchanged.

Improve the rubric descriptions so they accurately reflect the approved scoring scale and actual model characteristics.

Distinguish technical measurements from subjective ratings.

If the inconsistencies cannot be resolved without changing approved scores or selection rules, STOP before opening the Test set and report the issue.

Do not silently change scores to obtain a preferred ranking.

## 3. Finalize the model selection

Run the existing selection procedure:

`python -m src.run_phase7a --stage selection`

Verify the approved ranking:

1. Random Forest — approximately 0.7123
2. Gradient Boosting — approximately 0.6741
3. Logistic Regression — approximately 0.5900
4. Decision Tree — approximately 0.4761
5. k-NN — approximately 0.2206

Minor floating-point differences are acceptable, but any material ranking or score change requires investigation before Test access.

Set:

`pretest_selected_model = RandomForest`

Confirm the exact internal identifier from the existing implementation.

Record:

- Selected model
- Selection score
- Approved criterion weights
- Qualitative scores
- Normalization rules
- Selection formula
- Tie-breaking rules
- Frozen hyperparameters
- Preprocessing configuration
- Model artifact hashes
- Dataset and split hashes
- Approval metadata
- Selection timestamp

Freeze the final selection manifest before any Test data is read.

**Random Forest must remain the final selected model regardless of Phase 7B Test results.**

## 4. Verify training and evaluation protocol

Inspect the frozen protocol and existing saved model artifacts.

Our preferred continuation is to evaluate the already-finalized models trained exclusively on the frozen Train partition, without retraining.

Do not silently combine Train and Validation or introduce a new refitting procedure.

If the established frozen Phase 7B protocol requires a different training/refitting strategy, STOP before Test access and report the discrepancy.

Do not:

- Change hyperparameters
- Rerun hyperparameter searches
- Refit preprocessing on Validation or Test
- Change thresholds
- Change feature representations
- Change the selected model
- Modify previous experimental outputs

Use the existing finalized five candidates.

## 5. Mandatory pre-test checks

Before reading Test data, verify:

1. All required student approvals are recorded.
2. The final selected model is Random Forest.
3. The final selection manifest is frozen.
4. All five candidate configurations match their previously selected configurations.
5. All model artifact hashes match.
6. The Train/Validation/Test assignments are unchanged.
7. The Test set has never previously been evaluated.
8. No Test labels or predictions have been inspected during model selection.
9. The positive class is `Result = -1` (Phishing).
10. The evaluation uses the original frozen classification threshold.
11. Previous Phase 1–7A results remain unchanged.
12. The existing test suite passes.

If any check fails, do not access Test data.

## 6. Execute the one-time final Test evaluation

After all safeguards pass, execute the existing Phase 7B entry point:

`python -m src.run_phase7b`

Evaluate the five frozen candidate models on the untouched Test partition.

Each finalized candidate must be evaluated exactly once.

Expected Test partition: 1,664 rows.

Use identical evaluation rows and consistent metrics for every candidate.

Calculate and save:

- Test Accuracy
- Test Macro-F1
- Phishing Precision
- Phishing Recall
- Phishing F1
- Legitimate Precision
- Legitimate Recall
- Legitimate F1
- Confusion matrix
- TP, TN, FP, FN
- ROC-AUC
- Average Precision
- Test inference time

Where probabilities or decision scores are unavailable, clearly explain any metric limitation instead of inventing results.

Store the exact predictions, probabilities/scores when available, metric configurations, and dataset identifiers.

**Do not change the selected model after seeing the Test results.**

If another candidate performs better on Test, report that fact transparently, but preserve Random Forest as the pre-test selected model.

## 7. Final Test error analysis

For the selected Random Forest model, prepare a detailed technical error analysis.

Include:

- Number of phishing websites correctly detected
- Number of phishing websites missed (False Negatives)
- Number of legitimate websites incorrectly flagged (False Positives)
- Class-specific precision and recall
- The most relevant observed error patterns
- Performance comparison against CV and Validation
- Differences between Test and Validation performance

Use available feature representations and documented dataset semantics.

Do not invent website identities or real-world explanations absent from the dataset.

Respect the known limitations:

- Duplicated feature vectors
- Conflicting labels
- Group-aware splitting based on feature vectors rather than actual website identities
- Potential dataset shift
- Uncertain historical feature-code semantics

Distinguish actual observations from hypotheses.

Generate tables and figures suitable for the final academic report.

Do not write the student's independent scientific discussion.

## 8. Final model comparison

Create a unified table including:

| Model | CV Accuracy | CV Macro-F1 | Validation Accuracy | Validation Macro-F1 | Test Accuracy | Test Macro-F1 |

Also include a separate per-class metrics table.

Explain the evaluation protocol factually and clearly identify Random Forest as the model selected before Test access.

Do not rank candidates again for purposes of changing the official final choice.

Preserve the original selection ranking separately from the final Test performance ranking.

## 9. Reproducibility and artifacts

Use the existing project architecture and conventions.

Save Phase 7B outputs under an organized directory within:

`results/07_robustness_model_selection/final_test_phase7b/`

or the equivalent existing Phase 7B output directory.

Produce:

- Final approved selection manifest
- Final Test metrics CSV
- Unified CV/Validation/Test comparison CSV
- Per-class metrics CSV
- Confusion matrix CSV
- Confusion matrix figures
- ROC and Precision-Recall figures when supported
- Predictions and probability outputs
- Error-analysis tables
- Final evaluation methodology document
- Reproducibility metadata
- Integrity and hash verification report
- Phase 7B requirements checklist
- Technical summary

Export report figures as high-resolution PNG and vector PDF.

Save the exact prompt in:

`docs/prompts/phase7b_prompt.md`

Update the experimental decisions log, LLM usage log, and README.

Keep previous experimental outputs intact.

## 10. One-time execution protection

Phase 7B is a one-time evaluation.

After the Test run:

- Record execution completion permanently in the final evaluation manifest.
- Record execution time and artifact hashes.
- Prevent accidental re-execution.
- Never overwrite the original final Test results.
- Never automatically rerun the final Test evaluation.
- Never reselect or tune models using Test results.

If execution partially fails after Test access, do not automatically restart the evaluation. Report exactly what happened and preserve the audit record.

Post-execution verification must not cause another evaluation.

## 11. Technical verification

Run the existing unit and integration tests where safe.

Verify:

- The final model was selected before Test access.
- Frozen artifacts are preserved.
- Saved predictions and calculated metrics are consistent.
- Metric definitions are correct.
- All expected outputs exist.
- Required figures render successfully.
- Test labels never entered training or preprocessing fitting.
- No model selection or tuning occurred after Test access.
- The one-time execution guard prevents reruns.

Do not modify previous results to force expected metric values.

## 12. Final response — Turkish

Report the results clearly and concisely.

### A. Approval and model freeze

Confirm:

- Approval flags
- Resolved rubric inconsistencies
- Final selected model
- Multi-criteria score
- Freeze completion

### B. Final Test results

Present a table with all five models, including both Accuracy and Macro-F1 for CV, Validation, and Test.

### C. Random Forest performance

Report:

- Test Accuracy
- Test Macro-F1
- Phishing Precision
- Phishing Recall
- TP, TN, FP, FN
- ROC-AUC and AP

### D. Generalization assessment

Compare Random Forest's CV, Validation, and Test performance.

Highlight any meaningful difference without altering the experimental design.

### E. Model comparison

Explain which models performed best on Test, clearly distinguishing this from the official pre-test selection.

### F. Error analysis

Present the most important observed false-positive and false-negative patterns.

### G. Academic reporting assets

List the tables, figures, and files ready for the LaTeX report.

### H. Technical verification

Include:

- Automated test results
- Integrity checks
- Reproducibility information
- One-time evaluation guard status
- Confirmation that earlier phases remain unchanged

### I. Remaining work

Summarize what remains for the final LaTeX report, student-authored scientific interpretation, LLM Usage Disclosure, and submission package.

Do not begin writing the LaTeX report in this phase.

**Complete Phase 7B, preserve the frozen final model selection, and stop.**
