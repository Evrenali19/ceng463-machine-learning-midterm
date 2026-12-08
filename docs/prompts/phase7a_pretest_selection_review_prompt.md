<!-- Verbatim prompt for the Phase 7A pre-test selection review (pasted by the student, 2026-12-05). -->

# PHASE 7A — FINAL PRE-TEST MODEL SELECTION REVIEW

We have successfully completed Phase 7A of the CENG463 Machine Learning Take-Home Midterm project.

All five candidate models were compared, robustness experiments and paired bootstrap analyses were completed, and the automated test suite passed 402 tests.

The student has now explicitly approved the following multi-criteria selection weights.

Your task is to apply the approved weights, review and justify the qualitative scores, rerun the existing model-selection and sensitivity-analysis procedures, and prepare a transparent final pre-test decision for student review.

**Do not run Phase 7B. Do not access the held-out Test set.**

## 1. Review the existing implementation

Inspect the Phase 7A implementation and generated results, especially:

- `results/07_robustness_model_selection/`
- `model_selection/model_selection_config.json`
- `model_selection/multi_criteria_rubric.md`
- CV and Validation comparison results
- Robustness metrics
- Bootstrap summaries
- Saved training/inference benchmark results
- Sensitivity analysis implementation
- Experimental decision log
- Pre-test freeze manifest

Preserve all previously finalized model configurations and numerical experimental results.

Do not retrain, retune, or modify any model.

## 2. Approved selection weights

The student explicitly approved:

| Criterion | Weight |
|---|---:|
| Predictive performance | 0.40 |
| Robustness | 0.25 |
| Interpretability | 0.15 |
| Training cost | 0.05 |
| Inference cost | 0.10 |
| Implementation complexity | 0.05 |
| TOTAL | 1.00 |

These weights are approved and must be used exactly.

Record this approval in the configuration and experimental decision log.

Do not change these weights to favor a particular model.

For predictive performance, preserve the existing documented subcriteria:

- CV Macro-F1
- Validation Macro-F1
- CV Accuracy
- Validation Accuracy

Use the already defined equal subweights unless an inconsistency with the frozen Phase 7A protocol is found.

Keep phishing recall visible as a supplementary safety-relevant metric. Do not silently modify its weight.

## 3. Review qualitative scoring

The previous Phase 7A multi-criteria comparison used provisional scores for:

- Interpretability
- Implementation complexity

These scores were assigned by the assistant and have NOT yet been approved by the student.

Review the scoring rubric and the proposed scores for all five models:

1. Logistic Regression
2. k-NN
3. Decision Tree
4. Random Forest
5. Gradient Boosting

For interpretability, evaluate factors such as:

- Ability to explain an individual prediction
- Transparency of the decision mechanism
- Ease of understanding the model globally
- Whether feature contributions can be interpreted

For implementation complexity, evaluate:

- Architectural complexity
- Dependencies
- Deployment and maintenance requirements
- Complexity of inference
- Operational considerations

Use one consistent, explicitly documented scoring scale.

Do not assign scores based on personal preference or expected rankings.

For every model, provide:

- Interpretability score
- Interpretability justification
- Implementation complexity score
- Implementation complexity justification
- Supporting technical evidence
- Any subjective assumptions or uncertainties

Keep the numerical measurements separate from subjective judgments.

If the existing scores are reasonable, preserve them and explain why.

If there are inconsistencies, identify them and provide a justified alternative without silently changing the approved rubric.

Mark these scores as PENDING STUDENT APPROVAL.

## 4. Recalculate multi-criteria rankings

Use the approved weights and the existing Phase 7A normalization scheme.

In particular:

- Preserve the documented normalization methods.
- Preserve the documented model-comparison metrics.
- Preserve the robustness summary definition.
- Preserve the established training and inference benchmark measurements.
- Preserve the existing tie-breaking rules.
- Do not adjust normalization to favor any candidate.

Recalculate scores for all five models.

Generate a detailed comparison table showing:

- Predictive performance normalized score
- Robustness normalized score
- Interpretability score
- Training cost normalized score
- Inference cost normalized score
- Implementation complexity score
- Weighted contribution of each criterion
- Final composite score
- Ranking

Show the exact calculations for at least one model so that the scoring method can be independently verified.

Compare the new ranking against the previous equal-weight ranking.

Explain mathematically why each model's ranking changed or remained the same.

Do not declare a final approved winner while the qualitative scores remain unapproved.

Instead, report the highest-ranked candidate under the reviewed provisional qualitative scores.

## 5. Sensitivity analysis

Execute the existing sensitivity-analysis framework using the newly approved weights.

Evaluate whether the ranking is stable under reasonable weight variations.

At minimum, report:

- Ranking under the approved baseline weights
- Results when predictive performance weight increases or decreases
- Results when robustness receives greater emphasis
- Results when interpretability receives greater emphasis
- Results when computational cost receives greater emphasis
- Percentage of tested configurations where each model ranks first
- Whether the baseline winner is sensitive to small scoring changes

All weight scenarios must remain normalized and sum to one.

Also assess sensitivity to the provisional qualitative scores within the documented rubric.

Clearly distinguish:

1. Approved baseline criterion weights
2. Provisional qualitative ratings
3. Hypothetical sensitivity scenarios

Do not replace the approved baseline weights with weights from a more favorable sensitivity scenario.

Generate readable sensitivity-analysis tables and figures.

## 6. Scientific and methodological safeguards

The student wants model selection based on evidence, not on a predetermined favorite.

Therefore:

- Do not automatically favor Gradient Boosting because it has the highest Validation Macro-F1.
- Do not automatically favor Logistic Regression because it has the lowest computational cost.
- Do not use Test results.
- Do not perform additional hyperparameter tuning.
- Do not reselect the robustness metric after observing the ranking.
- Do not alter subjective scores merely to change the winner.
- Do not change the selection criteria.
- Do not create new model candidates.
- Do not modify the regression experiments.
- Do not overwrite original Phase 7A comparison artifacts.

The analysis must remain reproducible and transparent.

## 7. Pre-test freeze preparation

Prepare an updated reviewable pre-test selection manifest containing:

- The five finalized candidates
- Frozen hyperparameters
- Existing model artifact hashes
- Frozen dataset and split hashes
- Approved criterion weights
- Performance subcriteria
- Normalization formulas
- Robustness scoring method
- Reviewed provisional qualitative scores
- Complete composite-score table
- Sensitivity results
- Proposed highest-ranked candidate
- Original tie-breaking rules
- Remaining approval requirements

The manifest must distinguish approved and unapproved fields.

Do not falsely mark the final model as student-approved.

Do not activate final Test access.

Once the student approves the qualitative scores and final selection, the manifest can be finalized in the subsequent step before the one-time Test evaluation.

## 8. Outputs

Save new selection-review outputs under an appropriately named subdirectory within:

`results/07_robustness_model_selection/`

Suggested artifacts:

- approved_weights.json
- qualitative_score_review.csv
- qualitative_scoring_justifications.md
- revised_model_ranking.csv
- criterion_contributions.csv
- sensitivity_analysis_summary.csv
- qualitative_score_sensitivity.csv
- final_pretest_selection_review.md
- updated_pretest_manifest.json

Generate additional figures where useful.

Keep all previously generated experimental results unchanged.

Update:

- Experimental decision log
- LLM usage log
- Relevant README documentation

Save this prompt to:

`docs/prompts/phase7a_pretest_selection_review_prompt.md`

## 9. Technical verification

Run the appropriate existing selection pipeline, including:

`python -m src.run_phase7a --stage selection`

Use the project's actual environment and commands.

Run the full automated test suite.

Verify:

- Approved weights sum to 1
- Candidate model list is unchanged
- Existing model configurations are unchanged
- Existing Validation predictions are unchanged
- Old experimental files are preserved
- Qualitative scores remain marked as provisional until approved
- Test access is still blocked
- Sensitivity analysis is deterministic
- All new artifacts are reproducible

## 10. Final response in Turkish

Provide the following sections.

### A. Approved weights

Confirm the exact criterion weights used.

### B. Qualitative model assessment

Show interpretability and implementation-complexity scores for all five models, with brief explanations.

### C. Updated model ranking

Show the full five-model ranking and composite scores.

Clearly identify the highest-ranked candidate under the provisional qualitative scores.

### D. Comparison with the previous ranking

Explain what changed when the weights were updated.

### E. Sensitivity analysis

Explain whether the top-ranked model remains stable under changes to the weights and qualitative ratings.

### F. Recommendation for student review

Present an evidence-based proposed final model and the most relevant alternative.

Do not mark the recommendation as formally approved.

### G. Final Test readiness

Confirm that all technical preparations are ready for Phase 7B and explicitly state that the Test set was not accessed.

### H. Remaining approvals

List exactly what the student still needs to approve before the one-time final Test evaluation.

### I. Reproducibility

Provide test results, generated paths, exact commands, and hash verification outcomes.

**Stop after this selection review. Do not start Phase 7B, do not access the Test set, and do not begin the LaTeX report.**
