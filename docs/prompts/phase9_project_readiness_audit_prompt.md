# CENG463 TAKE-HOME MIDTERM
# PHASE 9 — COMPREHENSIVE PROJECT AUDIT, SAFE CLEANUP & REPORT READINESS

You are acting as a senior ML research engineer, reproducibility auditor, and Python repository maintainer.

We have completed eight phases of the CENG463 Machine Learning Take-Home Midterm project, covering two datasets and five mandatory assignment questions.

The numerical experiments have been finalized, including the one-time held-out Test evaluations.

The only major deliverable not yet created is the final student-authored LaTeX report and its submission package.

Your objective is to comprehensively audit the project, remove only demonstrably unnecessary and safe-to-delete artifacts, preserve all scientific and reproducibility evidence, and verify that the repository is ready for the final report.

**Do not write the LaTeX report or its scientific interpretations.**

## 0. Essential academic integrity constraints

Read the official assignment PDF before doing anything else.

Locate:

`CENG463_Fall_2026_27_TakeHome.pdf`

Search the project and the user's existing local Downloads directory if necessary.

If found outside the project, preserve a copy under:

`docs/assignment/`

If the official PDF is unavailable, report the missing source and do not claim to have completed the requirements audit.

The assignment expressly limits LLM assistance to coding, debugging, and environment setup.

You must NOT:

- Write scientific interpretations for the student's report.
- Generate fabricated findings.
- Invent explanations unsupported by the data.
- Replace the student's independent reasoning.
- Create a completed scientific discussion section.
- Write the final academic report.
- Change experimental conclusions to improve grades.

You MAY:

- Inspect code, files and results.
- Audit assignment compliance.
- Verify experiment integrity.
- Identify missing evidence.
- Improve technical reproducibility.
- Detect broken links and paths.
- Organize technical files.
- Perform safe repository cleanup.
- Create technical checklists and file inventories.
- Generate objective diagnostics.
- Identify questions the student must independently answer.

Preserve the existing LLM Usage Disclosure logs, session records and prompt history.

## 1. Project context

The project covers:

Q1 — Dataset preparation, leakage and experimental design.

Q2 — Logistic Regression, Naive Bayes, k-NN, classification metrics and error analysis.

Q3 — Gym Crowdedness numerical regression, regularization, generalization and residual analysis.

Q4 — Decision Trees, Random Forest, AdaBoost and Gradient Boosting.

Q5 — Robustness, paired bootstrap, multi-criteria model selection and final classification evaluation.

Classification dataset:

UCI Phishing Websites, 11,055 rows, 30 categorical predictors, target Result.

Regression dataset:

Gym Crowdedness, 62,184 rows, target number_people.

Completed phases:

- Phase 1: Dataset import, schema extraction and audit.
- Phase 2: Group-aware classification split.
- Phase 3: Preprocessing and leakage demonstrations.
- Phase 4: Classification baselines and fundamental classifiers.
- Phase 5: Trees, ensembles and feature importance.
- Phase 6: Regression and regularization.
- Phase 6 independent audit: Validation metrics and distribution shift.
- Phase 7A: Robustness, bootstrap and multi-criteria selection.
- Phase 7B: One-time final classification Test evaluation.
- Phase 8: One-time final regression Test evaluation.

The last reported full test suite passed 435 tests.

Treat this context as guidance, NOT as proof of project correctness. Independently verify it against the actual files.

## 2. ABSOLUTE PROTECTION RULES

The finalized experiments must remain immutable.

DO NOT:

- Rerun Phase 7B or Phase 8 final Test evaluations.
- Reset execution guards.
- Reopen held-out Test data for new experimentation.
- Retune hyperparameters.
- Retrain models.
- Change frozen dataset partitions.
- Change feature engineering or preprocessing definitions.
- Modify saved model artifacts.
- Modify original raw datasets.
- Rewrite historical experiment decisions.
- Delete or rewrite scientific evidence.
- Overwrite existing plots or metrics.
- Change the officially selected models.
- Silently repair historical results.
- Trigger automatic final-test execution through imports or tests.

Official selected models:

Classification: Random Forest.

Regression: Random Forest Regressor.

Both selections were frozen before final Test evaluation.

Historical results must remain unchanged even if you discover limitations.

If a problem requires altering a frozen experiment, document it as a limitation and STOP rather than changing the results.

## 3. Full repository inventory

Start by inspecting the complete project directory.

Identify:

- Project root
- Source code
- Python scripts
- Existing notebooks
- Configuration files
- Raw datasets
- Processed datasets
- Split manifests
- Trained model artifacts
- Results
- Figures
- CSV tables
- Technical documentation
- Decision logs
- LLM usage records
- Saved prompts
- Tests
- Environments and dependency files
- Existing report directory
- Temporary files
- Potentially redundant copies

Generate a machine-readable file inventory with:

- Relative path
- File type
- File size
- SHA-256 hash
- Last modification time
- Whether it is referenced by code/config/docs
- Whether it is needed for reproducibility
- Whether it is needed for reporting
- Whether it belongs to a protected artifact
- Proposed retention category

Use categories:

A — Critical, immutable evidence.

B — Required for code, reproducibility or report.

C — Potentially redundant; requires human review.

D — Disposable temporary/cache artifact.

Provide folder sizes and total project size before cleanup.

Record the existing Git status if applicable.

Do not initialize a repository, commit, push, or publish anything without explicit authorization.

## 4. Assignment compliance audit — all 25 subquestions

Read the official PDF in full.

Create a 25-row requirements matrix covering:

Q1(a), Q1(b), Q1(c), Q1(d), Q1(e).

Q2(a), Q2(b), Q2(c), Q2(d), Q2(e).

Q3(a), Q3(b), Q3(c), Q3(d), Q3(e).

Q4(a), Q4(b), Q4(c), Q4(d), Q4(e).

Q5(a), Q5(b), Q5(c), Q5(d), Q5(e).

For each subquestion record:

- Exact official requirement, faithfully paraphrased.
- Required experiment or evidence.
- Existing implementation.
- Relevant configuration.
- Existing result files.
- Required figure/table availability.
- Reproducibility status.
- Any limitation or concern.
- Status: COMPLETE / PARTIAL / MISSING / UNVERIFIED.
- Missing action, if any.

Do not mark an item COMPLETE merely because the README claims it was completed.

Verify actual evidence.

Do not silently reinterpret or weaken assignment requirements.

## 5. Specific classification checks

Verify the following.

### Q1

- Exact dataset size and class distribution.
- Original UCI sources and DOCX preservation.
- Original ARFF-to-CSV conversion and provenance.
- Missing values, duplicates and contradictory labels.
- Feature dictionary completeness.
- Correct and sourced target-label semantics.
- Ordinary random versus stratified split comparison.
- Group-aware split reasoning.
- Fixed splits and CV folds.
- Leakage-safe preprocessing.
- Unknown categorical values.
- The 68-column one-hot representation.
- The deliberately invalid leakage demonstration.
- The valid/invalid metric comparison.
- Dataset audit table.
- Protocol diagram.
- At least three validity threats.

Flag unsupported label semantics or ambiguous original documentation.

### Q2

- Dummy baseline.
- Logistic Regression.
- Naive Bayes variants.
- k-NN.
- Appropriate preprocessing for each model.
- At least two meaningful tuning dimensions per non-dummy family.
- Accuracy and Macro-F1.
- Per-class Precision, Recall and F1.
- Confusion matrices.
- ROC-AUC and PR-AUC when supported.
- Average Precision versus trapezoidal PR-AUC naming consistency.
- Controlled class-imbalance experiment.
- At least ten documented Validation misclassifications.
- Supporting example-level evidence.

### Q4

- Decision Tree, Random Forest, AdaBoost, Gradient Boosting.
- Strongest non-tree Q2 reference and its CV selection justification.
- Gini versus Entropy.
- Depth, min_samples_leaf and additional tree complexity control.
- Small-tree visualization.
- At least three documented decision paths.
- Random Forest number of trees, depth and max_features.
- Ensemble complexity curves.
- Boosting learning-rate comparisons.
- Training and inference timings.
- Built-in feature importance.
- Permutation importance on held-out Validation.
- At least two examples of misleading feature importance.

### Q5

- At least four finalized classification candidates.
- Mean and standard deviation of CV scores.
- Controlled missing-value corruption at three nonzero severities.
- Same corrupted validation examples for all models.
- Macro-F1 versus severity plots.
- Paired bootstrap comparison.
- Bootstrap sampling unit, seed, number of resamples and confidence interval.
- Multi-criteria scoring formula and weights.
- Qualitative scoring justifications.
- Sensitivity analysis.
- Pre-test model selection freeze.
- One-time final Test evaluation.
- Final model comparison and limitations.

Verify that validation/bootstrapping evidence was not used to modify frozen Test selections after the fact.

## 6. Specific regression checks

Inspect Question 3 in detail.

Verify:

- Dataset provenance and source attribution.
- Number of rows and features.
- Target type and distribution.
- Missing-value analysis.
- Highly correlated predictors.
- Outlier analysis.
- Chronological split.
- Expanding-window CV.
- Training-only preprocessing.
- Scaling where relevant.
- Dummy, OLS, Ridge, Lasso, Decision Tree and Random Forest.
- Regularization grids.
- Ridge coefficient shrinkage analysis.
- Lasso coefficient sparsity analysis.
- Correlated-feature discussion evidence.
- Train-versus-validation learning or complexity curves.
- Polynomial degree experiments.
- Tree depth experiments.
- MAE, RMSE and R².
- Proper units.
- Actual-versus-predicted plots.
- Residual-versus-predicted plots.
- At least five large Validation residual examples.
- Final Test metrics and saved predictions.
- Reproducibility and integrity records.

IMPORTANT COMPLIANCE CONCERN:

The official PDF requests a dataset with a continuous response, but the selected target `number_people` is an integer count variable.

Do not assume this automatically satisfies the literal requirement.

Evaluate this as a potential compliance limitation and clearly flag it for the student's review.

Do not substitute another dataset, change the target or rerun experiments.

SECOND IMPORTANT CONCERN:

Check whether the existing Phase 6 Train-fold versus CV curves satisfy Q3(c)'s requested training-versus-validation learning/complexity curves.

If the figures do not match the requirement literally, mark the item PARTIAL and identify what evidence is missing.

Do not invent an existing result.

## 7. Scientific integrity of results

Audit saved results without reopening the finalized Test evaluations.

Verify from existing manifests, stored predictions and metadata:

Classification:

- Selected RF Test Accuracy approximately 0.9621.
- Selected RF Test Macro-F1 approximately 0.9616.
- Confusion matrix TP 704, FN 33, FP 30, TN 897.
- GB Macro-F1 approximately 0.9617.
- RF selection predates Test evaluation.

Regression:

- Selected RF Test MAE approximately 12.38 people.
- Test RMSE approximately 17.79.
- Test R² approximately -0.552.
- Dummy Test MAE approximately 18.66.
- Negative R² remains an authentic result.
- Regression selection predates Test evaluation.

Flag differences between saved artifacts and the historical records.

Do not overwrite numbers to reconcile inconsistencies.

Use saved results for post-hoc integrity checks.

Do not call the original one-time Test evaluation functions.

## 8. Evidence dependency audit

Trace which project files depend on other files.

Check that no file proposed for deletion is referenced by:

- Python imports
- Scripts
- Tests
- Configuration files
- Dataset loaders
- Figures
- Report-ready tables
- Provenance records
- Hash manifests
- Existing documentation
- Frozen model manifests
- Reproduction commands

Pay special attention to final evaluation and Phase 6 independent-audit artifacts.

Preserve all necessary original source files.

Preserve all report-ready figures and tables.

Preserve all experiment configs and model-selection records.

Preserve all model artifacts needed to reproduce stored predictions.

Preserve documentation explaining unusual methodology choices.

## 9. LLM disclosure — DO NOT DELETE

Preserve the complete existing LLM usage history.

In particular, locate and retain:

- `docs/llm_usage_log.md`
- `docs/prompts/`
- Experimental decision logs
- Every existing saved Phase 1–8 prompt
- Existing model-assistance records
- Tool/model usage descriptions where available

Check whether usage history is complete and chronologically coherent.

Do not fabricate missing past prompts or sessions.

Do not retroactively claim that the student independently wrote material produced by an LLM.

If a disclosure entry is missing, flag it and provide a factual placeholder for the student to complete.

Record this audit session accurately in the log.

## 10. Safe cleanup policy

First produce a DRY-RUN cleanup report.

Never delete any file unless it is clearly disposable and its removal does not compromise reproducibility, evidence integrity or current project execution.

Examples of potentially safe cleanup:

- Unreferenced `__pycache__` directories
- Generated `.pyc` files
- Unreferenced `.pytest_cache`
- `.DS_Store`
- Clearly disposable temporary caches

These may be removed only after dependency and protected-hash checks.

NEVER automatically remove:

- Raw data
- ARFF or DOCX sources
- Processed canonical CSVs
- Split manifests
- Model artifacts
- Results or plots
- Figure captions
- Configurations
- Tests
- Python source files
- Notebooks
- Requirements/environment files
- Provenance records
- LLM logs
- Saved prompts
- Experimental decisions
- Integrity manifests
- The assignment PDF
- Reference documents
- The report directory

Do not automatically delete alternative or intermediate results merely because the final model has been chosen.

They may be required by Questions 1–5.

Do not remove large files purely because of size.

Do not remove duplicate-looking files until their roles and references are understood.

Do not remove `.venv` from the working project; it may be excluded from the eventual submission archive if reproducible from the dependency files.

For all uncertain candidates, produce a review table rather than deleting them.

If there is no reliable recovery mechanism for a proposed deletion, preserve the file.

After identifying harmless disposable caches, perform only these narrowly justified safe removals.

Keep a complete cleanup log with:

- Removed path
- File count
- Freed space
- Reason
- Verification method

Never claim anything was removed unless it actually was.

## 11. Post-cleanup integrity verification

After cleanup:

- Compare protected file hashes against the pre-cleanup snapshot.
- Verify all frozen models remain unchanged.
- Verify final Test results remain unchanged.
- Verify saved CSV and figure assets remain unchanged.
- Verify historical LLM logs remain intact.
- Verify experiment configurations remain unchanged.
- Verify dataset source files remain unchanged.
- Check Python module imports.
- Run safe automated unit/integration tests where permitted.
- Avoid triggering evaluation or retraining through test helpers.
- Never bypass the one-time Test protection.

If any protected file changes unexpectedly, stop, report the incident and restore from a verified safe snapshot if available.

## 12. Reproducibility audit

Inspect:

- Python version
- Dependency versions
- requirements.txt
- Existing environment setup
- Source entry points
- README commands
- Random seeds
- Frozen manifests
- Data paths
- Dataset dependencies
- Model serialization
- Figure generation
- Operating-system assumptions

Verify whether the project can be recreated on a clean machine from documented inputs.

Do not actually rerun completed experiments in the current working tree.

If final-test one-time guards complicate clean-room reproducibility, document a safe independent-copy reproduction approach without disabling protections in the active project.

Check that all necessary scripts remain available.

Check that no imported script inadvertently triggers a Test evaluation.

Report missing dependency pins, broken paths or undocumented commands.

Do not silently modify dependency versions.

## 13. Report readiness — technical evidence only

DO NOT write the scientific report.

Instead, prepare a report-readiness manifest matching the nine official sections:

1. Introduction, research questions and datasets
2. Data audit, preprocessing and leakage controls
3. Methods and experimental design (Q1–Q5)
4. Validation scheme, tuning grids, random seeds and computing environment
5. Results, labeled tables and plots
6. Error analysis, robustness, uncertainty and limitations
7. Final model-selection rationale and Test evaluation
8. LLM Usage Disclosure
9. References and reproducibility appendix

For each section list:

- Existing evidence files
- Available figures
- Available result tables
- Relevant code/configurations
- Required citations/source information
- Missing technical evidence
- Questions requiring student-authored interpretation

Scientific narrative and conclusions must remain STUDENT-AUTHORED.

Do not draft scientific paragraphs.

Do not invent discussion text.

Do not fill missing evidence with plausible fabricated values.

Check that report-ready images have:

- Valid paths
- Correct dimensions
- Readable labels
- Appropriate units
- Captions/metadata where available
- Suitable PDF/vector variants when available

Ensure both Accuracy and Macro-F1 are available in classification tables.

Ensure MAE, RMSE and R² are available with units in regression tables.

Check that every mandatory model appears in its relevant question's evidence set.

## 14. Source and citation audit

Verify the recorded source of:

- UCI Phishing Websites dataset
- Original feature documentation
- Gym Crowdedness dataset
- Any Kaggle notebook used as reference
- External code or research material

Check source URLs and bibliographic metadata where available.

Check dataset usage-rights documentation and explicitly flag missing information.

Do not invent citations.

Check whether a valid GitHub or Colab repository link is already available.

If the project has not been published, report this as a remaining requirement.

Do not publish code or data without approval.

## 15. Submission-package readiness

Perform a DRY-RUN packaging audit.

Do not build the final ZIP yet.

Check the eventual submission requirements:

- `CENG463_Midterm_<StudentID>.zip`
- LaTeX source files
- Compiled PDF
- Executable scripts/notebooks
- requirements.txt/environment
- Reproduction instructions
- Saved figures and tables
- Hardware/software environment summary
- Repository link
- LLM Usage Disclosure
- References and acknowledgments

The final report and ZIP are intentionally not created yet.

Mark them as PENDING — EXPECTED.

Do not mark the project incomplete merely because the report has not yet been written.

Identify files that should be excluded from the future ZIP, such as:

- `.venv`
- Disposable caches
- Local editor metadata
- Unnecessary operating-system files
- Clearly local-only scratch files

Preserve all required artifacts in the working project.

Estimate the future submission size where possible, without copying large files.

## 16. Required audit outputs

Create an organized directory, for example:

`results/09_project_readiness_audit/`

Include:

- `project_inventory.csv`
- `project_size_summary.md`
- `requirements_matrix_q1_q5.csv`
- `requirements_audit.md`
- `report_evidence_manifest.csv`
- `report_readiness.md`
- `reproducibility_audit.md`
- `source_and_citation_audit.md`
- `llm_disclosure_completeness.md`
- `cleanup_dry_run.csv`
- `cleanup_applied.csv`
- `cleanup_review_required.csv`
- `post_cleanup_integrity_report.md`
- `submission_package_dry_run.md`
- `remaining_student_actions.md`
- `audit_summary.md`

Do not create large redundant copies of existing model or result files.

Use relative paths and references wherever possible.

Update README with only objective technical audit information.

Save this prompt verbatim under:

`docs/prompts/phase9_project_readiness_audit_prompt.md`

Record this coding/environment audit session in the existing LLM usage log.

Preserve historical records instead of rewriting them.

## 17. Final verification

Before finishing verify:

- Original raw datasets remain intact.
- Both frozen partitions remain unchanged.
- Classification final Test outputs remain unchanged.
- Regression final Test outputs remain unchanged.
- All trained model artifacts remain available.
- All required Python scripts remain available.
- All existing tests and evidence remain available.
- All existing LLM disclosure records remain available.
- All technical plots needed by the assignment are present or explicitly listed as missing.
- Every mandatory question has an evidence status.
- Any cleanup changed only permitted disposable files.
- No Test evaluation was rerun.
- No model was retrained or retuned.
- No scientific report text was generated.

## 18. Final response — IN TURKISH

Provide a concise but technically thorough summary.

### A. Project inventory

- Total project size before/after
- Major directories and their purpose
- File counts and distribution
- Important dependencies

### B. Assignment compliance

Provide a summary table:

| Question | Complete | Partial | Missing | Critical concerns |

Then list the specific unresolved subquestions.

### C. Report readiness

- Which sections have complete evidence?
- Which tables and figures are available?
- Which technical evidence is missing?
- Which sections require independent student writing?

### D. Cleanup results

- Files safely removed
- Space recovered
- Files deliberately preserved
- Additional deletion candidates needing review

### E. Reproducibility

- Environment status
- Executable scripts
- Dataset paths
- Git/repository status
- Broken links or dependencies
- Test results and integrity checks

### F. Scientific and methodological compliance risks

Pay special attention to:

- Q3 integer count target versus continuous-response wording
- Q3 training-versus-validation curve requirement
- Original dataset semantics
- Source citations
- Classification duplication/group constraints
- Regression temporal distribution shift
- One-time Test policies
- Any other verified gaps

Do not write scientific interpretations on the student's behalf.

### G. LLM records

Confirm that all usage logs and saved prompts are preserved.

### H. Readiness verdict

Choose one:

1. READY FOR STUDENT-AUTHORED LATEX REPORT
2. READY WITH NON-BLOCKING WARNINGS
3. BLOCKED BY MISSING TECHNICAL REQUIREMENTS

Explain the evidence behind the verdict.

### I. Next actions

Provide a prioritized list of concrete remaining technical tasks, excluding the intentional absence of the LaTeX report itself.

STOP after the audit and safe cleanup.

Do not start another experiment, do not write the scientific report, do not create the final ZIP, and do not rerun either Test evaluation.
