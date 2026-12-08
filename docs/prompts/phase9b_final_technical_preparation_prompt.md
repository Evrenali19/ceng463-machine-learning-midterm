# PHASE 9B — FINAL TECHNICAL READINESS, GITHUB PUBLICATION & SUBMISSION PREPARATION

You are acting as a senior Machine Learning engineer, Python repository maintainer, reproducibility engineer, and technical project auditor.

We have completed Phases 1–9 of our CENG463 Take-Home Midterm. Phase 9 returned:

**READY WITH NON-BLOCKING WARNINGS**

- 23 of 25 mandatory subquestions complete.
- Q3(a) and Q3(c) require final compliance attention.
- All 435 tests pass.
- Classification and regression final Test evaluations are finished.
- Historical experiments, models, datasets, and results are frozen.
- The scientific LaTeX report is not yet written.

This is our FINAL TECHNICAL PREPARATION PHASE before writing the report.

Student ID: **<STUDENT_ID>**

Working project: `ML Take Home Midterm`

The goal is to leave behind a clean, reproducible, well-documented GitHub repository and a fully prepared submission package.

**After this phase, ideally the only remaining deliverable will be the student-authored LaTeX report and its compiled PDF.**

## 0. Read and understand the project first

Before making changes, inspect:

- Official `CENG463_Fall_2026_27_TakeHome.pdf`
- README.md
- requirements.txt
- docs/experimental_decisions.md
- docs/llm_usage_log.md
- docs/prompts/
- results/09_project_readiness_audit/
- Phase 1–8 source code, configurations, tests and evidence manifests
- Final Test and model-selection manifests
- Existing repository and submission-related files

Study the exact official submission format, all Q1–Q5 requirements, and academic integrity restrictions.

Do not simply trust the previous audit: verify relevant findings against the existing files.

## 1. NON-NEGOTIABLE PROJECT INTEGRITY

DO NOT:

- Rerun Phase 7B classification Test.
- Rerun Phase 8 regression Test.
- Reopen Test labels for new experimentation.
- Change frozen train/validation/test splits.
- Change model-selection decisions.
- Retune original models.
- Overwrite saved models.
- Rewrite previous experiments.
- Delete scientific evidence.
- Alter old results to make them look better.
- Falsify Git history or LLM usage history.
- Generate the student's scientific conclusions.
- Write the scientific LaTeX report.

Existing final results must remain unchanged.

Classification final model: Random Forest.

Regression final model: Random Forest Regressor.

All Phase 1–9 evidence, prompts, decision records and LLM logs must remain preserved locally.

Before changes, record SHA-256 hashes for protected files.

After changes, verify their integrity.

## 2. Resolve Q3(a) documentation

The regression target is `number_people`, an integer count variable representing gym occupancy.

We are NOT changing the dataset, target, split or models.

Prepare a concise, technically accurate dataset-target metadata note explaining:

- The target is numeric.
- It represents a count of people.
- Its observed range is 0–145.
- It has 128 distinct observed values according to the previous audit.
- It is suitable for numerical regression.
- It is technically discrete/count-valued rather than a mathematically continuous measurement.

Do not claim that this resolves the instructor's interpretation of "continuous response."

Record it as a documented methodological qualification.

Do not rewrite the experimental conclusions.

## 3. Complete Q3(c) — Training vs Validation curves

This task is explicitly authorized.

The instructor requires training-versus-validation learning or complexity curves.

We already have Train-fold versus CV-held-out-fold complexity curves.

We want BOTH:

A. Preserve and clearly document the existing Train-vs-CV curves.

B. Add a complementary comparison involving the separately held-out Validation set where scientifically and technically feasible.

Follow this order.

### Step A — Existing figures

Inspect the saved Decision Tree depth and polynomial complexity plots.

Verify:

- Training metric on the vertical axis.
- Held-out CV validation metric on the same plot.
- Model complexity parameter on the horizontal axis.
- Correct axis labels, legend, units and provenance.
- Training/validation measurements correspond to the same configurations.

If these already satisfy Q3(c), preserve them without modification.

### Step B — Additional independent Validation visualization

Prefer reconstruction from already saved predictions or historical measurements.

If archived measurements at multiple complexity levels exist, create a new descriptive Train-versus-holdout-Validation curve using those measurements.

If insufficient historical measurements exist, you may run a LIMITED supplementary diagnostic under these strict conditions:

- Use Train and Validation only.
- Never read Test data.
- Never modify existing models or output files.
- Use only previously documented model families and complexity values.
- Do not introduce new hyperparameter search spaces.
- Do not optimize model selection using the new Validation results.
- Do not modify the official Random Forest selection.
- Do not alter any frozen evidence.
- Clearly label the new figure POST-HOC DESCRIPTIVE DIAGNOSTIC.
- Explicitly document that it was created after final Test evaluation and was NOT part of pre-Test development or selection.
- Save it to a new Phase 9B directory, not the existing Phase 6 experiment directories.

Prefer one concise Decision Tree depth comparison. Add a second polynomial curve only if useful and technically justified.

If the plot cannot be generated without breaking these rules, do not generate it; report the blocker.

Create figures in PNG (300 dpi) and PDF formats with clear, accurate labels.

Do not write the scientific interpretation of the curves.

## 4. Dependencies and reproducibility

Audit `requirements.txt` against all imports actually used in the project.

The previous audit noted potentially missing direct pins for packages such as:

- threadpoolctl
- lxml
- Pillow

Verify whether these and any other packages need direct declaration.

Check the active environment, package versions and usage before editing.

Update dependencies only where technically necessary.

Preserve a machine-readable environment snapshot.

Document:

- Python version
- macOS version
- CPU architecture
- RAM
- Relevant package versions
- Random seeds
- Reproduction commands
- Expected input data paths
- Required permissions and dependencies

Create or improve:

`REPRODUCIBILITY.md`

Include installation, data acquisition, audit verification, experiment execution and result verification instructions.

Very important:

Historical experiment scripts may overwrite prior saved outputs if executed in the working directory.

Document a safe method to reproduce experiments in an isolated COPY of the repository.

Do not run completed experiments in the active repository.

Do not disable final-Test guards.

## 5. Dataset provenance, source citations and licenses

This section is extremely important.

We need complete, trustworthy references for the academic report and GitHub repository.

Verify the actual provenance of both datasets.

### Dataset A — UCI Phishing Websites

Inspect and verify:

- Official UCI repository page
- Dataset name and ID
- Original creators
- Source publication
- Publication year
- DOI if available
- Official licensing terms
- Original ARFF and feature documentation
- SHA-256 hashes
- Target-label interpretation and documentation uncertainty

Do not treat an unsupported target-label mapping as officially documented.

Preserve ambiguity where the original source does not specify it.

### Dataset B — Gym Crowdedness

Inspect and verify:

- Exact Kaggle or primary dataset source
- Dataset creator/owner
- Dataset URL
- License and redistribution rights
- Dataset version if available
- Download/access instructions
- Original source references
- File checksums
- Relationship between local data.csv and any publicly hosted version

A previous audit found a Kaggle mirror and a separately referenced source, but did not confirm exact equivalence or redistribution rights.

Do not invent a license.

Do not assume that the permission to download a dataset includes permission to redistribute it on GitHub.

### Supporting sources

Audit:

- Kaggle notebooks referenced during development
- Research papers
- OpenML references
- Any external code or algorithms used
- Official scikit-learn documentation when relevant

Prepare:

- `docs/references/datasets.md`
- `docs/references/bibliography.bib`
- `docs/references/source_verification.md`
- `docs/references/license_and_redistribution.md`

Bibliography entries must be factually grounded.

Do not fabricate bibliographic fields, DOIs, authors or source versions.

If there are unresolved licenses, document them and exclude affected raw data from PUBLIC publication.

Provide reproducible download instructions or source links instead.

## 6. Review all LLM disclosure records

This is a high-priority requirement.

Inspect the complete:

`docs/llm_usage_log.md`

and all existing files under:

`docs/prompts/`

The previous audit found 13 recorded sessions and 13 saved prompts.

Perform an explicit completeness and consistency review.

For each session, identify:

- Session number
- Date if recorded
- Tool/model if known
- Purpose
- Relevant prompt file
- Files created or modified
- Type of assistance
- What was technically executed
- Missing information requiring student review

Do not fabricate missing information.

Do not replace existing history with a fabricated cleaned-up history.

The previous audit found blank "Student review / changes" fields in Sessions 4–13.

Explain precisely what these fields mean.

Prepare a table showing which real student actions or decisions need to be described.

Do not fill them with invented answers.

Explain in Turkish, in 2–3 sentences EACH:

1. What `llm_usage_log.md` contains and why the assignment requires it.
2. What `docs/prompts/` contains and how it relates to the usage log.
3. What `experimental_decisions.md` contains and how it differs from the LLM log.

Additionally, produce a short summary of each saved prompt's purpose.

Create:

`results/09b_final_preparation/llm_records_review.md`

Preserve all original LLM records locally.

### GitHub publication decision

Determine whether full LLM logs/prompts can be published without revealing:

- Private paths
- Personal information not needed by the assignment
- Credentials or tokens
- Sensitive unrelated content
- Licensed/restricted third-party data

Recommend one of:

A. Publish all after review.

B. Publish a safely redacted public copy, while preserving complete originals in the local project/submission package.

Do not publicly upload potentially sensitive full logs without a review.

If redaction is necessary, maintain an explicit redaction log and preserve originals unchanged.

## 7. Full README review and improvement

Audit the existing README for correctness, clarity and reproducibility.

I want a professional GitHub repository.

The README should clearly explain:

- Project title
- Course and project scope
- Five assignment questions
- Two datasets
- Repository structure
- Environment setup
- Data sources and acquisition
- How to run available scripts
- Where figures and metrics are stored
- How experiment outputs are organized
- How to run safe tests
- How to reproduce results in an isolated copy
- How to inspect the frozen final Test evidence
- References
- LLM assistance disclosure
- Academic integrity and reproduction notes
- Report status

Keep the README technical and factual.

Do not create student scientific interpretations or fabricated claims.

Preserve useful existing README information.

Check every relative link.

Check all example commands for validity.

If adding a short numerical results table from saved files, label it clearly as archived measured results, not new experiments.

Create a README review report describing:

- What was already correct
- What was missing
- What was fixed
- What remains for the student to complete

## 8. Figures, tables and final report assets

The repository already includes numerous figures and tables.

The previous audit found approximately 76 PNG figures and many PDF figure versions.

Do not delete or regenerate historical evidence unnecessarily.

Verify:

- All relevant classification plots
- Regression plots
- ROC and Precision-Recall curves
- Confusion matrices
- Preprocessing and protocol diagrams
- Hyperparameter curves
- Decision Tree visualizations
- Feature importance
- Robustness curves
- Bootstrap figures
- Model comparison figures
- Regression residuals
- Actual-versus-predicted charts
- Distribution-shift diagnostics
- Final Test tables

Inspect file integrity and readability.

Create one central, technically descriptive index:

`docs/FIGURE_AND_TABLE_INDEX.md`

For every report-relevant asset include:

- Question identifier
- Figure/table title
- Path
- File format
- Units
- Source phase
- Related CSV/config
- Report-section destination
- Whether it is a historical or Phase 9B supplementary result

Preserve both PNG and PDF versions where available.

Prepare machine-readable LaTeX asset references if helpful.

Do not insert scientific interpretations into figure captions.

We will later use the same figures in:

1. The LaTeX report
2. The GitHub repository
3. The submission ZIP

## 9. Initialize and prepare GitHub repository

The project currently has no Git repository.

We want a professional GitHub repository to host the project.

Suggested repository name:

`ceng463-machine-learning-midterm`

Do not include my student ID in the public repository name unless necessary.

Check GitHub CLI availability:

`gh --version`

Check login:

`gh auth status`

If GitHub CLI is missing, use the official supported installation path where permitted.

If GitHub authentication is required, prompt me to complete the interactive login securely.

Never ask me to paste an access token into chat.

Never print credentials.

Initialize Git locally if necessary.

Prepare a suitable `.gitignore`, excluding:

- `.venv/`
- Python caches
- pytest caches
- macOS metadata
- Temporary files
- Environment secrets
- Local machine configuration
- Unnecessary large caches
- Build-only LaTeX auxiliary files

Do NOT ignore required results, figures, scripts, documentation, frozen manifests or reproducibility assets.

Review the Git staged file list before pushing.

Check for:

- Secrets
- Credentials
- Personal/private information
- Oversized files
- Dataset redistribution restrictions
- Accidental unrelated files
- Unresolved license conflicts

Use a non-destructive workflow.

### Remote repository creation

Create a new repository using the authenticated GitHub account if access is available.

If all planned public files are safe and legally publishable, prepare the PUBLIC repository as requested.

If material licensing/privacy concerns remain unresolved, use a PRIVATE repository or stop before external publication, report exactly what requires approval, and do not expose restricted material.

If interaction is required for authentication or publication approval, pause at that point rather than bypassing the safeguard.

Do not change the visibility of an existing unrelated repository.

Publish only an approved safe manifest.

Push the reviewed project if all checks pass.

Verify the real repository URL and that files are accessible under the intended access policy.

Do not invent a GitHub link.

Save the verified URL in:

- README.md
- `docs/repository_info.md`
- Future report metadata/configuration

The report itself will be updated later, once written.

## 10. Prepare final submission package

Official filename:

`CENG463_Midterm_<STUDENT_ID>.zip`

Review the official PDF's submission requirements.

The final ZIP must contain:

1. LaTeX report source files.
2. Compiled report PDF.
3. Executable Python scripts and/or notebooks.
4. Dependency/environment files.
5. Reproduction instructions.
6. Saved tables and figures.
7. A compact hardware/software environment summary.
8. Repository URL within the report.

### What to do now

Since the report has not yet been written:

- Prepare all NON-REPORT deliverables.
- Create a clean staging structure.
- Create technical reproducibility documents.
- Include required scripts, configurations and evidence.
- Include the appropriate LLM disclosure records.
- Exclude `.venv` and disposable caches.
- Honor dataset licensing decisions.
- Make the future archive deterministic where feasible.

Create a packaging script, such as:

`scripts/build_submission.py`

This script must:

- Validate the required file set.
- Verify that the final LaTeX PDF exists.
- Verify that the LaTeX source exists.
- Verify the repository link.
- Verify required result assets.
- Exclude the environment/caches.
- Generate `CENG463_Midterm_<STUDENT_ID>.zip`.
- Produce a SHA-256 checksum.
- Validate the archive's contents.
- Fail clearly if the report is not yet present.

Also create:

`scripts/check_submission_readiness.py`

It should support a pre-report check that marks only the report files as EXPECTED/PENDING.

Do NOT create a misleading supposedly complete final ZIP without the report.

Instead, leave the package technically ready to build immediately after report completion.

The target is: once the LaTeX report and PDF are added, a single documented command generates the required ZIP.

Estimate final ZIP size.

Produce an archive-content manifest.

## 11. Technical corrections from Phase 9

Review the previously reported concerns:

- Missing dependency pins.
- Incorrect historical documentation path D-040.
- `oof_predictions.csv` explanatory metadata if necessary.
- Source and dataset licensing records.
- Missing LLM student-review fields.
- Q3(a) count-valued target note.
- Q3(c) training-versus-validation curves.
- Broken README links.
- Missing repository URL.
- Missing technical environment summary.

Fix only objective technical/documentation issues.

Preserve original historical decisions.

If a historical decision note contains an incorrect path, add a transparent correction or erratum rather than silently rewriting the original experimental record.

Do not reinterpret negative regression R² as a code bug.

Do not modify Test metrics.

Do not make unsupported causal claims about distribution shift.

## 12. Final integrity and checks

Before finalizing:

- Verify frozen file hashes.
- Verify saved models remain unchanged.
- Verify all frozen splits remain unchanged.
- Verify final Test results remain unchanged.
- Verify no held-out Test data was newly accessed.
- Verify original Phase 1–9 evidence remains unchanged.
- Run only safe tests which do not retrain models or reread held-out Test labels.
- Check README links.
- Check GitHub repository URL, if successfully published.
- Check dependency installation instructions.
- Check archive staging and packaging script.
- Check figures and tables.
- Check LLM disclosure records.
- Check dataset source/license documentation.

Report exact before/after integrity results.

## 13. Required outputs

Create:

`results/09b_final_preparation/`

With:

- `phase9b_summary.md`
- `q3_compliance_followup.md`
- `supplementary_figures/`
- `dependency_audit.md`
- `references_and_licenses_audit.md`
- `llm_records_review.md`
- `readme_review.md`
- `figure_table_manifest.csv`
- `github_publication_review.md`
- `submission_readiness.md`
- `submission_contents_manifest.csv`
- `final_integrity_report.md`

Also create or improve:

- README.md
- REPRODUCIBILITY.md
- ENVIRONMENT.md
- docs/FIGURE_AND_TABLE_INDEX.md
- docs/references/
- docs/repository_info.md
- requirements.txt (only if necessary)
- .gitignore
- scripts/build_submission.py
- scripts/check_submission_readiness.py

Preserve:

- All original prompts
- All LLM usage logs
- All experiment decisions
- All necessary code
- All scientific evidence
- All trained models
- All finalized Test results

Save this prompt in:

`docs/prompts/phase9b_final_technical_preparation_prompt.md`

Record this technical assistance session in the LLM usage log.

## 14. Final response — IN TURKISH

When finished, give me a clear, detailed but not unnecessarily long summary.

### A. Technical readiness

Which warnings from Phase 9 have been resolved?

Which remain?

### B. Q3(c)

Which existing plots were preserved?

Was a new Train-versus-Validation curve created?

Where is it?

If any new fit was necessary, clearly identify it as post-hoc and unrelated to model selection.

### C. Sources and licenses

Which exact sources were verified?

What are the correct dataset citations?

Can the underlying data legally be redistributed?

What remains uncertain?

### D. LLM disclosure

Explain the usage log and prompt archive in simple Turkish.

Summarize the 13 recorded prompts.

Explain which student-review fields need my input.

State what was included or excluded from the public repository.

### E. README and GitHub

Was the README improved?

Was a Git repository initialized?

Was a GitHub repository actually created?

Was the project pushed?

What is the verified repository URL?

If not completed, what exact human action is required?

### F. Figures and tables

How many figures and tables were verified?

Are they ready for LaTeX inclusion?

Are PNG and PDF variants preserved?

### G. Submission package

What is ready?

What is still missing?

What is the expected final ZIP filename?

How will the ZIP be generated after the report is written?

### H. Final integrity

How many safe tests passed?

Were any frozen results modified?

Were final Test sets left untouched?

### I. Final verdict

Choose:

- READY FOR REPORT AUTHORING
- READY WITH MINOR TECHNICAL WARNINGS
- BLOCKED BY TECHNICAL ISSUE

Do not write the scientific LaTeX report.

Do not begin a new experiment beyond the explicitly authorized Q3(c) supplementary diagnostic.

Do not fabricate data or scientific interpretations.

STOP when all permitted technical preparation work is finished.
