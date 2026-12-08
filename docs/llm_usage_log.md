# LLM usage log

This log records where an LLM assisted with the project, as the assignment requires.
The course rules allow LLM help for coding, debugging and environment setup. They do **not** allow it
for the scientific interpretation in the report. Add one entry per session.

---

## Session 1 — Phase 1 (2026-12-02)

- **Tool / model:** Claude Code (Anthropic), model Claude Opus 5.5.
- **Prompt:** stored verbatim in [`docs/prompts/phase1_prompt.md`](prompts/phase1_prompt.md).
- **What the assistant did:**
  - Inspected the project folder, the Python installations and the (absent) git repository.
    Created a local `.venv` (Python 3.12.4) and `requirements.txt`.
  - Created the directory structure, `.gitignore`, `pytest.ini` and `README.md`.
  - Wrote the data-loading module (`src/data/load_arff.py`) with two independent ARFF readers
    (scipy-based + plain-text cross-check).
  - Wrote the ARFF -> CSV conversion with verification and SHA-256 provenance (`src/data/convert.py`).
  - Wrote a full DOCX extractor (`src/data/docx_extract.py`). The feature rules in the DOCX are
    Office-Math equations that `python-docx` does not return. The extractor therefore reads the XML
    directly and checks that every text node was emitted.
  - Wrote the curated DOCX section -> ARFF attribute mapping and documentation-issue notes
    (`src/data/feature_metadata.py`). The generator writes `docs/dataset_feature_dictionary.md`.
  - Wrote the descriptive dataset audit (`src/data/audit.py`), the plots and the pytest suite (`tests/`).
  - Used a web-fetch sub-agent to read the UCI dataset page and record what it states and what it
    does not state (target and code meanings: not stated).
  - Ran the pipeline and the tests (71 passed). A deliberate corruption of a CSV copy was caught by
    the tests. The CSV was then regenerated, and its hash was identical to the original run.
- **What the assistant did NOT do:** no train/test split, no model training, no preprocessing of
  modelling data, no feature engineering, no scientific interpretation or report text.
- **Nature of the outputs:** all numbers in `results/01_dataset_audit/` are computed by code from the
  data files. The text in the generated Markdown files describes checks and points to source statements.
  Items listed "for manual investigation" are open questions, not conclusions.
- **Student review required:** the student should verify the documentation-issue notes in
  `src/data/feature_metadata.py` against the original DOCX before relying on them in the report.

---

## Session 2 — Phase 2 (2026-12-02)

- **Tool / model:** Claude Code (Anthropic), model Claude Opus 5.5.
- **Prompt:** stored verbatim in [`docs/prompts/phase2_prompt.md`](prompts/phase2_prompt.md).
- **Information supplied by the student (not verified by the assistant):** class interpretation
  `Result = -1` = Phishing, `1` = Legitimate ("after a separate documentation review"). Recorded with
  this provenance in `src/protocol/config.py`, `data/splits/split_config.json` and the feature dictionary.
- **What the assistant did:**
  - Implemented content-addressed feature-vector group IDs (`src/protocol/groups.py`).
  - Implemented four split strategies (random, stratified, group-aware stratified [primary], group
    shuffle [reference]), group-aware 5-fold CV inside Train, and descriptive split statistics
    (`src/protocol/splitting.py`).
  - Froze the primary split and CV folds in `data/splits/`. Wrote access helpers with safeguards
    (`src/protocol/split_io.py`), the Phase 2 runner and figures (`src/protocol/run_phase2.py`,
    `src/protocol/figures.py`), and 49 new tests.
  - Added descriptive checks: seed sensitivity (50 seeds) and near-duplicate (Hamming distance) exposure.
  - Ran the full suite (120 passed). A deliberately leaked manifest row was caught by the tests;
    the manifest was then restored.
- **What the assistant did NOT do:** no model training, no predictive metrics, no preprocessing
  fitted, no duplicate deletion, no label resolution, no feature selection, no Q1(d) leakage
  experiment, no report text.
- **Student review required:** decisions D-003 to D-009 and the open questions in
  `docs/experimental_decisions.md`.

---

## Session 3 — Phase 3 (2026-12-02)

- **Tool / model:** Claude Code (Anthropic), model Claude Opus 5.5.
- **Prompt:** stored verbatim in [`docs/prompts/phase3_prompt.md`](prompts/phase3_prompt.md).
- **Sources read:** project code and artifacts of Phases 1–2; the course PDF
  (`CENG463_Fall_2026_27_TakeHome.pdf`, local copy) to check the Q1 wording.
- **Information supplied by the student:** positive class `-1` (Phishing) for metrics.
- **What the assistant did:**
  - Implemented reusable preprocessing (`src/preprocessing/`): one-hot (main), ordinal (CategoricalNB),
    inactive numeric branch, model-family registry, runtime validation checks.
  - Implemented metrics with explicit `pos_label=-1` (`src/evaluation/metrics.py`).
  - Fixed the Q1(d) settings in the decision log (D-011) **before** the first run. A column-count
    typo in that entry (70 -> 68) was corrected before the run; k was unchanged.
  - Implemented and ran the Q1(d) experiment once with these settings (`src/experiments/q1d_leakage.py`).
    Result: identical metrics in both conditions. The setup was not changed afterwards. Descriptive
    selection diagnostics were added (D-013).
  - Built the Q1 evidence inventory (`src/reporting/q1_evidence.py`), figures, the entry point
    `src/run_phase3.py`, and 56 tests. Ran the suite (176 passed). Three deliberate code mutations
    (wrong pos_label, 0 treated as missing, production importing invalid code) were caught by the
    tests. The code was then restored.
- **What the assistant did NOT do:** no Q2/Q4/Q5 models, no tuning, no use of validation labels or
  test data, no feature dropping or engineering, no re-splitting, no scientific interpretation or
  report text. `q1_requirements_checklist.md` lists the discussion points the student must write.
- **Student review required:** D-010 to D-014 and the open questions in `docs/experimental_decisions.md`.

---

## Session 4 — Phase 3 extension: second Q1(d) demonstration (2026-12-02)

- **Tool / model:** Claude Code (Anthropic), model Claude Opus 5.5.
- **Prompt:** stored verbatim in [`docs/prompts/phase3b_target_leakage_prompt.md`](prompts/phase3b_target_leakage_prompt.md).
- **Chronology:** requested by the student after reviewing the zero difference of the first Q1(d)
  demonstration. Settings were written to the decision log (D-015) before the first run.
- **What the assistant did:**
  - Implemented `src/experiments/q1d_target_leakage.py` (isolated from production code): valid baseline
    (one-hot 68 columns -> LogisticRegression, same parameters as demonstration 1) vs DELIBERATELY INVALID —
    TARGET LEAKAGE (plus one column built from fit and held-out labels). No feature selection in either
    condition (assistant's design choice, so that the column is the only difference; student to confirm).
  - Added step 3b to `src/run_phase3.py`, a figure, the combined table of both demonstrations, threat T11
    and the updated Q1 checklist. Added 19 tests (195 passed). One mutation (leaked column given to the
    valid condition) was caught by 3 tests; the code was then restored.
  - Environment issue: macOS iCloud storage optimisation had evicted ~14,000 project/venv files (disk 96%
    full), which made Python imports hang. The student freed space; all files were downloaded again and
    every recorded hash was verified unchanged before running.
- **Verified unchanged:** demonstration 1 configuration and outputs (10 files byte-identical to the first
  Phase 3 run), raw data, processed CSV, frozen split, Phase 1/2 results. Intentionally updated:
  `validity_threats.csv`, `q1_requirements_checklist.md`, `phase3_technical_summary.md`, `phase3_provenance.json`.
- **What the assistant did NOT do:** no use of validation or test data, no tuning, no Phase 4 work, no
  interpretation or report text.

---

## Session 5 — Phase 4: Question 2 classification (2026-12-02)

- **Tool / model:** Claude Code (Anthropic), model Claude Opus 5.5.
- **Prompt:** stored verbatim in [`docs/prompts/phase4_prompt.md`](prompts/phase4_prompt.md).
- **Chronology:** search spaces, selection rule, class-weight intervention, error-analysis selection and
  threshold policy were written to the decision log (D-016 – D-020) before any Q2 model was trained.
  Post-run observations were added afterwards as D-021 without changing any setting.
- **What the assistant did:**
  - Implemented the production package `src/classification/` (models / search spaces, CV tuning with
    warning and failure capture, selection, refit + single validation evaluation, class-weight
    intervention, threshold analysis, error analysis, figures) and `src/run_phase4.py`; added Phase 4
    metric helpers to `src/evaluation/metrics.py` (existing functions unchanged).
  - Ran 37 configurations x 5 frozen folds (185 fits) on the training partition, refitted the four
    selected pipelines on Train and evaluated them once on validation; saved predictions, probabilities,
    pipelines (joblib), figures (PNG + PDF) and factual summaries.
  - Diagnosed an unexpected result (KNN uniform euclidean != manhattan, contrary to the pre-run note in
    D-016) and recorded the cause (tie handling among equidistant neighbours) in D-021.
  - Figures were rendered and inspected; layout problems (overlapping labels, axis range dominated by the
    Dummy baseline, ROC/PR drawing of the constant Dummy score) were fixed. Data values were not changed.
  - Added 55 tests (250 passed in total); 7 injected mutations were all caught; a rerun reproduced every
    output except timestamps / timing columns.
- **Verified unchanged:** raw files, processed CSV, frozen split, Phase 1–3 results (hashed before and after
  the run; `phase4_provenance.json`).
- **What the assistant did NOT do:** no test-set access, no resplitting, no change to data or features, no
  tree models, MLP, Q3 or Q5 work, no reuse of the leak feature or of `src/experiments`, no scientific
  interpretation or report text.

---

## Session 6 — Phase 5: Question 4 trees and ensembles (2026-12-03)

- **Tool / model:** Claude Code (Anthropic), model Claude Opus 5.5.
- **Prompt:** stored verbatim in [`docs/prompts/phase5_prompt.md`](prompts/phase5_prompt.md).
- **Chronology:** grids, fixed settings, selection reuse (D-017), training-metric / curve definitions, small-tree
  and decision-path rules, RF diversity quantities, feature-importance procedure and timing protocol were written
  to the decision log (D-022 – D-027) before any Q4 model was trained or scored. Only a timing-only benchmark
  (5 fits on CV fold 0, no metric computed) was run beforehand to size the grids.
- **What the assistant did:**
  - Implemented the production package `src/trees/` (models / grids, CV tuning with training-fold metrics,
    staged boosting and sub-forest curves, RF diversity, refit + single validation evaluation, small tree and
    decision paths, built-in vs permutation importance, timing benchmark, figures) and `src/run_phase5.py`.
  - Reused the Phase 4 selection rule and the Phase 4 k-NN configuration unchanged (no retuning); checked that
    the k-NN reproduces the Phase 4 CV fold metrics and validation predictions.
  - Ran the full pipeline twice (`python -m src.run_phase5`, exit 0, ~12 min each: 541 configurations x 5 folds,
    0 warnings, 0 failed fits). Run 1 vs run 2: same 89 files; 55 byte-identical (incl. all saved models); all 21
    differing CSVs equal after dropping timing columns; the other differences are PDF metadata, the two timing
    figures, `run_config.json`, the technical summary and the provenance file (timings / timestamps).
  - Full test suite: 313 passed (250 earlier + 63 new in `tests/test_phase5_trees.py`).
  - Fixed bugs found during development (parameter-key normalisation between memory and CSV values, NaN warning
    cells read from CSV) and figure layout issues found by rendering and inspecting every figure.
  - Recorded post-run observations without changing anything (D-028) and new open questions (11–15).
- **Verified unchanged:** raw files, processed CSV, frozen split, Phase 1–4 results (hashed before and after the
  run; `phase5_provenance.json`).
- **What the assistant did NOT do:** no test-set access, no resplitting, no change to data or features, no use of
  validation results or validation feature importance for tuning, no Phase 6 / Q5 work, no reuse of
  `src/experiments`, no scientific interpretation or report text.

---

## Session 7 — Phase 6: Question 3 regression on Gym Crowdedness (2026-12-03)

- **Tool / model:** Claude Code (Anthropic), model Claude Opus 5.5.
- **Prompt:** stored verbatim in [`docs/prompts/phase6_prompt.md`](prompts/phase6_prompt.md).
- **Chronology:** the CSV was not at the expected path; a byte-identical local copy was copied there (read-only)
  and documented (D-029). The audit ran first (all rows, descriptive). Task definition, temporal protocol,
  representations, grids, selection rule, complexity / regularization / residual / timing settings were written to
  the decision log (D-029 – D-036) and the split was frozen before any model was trained or scored. Before the
  full run, only timing checks were made (one RF fit; Lasso fit times on CV fold 4; no metric computed).
- **What the assistant did:**
  - Implemented the production package `src/regression/` (data access with hash checks and a guarded test
    partition, audit, chronological protocol, preprocessing representations, models / grids, CV tuning with
    training-fold metrics, refit + single validation evaluation, complexity curves, regularization analysis,
    residual analysis, timing, figures) and `src/run_phase6.py`.
  - Run 1 stopped in the figure stage (NaN for max_depth=None in the complexity table; a pandas dtype issue in
    code, not in the experiments). Fixed, together with three figure-layout issues found by rendering every
    figure. Run 2 and run 3 (`python -m src.run_phase6`, exit 0, ~3.4 min each): 273 configurations x 5 folds,
    0 failed fits, 0 warnings. Run 2 vs run 3: 106 files each; 72 byte-identical (incl. all saved models and all
    validation outputs); differences are timing fields, PDF metadata, the timing figure, provenance / summary
    files, and floating-point noise <= 3e-14 in the parallel Random Forest CV values (selection unchanged).
  - After seeing the validation results, checked them for a pipeline error with an independent refit outside the
    pipeline (CSV + manifest only); the level matched. Recorded the measured facts in D-037 without changing the
    protocol, grids or split; added open questions 16–19.
  - Full test suite: 360 passed (313 earlier + 47 new in `tests/test_phase6_regression.py`).
- **Verified unchanged:** Gym CSV (SHA-256), phishing raw / processed / split files, all Phase 1–5 results (hashed
  before and after each run; `phase6_provenance.json`).
- **What the assistant did NOT do:** no regression test-partition access, no resplitting of phishing data, no change
  to the Gym CSV, no removal of outliers or duplicates, no target transformation, no clipping in the main results,
  no grid change after validation, no Q2 / Q4 rework, no Q5 work, no reuse of `src/experiments`, no scientific
  interpretation or report text.

---

## Session 8 — Phase 6 independent regression audit (2026-12-03)

- **Tool / model:** Claude Code (Anthropic), model Claude Opus 5.5.
- **Prompt:** stored verbatim in [`docs/prompts/phase6_audit_prompt.md`](prompts/phase6_audit_prompt.md).
- **What the assistant did:**
  - Wrote `src/regression/independent_audit.py` and `src/run_phase6_audit.py` (`python -m src.run_phase6_audit`, ~17 s).
    The audit code reads the CSV and the frozen manifest directly, drops Test targets at load time, does not use the
    Phase 6 data, metrics or preprocessing modules for recomputation, and hashes all Phase 1–6 files before and after
    the run.
  - Recomputed metrics with NumPy and sklearn; built SSE / SST / R² breakdowns; rebuilt the linear design and refitted
    all six frozen configurations; ran row-alignment (42) and preprocessing (46) checks; ran per-row temporal checks;
    computed shift, sampling, gap, coverage and numerical-stability tables; computed diagnostic baselines (labelled
    DIAGNOSTIC ONLY); made 3 figures, rendered them and fixed two layout issues (legend overlap, line across hours with
    no data).
  - Two of its own checks were corrected during the audit: (1) the first RF row-order check was vacuous because Train
    raw order equals chronological order, so it was replaced by random permutations; (2) an exact OLS match was
    cross-checked with `pinv`, which found the solver-sensitivity observation.
  - Wrote `audit_findings.md` and `recommended_actions.md` (computations and classifications only), D-038, and open
    questions 20–21. Added `tests/test_phase6_independent_audit.py` (19 tests, including deliberate row-alignment and
    feature-order corruption).
- **Verified unchanged:** Gym CSV, all Phase 1–5 files, and all Phase 6 outputs listed in `phase6_provenance.json`
  (`audit_provenance.json`: 0 changed, 0 mismatching).
- **What the assistant did NOT do:** no Test targets read, no Test predictions, no change to configurations, grids,
  split or Phase 6 results, no tuning on Validation, no new model selected, no recommended action executed, no Phase
  7 work, no scientific interpretation.

---

## Session 9 — Phase 7A: Question 5(a–d) and preparation of 5(e) (2026-12-03)

- **Tool / model:** Claude Code (Anthropic), model Claude Opus 5.5.
- **Prompt:** stored verbatim in [`docs/prompts/phase7a_prompt.md`](prompts/phase7a_prompt.md).
- **Chronology:** the PDF (Q5, integrity rules), the saved Phase 4/5 artifacts, the split manifest and the existing code
  were inspected first. The Phase 7A protocol (D-039 – D-045) was written to the decision log before any Phase 7A
  computation.
  - One verification command used `get_xy("val")`, which loads all rows internally. The tool permission system
    blocked it before it ran. The check was then done against the saved Phase 4 row IDs and labels instead.
  - The first full run stopped at a figure (a matplotlib legend argument); the evidence files were regenerated in the
    next run. The second run failed its own check: the k-NN refit did not equal the saved predictions under the
    one-thread timing setting. The investigation found thread-dependent selection among equal-distance neighbours.
    It was recorded as D-046, and the check was changed to default threading; no model or result was changed.
- **What the assistant did:**
  - Implemented `src/selection/` (test-free loading and guard, candidate registry, CV / validation comparison,
    timing, robustness, bootstrap, multi-criteria scoring, sensitivity, figures), `src/run_phase7a.py` and the guarded
    but **not executed** `src/run_phase7b.py`.
  - Created a rubric and a PROVISIONAL configuration: equal weights, plus qualitative scores derived from the rubric
    descriptors and listed with the measurable facts used. All of it is labelled as not approved; no model was
    selected.
  - Rendered all 9 figures and fixed layout issues (label overlaps, grid over bars).
  - Added `tests/test_phase7a_selection.py` (23 tests). Full suite: 402 passed. Two full runs: all 30 deterministic
    outputs byte-identical.
- **Verified unchanged:** all data / split files and all Phase 1–6 result files (hashed before and after each run).
- **What the assistant did NOT do:** no test rows, labels or predictions read; no Phase 7B run; no retuning or refitting
  for predictions; no regression experiment; no change to the dataset, split or CV folds; no approval invented; no
  scientific interpretation or report text.

---

## Session 10 — Phase 7A pre-test selection review (2026-12-05)

- **Tool / model:** Claude Code (Anthropic), model Claude Opus 5.5.
- **Prompt:** stored verbatim in [`docs/prompts/phase7a_pretest_selection_review_prompt.md`](prompts/phase7a_pretest_selection_review_prompt.md).
- **Student decision recorded:** the criterion weights 0.40 / 0.25 / 0.15 / 0.05 / 0.10 / 0.05 (D-047). The assistant
  entered them in `model_selection_config.json` and set only `criteria_weights_approved`. `approved_by` stays empty;
  the qualitative scores and the normalization/rule flag are still unapproved.
- **What the assistant did:**
  - Copied the equal-weight selection outputs byte-identically to `selection_review/archive_equal_weight_provisional_run/`
    before any change.
  - Made the status labels in tables and figures follow the approval flags ("approved weights; qualitative scores
    PENDING approval").
  - Re-ran `python -m src.run_phase7a --stage selection`.
  - Wrote `src/selection/review.py`, `src/selection/review_figures.py` and `src/run_phase7a_review.py`. Added
    sensitivity scenarios beyond D-044 (emphasis, weight transfers, local Dirichlet, minimal weight change, single-score
    and rubric-boundary changes). These were designed after the approved-weight ranking had been previewed in memory;
    they cover the families the prompt lists.
  - Rendered the 4 review figures; fixed a column-label typo and a table-escaping error found while reading the outputs.
  - Added `tests/test_phase7a_selection_review.py` (12 tests; full suite 414 passed). Full suite run (see README).
- **Qualitative scoring text:** at the student's request, the assistant drafted the score justifications, uncertainties,
  neighbouring levels and three rubric-wording issues. No score was changed. They are marked PENDING STUDENT
  APPROVAL and must be reviewed by the student. The selection review document states computations and facts only;
  its "proposed highest-ranked candidate" is the mechanical MCDA output, not a recommendation adopted by the student.
- **Verified:**
  - Phase 7A evidence files (CV, validation, timing, robustness, bootstrap) are unchanged against the archived hashes.
  - Phase 1–6 and data files are unchanged.
  - Model artifacts are unchanged.
  - The selection-stage and review outputs are byte-identical across reruns. The only exception is the review
    manifest, which stores the timestamped hash of the frozen manifest.
  - Phase 7B still refuses and reads no data.
- **What the assistant did NOT do:** no test access; no Phase 7B run; no refit, retuning or new candidate; no change
  to the criteria, normalization, robustness metric, timing evidence or tie-break; no change to qualitative scores;
  no regression change; no report text.

---

## Session 11 — Phase 7B: final model freeze and one-time test evaluation (2026-12-05)

- **Tool / model:** Claude Code (Anthropic), model Claude Opus 5.5.
- **Prompt:** stored verbatim in [`docs/prompts/phase7b_prompt.md`](prompts/phase7b_prompt.md).
- **Student decisions recorded (D-048):** the student explicitly approved, in the conversation, the weights, the qualitative scores,
  the scoring rules and the Random Forest selection. The assistant first checked that the configuration matched these
  decisions, then set the approval flags. `approved_by` records "explicit student confirmation in the conversation"; no
  identity or signature was invented.
- **What the assistant did:**
  - Clarified the rubric wording (3 issues) without changing any score.
  - Re-ran `--stage selection`: Random Forest, 0.712313; ranking identical to the review.
  - Extended the manifest with the selection metadata.
  - Wrote the 12 pre-test checks and the one-time evaluation code in `src/run_phase7b.py`: exclusive start marker,
    read-only outputs, failure record, no automatic restart.
  - Added refusal guards to `run_phase7a` and `run_phase7a_review`.
  - Made the earlier tests state-robust; no test can trigger the evaluation.
  - Recorded D-048 before test access.
  - Ran the pre-test checks (all passed), then the one-time evaluation (completed once).
  - Wrote `src/run_phase7b_report.py`, `src/selection/final_analysis.py` and `src/selection/final_figures.py`. They
    read saved results only. They produce the unified and per-class tables, the bootstrap intervals, the RF error
    analysis, the distribution comparison and the figures.
  - Fixed one table-labelling bug and one figure overlap after the run; no number changed.
  - Added `tests/test_phase7b_final_test.py` (10 tests). Full suite 424 passed.
  - Recorded D-049.
- **Verified:**
  - The one-time outputs are unchanged against the execution-record hashes.
  - The metrics recompute from the saved predictions.
  - The selection was frozen before test access.
  - The model artifacts and the Phase 1–7A results are unchanged.
  - The guards refuse a rerun. This is verified by tests with test access blocked: the direct rerun command was
    blocked by the Claude Code permission classifier and was not executed.
- **What the assistant did NOT do:**
  - no second test evaluation;
  - no refit, retuning, threshold or representation change;
  - no change of the selected model after seeing the test results;
  - no website identities;
  - no scientific interpretation or discussion text;
  - no LaTeX report.

---

## Session 12 — Phase 8: Q3 final regression test evaluation (2026-12-06)

- **Tool / model:** Claude Code (Anthropic), model Claude Opus 5.5.
- **Prompt:** stored verbatim in [`docs/prompts/phase8_gym_final_test_prompt.md`](prompts/phase8_gym_final_test_prompt.md).
- **Student decisions recorded (D-050):** the official regression selection rule is the lowest Train CV MAE (the D-032
  primary metric applied across the six models), giving Random Forest. The policy is Train-only frozen models, no refit
  and no clipping, and the six models are evaluated once.
- **What the assistant did:**
  - Reviewed the Phase 6 decisions, configurations, artifacts, split, CV, validation outputs and audit. Found no
    conflicting selection or refit rule.
  - Wrote `src/regression/final_test.py` (Train / Validation loader that skips test rows at parse time; metrics) and
    `src/run_phase8.py` (freeze, 13 pre-test checks, one-time evaluation with an exclusive start marker, read-only outputs
    and a failure record).
  - Added refusal guards to `run_phase6` and `run_phase6_audit`.
  - Made two coexistence changes that alter no result: `protected_hashes` excludes `final_test/`, and the Phase 7B
    report's scan also allows the regression entry point.
  - Recorded D-050 before test access.
  - Fixed a bug in the new check 10 that made the first pre-test run fail; the gate refused and no test data was read.
  - Ran the checks (all passed) and the one-time evaluation (completed once).
  - Wrote `src/regression/final_analysis.py`, `src/regression/final_figures.py` and `src/run_phase8_report.py`. They
    read saved results only and produce the tables, the 7 figures and the documents.
  - Fixed figure-layout issues after the run; no number changed.
  - Added `tests/test_phase8_gym_final_test.py` (11 tests). Full suite 435 passed.
  - Recorded D-051.
- **Verified:**
  - The saved metrics recompute from the saved predictions (NumPy and sklearn).
  - All 9,304 test rows are evaluated once per model, aligned with their targets, in the same order for every model.
  - The artifacts, the Phase 6 and audit outputs, the classification Phase 7B outputs and the Phase 1–7A evidence are
    unchanged.
  - The guards refuse a rerun (tests with test access blocked).
- **What the assistant did NOT do:**
  - no second test evaluation; no refit, retuning, clipping or rounding;
  - no change of the official model after the test results;
  - no change to classification results;
  - no causal explanation of the distribution shift;
  - no scientific interpretation; no LaTeX report.

---

## Session 13 — Phase 9: project readiness audit and safe cleanup (2026-12-08)

- **Tool / model:** Claude Code (Anthropic), model Claude Opus 5.5.
- **Prompt:** stored verbatim in [`docs/prompts/phase9_project_readiness_audit_prompt.md`](prompts/phase9_project_readiness_audit_prompt.md).
- **What the assistant did (coding / environment / technical audit only):**
  - Located the official assignment PDF in `~/Downloads/`, copied it byte-identically to `docs/assignment/` and read
    all 5 pages.
  - Wrote a read-only audit tool, `src/run_phase9_audit.py` (with `src/audit/phase9_evidence.py`). Modes:
    - `--pre`: inventory with SHA-256 and categories A–D, sizes, a hash-record check of 1,701 recorded pairs, and
      integrity checks recomputed from SAVED outputs only;
    - `--evidence`: the 25-row requirements matrix, report-evidence manifest, figure and documentation-path checks;
    - `--apply-cleanup`;
    - `--post`.
  - Two generic web searches checked the UCI metadata and looked for the Gym dataset's public source. No project or
    personal data was sent.
  - Cleanup removed only disposable caches: 17 paths, 111 files, 2,662,643 bytes (`__pycache__`, `.pytest_cache`,
    four `.DS_Store`). `results/06_gym_regression/.DS_Store` was kept because the Phase 7A protected-input record
    lists it.
  - An aborted first cleanup attempt removed three of these paths (`.DS_Store`, `.pytest_cache`, `data/.DS_Store`)
    before a safety assertion stopped it and before the log was written. The run was fixed to log each removal
    immediately, and the three removals are documented in `cleanup_applied.csv`.
  - Post-cleanup checks:
    - 710 files compared with the snapshot, 0 unexpected changes;
    - all `src` modules import without side effects;
    - full test suite 435 passed (`PYTHONDONTWRITEBYTECODE=1`, `-p no:cacheprovider`);
    - an independent pre/post hash comparison confirmed that only disposable files were removed.
  - Updated README with objective technical information (stale status lines, directory tree, threat count, Phase 9
    section).
- **Verified:**
  - Raw data and both frozen partitions are unchanged.
  - Phase 7B and Phase 8 one-time outputs equal their execution-record hashes and are read-only.
  - Saved test metrics recompute from saved predictions: classification RF Accuracy 0.9621, Macro-F1 0.9616,
    confusion 704 / 33 / 30 / 897, GB Macro-F1 0.9617; regression RF MAE 12.38, RMSE 17.79, R² −0.552, Dummy MAE 18.66.
  - Both selections were frozen before test access.
- **Findings recorded for the student (no change made):**
  - Q3(a) integer-count target vs "continuous response" (PARTIAL);
  - Q3(c) curves use CV held-out folds, not the Validation partition (PARTIAL);
  - Gym dataset source and licence undocumented;
  - no git repository or link;
  - three direct imports unpinned;
  - Phase 1–5 runners unguarded;
  - D-040 cites a non-existent file;
  - the PDF deadline (2026-12-01) precedes the recorded session dates.
- **What the assistant did NOT do:**
  - no test evaluation (no one-time function called, no guard reset, no test data loaded through the loaders);
  - no retraining, retuning or re-run of any Phase 1–8 pipeline;
  - no change to raw data, splits, models, results, figures, decision log or earlier prompts / log entries;
  - no change to `requirements.txt`;
  - no git init, commit, push or publication; no ZIP;
  - no scientific interpretation; no report text.
- **Student review / changes:** [student to complete]

---

## Session 14 — Phase 9B: final technical readiness, GitHub publication, submission tooling (2026-12-08)

- **Tool / model:** Claude Code (Anthropic), model Claude Opus 5.5.
- **Prompt:** stored verbatim in [`docs/prompts/phase9b_final_technical_preparation_prompt.md`](prompts/phase9b_final_technical_preparation_prompt.md).
  The public copy has the student ID replaced by `<STUDENT_ID>`; the unredacted original is kept locally
  ([`docs/prompts/REDACTION_LOG.md`](prompts/REDACTION_LOG.md)).
- **Student decisions recorded (asked in the conversation before any commit):**
  - GitHub account Evrenali19;
  - public visibility;
  - redact the student ID in the public copy;
  - include the raw Gym CSV;
  - commit author e-mail = GitHub noreply address.

  The Q3(c) diagnostic and the dependency update were authorized in the prompt.
- **What the assistant did (coding / environment / technical documentation):**
  - Recorded SHA-256 hashes of all 734 project files before any change.
  - **Q3(c):**
    - Wrote and ran `src/run_phase9b_q3c_diagnostic.py`, a POST-HOC DESCRIPTIVE diagnostic: documented D-033
      configurations, fitted on Train, evaluated on Train and Validation. The Test partition was blocked and every
      partition request logged; no model was saved; nothing was used for selection.
    - The archived decision tree's Validation metrics were reproduced exactly.
    - The polynomial R² panel was first drawn on a hard-to-read symlog axis. The run's own outputs were deleted and
      regenerated with a linear axis; the data CSVs were byte-identical.
  - **Q3(a):** wrote `docs/q3_target_metadata.md` (target facts; compliance not claimed).
  - **Dependencies:**
    - pinned `threadpoolctl`, `lxml`, `pillow` (the installed versions); wrote `requirements-lock.txt`,
      `environment_snapshot.json` and `ENVIRONMENT.md`;
    - checked a fresh virtual environment (identical freeze).
  - **Provenance and licences:** checked public pages and APIs (UCI, DataCite, Crossref, Kaggle, OpenML, the
    author's Medium feed, library citation pages). No personal or project data was sent.
    - Downloaded the UCI archive: hashes identical to the local files.
    - Downloaded the OpenML Gym copy: it reproduces the local CSV byte for byte.
    - Wrote `docs/references/` (datasets, verified BibTeX, source verification, licences), `data/DATA_LICENSES.md`
      and `scripts/fetch_gym_dataset.py`.
  - **Scripts:**
    - `scripts/run_safe_tests.py`: static exclusion of tests that load held-out Test rows or train models;
    - `restore_read_only_permissions.py`, `build_figure_table_index.py` (78 figures, 50 tables; integrity and DPI
      checks; visual contact-sheet review);
    - `check_submission_readiness.py`, `build_submission.py` (refuses without the report; deterministic ZIP).
  - **Documentation:**
    - rewrote `README.md` (the old text was moved unchanged to `docs/PHASE_DOCUMENTATION.md`);
    - wrote `REPRODUCIBILITY.md` and the Phase 9B reports in `results/09b_final_preparation/`;
    - added D-052 and errata E-1 / E-2 to the decision log (original entries unchanged).
  - **Git and GitHub:**
    - `git init`; `.gitignore`; `.gitattributes` (`* -text`, after git warned it would convert the CRLF raw ARFF
      files); reviewed the staged files for secrets, personal data, sizes and licences;
    - local commit; clean-clone test (391 passed, 44 deselected);
    - created and pushed the public repository https://github.com/Evrenali19/ceng463-machine-learning-midterm and
      verified it (HTTP 200 without authentication, remote `main` = local `HEAD`).
- **Verified:**
  - All `results/` files (589) are unchanged against the pre-9B snapshot, including the saved models, splits and both
    one-time Test outputs (also checked against the execution records).
  - Only the six intended files changed (`final_integrity_report.md`).
  - Safe tests: 391 passed, 44 deselected.
- **What the assistant did NOT do:**
  - no Test access; no re-run of any Phase 1–9 runner or audit; no retuning or refitting of the original models;
  - no change to splits, models, results, selections or guards;
  - no deletion of evidence;
  - no scientific interpretation; no LaTeX report; no final ZIP (the report does not exist yet);
  - no licence for the project code (left to the student);
  - no "Student review / changes" text written for the student.
- **Student review / changes:** [student to complete]

---

<!-- Template for later sessions:
## Session N — Phase X (YYYY-MM-DD)
- Tool / model:
- Prompt: docs/prompts/phaseX_prompt.md
- What the assistant did:
- What the assistant did NOT do:
- Student review / changes:
-->
