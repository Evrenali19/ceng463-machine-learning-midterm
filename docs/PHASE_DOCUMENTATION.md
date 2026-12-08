# Phase documentation (README of Phases 1–9, preserved)

> This file is the project README as it stood at the end of Phase 9 (2026-12-08), moved here unchanged in Phase 9B
> when the top-level `README.md` was rewritten. It keeps the detailed per-phase commands, the directory tree and the
> generated-file table. Paths are relative to the repository root.
>
> Superseded statements (kept as written, corrected here):
> - "upstream source and licence not yet documented" (Gym Crowdedness): now documented in
>   `docs/references/datasets.md` and `docs/references/license_and_redistribution.md`.
> - `run_phase9_audit --evidence` / `--post` "(re-runnable)": after Phase 9 they would rewrite the archived Phase 9
>   evidence, so **do not re-run them**. See `REPRODUCIBILITY.md`.
> - "3 unpinned direct imports" and "repository link" (open items): resolved in Phase 9B (`requirements.txt`;
>   `docs/repository_info.md`).
> - Test counts: the full suite has 435 tests. Phase 9B adds `scripts/run_safe_tests.py` (safe subset).

---

# CENG463 Machine Learning — Take-Home Midterm

Code, data artefacts and documentation for the CENG463 take-home midterm.
Questions 1, 2, 4 and 5 use the **UCI Phishing Websites** dataset (classification). Question 3 uses the
**Gym Crowdedness** regression dataset (`data/raw/gym_crowdedness/data.csv`; upstream source and licence not yet
documented, see `results/09_project_readiness_audit/source_and_citation_audit.md`).

> Status (2026-12-08): **Phases 1–8 complete.** All experiments are finished, including the one-time test
> evaluations: Phase 7B (classification, 2026-12-05) and Phase 8 (regression, 2026-12-06). Both entry points now
> refuse to run. **Phase 9 readiness audit complete** (`results/09_project_readiness_audit/`). Remaining: the
> student-authored LaTeX report and the submission package.

## Dataset source

- UCI Machine Learning Repository, *Phishing Websites* (id 327):
  https://archive.ics.uci.edu/dataset/327/phishing+websites
- Creators: R. Mohammad, L. McCluskey (DOCX also lists F. Thabtah). DOI: `10.24432/C51W2X`.
  License: CC BY 4.0 (as stated on the UCI page).
- The original files are in `phishing+websites/` and are **never modified**. Their SHA-256 hashes are
  checked by `tests/test_raw_integrity.py`:
  - `Training Dataset.arff` — the dataset (11,055 rows, 30 features + `Result`)
  - `Phishing Websites Features.docx` — the feature documentation
  - `.old.arff` — hidden file shipped in the UCI zip. Documented in the audit, **not used**.

## Directory structure

```text
ML Take Home Midterm/
├── phishing+websites/            # original UCI files (read-only by convention)
├── data/raw/gym_crowdedness/data.csv  # Q3 regression dataset (read-only copy; SHA-256 checked)
├── data/processed/               # generated: faithful CSV + provenance.json
├── data/splits/                  # generated: FROZEN split manifest, strategy assignments, config
├── src/
│   ├── data/
│   │   ├── paths.py              # all project paths (pathlib, relative to project root)
│   │   ├── load_arff.py          # reusable loaders (scipy ARFF, raw-text ARFF, processed CSV)
│   │   ├── convert.py            # ARFF -> CSV + verification + provenance
│   │   ├── docx_extract.py       # complete DOCX extraction (incl. Office-Math rules)
│   │   ├── feature_metadata.py   # curated DOCX section <-> ARFF name mapping + doc notes
│   │   ├── feature_dictionary.py # generates docs/dataset_feature_dictionary.md
│   │   └── audit.py              # descriptive dataset audit + plots
│   ├── protocol/
│   │   ├── config.py             # seed, ratios, strategies, CV, target mapping + provenance
│   │   ├── groups.py             # feature-vector group IDs (metadata only)
│   │   ├── splitting.py          # split strategies, CV assignment, split statistics
│   │   ├── split_io.py           # frozen-split access for later phases (get_xy, cv_splits)
│   │   ├── figures.py            # Phase 2 figures
│   │   └── run_phase2.py         # runs the whole Phase 2 pipeline
│   ├── preprocessing/            # PRODUCTION preprocessing (Q1(c); reused in Q2, Q4, Q5)
│   │   ├── schema.py             # categorical/numeric predictors, ARFF-declared code sets
│   │   ├── pipelines.py          # build_preprocessor(), model-family registry
│   │   └── validation.py         # runtime checks -> preprocessing_validation.json
│   ├── evaluation/metrics.py     # metrics with explicit pos_label = -1 (Phishing)
│   ├── experiments/              # experiments; q1d_leakage.py holds DELIBERATELY INVALID code
│   │   ├── q1d_leakage.py        # Q1(d) demo 1: global feature-selection leakage (training CV only)
│   │   ├── q1d_target_leakage.py # Q1(d) demo 2: artificial target-derived feature (added after demo 1)
│   │   └── phase3_figures.py     # Phase 3 figures
│   ├── reporting/q1_evidence.py  # Q1 audit table, validity threats, requirement checklist
│   ├── classification/           # PRODUCTION Q2 code (never imports src/experiments)
│   │   ├── models.py             # model families, representations, search spaces (D-016)
│   │   ├── tuning.py             # frozen-fold CV, warning/failure capture, selection rule (D-017)
│   │   ├── evaluate.py           # refit on Train, single validation evaluation, model saving
│   │   ├── imbalance.py          # Q2(d) class-weight intervention (D-018)
│   │   ├── threshold.py          # threshold analysis on training OOF probabilities (D-020)
│   │   ├── error_analysis.py     # Q2(e) error tables (D-019)
│   │   └── figures.py            # Phase 4 figures (PNG + PDF)
│   ├── run_phase1.py             # runs the whole Phase 1 pipeline
│   ├── run_phase3.py             # runs the whole Phase 3 pipeline
│   ├── trees/                    # PRODUCTION Q4 code (never imports src/experiments)
│   │   ├── models.py             # tree/ensemble families, grids, k-NN reference (D-022)
│   │   ├── tuning.py             # frozen-fold CV with training-fold metrics, selection (D-017, D-023)
│   │   ├── curves.py             # staged boosting / sub-forest curves, RF diversity (D-023, D-025)
│   │   ├── evaluate.py           # refit on Train, single validation evaluation, model saving
│   │   ├── interpret.py          # small tree, decision paths in original-feature terms (D-024)
│   │   ├── importance.py         # built-in vs validation permutation importance (D-026)
│   │   ├── timing.py             # repeated single-threaded timing benchmark (D-027)
│   │   └── figures.py            # Phase 5 figures (PNG + PDF)
│   ├── regression/               # PRODUCTION Q3 code, Gym Crowdedness (never imports src/experiments)
│   │   ├── data.py               # raw loading + hash check, frozen-split access (test guarded)
│   │   ├── audit.py              # Phase 6A descriptive audit (D-029)
│   │   ├── protocol.py           # chronological day-aligned split + expanding-window CV (D-030)
│   │   ├── preprocessing.py      # tree_raw / linear_raw / linear_onehot / linear_cyclical (D-031)
│   │   ├── models.py, tuning.py  # grids (D-032), CV with training-fold metrics, selection by CV MAE
│   │   ├── evaluate.py           # refit on Train, single validation evaluation, model saving
│   │   ├── complexity.py         # DT depth and polynomial-degree curves (D-033)
│   │   ├── regularization.py     # coefficient paths, OLS/Ridge/Lasso comparison, VIF, rank (D-034)
│   │   ├── residuals.py          # large residuals, pattern tables, clipping intervention (D-035)
│   │   ├── timing.py             # timing benchmark (D-036)
│   │   ├── figures.py            # Phase 6 figures (PNG + PDF)
│   │   ├── independent_audit.py  # independent Phase 6 audit computations (D-038)
│   │   └── final_test.py, final_analysis.py, final_figures.py  # Phase 8 helpers (no test access outside run_phase8)
│   ├── selection/                # PRODUCTION Q5 code, Phase 7A (never requests the test partition)
│   │   ├── data.py               # test-free loading (test rows skipped at parse time), guard, candidate registry (D-039)
│   │   ├── compare.py            # CV / validation comparison from saved files, standardized timing (D-040)
│   │   ├── robustness.py         # missing-feature (NaN) masks and evaluation (D-041)
│   │   ├── bootstrap.py          # paired group / row bootstrap (D-042)
│   │   ├── mcda.py, config_template.py  # multi-criteria scoring, rubric, sensitivity analysis (D-043, D-044)
│   │   ├── figures.py            # Phase 7A figures (PNG + PDF)
│   │   ├── review.py             # pre-test selection review computations (D-047)
│   │   ├── review_figures.py     # selection-review figures
│   │   └── final_analysis.py, final_figures.py  # Phase 7B post-hoc analysis of saved outputs
│   ├── run_phase4.py             # runs the whole Phase 4 pipeline
│   ├── run_phase5.py             # runs the whole Phase 5 pipeline
│   ├── run_phase6.py             # runs the whole Phase 6 pipeline (Q3)
│   ├── run_phase6_audit.py       # independent Phase 6 regression audit (writes only independent_audit/)
│   ├── run_phase7a.py            # Phase 7A: Q5(a-d) + pre-test freeze (no test access)
│   ├── run_phase7a_review.py     # Phase 7A pre-test selection review (writes only selection_review/)
│   ├── run_phase7b.py            # Phase 7B: one-time classification test evaluation (EXECUTED ONCE; now refuses)
│   ├── run_phase7b_report.py     # Phase 7B post-hoc analysis of the SAVED test outputs (no predict)
│   ├── run_phase8.py             # Phase 8: one-time regression test evaluation (EXECUTED ONCE; now refuses)
│   ├── run_phase8_report.py      # Phase 8 post-hoc analysis of the SAVED test outputs (no predict)
│   ├── run_phase9_audit.py       # Phase 9 read-only readiness audit + safe cache cleanup
│   └── audit/phase9_evidence.py  # Phase 9 requirements matrix and report-evidence manifest (data)
├── experiments/                  # later phases (Q1, Q2, Q4, Q5; Q3 regression)
├── notebooks/                    # optional exploration (not required for reproduction)
├── results/01_dataset_audit/     # generated audit artefacts
├── results/02_experimental_protocol/  # generated split comparison + protocol artefacts
├── results/03_preprocessing_and_leakage/  # generated preprocessing checks, Q1(d) results, Q1 evidence
├── results/04_classification/    # generated Q2 tuning, validation, imbalance, threshold, error analysis
├── results/05_trees_and_ensembles/  # generated Q4 tuning, curves, validation, DT/RF/boosting, importance, timing
├── results/06_gym_regression/    # generated Q3 audit, split, tuning, validation, complexity, regularization, residuals
├── results/07_robustness_model_selection/  # generated Q5: comparison, robustness, bootstrap, selection, sensitivity, freeze, final_test_phase7b/
├── results/09_project_readiness_audit/     # Phase 9 audit outputs (inventory, requirements matrix, readiness, cleanup logs)
├── docs/
│   ├── dataset_feature_dictionary.md   # generated feature dictionary
│   ├── source_extracts/                # generated verbatim DOCX dump (.md + .json)
│   ├── assignment/                     # official assignment PDF (copy, Phase 9)
│   ├── experimental_decisions.md       # decision log D-001 ... D-051 + open questions
│   ├── llm_usage_log.md                # LLM-assistance disclosure (Sessions 1-13)
│   └── prompts/                        # verbatim prompts, Phases 1-9 (13 files)
├── report/                       # final report (later; written by the student)
├── tests/                        # pytest validation suite
├── requirements.txt
├── pytest.ini
└── .gitignore
```

## Environment setup

Requires Python 3.12 (tested with 3.12.4 on macOS). From the project root:

```bash
python3.12 -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

## Reproducing Phase 1

From the project root, with the virtual environment active:

```bash
python -m src.run_phase1     # conversion -> DOCX extraction -> feature dictionary -> audit
python -m pytest             # full test suite
```

Individual steps can also be run on their own:

```bash
python -m src.data.convert              # data/processed/phishing_websites.csv + provenance.json
python -m src.data.docx_extract         # docs/source_extracts/docx_full_extraction.{md,json}
python -m src.data.feature_dictionary   # docs/dataset_feature_dictionary.md
python -m src.data.audit                # results/01_dataset_audit/*
```

All outputs are deterministic. Re-running conversion reproduces the same CSV SHA-256
(`685e9fbd…0d72`, recorded in `data/processed/provenance.json`).

## Reproducing Phase 2

```bash
python -m src.protocol.run_phase2   # ~1.5 min (includes a 50-seed sensitivity check)
python -m pytest                    # full suite: 120 tests
```

Phase 2 reads `data/processed/phishing_websites.csv` and refuses to run if its hash differs from
`data/processed/provenance.json`. Re-running reproduces the frozen manifest exactly (tested).

## Reproducing Phase 3

```bash
python -m src.run_phase3    # ~3 s: provenance -> preprocessing checks -> Q1(d) demo 1 -> demo 2 -> evidence -> output validation
python -m pytest            # full suite (250 tests after Phase 4)
```

`run_phase3` verifies the raw, processed and frozen-split hashes first and refuses to run if any
differ. It records the hashes of all 38 read-only inputs (raw files, CSV, split, Phase 1/2 results)
and checks after the run that none changed. It lives at `src/` because it imports both production
code and the deliberately invalid experiment, which must stay in separate packages (enforced by a test).

## Reproducing Phase 4

```bash
python -m src.run_phase4    # ~12 s: provenance -> 37 configs x 5 folds -> selection -> validation -> imbalance -> threshold -> errors -> figures
python -m pytest            # full suite: 250 tests after Phase 4 (313 after Phase 5)
```

`run_phase4` verifies raw / processed / split hashes, hashes every Phase 1–3 artifact before and after the
run, uses only the training partition (frozen 5 folds) for tuning, and evaluates each selected model once
on validation. Settings were fixed in advance (D-016 – D-020); post-run observations are in D-021. Results
are deterministic except the timing columns. Saved pipelines: `results/04_classification/models/*.joblib`
(load with `joblib.load`; sklearn version in the matching `.json`).

## Reproducing Phase 5

```bash
python -m src.run_phase5    # ~11-13 min: provenance -> 541 configs x 5 folds (+ curves, RF diversity) -> selection -> validation -> DT / RF / boosting analyses -> importance -> timing -> figures
python -m pytest            # full suite: 313 tests after Phase 5 (379 after Phase 6 + audit, 402 after Phase 7A, 414 after the selection review, 424 after Phase 7B, 435 after Phase 8)
```

`run_phase5` verifies raw / processed / split hashes and every Phase 1–4 artifact before and after the run,
tunes only on the training partition (frozen 5 folds, D-017 rule unchanged), evaluates each selected model once
on validation, and checks that the Phase 4 k-NN reference reproduces its Phase 4 CV fold metrics and validation
predictions. Settings were fixed in advance (D-022 – D-027); post-run observations are in D-028. Results are
deterministic except the timing columns. Saved pipelines: `results/05_trees_and_ensembles/models/*.joblib`.

## Reproducing Phase 6 (Question 3, Gym Crowdedness regression)

```bash
python -m src.run_phase6                 # ~3.5 min: provenance -> audit -> frozen chronological split -> 273 configs x 5 expanding folds -> selection by CV MAE -> validation -> complexity -> regularization -> residuals -> timing -> figures
python -m src.run_phase6 --stage audit   # audit + split only (no model)
python -m src.run_phase6_audit           # ~17 s: independent audit (needs the run_phase6 outputs; writes only independent_audit/)
python -m pytest                         # full suite: 435 tests (after Phase 8)
```

Dataset: `data/raw/gym_crowdedness/data.csv` (62,184 rows; SHA-256 checked on every load; never modified). Target
`number_people` (integer count, used unchanged; see D-029). The split is chronological by whole local dates
(70.04 / 15.00 / 14.96 %), frozen in `results/06_gym_regression/splits/` on first run and verified afterwards; CV is
a 5-fold expanding window inside Train (D-030). The regression test partition is guarded (`GymTestAccessError`); it was
not accessed in Phase 6 and was evaluated once in Phase 8 (below). `run_phase6` hashes every Phase 1–5 artifact before and after the run. Settings were fixed before
any model (D-029 – D-036); post-run observations are in D-037. Results are deterministic except timing columns and
floating-point noise (<= 3e-14) in the parallel Random Forest CV values; selection, validation results and saved
models are identical between runs. Saved pipelines: `results/06_gym_regression/models/*.joblib`.

Independent audit (D-038, prompt `docs/prompts/phase6_audit_prompt.md`): `run_phase6_audit` recomputes metrics with
NumPy, refits the six frozen configurations outside the Phase 6 pipeline, checks row alignment, preprocessing and
temporal features, and tabulates the Train/Validation shift. It drops Test targets at load, makes no Test prediction,
and verifies that no Phase 1–6 file changed. Findings: `results/06_gym_regression/independent_audit/audit_findings.md`;
proposed actions (none executed): `recommended_actions.md`.

## Reproducing Phase 7A (Question 5 a–d, preparation of e; NO test evaluation)

```bash
python -m src.run_phase7a                    # ~40 s: candidate comparison, timing, missing-feature robustness, bootstrap, multi-criteria scoring, sensitivity, pre-test freeze manifest
python -m src.run_phase7a --stage selection  # ~1 s: re-score from the SAVED evidence after editing model_selection_config.json (does not re-time)
python -m src.run_phase7a_review             # ~5 s: pre-test selection review (D-047; run after --stage selection)
python -m pytest                             # full suite: 435 tests (after Phase 8)
```

Candidates: Logistic Regression and k-NN (Q2, `results/04_classification/models/`), Decision Tree, Random Forest and
Gradient Boosting (Q4, `results/05_trees_and_ensembles/models/`), used as saved (not refitted or retuned; D-039).
During the run, the shared loaders that read all rows are blocked, and test rows are skipped while the CSV is parsed.
Settings were fixed before running (D-039 – D-045); post-run observation D-046 (k-NN thread-dependent ties).
**Selection review (D-047, 2026-12-05):** the student approved the criterion weights 0.40 / 0.25 / 0.15 / 0.05 / 0.10 /
0.05, recorded in `results/07_robustness_model_selection/model_selection/model_selection_config.json`. The qualitative
scores are **PENDING STUDENT APPROVAL**, and the normalization/rule approval flag is not set. The review
(`results/07_robustness_model_selection/selection_review/`) holds:
- the approved weights;
- the qualitative-score review;
- the revised ranking and contributions, with a worked calculation;
- the comparison with the equal-weight run (archived byte-identically in `archive_equal_weight_provisional_run/`);
- additional sensitivity scenarios;
- a reviewable manifest (`updated_pretest_manifest.json`) and 4 figures.

At review time no model was selected. The selection was frozen later, after the student's final approval (D-048; see
Phase 7B below). After Phase 7B, `run_phase7a` and `run_phase7a_review` refuse to run, so the frozen evidence is kept. Byte-identical between runs: all outputs except the timing tables and the files derived
from them, and the review manifest (which stores the frozen manifest's timestamped hash).

## Reproducing Phase 7B (Question 5 e: frozen selection, one-time test evaluation)

**Executed once on 2026-12-05 (D-048, D-049). It cannot be repeated.** Commands, in the order they were run:

```bash
python -m src.run_phase7a --stage selection                    # froze the approved selection: pretest_selected_model = random_forest (now refuses)
python -m src.run_phase7b --pretest-checks-only                # 12 mandatory checks, no test data read (now refuses)
python -m src.run_phase7b --confirm-one-time-test-evaluation   # the ONLY test access; executed once (now refuses)
python -m src.run_phase7b_report                               # re-runnable: analysis of the SAVED results only (no predict)
python -m pytest                                               # full suite: 435 tests
```

- Approvals: the student approved them in the conversation (prompt `docs/prompts/phase7b_prompt.md`): the weights,
  the qualitative scores and the scoring rules. They are recorded in `model_selection/model_selection_config.json`.
- Selection: **Random Forest**, frozen before test access (`pretest_freeze/pretest_freeze_manifest.json`). It stays the
  official selection whatever the test results.
- Candidates: the five saved Train-only pipelines, used without refit, retuning or threshold change, under the
  unchanged `predict()` rule.
- One-time protection:
  - `final_test_phase7b/EXECUTION_STARTED.json` was created exclusively before data access;
  - outputs are read-only, with their SHA-256 in `phase7b_execution_record.json`;
  - the entry points refuse to run again.
- `final_test_phase7b/evaluation/`: the raw one-time outputs (metrics, per-class metrics, confusion matrices,
  predictions and probabilities, inference times, test rows, metric configuration).
- `final_test_phase7b/analysis/`:
  - the unified CV / Validation / Test table, with the official selection ranking and a separate descriptive test ranking;
  - per-class tables; descriptive group-bootstrap intervals;
  - the Random Forest error analysis; the Validation-vs-Test feature-distribution comparison;
  - 5 figures (PNG 300 dpi + PDF);
  - the methodology, technical summary, requirements checklist, integrity report and reproducibility metadata.

## Reproducing Phase 8 (Question 3 final regression test evaluation)

**Executed once on 2026-12-06 (D-050, D-051). It cannot be repeated.** Commands, in the order they were run:

```bash
python -m src.run_phase8 --freeze-selection                    # official selection: Random Forest (lowest Train CV MAE); now refuses
python -m src.run_phase8 --pretest-checks-only                 # 12 mandatory checks + Phase 7B immutability; no test data (now refuses)
python -m src.run_phase8 --confirm-one-time-test-evaluation    # the ONLY regression test access; executed once (now refuses)
python -m src.run_phase8_report                                # re-runnable: analysis of the SAVED results only (no predict)
python -m pytest                                               # full suite: 435 tests
```

- Models: the six saved Phase 6 pipelines (fitted on Train only), unchanged. No refit, no retuning, no Train+Validation
  fit; predictions are neither rounded nor clipped.
- Official selection: Random Forest (n_estimators 50, max_depth 10, min_samples_leaf 20). It is fixed before test access
  and is not changed by the test results. Best by Validation MAE: Dummy, which is not a selection criterion.
- One-time protection: `final_test/EXECUTION_STARTED.json` was created exclusively before data access; outputs are
  read-only. `run_phase8`, `run_phase6` and `run_phase6_audit` refuse to run afterwards.
- `results/06_gym_regression/final_test/evaluation/`: the raw one-time outputs (metrics, predictions, test rows,
  inference times, metric configuration).
- `results/06_gym_regression/final_test/analysis/`:
  - the unified CV / Validation / Test table and the R² decomposition;
  - date-block bootstrap intervals;
  - the Random Forest residual analysis (subgroups, daily trend, largest errors);
  - the Train / Validation / Test distribution comparison;
  - 7 figures (PNG 300 dpi + PDF);
  - the methodology, technical summary, requirements checklist, integrity report and reproducibility metadata.

## Phase 9 — project readiness audit and safe cleanup (2026-12-08)

Prompt: `docs/prompts/phase9_project_readiness_audit_prompt.md`. The audit is read-only with respect to every
Phase 1–8 artifact. It calls no loader, model or test-evaluation function, and writes only to
`results/09_project_readiness_audit/`.

```bash
PYTHONDONTWRITEBYTECODE=1 python -m src.run_phase9_audit --pre            # inventory, sizes, hash records, saved-output integrity (refuses after cleanup)
PYTHONDONTWRITEBYTECODE=1 python -m src.run_phase9_audit --evidence       # requirements matrix, report manifest, figure / doc-path checks (re-runnable)
PYTHONDONTWRITEBYTECODE=1 python -m src.run_phase9_audit --apply-cleanup  # removes only __pycache__ / .pytest_cache / .DS_Store rows of the dry run (once)
PYTHONDONTWRITEBYTECODE=1 python -m src.run_phase9_audit --post           # hash comparison vs snapshot, imports, full test suite (re-runnable)
```

Objective results:
- 25 sub-questions: 23 COMPLETE and 2 PARTIAL (Q3(a): integer-count target vs "continuous response"; Q3(c): curves
  use CV held-out folds, not the Validation partition).
- Saved test metrics recompute from the saved predictions.
- Cleanup: 17 paths, 111 files, 2.66 MB of caches. `results/06_gym_regression/.DS_Store` was kept because it is
  hash-recorded.
- 0 protected files changed; 435 tests pass.
- Open technical items: Gym dataset source / licence; repository link; 3 unpinned direct imports (`threadpoolctl`,
  `lxml`, `pillow`).
- **Do not re-run `run_phase1` … `run_phase5` in this working tree.** They have no guard and would rewrite
  hash-recorded outputs; use an independent copy (`reproducibility_audit.md`).
- Full list: `results/09_project_readiness_audit/audit_summary.md` and `remaining_student_actions.md`.

### Using the preprocessing in later phases

```python
from sklearn.pipeline import Pipeline
from sklearn.model_selection import GridSearchCV
from src.preprocessing.pipelines import build_preprocessor, preprocessor_for_family
from src.evaluation.metrics import classification_metrics      # pos_label = -1
from src.protocol.split_io import get_xy, cv_splits

X_train, y_train = get_xy("train")
pipe = Pipeline([("prep", build_preprocessor("onehot")), ("clf", ...)])   # fitted per CV fit set
GridSearchCV(pipe, param_grid, cv=cv_splits(), scoring="f1_macro").fit(X_train, y_train)
# CategoricalNB: preprocessor_for_family("categorical_nb") + CategoricalNB(min_categories=4)
```

Never import from `src/experiments/q1d_leakage.py` or `src/experiments/q1d_target_leakage.py` in later
experiments. The artificial column `leaked_target_is_phishing` exists only inside the second module; it is
never written to the dataset, and the production preprocessor drops any column it does not know.

### Q1(d): two demonstrations

1. **Global supervised feature selection** (pre-registered, D-011): measured difference 0.
2. **Artificial target-derived feature** (D-015): **added after demonstration 1 showed a zero difference**.
   Outputs in `results/03_preprocessing_and_leakage/target_leakage_demo/`; both side by side in
   `target_leakage_demo/q1d_demonstrations_comparison.md`.

### Using the frozen split in later phases

```python
from src.protocol.split_io import get_xy, cv_splits
X_train, y_train = get_xy("train")            # 30 original features only
X_val, y_val = get_xy("val")
folds = cv_splits()                           # 5 group-aware (fit, held-out) index pairs
# GridSearchCV(Pipeline([...]), param_grid, cv=folds).fit(X_train, y_train)
X_test, y_test = get_xy("test", allow_test=True)   # final evaluation only; ALREADY EXECUTED ONCE (Phase 7B), never call again
```

## Generated files

| File | Content |
|---|---|
| `data/processed/phishing_websites.csv` | Faithful conversion of the ARFF: 11,055 rows x 31 columns, original codes, original row order, no index column, UTF-8, LF |
| `data/processed/provenance.json` | SHA-256 of raw and processed files, verification checks, type-change note, package versions |
| `docs/dataset_feature_dictionary.md` | Every feature: DOCX rule (verbatim), outcome labels, ARFF codes, observed counts, type, documentation issues. Evidence-tagged [DOCX]/[ARFF]/[INFERRED]/[UNKNOWN] |
| `docs/source_extracts/docx_full_extraction.md` / `.json` | Verbatim reading-order dump of the whole DOCX (paragraphs, tables, equations, citations, bibliography) |
| `results/01_dataset_audit/dataset_audit.md` | Readable audit report |
| `results/01_dataset_audit/dataset_summary.json` | Machine-readable summary |
| `results/01_dataset_audit/feature_profile.csv` | Per-column type, declared/observed codes, counts, shares, flags, DOCX outcome count |
| `results/01_dataset_audit/class_distribution.csv` / `.png` | Target counts and percentages (+ 300-dpi plot) |
| `results/01_dataset_audit/missing_values.csv` | Missing-value profile (NaN, `?`, empty, non-integer tokens) |
| `results/01_dataset_audit/duplicate_summary.csv` | Exact duplicates, duplicate feature vectors, label conflicts, identical/negated columns |
| `results/01_dataset_audit/conflicting_label_groups.csv` | Each feature vector seen with both labels, with row indices |
| `results/01_dataset_audit/domain_violations.csv` | One row per column x check. Status shows "OK (no violations)" when empty |
| `results/01_dataset_audit/documentation_consistency.csv` | DOCX outcome count vs ARFF codes per feature |
| `results/01_dataset_audit/feature_target_crosstab.csv` | Class counts per feature code |
| `results/01_dataset_audit/feature_target_association.csv` | Cramér's V, mutual information, polarity, review flags (descriptive only) |
| `results/01_dataset_audit/feature_pairwise_cramers_v.csv` | 30 x 30 feature-feature association matrix |
| `results/01_dataset_audit/row_order_class_balance.csv` | Class share per tenth of the file (row-order check) |
| `results/01_dataset_audit/feature_value_distributions.png` | Code shares for all 30 features (300 dpi) |
| `data/splits/primary_split_manifest.csv` | **Frozen** primary split: row_id, group_id, group_index, group_size, group_is_conflicting, partition, cv_fold |
| `data/splits/strategy_comparison_assignments.csv` | Row-level assignments of strategies A-D (seed 42) |
| `data/splits/split_config.json` / `split_provenance.json` | Methods, seed, ratios, CV, target mapping + provenance / hashes, versions |
| `results/02_experimental_protocol/experimental_protocol.md` | Readable Phase 2 protocol and all statistics |
| `results/02_experimental_protocol/split_comparison.csv` / `.png` | Sizes, class deviation and overlap per strategy |
| `results/02_experimental_protocol/split_class_distributions.csv` | Class counts / shares / deviations per strategy x partition |
| `results/02_experimental_protocol/class_proportion_comparison.png` | Class share per partition and strategy |
| `results/02_experimental_protocol/group_overlap_analysis.csv` | Shared groups and rows (exact-row vs label-conflict) per partition pair |
| `results/02_experimental_protocol/partition_duplicate_statistics.csv` | Within-partition duplicates / conflicts per strategy |
| `results/02_experimental_protocol/duplicate_group_summary.csv`, `group_size_distribution.csv` | Feature-vector group statistics |
| `results/02_experimental_protocol/conflicting_label_group_summary.csv` | The 64 conflicting groups with class composition, partition, fold |
| `results/02_experimental_protocol/cv_fold_summary.csv` | 5-fold CV sizes, class balance, group disjointness |
| `results/02_experimental_protocol/near_duplicate_analysis.csv` | Min Hamming distance of val/test vectors to Train |
| `results/02_experimental_protocol/split_seed_sensitivity.csv` | Strategy statistics over seeds 0-49 (descriptive) |
| `results/02_experimental_protocol/experimental_protocol_diagram.png` | Protocol diagram |
| `results/03_preprocessing_and_leakage/preprocessing_config.json` | Predictors, code sets, representations, model-family preprocessing, Q1(d) settings, input provenance |
| `results/03_preprocessing_and_leakage/feature_encoding_summary.csv` | Per feature: codes, one-hot columns, ordinal mapping, train counts, smallest level count in any CV fit set |
| `results/03_preprocessing_and_leakage/preprocessing_validation.json` | 11 runtime checks (column isolation, zero category, unknowns, fit boundaries, family contracts, ...) |
| `results/03_preprocessing_and_leakage/leakage_cv_results.csv` | Q1(d): per fold x condition metrics, selected columns, group-overlap check |
| `results/03_preprocessing_and_leakage/leakage_comparison_summary.csv` | Q1(d): mean / SD per condition and invalid − valid differences |
| `results/03_preprocessing_and_leakage/leakage_comparison.png` | Q1(d) figure (invalid condition labelled) |
| `results/03_preprocessing_and_leakage/leakage_cv_predictions.csv` | Q1(d) out-of-fold predictions with row IDs (training rows only) |
| `results/03_preprocessing_and_leakage/leakage_selection_chi2_scores.csv`, `leakage_selection_margin.csv`, `leakage_prediction_agreement.csv` | Q1(d) diagnostics: chi² ranks per fit set, rank-k vs k+1 margin, row-level agreement |
| `results/03_preprocessing_and_leakage/preprocessing_leakage_diagram.png` | Preprocessing architecture + valid/invalid flow diagram |
| `results/03_preprocessing_and_leakage/q1_dataset_audit_table.csv` | Compact dataset audit table (values read from Phase 1/2 artifacts) |
| `results/03_preprocessing_and_leakage/validity_threats.csv` | 11 threats to validity, status CONFIRMED / DEMONSTRATED / HYPOTHETICAL |
| `results/03_preprocessing_and_leakage/q1_requirements_checklist.md` | Q1(a–e) -> supporting artifacts -> discussion points for the student |
| `results/03_preprocessing_and_leakage/phase3_technical_summary.md` / `phase3_provenance.json` | Factual run summary / input + output hashes, versions |
| `results/03_preprocessing_and_leakage/target_leakage_demo/target_leakage_cv_results.csv` / `target_leakage_summary.csv` | Q1(d) demo 2: per-fold metrics + confusion counts / mean, SD, differences |
| `results/03_preprocessing_and_leakage/target_leakage_demo/target_leakage_confusion_matrices.csv` / `target_leakage_cv_predictions.csv` | Per-fold and pooled confusion matrices / out-of-fold predictions (training rows only) |
| `results/03_preprocessing_and_leakage/target_leakage_demo/target_leakage_comparison.png` | Demo 2 figure (invalid condition labelled) |
| `results/03_preprocessing_and_leakage/target_leakage_demo/target_leakage_config.json` / `target_leakage_methodology.md` / `target_leakage_provenance.json` | Configuration incl. chronology / methodology + results / hashes, versions |
| `results/03_preprocessing_and_leakage/target_leakage_demo/q1d_demonstrations_comparison.csv` / `.md` | Both Q1(d) demonstrations in one table |
| `results/04_classification/configs/model_search_spaces.json` / `selected_hyperparameters.json` / `run_config.json` | Search spaces (D-016) / selected configuration per family + best non-tree classifier / versions, hardware, runtime |
| `results/04_classification/tuning/cv_all_candidates.csv` | Every configuration x fold: metrics, confusion counts, fit/predict times, warnings, failures |
| `results/04_classification/tuning/cv_model_summary.csv` / `cv_selected_summary.csv` / `cv_selected_oof_predictions.csv` | Mean / SD per configuration / selected rows / out-of-fold predictions of the selected configurations |
| `results/04_classification/validation/validation_model_metrics.csv` / `validation_class_metrics.csv` / `confusion_matrices.csv` | Validation metrics (incl. ROC-AUC, AP, trapezoidal PR-AUC) / per class / confusion counts |
| `results/04_classification/validation/validation_predictions.csv` / `validation_roc_pr_curves.csv` | Validation predictions and P(Phishing) with row IDs / curve points |
| `results/04_classification/imbalance/` | Q2(d) intervention: per fold, mean/SD + differences, pooled class-level table, pooled confusion, grid context |
| `results/04_classification/threshold/threshold_analysis.csv` | OOF metrics per threshold; validation at 0.5 and t* |
| `results/04_classification/error_analysis/` | All validation errors, 10 review examples, feature context (code meanings UNDOCUMENTED), data-driven summaries |
| `results/04_classification/figures/` | 8 figures (PNG 300 dpi + PDF) and `figure_captions.json` |
| `results/04_classification/computational_cost.csv` | Fit / predict times (CV mean and final refit) |
| `results/04_classification/q2_requirements_checklist.md` / `phase4_technical_summary.md` / `phase4_provenance.json` | Q2(a–e) evidence map / factual summary / input + output hashes |
| `results/05_trees_and_ensembles/configs/` | Search spaces (D-022), selected hyperparameters per family, entropy-vs-log_loss check, run configuration |
| `results/05_trees_and_ensembles/tuning/` | Every configuration x fold (held-out + training-fold metrics, times, warnings), per-configuration summary with gaps, selected rows, OOF predictions |
| `results/05_trees_and_ensembles/curves/` | Boosting staged curves and RF sub-forest curves (per fold and mean / SD), curve-vs-grid consistency check |
| `results/05_trees_and_ensembles/validation/` | Validation metrics (and full-Train resubstitution), per-class metrics, confusion matrices, predictions, ROC / PR points |
| `results/05_trees_and_ensembles/decision_tree/` | DT hyperparameter tables, depth slice / best per depth, marginals, criterion comparison, small tree (nodes, paths, text, CV), largest-leaf paths of the tuned tree |
| `results/05_trees_and_ensembles/random_forest/` | RF comparison, n_estimators / depth / max_features tables, diversity per fold and summary |
| `results/05_trees_and_ensembles/boosting/` | AdaBoost / GB comparison over n_estimators x learning_rate |
| `results/05_trees_and_ensembles/feature_importance/` | Built-in (per column and per feature), permutation (summary + raw repeats, procedure), Cramér's V, grouped pairs, rank comparison / agreement |
| `results/05_trees_and_ensembles/timing/` | Timing benchmark raw / summary, per-fold CV costs |
| `results/05_trees_and_ensembles/figures/` | 14 figures (PNG 300 dpi + PDF) and `figure_captions.json` |
| `results/05_trees_and_ensembles/model_comparison.csv` | CV, training-resubstitution and validation metrics + median fit / predict time per selected model |
| `results/05_trees_and_ensembles/q4_requirements_checklist.md` / `phase5_technical_summary.md` / `phase5_provenance.json` | Q4(a–e) evidence map / factual summary / input + output hashes |
| `results/06_gym_regression/audit/` | Q3 audit: `dataset_audit.md`, `feature_dictionary.md`, missing values, duplicates, time consistency / DST, sampling gaps, coverage, calendar flags, correlations, outliers, autocorrelation, leakage risks |
| `results/06_gym_regression/splits/` | Frozen `regression_split_manifest.csv` + config / provenance, split summary, boundary gaps, CV blocks, `cv_fold_summary.csv` |
| `results/06_gym_regression/preprocessing/` | Representations (output columns) and preprocessing configuration |
| `results/06_gym_regression/configs/` | `regression_search_spaces.json`, `selected_regression_hyperparameters.json`, run configuration |
| `results/06_gym_regression/tuning/` | `regression_cv_results.csv` (every configuration x fold, held-out + training-fold metrics), summary, selected rows, OOF predictions |
| `results/06_gym_regression/validation/` | `regression_validation_metrics.csv` (+ training resubstitution), validation predictions with row IDs |
| `results/07_robustness_model_selection/selection_review/` | Pre-test selection review (D-047): `approved_weights.json`, `qualitative_score_review.csv`, `qualitative_scoring_justifications.md`, `revised_model_ranking.csv`, `criterion_contributions.csv`, `pairwise_score_differences.csv`, `worked_example_calculations.md`, `sensitivity_analysis_summary.csv`, `sensitivity_weight_scenarios.csv`, `local_dirichlet_summary.csv`, `min_weight_change_to_flip.csv`, `qualitative_score_sensitivity.csv` (+ ±1 summaries), `final_pretest_selection_review.md`, `updated_pretest_manifest.json`, `figures/`, `review_provenance.json`, `archive_equal_weight_provisional_run/` |
| `results/09_project_readiness_audit/` | Phase 9: `project_inventory.csv` (every file, SHA-256, category A–D), `project_size_summary.md`, `requirements_matrix_q1_q5.csv`, `requirements_audit.md`, `report_evidence_manifest.csv`, `report_readiness.md`, `reproducibility_audit.md`, `source_and_citation_audit.md`, `llm_disclosure_completeness.md`, `cleanup_dry_run.csv` / `cleanup_applied.csv` / `cleanup_review_required.csv`, `post_cleanup_integrity_report.md`, `submission_package_dry_run.md`, `remaining_student_actions.md`, `audit_summary.md`, plus `hash_record_check.csv`, `figure_asset_checks.csv`, `documentation_path_checks.csv`, `static_guard_scan.csv` |
| `results/06_gym_regression/final_test/` | Phase 8 (one-time, read-only): `pretest_freeze/` (selection manifest + hash, pre-test checks), `EXECUTION_STARTED.json`, `phase8_execution_record.json`, `evaluation/` (test metrics, predictions, test rows, inference times, metric configuration), `analysis/` (unified table, R² decomposition, bootstrap, RF residual and subgroup tables, largest errors, distribution comparison, figures, methodology, summary, checklist, integrity report, reproducibility metadata) |
| `results/07_robustness_model_selection/final_test_phase7b/` | Phase 7B (one-time, read-only): `EXECUTION_STARTED.json`, `phase7b_execution_record.json`, `final_approved_selection_manifest.json`, `phase7b_pretest_checks.json`, `evaluation/` (test metrics, class metrics, confusion matrices, predictions, inference times, test rows, metric configuration), `analysis/` (unified / per-class / bootstrap tables, RF error analysis, distribution shift, figures, methodology, summary, checklist, integrity report, reproducibility metadata) |
| `results/07_robustness_model_selection/` | Q5 (Phase 7A): `configurations/` (finalized candidates, protocol), `cv_comparison/`, `validation_comparison/` (metrics, confusion matrices, predictions, timing, integrated table), `robustness/` (protocol, masks, repetition results, summary, scores), `bootstrap/`, `model_selection/` (rubric, config, evidence, scores), `sensitivity/`, `pretest_freeze/` (manifest + hash), `figures/`, `provenance/`, checklist, technical summary |
| `results/06_gym_regression/independent_audit/` | Independent audit (D-038): `audit_findings.md`, `recommended_actions.md`, `audit_provenance.json`, metric / SSE-SST verification, alignment and preprocessing checks, temporal checks, shift / sampling / gap tables, reconstructions, diagnostic baselines, 3 figures |
| `results/06_gym_regression/complexity/` | `complexity_curve_data.csv` (DT depth, polynomial degree), per-fold values, DT / RF grid summaries |
| `results/06_gym_regression/regularization/` | Coefficient paths and path summary (Lasso non-zero counts), `ridge_lasso_coefficient_analysis.csv`, design rank, correlated predictors, VIF (Train only) |
| `results/06_gym_regression/residual_analysis/` | `large_validation_residuals.csv` (top 20 per model; + 10 distinct dates), residual patterns, concentration, clipping intervention |
| `results/06_gym_regression/timing/`, `models/`, `figures/` | Timing benchmark / saved pipelines / 15 figures (PNG 300 dpi + PDF) and `figure_captions.json` |
| `results/06_gym_regression/regression_model_comparison.csv` | CV mean ± SD, training-fold, resubstitution and validation MAE / RMSE / R² + timing per selected model |
| `results/06_gym_regression/q3_requirements_checklist.md` / `phase6_technical_summary.md` / `phase6_provenance.json` | Q3(a–e) evidence map / factual summary / input + output hashes |

## Phase status

**Completed (Phase 1)**
- Environment, structure, loaders, faithful CSV conversion with provenance and tests.
- Complete DOCX extraction and feature dictionary.
- Descriptive audit: schema, classes, missingness, domains, duplicates, conflicts, associations,
  row order, redundancy, `.old.arff` inventory.

**Completed (Phase 2)**
- Feature-vector groups. Comparison of random / stratified / group-aware splits. Frozen group-aware
  70/15/15 split (seed 42). Frozen 5-fold group-aware CV in Train. Safeguarded data access. 49 tests.

**Completed (Phase 3)**
- Reusable leakage-safe preprocessing (one-hot main, ordinal for CategoricalNB, inactive numeric
  branch). Q1(d) valid vs deliberately invalid comparison on training CV. Q1(a–e) evidence inventory. 56 tests.
- Extension: second Q1(d) demonstration (artificial target-derived feature), added after the first
  showed a zero difference (D-015). 19 tests.

**Completed (Phase 4)**
- Question 2 (a–e): 4 model families, 37 configurations on the frozen training CV, selection by mean CV
  Macro-F1 (D-017), one validation evaluation per selected model, class-weight intervention, threshold
  analysis on training OOF probabilities, error analysis. 55 tests.

**Completed (Phase 5)**
- Question 4 (a–e): Decision Tree, Random Forest, AdaBoost, Gradient Boosting (540 configurations) plus the
  unchanged Q2 k-NN reference on the frozen training CV; D-017 selection; one validation evaluation per selected
  model; training-vs-CV gaps; staged / sub-forest complexity curves; RF diversity; small tree and decision paths;
  built-in vs permutation importance; timing. 63 tests.

**Completed (Phase 6)**
- Question 3 (a–e) on the Gym Crowdedness dataset: audit, frozen chronological split with expanding-window CV,
  Dummy / OLS / Ridge / Lasso / Decision Tree / Random Forest (273 configurations), selection by CV MAE, one
  validation evaluation per selected model, complexity curves, regularization paths, residual analysis, timing.
  47 tests.
- Independent Phase 6 audit (D-038): no confirmed bug; findings and recommended actions await a student decision.
  19 tests.

**Completed (Phase 7A)**
- Question 5 (a–d) and the preparation of (e): comparison of five frozen candidates (CV + validation + standardized
  timing), missing-feature robustness (0/5/10/20 %, 10 masks), paired group bootstrap GB − LR (+ row bootstrap),
  multi-criteria framework with sensitivity analysis, pre-test freeze manifest, guarded Phase 7B entry point.
  23 tests. **Test partition not accessed.**
- Pre-test selection review (D-047): approved weights applied; qualitative scores reviewed (unchanged, pending
  approval); revised ranking, comparison with the equal-weight run, extended sensitivity analysis, reviewable
  manifest. 12 tests. **Test partition not accessed; no model selected.**

**Completed (Phase 7B)**
- Student approvals recorded (D-048). Rubric wording clarified without score changes. Selection frozen before test
  access (**Random Forest**). 12 pre-test checks passed. One-time test evaluation of the five frozen candidates
  (1,664 rows). Post-hoc analysis of the saved results: unified table, per-class table, bootstrap intervals, RF error
  analysis, figures (D-049). 10 tests.

**Completed (Phase 8)**
- Q3 final regression test evaluation (D-050, D-051): official selection Random Forest (lowest Train CV MAE), frozen
  before test access. 13 pre-test checks passed. One-time evaluation of the six frozen models (9,304 rows). Post-hoc
  analysis of the saved results: unified table, R² decomposition, residual and subgroup analysis, distribution
  comparison, figures. 11 tests.

**Completed (Phase 9)**
- Readiness audit and safe cleanup (see the Phase 9 section). No experiment re-run; no protected file changed.

**Remaining**
- Open questions in `docs/experimental_decisions.md` (Q3: items 16–21; Q5: item 25).
- Student decisions on Q3(a) and Q3(c) (PARTIAL items); Gym dataset citation; repository link.
- Scientific discussion and the LaTeX report (written by the student; LLM use is limited to code/tooling, see
  `docs/llm_usage_log.md`); LLM Usage Disclosure section; final submission package.

## Notes

- Feature values are **category codes**, not measurements. See the feature dictionary before
  choosing an encoding.
- The meanings of the codes (-1/0/1) and of the target (`Result` = -1/1) are **not stated** in the
  DOCX or on the UCI page. From Phase 2 on, the student-supplied interpretation `-1` = Phishing,
  `1` = Legitimate is used (provenance: `docs/experimental_decisions.md`, D-003).
- Evaluation is **feature-vector-disjoint**, not website-disjoint.
