# CENG463 Machine Learning — Take-Home Midterm

Code, frozen data splits, saved results, figures and documentation for the CENG463 (Fall 2026–27) take-home midterm.
The project covers the full workflow the assignment asks for:
- data audit and leakage control;
- classification;
- numerical regression with regularization;
- decision trees and ensembles;
- robustness, statistical comparison, and a final model selection evaluated once on an untouched Test set.

> **Status (2026-12-08).** All experiments are finished. The one-time Test evaluations were executed on 2026-12-05
> (classification, Phase 7B) and 2026-12-06 (regression, Phase 8); both entry points now refuse to run.
> **The LaTeX report is not part of this repository yet.** It is written by the student and will be added under
> `report/`.
>
> **Repository:** https://github.com/Evrenali19/ceng463-machine-learning-midterm (details: [`docs/repository_info.md`](docs/repository_info.md))

## Contents

1. [Assignment questions](#assignment-questions)
2. [Datasets](#datasets)
3. [Repository structure](#repository-structure)
4. [Environment setup](#environment-setup)
5. [Data acquisition](#data-acquisition)
6. [Running the code](#running-the-code)
7. [Where results, figures and tables are stored](#where-results-figures-and-tables-are-stored)
8. [Safe tests](#safe-tests)
9. [Reproducing results in an isolated copy](#reproducing-results-in-an-isolated-copy)
10. [Inspecting the frozen final Test evidence](#inspecting-the-frozen-final-test-evidence)
11. [Archived measured results](#archived-measured-results)
12. [References](#references)
13. [LLM assistance disclosure](#llm-assistance-disclosure)
14. [Academic integrity and reproduction notes](#academic-integrity-and-reproduction-notes)
15. [Report status](#report-status)

## Assignment questions

| Question | Topic | Dataset | Main results folder |
|---|---|---|---|
| Q1 | Data preparation, leakage, experimental design | UCI Phishing Websites | `results/01_dataset_audit/`, `results/02_experimental_protocol/`, `results/03_preprocessing_and_leakage/` |
| Q2 | Classification algorithms and error analysis | UCI Phishing Websites | `results/04_classification/` |
| Q3 | Regression, regularization and generalization | Gym Crowdedness | `results/06_gym_regression/` (incl. `final_test/`), `results/09b_final_preparation/supplementary_figures/` |
| Q4 | Decision trees, bagging and boosting | UCI Phishing Websites | `results/05_trees_and_ensembles/` |
| Q5 | Robustness, statistical comparison, model selection, final Test | UCI Phishing Websites | `results/07_robustness_model_selection/` (incl. `final_test_phase7b/`) |

Each results folder has a requirements checklist that maps the sub-questions to evidence files
(`q1_requirements_checklist.md`, …). There is also a project-wide matrix in
`results/09_project_readiness_audit/requirements_matrix_q1_q5.csv`.

## Datasets

| | UCI Phishing Websites (Q1, Q2, Q4, Q5) | Gym Crowdedness (Q3) |
|---|---|---|
| Source | UCI Machine Learning Repository, dataset 327, DOI [10.24432/C51W2X](https://doi.org/10.24432/C51W2X) | Kaggle, "Crowdedness at the Campus Gym" by Nick Rose (version 2); identical copy on OpenML (dataset 43752) |
| Licence | CC BY 4.0 | Kaggle label "Database: Open Database, Contents: Database Contents" (ODbL 1.0 / DbCL 1.0) |
| Size | 11,055 rows, 30 categorical features (codes −1/0/1), target `Result` ∈ {−1, 1} | 62,184 rows, 9 predictors used, target `number_people` (integer count 0–145) |
| Files | `phishing+websites/` (unchanged), `data/processed/phishing_websites.csv` | `data/raw/gym_crowdedness/data.csv` (unchanged, read-only) |
| Split | Group-aware stratified 70/15/15 (seed 42), frozen; 5-fold group-aware CV inside Train | Chronological by whole dates 70/15/15, frozen; 5-fold expanding-window CV inside Train |
| Notes | The meaning of `Result = -1` (Phishing) comes from the student's documentation review (D-003); UCI does not state it | Count-valued target: see [`docs/q3_target_metadata.md`](docs/q3_target_metadata.md) |

Details, citations and verification: [`docs/references/datasets.md`](docs/references/datasets.md),
[`docs/references/source_verification.md`](docs/references/source_verification.md),
[`docs/references/license_and_redistribution.md`](docs/references/license_and_redistribution.md),
[`data/DATA_LICENSES.md`](data/DATA_LICENSES.md).

## Repository structure

```text
.
├── README.md, REPRODUCIBILITY.md, ENVIRONMENT.md
├── requirements.txt              # direct dependencies (pinned)
├── requirements-lock.txt         # full environment lock (pip freeze)
├── pytest.ini
├── phishing+websites/            # original UCI files (unchanged; SHA-256 checked)
├── data/
│   ├── raw/gym_crowdedness/      # original Gym CSV (unchanged, read-only)
│   ├── processed/                # faithful ARFF -> CSV conversion + provenance
│   ├── splits/                   # FROZEN classification split manifest + config
│   └── DATA_LICENSES.md
├── src/                          # all code (run as modules from the repository root)
│   ├── data/, protocol/, preprocessing/, evaluation/, reporting/   # Phases 1-3
│   ├── experiments/              # Q1(d) DELIBERATELY INVALID demonstrations (isolated)
│   ├── classification/           # Q2
│   ├── trees/                    # Q4
│   ├── regression/               # Q3 (incl. independent audit and Phase 8 helpers)
│   ├── selection/                # Q5 (Phase 7A / 7B)
│   ├── audit/                    # Phase 9 audit data
│   └── run_phase*.py             # entry points (see "Running the code")
├── tests/                        # pytest suite (435 tests)
├── scripts/                      # Phase 9B tooling: safe tests, data fetch, permissions, figure index, submission
├── results/
│   ├── 01_dataset_audit/ … 07_robustness_model_selection/   # experiment outputs per phase
│   ├── 09_project_readiness_audit/                          # Phase 9 audit (archived)
│   └── 09b_final_preparation/                               # Phase 9B reports and the Q3(c) supplementary figures
├── docs/
│   ├── experimental_decisions.md # decision log D-001 … D-052, open questions, errata
│   ├── llm_usage_log.md          # LLM-assistance log (one entry per session)
│   ├── prompts/                  # the prompts given to the LLM, one file per session
│   ├── references/               # datasets, bibliography.bib, source verification, licences
│   ├── FIGURE_AND_TABLE_INDEX.md # every figure / table with question, path, units, provenance
│   ├── latex/asset_paths.tex     # optional \assetpath{<id>} macros for the report
│   ├── PHASE_DOCUMENTATION.md    # detailed per-phase commands and generated-file table
│   ├── q3_target_metadata.md, dataset_feature_dictionary.md, source_extracts/
│   └── repository_info.md
├── report/                       # LaTeX report (to be added by the student)
├── experiments/, notebooks/      # empty placeholders (not used)
└── .gitignore
```

## Environment setup

Python 3.12 (recorded runs: CPython 3.12.4, macOS 27.0.1 arm64, Apple M4, 16 GiB; see [`ENVIRONMENT.md`](ENVIRONMENT.md)).

```bash
python3.12 -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python scripts/restore_read_only_permissions.py   # git / unzip do not keep the read-only file modes the tests check
```

## Data acquisition

- **UCI files:** included in `phishing+websites/`. Source archive:
  https://archive.ics.uci.edu/static/public/327/phishing+websites.zip
- **Gym CSV:** included in `data/raw/gym_crowdedness/data.csv`. If it is missing, run
  `python scripts/fetch_gym_dataset.py`. The script rebuilds the identical file from OpenML and verifies md5 and
  SHA-256. See [`REPRODUCIBILITY.md`](REPRODUCIBILITY.md#2-data).

## Running the code

All commands run from the repository root, with the virtual environment active.

| Command | What it does | Safe here? |
|---|---|---|
| `python scripts/run_safe_tests.py` | Test suite without tests that load held-out Test rows or train models | yes |
| `python -m pytest -p no:cacheprovider` | Full test suite (435 tests; includes in-memory refits) | yes (writes nothing) |
| `python -m src.run_phase7b_report`, `python -m src.run_phase8_report` | Re-create the post-hoc analysis of the SAVED Test outputs (no prediction) | yes |
| `python scripts/build_figure_table_index.py` | Rebuild the figure / table index from the saved files | yes |
| `python scripts/check_submission_readiness.py --pre-report` | Check required files before the report exists | yes |
| `python -m src.run_phase1`, `src.protocol.run_phase2`, `src.run_phase3`, `src.run_phase4`, `src.run_phase5` | Historical experiment runners (no guard) | **no**: only in an isolated copy |
| `python -m src.run_phase6`, `src.run_phase6_audit`, `src.run_phase7a`, `src.run_phase7a_review`, `src.run_phase7b`, `src.run_phase8` | Guarded runners | they refuse (experiments finished) |
| `python -m src.run_phase9_audit …` | Phase 9 audit | **no**: rewrites the archived Phase 9 evidence |

Per-phase details (runtimes, stages, outputs): [`docs/PHASE_DOCUMENTATION.md`](docs/PHASE_DOCUMENTATION.md).

## Where results, figures and tables are stored

- Every phase writes to its own `results/<NN>_…/` folder:
  - `figures/` (PNG 300 dpi + PDF, with `figure_captions.json`);
  - CSV / JSON tables;
  - a technical summary and a provenance file with input and output SHA-256 values.
- **Index of all 78 figures and 50 key tables:** [`docs/FIGURE_AND_TABLE_INDEX.md`](docs/FIGURE_AND_TABLE_INDEX.md).
  It gives the question, path, units, phase, related data and suggested report section. Machine-readable version:
  `results/09b_final_preparation/figure_table_manifest.csv`.
- Saved model pipelines: `results/04_classification/models/`, `results/05_trees_and_ensembles/models/`,
  `results/06_gym_regression/models/` (joblib; the scikit-learn version is in the matching `.json`).
- The Q3(c) supplementary Train-vs-Validation curves (POST-HOC DESCRIPTIVE DIAGNOSTIC, created after the final Test
  evaluation, not used for selection) are in `results/09b_final_preparation/supplementary_figures/`. See
  [`q3_compliance_followup.md`](results/09b_final_preparation/q3_compliance_followup.md).

## Safe tests

```bash
PYTHONDONTWRITEBYTECODE=1 python scripts/run_safe_tests.py
```

- The script statically excludes tests that would:
  - load held-out Test rows through the data loaders;
  - train models in memory.
- It prints each excluded test and the reason, then runs the rest (391 passed in Phase 9B).
- Reading the saved, frozen Test outputs is how their integrity is checked, so those tests stay included.

## Reproducing results in an isolated copy

Phases 1–5 have no guard and would overwrite hash-recorded evidence. Run them only in an independent copy and compare
the outputs. Phases 6–8 refuse to run because their one-time Test evaluations are complete; their guards must not be
disabled. Step-by-step instructions: [`REPRODUCIBILITY.md`](REPRODUCIBILITY.md#4-reproducing-experiments-only-in-an-isolated-copy).

## Inspecting the frozen final Test evidence

| | Classification (Q5(e), Phase 7B) | Regression (Q3, Phase 8) |
|---|---|---|
| Folder | `results/07_robustness_model_selection/final_test_phase7b/` | `results/06_gym_regression/final_test/` |
| Selection frozen before Test | `final_approved_selection_manifest.json` | `pretest_freeze/` |
| One-time marker / record | `EXECUTION_STARTED.json`, `phase7b_execution_record.json` | `EXECUTION_STARTED.json`, `phase8_execution_record.json` |
| Raw outputs (read-only) | `evaluation/` | `evaluation/` |
| Post-hoc analysis of saved outputs | `analysis/` | `analysis/` |

The output hashes can be checked against the execution records without loading any data (snippet in
[`REPRODUCIBILITY.md`](REPRODUCIBILITY.md#5-inspecting-the-frozen-final-test-evidence-read-only)).

## Archived measured results

> **Archived measured results.** These values were copied from the saved one-time Test outputs. They are not new
> experiments. Selections were frozen before Test access by rules recorded in D-048 and D-050, and they are not
> changed by these numbers. Interpretation is in the report.

**Classification Test set** (1,664 rows; positive class Phishing = −1). Source:
`results/07_robustness_model_selection/final_test_phase7b/evaluation/test_model_metrics.csv`.

| Model | Accuracy | Macro-F1 | Phishing precision | Phishing recall | ROC-AUC | Average precision |
|---|---|---|---|---|---|---|
| Logistic Regression | 0.9525 | 0.9520 | 0.9398 | 0.9539 | 0.9889 | 0.9871 |
| k-NN | 0.9465 | 0.9459 | 0.9332 | 0.9471 | 0.9878 | 0.9855 |
| Decision Tree | 0.9387 | 0.9380 | 0.9205 | 0.9430 | 0.9850 | 0.9802 |
| **Random Forest (selected before Test)** | 0.9621 | 0.9616 | 0.9591 | 0.9552 | 0.9936 | 0.9923 |
| Gradient Boosting | 0.9621 | 0.9617 | 0.9470 | 0.9688 | 0.9936 | 0.9927 |

**Regression Test set** (9,304 rows; MAE and RMSE in people, R² dimensionless). Source:
`results/06_gym_regression/final_test/evaluation/test_metrics.csv`.

| Model | MAE | RMSE | R² |
|---|---|---|---|
| Dummy (mean) | 18.66 | 22.34 | −1.447 |
| OLS | 15.36 | 18.28 | −0.639 |
| Ridge | 15.26 | 18.19 | −0.623 |
| Lasso | 15.36 | 18.23 | −0.630 |
| Decision Tree | 12.86 | 18.68 | −0.711 |
| **Random Forest (selected before Test)** | 12.38 | 17.79 | −0.552 |

## References

BibTeX for both datasets, the dataset papers and the main Python libraries (scikit-learn, NumPy, pandas, SciPy,
Matplotlib): [`docs/references/bibliography.bib`](docs/references/bibliography.bib). Each field was checked against
the official source ([`source_verification.md`](docs/references/source_verification.md)).

## LLM assistance disclosure

- An LLM coding assistant (Claude Code, model Claude Opus 5.5) was used under the assignment rule: "LLMs may be used
  solely for coding, debugging, and environment setup assistance".
- Every session is logged in [`docs/llm_usage_log.md`](docs/llm_usage_log.md): what the assistant did and did not do.
- The prompts given to the assistant are in [`docs/prompts/`](docs/prompts/).
- Design decisions and who proposed or confirmed them are in
  [`docs/experimental_decisions.md`](docs/experimental_decisions.md).
- A structured review of these records: [`results/09b_final_preparation/llm_records_review.md`](results/09b_final_preparation/llm_records_review.md).
- The scientific interpretation and the report are written by the student.

## Academic integrity and reproduction notes

- Train / Validation / Test partitions were fixed before any transformation was fitted. All learned preprocessing
  sits inside scikit-learn Pipelines, fitted on Train or on CV fit folds only.
- Hyperparameters were chosen with CV / Validation. Each final candidate was evaluated **once** on the untouched
  Test set, after the selection was frozen.
- Raw data are never modified. Frozen splits, saved models and one-time outputs are hash-recorded and checked by
  the tests.
- Corrections to historical records are added as errata (`docs/experimental_decisions.md`); the original entries
  are not rewritten.
- Evaluation of the phishing data is feature-vector-disjoint, not website-disjoint (D-004 – D-009).

## Report status

| Item | Status |
|---|---|
| Experiments, figures, tables, evidence | complete (archived) |
| Q3(a) count-target qualification, Q3(c) supplementary curves | documented in Phase 9B; wording for the report is the student's |
| LaTeX report source and compiled PDF (`report/`) | **pending: written by the student** |
| Repository link in the report | https://github.com/Evrenali19/ceng463-machine-learning-midterm (to be cited in the report by the student) |
| Submission archive `CENG463_Midterm_<StudentID>.zip` | built by `scripts/build_submission.py` once the report exists |
