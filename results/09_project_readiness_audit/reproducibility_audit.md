# Phase 9 — reproducibility audit

Scope: environment, dependencies, entry points, seeds, paths, serialization, figures, OS assumptions, and a safe
clean-room approach. No completed experiment was re-run in the working tree.

## Environment (recorded 2026-12-08)

| Item | Value |
|---|---|
| Python | 3.12.4 (`.venv`, created with `python3.12 -m venv .venv`) |
| pip | 26.3 |
| OS | macOS 27.0.1, arm64 (`Darwin 27.0.0`) |
| Hardware | Apple M4, 10 cores, 16 GB RAM |
| Installed packages (`pip freeze`, 25) | cloudpickle 3.1.3, contourpy 1.4.0, cycler 0.12.1, fonttools 4.69.1, iniconfig 2.3.1, joblib 1.6.0, kiwisolver 1.5.1, lxml 6.2.1, matplotlib 3.11.2, narwhals 2.30.0, numpy 2.5.5, packaging 26.4, pandas 3.1.2, pillow 13.0.0, pluggy 1.7.0, Pygments 2.21.0, pyparsing 3.3.3, pytest 9.2.0, python-dateutil 4.0.0, python-docx 1.2.0, scikit-learn 1.9.1, scipy 1.18.1, threadpoolctl 3.8.0, typing_extensions 4.16.0, tzdata 2026.6 |

## Dependency pins

- `requirements.txt` pins the 8 direct dependencies to the installed versions: numpy, pandas, scipy, python-docx,
  scikit-learn, joblib, matplotlib, pytest.
- **Unpinned direct imports (finding; `requirements.txt` was NOT modified).** These three packages are imported
  directly but installed only as dependencies of other packages, so pip does not pin their versions:
  - `threadpoolctl`, imported by `src/selection/compare.py`, `src/run_phase7b.py` and `src/run_phase8.py`
    (installed via scikit-learn);
  - `lxml`, imported by `src/data/docx_extract.py` (installed via python-docx);
  - `PIL` / `pillow`, imported by `tests/test_phase6_regression.py` and `src/run_phase9_audit.py` (installed via
    matplotlib).
- Suggested additions, matching the installed versions: `threadpoolctl==3.8.0`, `lxml==6.2.1`, `pillow==13.0.0`.
  Whether to add them is the student's decision. They would not change any installed version.
- Optional: a full lock file (`pip freeze > requirements-lock.txt`) would pin all 25 packages.

## Entry points (README commands; all 18 modules exist)

| Command | Phase | Status in the working tree |
|---|---|---|
| `python -m src.run_phase1` (+ `src.data.convert`, `src.data.docx_extract`, `src.data.feature_dictionary`, `src.data.audit`) | 1 | runs; **no guard** |
| `python -m src.protocol.run_phase2` | 2 | runs; **no guard** (reproduces the frozen manifest; tested) |
| `python -m src.run_phase3` | 3 | runs; **no guard** |
| `python -m src.run_phase4` | 4 | runs; **no guard** |
| `python -m src.run_phase5` | 5 | runs (~11–13 min); **no guard** |
| `python -m src.run_phase6`, `python -m src.run_phase6_audit` | 6 | **refuse** (Phase 8 started) |
| `python -m src.run_phase7a`, `python -m src.run_phase7a_review` | 7A | **refuse** (Phase 7B started) |
| `python -m src.run_phase7b` | 7B | **refuses permanently** (one-time, executed 2026-12-05) |
| `python -m src.run_phase7b_report` | 7B | re-runnable; reads saved outputs only; **rewrites** `final_test_phase7b/analysis/` |
| `python -m src.run_phase8` | 8 | **refuses permanently** (one-time, executed 2026-12-06) |
| `python -m src.run_phase8_report` | 8 | re-runnable; reads saved outputs only; **rewrites** `final_test/analysis/` |
| `python -m src.run_phase9_audit --pre/--evidence/--apply-cleanup/--post` | 9 | `--pre` and `--apply-cleanup` refuse after cleanup; `--evidence` and `--post` are re-runnable and write only to `results/09_project_readiness_audit/` |
| `python -m pytest` | all | **435 passed** (Phase 9 post-cleanup run, `-p no:cacheprovider`, no bytecode written) |

**Risk (finding).** The Phase 1–5 runners have no guard. Their outputs are deterministic except timing columns and
PDF metadata. Re-running them in the working tree would therefore rewrite files that later phases recorded by
SHA-256, and the post-test integrity checks (Phase 7A record, Phase 8 manifest) would then fail.
**Do not re-run Phase 1–5 in the active project.** Use an independent copy (below). Adding refuse-guards is a
possible code change, left to the student.

## Static and import checks (Phase 9)

- All `src` modules import in a fresh interpreter without side effects. Entry points sit behind
  `if __name__ == "__main__"`.
- AST scan (`static_guard_scan.csv`):
  - `allow_test=True` calls occur only in `src/run_phase7b.py` and `src/run_phase8.py`;
  - no module-level call to `main` / `evaluate` / `get_xy` / `get_meta` / `predict` / `fit`.
- Tests touching the one-time entry points replace the data accessors with failing functions and stub `evaluate`.
  Post-execution tests read saved outputs only.
- No absolute paths in `src/` or `tests/`. All paths are derived from the project root (`src/data/paths.py`,
  `Path(__file__)`).

## Seeds and determinism

- `RANDOM_STATE = 42`: `src/protocol/config.py`, `src/regression/models.py`, estimators, CV.
- Bootstraps: seed 42, B = 10,000. Dirichlet sensitivity: `SEED_DIRICHLET = 42`.
- Robustness masks: `default_rng(7000 + 100 × severity% + repetition)`, saved in `corruption_masks.npz`.
- Phase 8 bootstrap: seed 42.
- Documented non-determinism: timing columns; floating-point noise ≤ 3e-14 in the parallel RF CV of Phase 6; k-NN
  thread-dependent tie for one validation row (D-046).

## Data paths and dataset dependencies

| Input | Path | Integrity |
|---|---|---|
| UCI ARFF / DOCX / .old.arff | `phishing+websites/` | SHA-256 = `data/processed/provenance.json` (verified Phase 9) |
| Processed CSV | `data/processed/phishing_websites.csv` | SHA-256 = provenance (verified) |
| Classification split | `data/splits/primary_split_manifest.csv` | sizes 7,731 / 1,660 / 1,664 (verified); hashed in later records |
| Gym CSV | `data/raw/gym_crowdedness/data.csv` (read-only) | SHA-256 = `GYM_SHA256` in `src/regression/data.py` (verified) |
| Regression split | `results/06_gym_regression/splits/regression_split_manifest.csv` | SHA-256 = `regression_split_provenance.json` (verified); sizes 43,555 / 9,325 / 9,304 |

## Model serialization

- 15 `.joblib` pipelines (Phase 4: 4, Phase 5: 5, Phase 6: 6), each with a `.json` sidecar recording the sklearn version.
- Pickle-based joblib files are only guaranteed to load with **scikit-learn 1.9.1** (pinned).
- The model hashes are recorded in the frozen manifests and were verified in Phase 9.
- `knn.joblib` (Phase 4) and `knn_reference.joblib` (Phase 5) are byte-identical by design (the Q4 reference
  reproduces the Q2 model).

## Figure generation

Figures are produced by the phase runners (matplotlib, PNG 300 dpi, PDF for Phases 4–8). Phase 7B / 8 figures
can be regenerated from saved outputs (`run_phase7b_report`, `run_phase8_report`), but doing so rewrites the
`analysis/` directories. PDF metadata contains timestamps, so re-generated PDFs differ byte-wise.

## Operating-system assumptions

- Tested on macOS (arm64) only. README gives the Windows venv activation line, but Windows was not tested.
- Read-only protection of one-time outputs uses POSIX permissions (`chmod 444`). On file systems without POSIX
  modes, the read-only check in the tests may behave differently.
- File names contain spaces (`Training Dataset.arff`, project directory); paths are handled with `pathlib`.

## Git / repository status

- The project directory is **not a git repository** (`git status`: "not a git repository").
- There is no remote and no GitHub / Colab link. The PDF requires a public or access-granted repository link in
  the report; this remains open.
- `.gitignore` already excludes `.venv/`, caches and `.DS_Store`, and keeps raw data and results tracked.
- Nothing was initialized, committed or published in Phase 9.

## Broken links / paths (documentation)

`documentation_path_checks.csv` scanned 667 back-ticked path tokens in README, `docs/*.md` and every results `.md`
(excluding this directory). 11 do not resolve. None blocks reproduction:
- `data/.DS_Store` (Session 13 of the LLM log): removed by the Phase 9 cleanup; correctly absent.
- `EXECUTION_FAILED.json`: created only on failure; correctly absent.
- `src/selection/data.protected_hashes`: a function reference, not a file.
- `src/selection/timing.py` (D-040): **wrong path**; the code is in `src/selection/compare.py`.
- `oof_predictions.csv` (independent audit): shorthand for `tuning/cv_selected_oof_predictions.csv`.
- 6 figure stems in the archived Phase 7A summary: the figures stay in the parent `figures/` directory.

## Safe clean-room reproduction (independent copy; protections in the active project stay untouched)

1. Copy the project without the environment and caches, e.g.
   `rsync -a --exclude .venv --exclude __pycache__ --exclude .pytest_cache "ML Take Home Midterm/" /tmp/ceng463_copy/`.
   Or clone the repository once it exists.
2. In the copy: `python3.12 -m venv .venv && source .venv/bin/activate && pip install -r requirements.txt`
   (plus the three unpinned packages if pins are added).
3. Verify without re-running anything: `python -m pytest`. All 435 tests check saved outputs, hashes and guards.
4. Phases 1–5 can be re-run **in the copy** and compared with the originals by hash or with a CSV diff that ignores
   timing columns.
5. Phases 6 / 7A refuse because of the copied guards. Re-running them in a copy would require deleting the copy's
   `EXECUTION_STARTED.json` files. **That would be a second test evaluation of the same test sets. It must never
   be reported as a result, and it should be done only if the instructor explicitly asks for it.** The final test
   results are verified instead by recomputing metrics from the saved predictions and by the recorded hashes
   (done in Phase 9).
