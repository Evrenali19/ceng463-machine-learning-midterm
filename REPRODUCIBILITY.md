# Reproducibility guide

This repository contains **finished** experiments.
- Both one-time Test evaluations have already been run: classification on 2026-12-05 (Phase 7B) and regression on
  2026-12-06 (Phase 8).
- Their entry points refuse to run again.
- Several historical runners would overwrite hash-recorded evidence if executed in this directory.

This guide therefore separates three activities:
1. **verifying** the archived results (safe, in place);
2. **reproducing** experiments (only in an isolated copy);
3. **inspecting** the frozen Test evidence (read-only).

Environment details: [`ENVIRONMENT.md`](ENVIRONMENT.md).

## 1. Installation

Requires Python 3.12 (recorded runs: 3.12.4, macOS arm64).

```bash
git clone <repository-url> ceng463-machine-learning-midterm   # or unzip the submission archive
cd ceng463-machine-learning-midterm
python3.12 -m venv .venv
source .venv/bin/activate                 # Windows: .venv\Scripts\activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt          # direct pins
# exact environment (optional):  python -m pip install -r requirements-lock.txt
python scripts/restore_read_only_permissions.py    # git does not keep read-only file modes (see section 2)
```

## 2. Data

| Dataset | Expected path | Integrity check |
|---|---|---|
| UCI Phishing Websites (raw, unchanged) | `phishing+websites/Training Dataset.arff`, `Phishing Websites Features.docx`, `.old.arff` | SHA-256 in `src/data/paths.py`; `tests/test_raw_integrity.py` |
| Processed CSV | `data/processed/phishing_websites.csv` | `data/processed/provenance.json` |
| Frozen classification split | `data/splits/primary_split_manifest.csv` | `data/splits/split_provenance.json` |
| Gym Crowdedness (raw, unchanged) | `data/raw/gym_crowdedness/data.csv` | SHA-256 `490412204d0d90c58036788adaaba1a16968dfab525fad3fefe78a18bc998ff4`, checked on every load |
| Frozen regression split | `results/06_gym_regression/splits/regression_split_manifest.csv` | split provenance in the same folder |

- **If the UCI files are missing:** download https://archive.ics.uci.edu/static/public/327/phishing+websites.zip and
  extract the three files into `phishing+websites/`. The SHA-256 values must match.
- **If the Gym CSV is missing** (for example, if the repository was published without it):

  ```bash
  python scripts/fetch_gym_dataset.py
  ```

  The script downloads the OpenML mirror (dataset 43752), checks its md5 and rebuilds `data.csv`. It writes the file
  read-only and only if the SHA-256 matches. The original source is the Kaggle dataset "Crowdedness at the Campus Gym"
  (see `docs/references/datasets.md`).

**Read-only files.** The Gym CSV and the one-time Test outputs are kept read-only, and tests check this.
`scripts/read_only_files.txt` lists them, and `python scripts/restore_read_only_permissions.py` restores the mode
after a git clone or an unzip.

Licences and attribution: [`data/DATA_LICENSES.md`](data/DATA_LICENSES.md).

## 3. Verifying the archived results (safe, in place)

```bash
PYTHONDONTWRITEBYTECODE=1 python scripts/run_safe_tests.py
```

- This runs the test suite except the tests that would load held-out Test rows from the data files or train models
  in memory. The script prints the excluded tests and the reason for each exclusion.
- The included tests check, among other things:
  - raw-data and split hashes;
  - that earlier-phase artifacts are unchanged against their hash records;
  - that saved metrics recompute from saved predictions (including the frozen Test predictions);
  - the one-time execution records and read-only outputs;
  - that every guarded entry point refuses to run.
- The full suite (`python -m pytest -p no:cacheprovider`) also contains in-memory refit checks and two Phase 2 tests
  that load the classification Test partition structurally (sizes, disjoint row ids; no model is evaluated). All of
  them ran in earlier phases (435 passed in Phase 9).

Other read-only checks:

```bash
python scripts/check_submission_readiness.py --pre-report     # required files, report / repository link status
python scripts/fetch_gym_dataset.py                           # verifies the Gym CSV hash (downloads only if missing)
```

**Do not re-run** `python -m src.run_phase9_audit` in this directory. Its `--pre`, `--evidence` and `--post` modes
rewrite the Phase 9 evidence in `results/09_project_readiness_audit/`, which is now archived.

## 4. Reproducing experiments: ONLY in an isolated copy

| Runner | Phase | State in this repository | Running it here would… |
|---|---|---|---|
| `python -m src.run_phase1` | 1 | no guard | rewrite `results/01_…` and `data/processed/` (hash-recorded) |
| `python -m src.protocol.run_phase2` | 2 | no guard | rewrite `results/02_…` and the frozen split files |
| `python -m src.run_phase3` | 3 | no guard | rewrite `results/03_…` |
| `python -m src.run_phase4` | 4 | no guard | rewrite `results/04_…` (saved models, timings) |
| `python -m src.run_phase5` | 5 | no guard | rewrite `results/05_…` (~12 min) |
| `python -m src.run_phase6`, `src.run_phase6_audit` | 6 | **refuse** (after Phase 8) | — |
| `python -m src.run_phase7a`, `src.run_phase7a_review` | 7A | **refuse** (after Phase 7B) | — |
| `python -m src.run_phase7b`, `src.run_phase8` | 7B, 8 | **refuse** (one-time, executed) | — |
| `python -m src.run_phase7b_report`, `src.run_phase8_report` | 7B, 8 | re-runnable, saved results only | regenerate the `analysis/` folders (no Test access) |
| `python -m src.run_phase9b_q3c_diagnostic` | 9B | refuses to overwrite its outputs | — |

**Safe procedure** (works for Phases 1–5; the outputs are deterministic except timing columns and PDF metadata):

```bash
# 1. make an independent copy OUTSIDE the repository (never a symlink)
cp -R ceng463-machine-learning-midterm /tmp/ceng463_repro
cd /tmp/ceng463_repro
python3.12 -m venv .venv && source .venv/bin/activate && pip install -r requirements.txt

# 2. run the historical runner(s) in the copy
python -m src.run_phase1
python -m src.protocol.run_phase2
python -m src.run_phase3
python -m src.run_phase4
python -m src.run_phase5

# 3. compare the copy with the archived repository (outside both trees)
cd /tmp && diff -rq ceng463_repro/results/04_classification <path-to-repository>/results/04_classification
```

- Differences in timing columns, `run_config.json`, provenance timestamps and PDF metadata are expected (see each
  phase's technical summary). Compare CSVs after dropping timing columns.
- **Phases 6–8 cannot be re-executed as recorded.** Their guards refuse, because the one-time Test evaluations
  already happened. **Do not disable or delete the guards**, the `EXECUTION_STARTED.json` markers or the execution
  records: they are the evidence that each Test evaluation happened exactly once. Their pre-test inputs (CV,
  Validation, saved models) are verified by the tests in section 3.

## 5. Inspecting the frozen final Test evidence (read-only)

| Question | Folder | Key files |
|---|---|---|
| Q5(e) classification (Phase 7B, 1,664 Test rows) | `results/07_robustness_model_selection/final_test_phase7b/` | `final_approved_selection_manifest.json` (selection frozen before Test), `EXECUTION_STARTED.json`, `phase7b_execution_record.json` (output hashes), `evaluation/test_model_metrics.csv`, `evaluation/test_predictions.csv`, `analysis/` |
| Q3 regression (Phase 8, 9,304 Test rows) | `results/06_gym_regression/final_test/` | `pretest_freeze/`, `EXECUTION_STARTED.json`, `phase8_execution_record.json`, `evaluation/test_metrics.csv`, `evaluation/test_predictions.csv`, `analysis/` |

Check the output hashes against the execution record without loading any data:

```bash
python - <<'EOF'
import hashlib, json, pathlib
for rec in ["results/07_robustness_model_selection/final_test_phase7b/phase7b_execution_record.json",
            "results/06_gym_regression/final_test/phase8_execution_record.json"]:
    r = json.loads(pathlib.Path(rec).read_text())
    files = r.get("output_sha256") or r.get("outputs_sha256") or {}
    bad = [p for p, h in files.items() if hashlib.sha256(pathlib.Path(p).read_bytes()).hexdigest() != h]
    print(rec, "files:", len(files), "mismatches:", bad)
EOF
```

## 6. Seeds, configuration and expected paths

- Seeds: see `ENVIRONMENT.md`. Every configuration is saved in the `configs/` or `configurations/` folders and in
  `docs/experimental_decisions.md`.
- All paths are relative to the repository root. Run commands from the root as modules (`python -m src.…`).
- There are no absolute paths in the code.
