# Dependency audit (Phase 9B, 2026-12-08)

## Method

1. Statically parsed every `import` / `from … import` in `src/`, `tests/` and `scripts/` (AST). Standard-library
   modules and project-internal modules were excluded.
2. Compared the result with `requirements.txt` and with the active `.venv` (`pip freeze`).
3. Built a fresh virtual environment from `requirements.txt` (python.org CPython 3.12.4, same machine, scratch
   directory) and compared its `pip freeze` with the project environment.

## Third-party imports vs requirements

| Import name | Distribution | Imported in | In `requirements.txt` before 9B | After 9B |
|---|---|---|---|---|
| `numpy` | numpy | src, tests | `numpy==2.5.5` | unchanged |
| `pandas` | pandas | src, tests, scripts | `pandas==3.1.2` | unchanged |
| `scipy` | scipy | src, tests | `scipy==1.18.1` | unchanged |
| `sklearn` | scikit-learn | src, tests | `scikit-learn==1.9.1` | unchanged |
| `joblib` | joblib | src, tests | `joblib==1.6.0` | unchanged |
| `matplotlib` | matplotlib | src, tests | `matplotlib==3.11.2` | unchanged |
| `docx` | python-docx | src | `python-docx==1.2.0` | unchanged |
| `pytest` | pytest | tests | `pytest==9.2.0` | unchanged |
| `threadpoolctl` | threadpoolctl | src (`selection/compare.py`, `run_phase7b.py`, `run_phase8.py`) | **missing** (transitive, via scikit-learn) | `threadpoolctl==3.8.0` |
| `lxml` | lxml | src (`src/data/docx_extract.py`) | **missing** (transitive, via python-docx) | `lxml==6.2.1` |
| `PIL` | pillow | src (`run_phase9_audit.py`), tests (`test_phase6_regression.py`), scripts (`build_figure_table_index.py`) | **missing** (transitive, via matplotlib) | `pillow==13.0.0` |

- The three added pins are the versions that were installed, and used, in every recorded run (the Phase 9 audit
  recorded the same versions).
- No other package was added, removed or changed. No package was upgraded.

## Files

| File | Content |
|---|---|
| `requirements.txt` | 11 direct pins: the 8 original lines unchanged, plus 3 lines with a usage comment and a dated header comment |
| `requirements-lock.txt` | New. The full `pip freeze` of the project `.venv` (25 packages) for exact reproduction |
| `results/09b_final_preparation/environment_snapshot.json` | New. Machine-readable Python, OS, hardware, packages, direct requirements and seeds |
| `ENVIRONMENT.md` | New. Compact human-readable summary (the assignment's "compact summary of the hardware/software environment") |

## Clean-environment check

- `python3.12 -m venv <scratch>/cleanenv && <scratch>/cleanenv/bin/pip install -r requirements.txt` → exit 0.
- `pip freeze` of the fresh environment equals `requirements-lock.txt` exactly: 25 packages, same versions.
- The full clone-and-test check is in `final_integrity_report.md` (section "Clean clone").

## Platform notes

- Recorded runs: macOS 27.0.1 arm64, Apple M4, CPython 3.12.4.
- No platform-specific package is required. Other platforms may produce small floating-point differences
  (`ENVIRONMENT.md`, determinism notes).
- No GPU, compiler or system library beyond the wheels is needed.
