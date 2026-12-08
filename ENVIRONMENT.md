# Hardware and software environment

This is the compact environment summary the assignment asks for. The machine-readable version is in
[`results/09b_final_preparation/environment_snapshot.json`](results/09b_final_preparation/environment_snapshot.json),
and each phase also records versions in its own provenance / run-configuration files.

## Hardware (all recorded runs)

| Item | Value |
|---|---|
| Machine | Apple Mac, **Apple M4** (arm64) |
| CPU cores | 10 logical (4 performance + 6 efficiency) |
| Memory | 16 GiB |
| GPU | not used |

## Operating system and Python

| Item | Value |
|---|---|
| OS | macOS 27.0.1 (build 26A434), Darwin kernel 27.0.0, arm64 |
| Python | CPython **3.12.4** (python.org build, Clang 13.0.0) |
| Virtual environment | `.venv`, created with `python3.12 -m venv .venv` |

## Python packages

Direct dependencies are pinned in [`requirements.txt`](requirements.txt). The full 25-package lock (pip freeze) is in
[`requirements-lock.txt`](requirements-lock.txt).

| Package | Version | Used for |
|---|---|---|
| numpy | 2.5.5 | arrays, metrics |
| pandas | 3.1.2 | tables, CSV I/O |
| scipy | 1.18.1 | ARFF reading, OLS (`lstsq`), statistics |
| scikit-learn | 1.9.1 | all models, pipelines, CV, metrics |
| joblib | 1.6.0 | saved model pipelines |
| matplotlib | 3.11.2 | figures (PNG 300 dpi + PDF) |
| python-docx | 1.2.0 | DOCX reading |
| lxml | 6.2.1 | DOCX XML (Office Math) extraction |
| threadpoolctl | 3.8.0 | thread limits in the timing benchmarks |
| pillow | 13.0.0 | figure DPI checks |
| pytest | 9.2.0 | test suite |

A fresh virtual environment built from `requirements.txt` on the same machine (Phase 9B) installed exactly the 25
packages of `requirements-lock.txt`.

## Randomness

| Item | Seed |
|---|---|
| Global `random_state` (splits, CV, models) | 42 (`src/protocol/config.py`, `src/regression/models.py`) |
| Bootstrap (Q5, Phase 7B, Phase 8) | 42, B = 10,000 |
| Dirichlet weight sensitivity | 42 (`src/selection/mcda.py`) |
| Missing-feature masks | `numpy.random.default_rng(7000 + 100 * severity_percent + repetition)` |

## Determinism notes (from the phase records)

- Results are byte-identical between reruns, except for timing columns, PDF metadata and timestamps.
- Parallel Random Forest CV values in Phase 6 vary by at most 3e-14 between runs.
- k-NN predictions can depend on the thread count when neighbours are at equal distances (D-021, D-046).
- Timings depend on the machine and its load. They are only comparable within one benchmark run on this machine.
- Other platforms or library versions may give small floating-point differences.
