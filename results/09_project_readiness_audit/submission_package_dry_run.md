# Phase 9 — submission package dry run (no ZIP built)

Required archive name (PDF): `CENG463_Midterm_<StudentID>.zip`. The student ID is not recorded in the project.
Submission is via the designated Microsoft Teams assignment only (PDF).

## Deliverables checklist

| PDF requirement | Present in the project | Status |
|---|---|---|
| LaTeX source report | `report/` contains only `.gitkeep` | **PENDING — EXPECTED** (student-authored) |
| Compiled PDF of the report | — | **PENDING — EXPECTED** |
| Report organized by the 9 required sections | `report_readiness.md` maps evidence to the 9 sections | evidence ready; text pending (student) |
| Executable scripts / notebooks | `src/` (Python modules, `python -m src.run_phase*`); `notebooks/` empty | ready (scripts) |
| `requirements.txt` or environment file | `requirements.txt` (8 pins) | ready; 3 transitive direct imports unpinned (see `reproducibility_audit.md`) |
| Instructions to reproduce | `README.md` (per-phase commands) | ready |
| Saved tables and figures | `results/01_dataset_audit/` … `results/07_robustness_model_selection/` (Phase 8 under `results/06_gym_regression/final_test/`): 76 PNG, 68 PDF, CSV tables | ready |
| Compact hardware / software summary | `reproducibility_audit.md` (Apple M4, macOS 27, Python 3.12.4, versions) | data ready; the summary in the report is student-authored |
| Public / access-granted GitHub or Colab link **in the report** | not a git repository; not published | **MISSING** (student action; publishing needs the student's approval) |
| LLM Usage Disclosure | `docs/llm_usage_log.md`, `docs/prompts/` | log ready; report section pending (student) |
| References and acknowledgments | UCI metadata recorded; Gym source missing | **partly missing** (Gym citation; software citations) |

## Files to exclude from the ZIP

| Path / pattern | Reason |
|---|---|
| `.venv/` (≈ 396 MB on disk) | local environment; recreate with `requirements.txt` |
| `__pycache__/`, `*.pyc`, `.pytest_cache/` | regenerable caches (removed in Phase 9; recreated when Python / pytest run) |
| `.DS_Store` | macOS metadata. **Exception:** `results/06_gym_regression/.DS_Store` is listed in the Phase 7A protected-input hash record; if excluded, the Phase 7A protected-hash comparison will not reproduce in an unpacked copy. The student should keep it, or note this in the README |
| editor / OS metadata (`.idea/`, `.vscode/`, `*.swp`) | none present |
| `docs/assignment/CENG463_Fall_2026_27_TakeHome.pdf` | optional: the instructor's own document; not needed by graders (student decision) |

## Size estimate (computed in memory, nothing copied)

From `project_size_summary.md` (pre-cleanup snapshot):
- Files that would be packaged (everything except `.venv` and category D): 710 files, 137.66 MB raw.
- **Estimated ZIP size (DEFLATE level 6, computed in memory, plus a header estimate): ≈ 37.1 MB.** The large items
  are CSVs (out-of-fold predictions, complexity curves, split manifest) and joblib models. They compress well.
- The Phase 9 outputs written after the estimate add well under 1 MB.
- The LaTeX sources and compiled report are not included yet.

## Pre-packaging steps for later (not done now)

1. Write the report (`report/`), compile it, and add the repository link.
2. Decide on the Gym citation, the requirement pins and the assignment-PDF inclusion.
3. Optionally publish the repository: the student must explicitly authorize any publication.
4. Build the ZIP from a clean copy, excluding the patterns above. Then run `python -m pytest` in an unpacked copy
   with a fresh venv.
