# Final integrity report (Phase 9B, 2026-12-08)

## 1. Hash comparison against the pre-Phase-9B snapshot

The snapshot was taken before any Phase 9B change: SHA-256 of all 734 project files (excluding `.venv`). It was
compared with the working tree after all Phase 9B work.

| Category | Files | Changed |
|---|---|---|
| Raw data (`phishing+websites/`, `data/raw/`) | 4 | 0 |
| Processed data | 2 | 0 |
| Split manifests / configurations (classification and regression) | 11 | 0 |
| Saved models (`*.joblib`) | 15 | 0 |
| Phase 7B one-time outputs (`final_test_phase7b/`) | 45 | 0 |
| Phase 8 one-time outputs (`06_gym_regression/final_test/`) | 60 | 0 |
| Phase 9 evidence (`results/09_project_readiness_audit/`) | 22 | 0 |
| **All of `results/` (Phases 1–9)** | **589** | **0** |
| **All snapshot files** | **734** | **6 (all intended, below); 0 missing** |

Intended changes (all documented):

| File | Change |
|---|---|
| `README.md` | Rewritten; the previous text is preserved unchanged in `docs/PHASE_DOCUMENTATION.md` |
| `requirements.txt` | 3 pins appended (`threadpoolctl`, `lxml`, `pillow`), plus comments; the original 8 lines are unchanged |
| `.gitignore` | Extended (secrets, local / private material, LaTeX auxiliaries, one `.DS_Store` exception) |
| `docs/experimental_decisions.md` | Append-only: D-052 row inserted after D-051, errata section at the end. `diff` shows 0 removed lines |
| `docs/llm_usage_log.md` | Append-only: Session 14. `diff` shows 0 removed lines |
| `docs/prompts/phase9b_final_technical_preparation_prompt.md` | Public copy redacted (3 occurrences of the student ID). The byte-identical original (SHA-256 `ce3a784e…563b`) is in `private/originals/` (`docs/prompts/REDACTION_LOG.md`) |

All other Phase 9B files are new (listed in `phase9b_summary.md`).

## 2. Frozen Test evidence

| Check | Result |
|---|---|
| Phase 7B outputs vs `phase7b_execution_record.json` (`output_sha256`) | 9 / 9 files identical |
| Phase 8 outputs vs `phase8_execution_record.json` (`output_sha256`) | 11 / 11 files identical |
| Read-only files (`scripts/read_only_files.txt`: Gym CSV plus one-time outputs) | 24 / 24 read-only in the working tree |
| Saved Test metrics recompute from saved predictions | yes (safe tests `test_saved_metrics_recompute_from_saved_predictions`, Phase 7B and Phase 8) |
| Guards refuse re-execution | yes (safe tests for `run_phase6`, `run_phase6_audit`, `run_phase7a`, `run_phase7a_review`, `run_phase7b`, `run_phase8`) |
| Classification Test metrics (archived) | RF Accuracy 0.9621, Macro-F1 0.9616 (unchanged file hash) |
| Regression Test metrics (archived) | RF MAE 12.38, RMSE 17.79, R² −0.552 (unchanged file hash) |

## 3. No new Test access in Phase 9B

- **Q3(c) supplementary diagnostic.**
  - Only `train` and `validation` were requested. The Test partition was blocked by a wrapper that raises regardless
    of `allow_test`, and every request was logged (`partitions_requested = ["train", "validation"]`,
    `test_partition_read = false`).
  - No Test `row_id` was among the loaded rows (asserted).
  - No model was saved, and nothing was used for selection.
- **Test runs.** Only the safe subset was executed (`scripts/run_safe_tests.py`). Excluded statically:
  - the 2 Phase 2 tests and the other tests that call a loader with `allow_test=True` outside a refusing guard;
  - every test that trains a model in memory: 34 test functions, 44 parametrized items in all.
- **No experiment runner was executed.** No `run_phase1`–`run_phase8`, no `run_phase9_audit`, no one-time entry
  point. The scripts run were all read-only or limited to Phase 9B files:
  - `run_phase9b_q3c_diagnostic`;
  - the figure-index builder;
  - the readiness check;
  - the fetch script (verify mode);
  - the read-only restorer (scratch clone only).
- No guard, marker or execution record was modified or reset.

## 4. Tests

| Where | Command | Result |
|---|---|---|
| Project working tree | `PYTHONDONTWRITEBYTECODE=1 python scripts/run_safe_tests.py` | **391 passed, 44 deselected** (15.9 s) |
| Clean clone of the first commit, fresh venv from `requirements.txt` | same, after `scripts/restore_read_only_permissions.py` | **391 passed, 44 deselected** (45.7 s) |

The full suite has 435 tests (Phase 9: 435 passed). The 44 deselected items were not run in Phase 9B, because of
the rule "run only safe tests which do not retrain models or reread held-out Test labels".

## 5. Other final checks

| Check | Result |
|---|---|
| README and document links | 52 relative Markdown links (including heading anchors) resolve |
| Repository URL | https://github.com/Evrenali19/ceng463-machine-learning-midterm: public, HTTP 200 without authentication, `main` = pushed commit (`github_publication_review.md`) |
| Dependency installation | Fresh venv from `requirements.txt` → `pip freeze` identical to `requirements-lock.txt` (25 packages) |
| Packaging | Refusal path verified in the project (no `dist/` written). Success path verified in a scratch clone with a dummy report (deterministic, validated; deleted) |
| Figures and tables | 78 figures: PNG integrity, ≥ 300 dpi, PDF headers. 50 tables. 0 problems (`figure_table_manifest.csv`). Visual contact-sheet review of all 78: every figure renders, none blank or clipped |
| LLM disclosure records | `llm_records_review.md` |
| Dataset sources and licences | `docs/references/*`, `data/DATA_LICENSES.md`, `references_and_licenses_audit.md` |
| Bytecode / caches | none created (`PYTHONDONTWRITEBYTECODE=1`, `-p no:cacheprovider`) |
| Git storage | `.gitattributes` `* -text`; 772 / 772 staged blobs byte-identical to the working tree. The CRLF raw ARFF files are stored unchanged |
