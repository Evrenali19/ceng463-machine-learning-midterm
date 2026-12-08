# Phase 9 — audit summary

Date: 2026-12-08. Prompt: `docs/prompts/phase9_project_readiness_audit_prompt.md`. Tool:
`python -m src.run_phase9_audit` (`--pre`, `--evidence`, `--apply-cleanup`, `--post`).
- The audit was read-only for all Phase 1–8 artifacts.
- No experiment, tuning, training or test evaluation was run.
- No guard was reset.
- No scientific interpretation is contained in these files.

## Verdict

**READY WITH NON-BLOCKING WARNINGS** for the student-authored LaTeX report.

Evidence:
- All 25 sub-questions have saved technical evidence: 23 COMPLETE, 2 PARTIAL, 0 MISSING
  (`requirements_matrix_q1_q5.csv`; 303 cited paths, 0 missing).
- All 77 report-manifest paths exist.
- Saved test metrics recompute exactly from saved predictions.
- Both final selections were frozen before test access.
- 0 protected files changed; 435 tests pass after cleanup.

Warnings (none requires changing a frozen result):
- **Q3(a)** — the integer count target vs "continuous response" wording: student / instructor decision.
- **Q3(c)** — the curves are training fold vs CV held-out fold, not the Validation partition. Choose between
  (a) describing them as CV-validation curves and (b) authorizing a descriptive Train-vs-Validation curve in a
  separate session.
- Gym dataset upstream source and licence are undocumented.
- No GitHub / Colab repository link yet (not a git repository).
- `threadpoolctl`, `lxml` and `pillow` are imported directly but not pinned.
- Phase 1–5 runners have no guard: do not re-run them in the working tree.
- Recorded session dates (2026-12-02 … 12-08) are after the PDF deadline (2026-12-01): student to confirm.

## Inventory and cleanup

| Measure | Before cleanup | After cleanup |
|---|---:|---:|
| Project files excluding `.venv` | 822 (140.33 MB; audit code included, no Phase 9 outputs yet) | 733 files (≈ 138.7 MB) = 711 remaining inventoried files + 22 Phase 9 output files |
| `.venv` (apparent size) | 14,068 files, 383.04 MB | unchanged (not touched) |
| Removed | — | 17 paths, 111 files, 2,662,643 bytes (`__pycache__` ×13, `.pytest_cache`, `.DS_Store` ×4 in root / data / results / tests) |
| Kept although disposable | — | `results/06_gym_regression/.DS_Store` (in the Phase 7A protected-input hash record) |
| Needing student review | — | `cleanup_review_required.csv` (nothing deleted) |

Disclosure of the first cleanup attempt: it removed `.DS_Store`, `.pytest_cache` and `data/.DS_Store`, then
stopped at a safety assertion before writing its log. Those three removals are recorded in `cleanup_applied.csv`
with dry-run counts. Every later removal was logged as it happened.

## Integrity (saved outputs only)

- Raw UCI files, processed CSV and Gym CSV hashes match their provenance records.
- Partition sizes: 7,731 / 1,660 / 1,664 and 43,555 / 9,325 / 9,304.
- Phase 7B and Phase 8 outputs equal their execution-record hashes and are read-only. Both guards are present.
- Hash records: 1,701 pairs checked; 1,685 MATCH, 6 bare-name MATCH, 7 SUPERSEDED, 3 DIFFERENT (pre-approval
  records, explained in `requirements_audit.md`).
- Recomputed from saved predictions:
  - classification RF Accuracy 0.9621, Macro-F1 0.9616, TP / FN / FP / TN 704 / 33 / 30 / 897; GB Macro-F1 0.9617;
  - regression RF MAE 12.38, RMSE 17.79, R² −0.552; Dummy MAE 18.66.
- Static scan: `allow_test=True` occurs only in the two one-time entry points. There are no risky module-level
  calls, and all modules import without side effects.

## Changes made in Phase 9

- **New:**
  - `docs/assignment/CENG463_Fall_2026_27_TakeHome.pdf` (byte copy);
  - `docs/prompts/phase9_project_readiness_audit_prompt.md`;
  - `src/audit/__init__.py`, `src/audit/phase9_evidence.py`, `src/run_phase9_audit.py`;
  - `results/09_project_readiness_audit/*`.
- **Edited:**
  - `README.md`: objective updates (status, Q3 dataset line, directory tree, threat count 10 → 11, Phase 9
    section, files-table row, duplicate "Remaining" line);
  - `docs/llm_usage_log.md`: Session 13 appended; diff shows no removed lines.
- **Removed:** only the disposable cache / metadata files listed in `cleanup_applied.csv`.
- **Not changed:** raw data, splits, models, results / figures of Phases 1–8, decision log, earlier prompts,
  `requirements.txt`, `.venv`.

## Files in this directory

| File | Content |
|---|---|
| `project_inventory.csv` | every file before cleanup: path, size, SHA-256, category A–D, extension |
| `project_size_summary.md` | sizes by directory / phase / type, largest files, ZIP estimate |
| `requirements_matrix_q1_q5.csv`, `requirements_audit.md` | 25-row compliance matrix and narrative audit |
| `report_evidence_manifest.csv`, `report_readiness.md` | evidence mapped to the 9 report sections |
| `reproducibility_audit.md` | environment, pins, entry points, seeds, OS, clean-room approach |
| `source_and_citation_audit.md` | dataset / literature / software citations, gaps |
| `llm_disclosure_completeness.md` | session ↔ prompt coverage, gaps, placeholders |
| `cleanup_dry_run.csv`, `cleanup_applied.csv`, `cleanup_review_required.csv` | cleanup plan, log and review list |
| `post_cleanup_integrity_report.md`, `post_cleanup_integrity.json` | post-cleanup verification |
| `submission_package_dry_run.md` | deliverables checklist, exclusions, size estimate |
| `remaining_student_actions.md` | prioritized actions |
| `hash_record_check.csv`, `figure_asset_checks.csv`, `documentation_path_checks.csv`, `static_guard_scan.csv`, `pre_cleanup_checks.json` | supporting check outputs |
