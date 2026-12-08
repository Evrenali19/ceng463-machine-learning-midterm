# Submission readiness (Phase 9B, 2026-12-08)

## Required deliverables (assignment PDF, "Submission Format and Deliverables")

| # | Deliverable | Status | Where |
|---|---|---|---|
| 1 | LaTeX source report | **PENDING (student)** | `report/*.tex` (with `\documentclass`) |
| 2 | Compiled report PDF | **PENDING (student)** | `report/*.pdf` |
| 3 | Executable Python scripts | ready | `src/` (entry points `python -m src.run_phase*`), `scripts/` |
| 4 | `requirements.txt` / environment file | ready | `requirements.txt`, `requirements-lock.txt` |
| 5 | Instructions to reproduce | ready | `REPRODUCIBILITY.md`, `README.md`, `docs/PHASE_DOCUMENTATION.md` |
| 6 | Saved tables and figures | ready | `results/` (78 figures, 50 key tables indexed in `docs/FIGURE_AND_TABLE_INDEX.md`) |
| 7 | Compact hardware / software summary | ready | `ENVIRONMENT.md`, `results/09b_final_preparation/environment_snapshot.json` |
| 8 | Repository link **in the report** | URL ready; citing it is **PENDING (student)** | https://github.com/Evrenali19/ceng463-machine-learning-midterm (`docs/repository_info.md`) |
| — | Archive name | ready | `CENG463_Midterm_<StudentID>.zip`. The ID is read from the git-ignored `submission.local.json` |
| — | Submission channel | student | Microsoft Teams assignment only (PDF: "Email submissions will not be accepted") |

`python scripts/check_submission_readiness.py --pre-report` → **MISSING: 0, PENDING (report): 3**. The 3 PENDING items
are the report source, the compiled PDF and the URL inside the report.

## Tools

| Script | Purpose | Verified |
|---|---|---|
| `scripts/check_submission_readiness.py` | Checks required files, required folders (minimum counts), the 128 indexed assets, the repository URL, the report (`.tex`, PDF header and size, URL in `.tex` and in the PDF via `pdftotext`, section keywords as warnings), caches and the student ID. `--pre-report` marks only the report items PENDING. `--estimate-size`, `--write-manifest` | yes: exit 1 before publication (URL MISSING), exit 0 with 3 PENDING after it |
| `scripts/build_submission.py` | Runs the final checks; **refuses (exit 2, writes nothing) if anything is missing**, including the report. Builds a deterministic ZIP (fixed timestamps, sorted entries, prefix `CENG463_Midterm_<id>/`), writes `.zip.sha256` and a contents CSV to `dist/`, then re-opens the ZIP and validates CRCs, the entry list, per-entry SHA-256, the required entries and the absence of caches. Files under `private/originals/` replace their redacted public copies | refusal: run in the project (no report) → REFUSED, `dist/` not created. Success path: run in a scratch clone with a dummy report, a fake URL and a fake ID → 771 entries, 37.27 MB, `unzip -t` OK, checksum OK, excluded paths absent, and a rebuild is byte-identical. The test ZIPs and the clone were deleted |

No final ZIP was created: the report does not exist yet.

## Archive contents (estimate, 2026-12-08)

- Files: 769 (139.55 MB uncompressed). Estimated ZIP: ~37.3 MB (DEFLATE level 9). Adding the report adds its size.
- Listing: `results/09b_final_preparation/submission_contents_manifest.csv`, with archive path, source path, size,
  SHA-256 and note. The public copy uses the placeholder `CENG463_Midterm_<StudentID>/`.
- Included top-level items: `README.md`, `REPRODUCIBILITY.md`, `ENVIRONMENT.md`, `requirements*.txt`, `pytest.ini`,
  `.gitignore`, `src/`, `tests/`, `scripts/`, `data/`, `phishing+websites/`, `results/`, `docs/`, `report/`.
- Excluded: `.venv/`, `.git/`, caches, `dist/`, `private/` (only its originals are substituted), `docs/assignment/`
  (the course PDF), `submission.local.json`, LaTeX auxiliary files, `experiments/` and `notebooks/` placeholders.

## Steps for the student after writing the report

```bash
# 1. put the report in report/ (main .tex + compiled .pdf), cite https://github.com/Evrenali19/ceng463-machine-learning-midterm
python scripts/check_submission_readiness.py            # final mode: everything must be OK (warnings are advisory)
git add report && git commit -m "Add LaTeX report" && git push
python scripts/build_submission.py                      # writes dist/CENG463_Midterm_<id>.zip + .sha256 + contents CSV
# 2. upload dist/CENG463_Midterm_<id>.zip to the Microsoft Teams assignment
```

## Notes for the student (facts, no change made)

- The PDF states the deadline as **December 1, 2026, 23:59**, and all project sessions are dated 2026-12-02 – 08
  (Phase 9 finding). Any arrangement with the instructor is outside this repository.
- The report must contain the nine required sections, including "LLM Usage Disclosure" (see
  `llm_records_review.md`) and "References and reproducibility appendix (commands, links, configurations)".
