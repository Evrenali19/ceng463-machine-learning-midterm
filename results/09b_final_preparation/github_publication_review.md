# GitHub publication review (Phase 9B, 2026-12-08)

## Result

| Item | Value |
|---|---|
| Repository | **https://github.com/Evrenali19/ceng463-machine-learning-midterm** |
| Visibility | Public (GitHub API `visibility = PUBLIC`; the page returns HTTP 200 without authentication) |
| Owner account | `Evrenali19`: one of two GitHub accounts logged in through `gh`, chosen by the student |
| Branch / first commit | `main` / `62c6e4f5c8957db3e0daa14da6debdb14884fd0a`. `git ls-remote origin main` equalled the local `HEAD` |
| Created with | `gh repo create Evrenali19/ceng463-machine-learning-midterm --public --source . --remote origin --push` (gh 2.100.0) |
| Recorded in | `README.md`, `docs/repository_info.md`, `results/09b_final_preparation/phase9b_summary.md` |

No existing repository was modified. The name was checked first ("Could not resolve to a Repository"), and no other
repository's visibility was touched. No token was requested, printed or written to any file.

## Decisions taken by the student (asked before any commit)

| Question | Choice |
|---|---|
| Owner account | Evrenali19 |
| Visibility | Public |
| Student ID in the Phase 9B prompt file | redacted in the public copy (`docs/prompts/REDACTION_LOG.md`); original in git-ignored `private/originals/`, used for the ZIP |
| Raw Gym CSV | included, unchanged, with ODbL / DbCL attribution (`data/DATA_LICENSES.md`) |
| Commit author e-mail | the GitHub noreply address of the owner account (repository-local `git config`; global config unchanged) |

## Pre-publication review of the staged file list (772 files, 139.5 MB)

| Check | Method | Result |
|---|---|---|
| Secrets | regex over all staged text files: GitHub / OpenAI-style tokens, AWS keys, private-key blocks, Slack tokens, `password=`, `api_key=` | none |
| Personal data | student ID, e-mail addresses, local username, `/Users/<name>` paths | Student ID: only in the Phase 9B prompt (redacted before the first commit) and in the archive paths of the submission manifest (changed to `<StudentID>` before the first commit). The local username appears once, in the frozen read-only marker `final_test_phase7b/EXECUTION_STARTED.json` (field `command`); it is kept unchanged as one-time evidence (`license_and_redistribution.md`). Gmail address: none in files; not in commit metadata (noreply) |
| Pushed history | `git grep <student-id> HEAD`, `git grep -i @gmail HEAD`, `git log --format=%ae%n%ce` | 0 hits, 0 hits, only the noreply address |
| Oversized files | largest staged files: 23.0 MB, 18.3 MB, 7.0 MB, 7.0 MB, 6.3 MB | all below GitHub's 50 MB warning limit; no Git LFS needed |
| Licensing | `docs/references/license_and_redistribution.md` | UCI files: CC BY 4.0. Gym CSV: ODbL / DbCL label. Course PDF: excluded (`docs/assignment/` ignored). No code licence chosen (student's decision) |
| Unrelated files | file list reviewed by top-level folder | none: no `.venv`, caches, editor files, local config or build outputs |
| Byte exactness | git blob hash of every staged file vs the working-tree bytes | 772 / 772 identical, after adding `.gitattributes` (`* -text`) |

**End-of-line issue found and fixed before the first commit.**
- The global git setting `core.autocrlf=input` would have converted the CRLF line endings of
  `phishing+websites/Training Dataset.arff` and `.old.arff` to LF in the repository. That would change their SHA-256
  and fail the raw-integrity tests in every clone.
- The new `.gitattributes` (`* -text`) disables all end-of-line conversion for this repository, so every file is
  stored byte for byte.

## `.gitignore`

| Excluded | Why |
|---|---|
| `.venv/`, `venv/`, `env/`, `__pycache__/`, `*.py[cod]`, `.pytest_cache/`, tool caches, `.ipynb_checkpoints/` | environments and caches |
| `.DS_Store` (except `results/06_gym_regression/.DS_Store`), `Thumbs.db`, `.idea/`, `.vscode/`, `*.swp`, `*~` | OS / editor files. The kept `.DS_Store` is listed in the Phase 7A protected-input hash record |
| `*.tmp`, `*.log`, `*.partial`, `tmp/` | temporary files. No `.log` file exists among the results |
| `.env`, `.env.*`, `*.pem`, `*.key`, `.netrc`, `submission.local.json`, `*.local.json` | secrets and local configuration |
| `private/`, `dist/`, `docs/assignment/` | unredacted originals, built archives, the course PDF |
| LaTeX auxiliary files (`*.aux`, `*.bbl`, `*.log`, `*.synctex.gz`, `*.toc`, …) | build by-products. The `.tex` sources and the compiled PDF are tracked |

Kept: every result, figure, table, script, test, document, frozen manifest, saved model and raw data file.
`git status --ignored` lists only `.venv/`, `docs/assignment/`, `private/` and `submission.local.json`.

## Clean-clone check (before publication)

The local commit was cloned into a scratch directory and checked with a fresh virtual environment built from
`requirements.txt`:
- `scripts/restore_read_only_permissions.py`: 24 files set read-only.
- `scripts/run_safe_tests.py`: **391 passed, 44 deselected**.
- The raw-file SHA-256 values equal the originals.

The scratch clone was deleted afterwards.

## After publication

- A second commit adds the verified URL (README, `docs/repository_info.md`), the Phase 9B reports and the
  Session 14 LLM-log entry. It is pushed the same way, and its hash is recorded in `final_integrity_report.md`.
- The student cites the URL in the LaTeX report. When the report is added to `report/`, commit and push it, then
  build the ZIP (`submission_readiness.md`).
