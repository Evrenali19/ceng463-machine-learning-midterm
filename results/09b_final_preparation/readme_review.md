# README review (Phase 9B, 2026-12-08)

Reviewed: `README.md` as it stood after Phase 9 (564 lines, 48 kB).
- Its full text was moved **unchanged** to `docs/PHASE_DOCUMENTATION.md`, behind a short note listing superseded
  statements. The byte comparison of the body with the old README is identical.
- The new `README.md` is a shorter, structured entry page that links to the detailed documents.

## Already correct (kept)

- The per-phase commands, runtimes, stages and safeguards (kept in `docs/PHASE_DOCUMENTATION.md`; the commands are
  summarized in the new "Running the code" table).
- The UCI source, DOI and licence, and the note that the class-code meanings are not stated by UCI.
- The directory tree and the generated-file table (kept in `docs/PHASE_DOCUMENTATION.md`; a compact tree is in the
  new README).
- The one-time Test protocol: commands in execution order, frozen selections, read-only outputs, refusing entry
  points.
- The warning not to run `run_phase1` … `run_phase5` in the working tree.
- Notes on feature-vector-disjoint evaluation and category-code features.

## Missing (before 9B)

| Required README element (prompt section 7) | Before 9B | After 9B |
|---|---|---|
| Project title, course, scope | present | present (rewritten) |
| Five assignment questions | implicit (by phase) | table: question → topic → dataset → folder |
| Two datasets | UCI only; Gym "source not yet documented" | both, with source, licence, size, split, notes |
| Repository structure | long tree | compact tree, plus the full tree in `PHASE_DOCUMENTATION.md` |
| Environment setup | present | present, plus the read-only restore step and `ENVIRONMENT.md` |
| Data sources and acquisition | UCI only | both, plus `scripts/fetch_gym_dataset.py` |
| How to run scripts | per phase | table with a "safe here?" column |
| Where figures and metrics are stored | generated-file table | summary plus the figure / table index |
| How experiment outputs are organized | partly | `results/<NN>_…/` convention described |
| How to run safe tests | `python -m pytest` only | `scripts/run_safe_tests.py` |
| Reproduce in an isolated copy | one line ("use an independent copy") | section, plus `REPRODUCIBILITY.md` |
| Inspect frozen final Test evidence | per-phase text | dedicated table, plus a hash-check snippet |
| References | none | `docs/references/bibliography.bib` |
| LLM assistance disclosure | one line under "Remaining" | dedicated section |
| Academic integrity and reproduction notes | scattered | dedicated section |
| Report status | "Remaining" list | table |

## Fixed

- Stale statements:
  - "Gym source / licence not yet documented" → now documented;
  - "`run_phase9_audit --evidence/--post` re-runnable" → do not re-run (this would rewrite the archived Phase 9
    evidence);
  - "3 unpinned direct imports" → pinned.
- Relative links: all 52 Markdown links in the README and the new / updated documents resolve, including heading
  anchors. Checked with a script; external URLs were not fetched.
- Commands:
  - The non-mutating commands were run: `scripts/run_safe_tests.py`, `scripts/fetch_gym_dataset.py` (verify mode),
    `scripts/check_submission_readiness.py --pre-report`, `scripts/build_figure_table_index.py`, the
    execution-record hash snippet.
  - Experiment runners were **not** run (by design). Their module paths were checked to exist.
  - The installation commands were checked in a fresh virtual environment (`dependency_audit.md`).
- Archived results: the Test tables were copied from the saved one-time outputs and are labelled "archived measured
  results". No interpretation was added.

## Remaining for the student

1. Add the repository URL to the LaTeX report. After publication it is recorded in `docs/repository_info.md`.
2. Add the LaTeX report (`report/`) and update the "Report status" table.
3. Optional: choose a licence for the code and documentation. None was added, because this is the student's
   decision.
4. Optional: remove the empty `experiments/` and `notebooks/` placeholders (a Phase 9 finding; they are harmless).
