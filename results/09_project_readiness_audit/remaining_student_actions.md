# Phase 9 — remaining student actions (prioritized)

The intentional absence of the LaTeX report is **not** listed as a defect. Nothing below may change a frozen
selection, a split, a model, or a test result.

## Priority 1 — compliance decisions (answers change what the report must contain)

1. **Q3(a) continuous response.** Decide, with the instructor if needed, whether the integer count target
   `number_people` (128 distinct values, 0–145) satisfies "a real dataset with a continuous response". If kept,
   state and justify it in the report (open question 19).
2. **Q3(c) training-vs-validation curves.** Choose one:
   - (a) describe the existing curves explicitly as training-fold vs CV-validation-fold curves; or
   - (b) explicitly authorize a separate, documented, descriptive Train-vs-Validation-partition curve (Train fit,
     Validation evaluation only, no test access, not used for selection). This would be a new technical step in a
     new session (open question 20; independent audit, recommended action 4).
3. **Submission timing.** The PDF deadline is 2026-12-01 23:59; the project sessions are dated 2026-12-02 to
   2026-12-08. Confirm the applicable deadline or extension.

## Priority 2 — missing technical / citation evidence

4. **Gym dataset source and licence.** Identify the upstream source and version, its licence and the access date.
   A public dataset with the same columns exists ("Crowdedness at the Campus Gym", Kaggle / OpenML 43752), but its
   identity with the local file was not verified and the row counts differ in the public description. See
   `source_and_citation_audit.md`.
5. **Repository link.** Create a GitHub / Colab repository and put its link in the report (PDF requirement). Before
   publishing, decide whether the assignment PDF and the datasets may be redistributed. The assistant publishes
   nothing without explicit approval.
6. **Label semantics source (Q1).** Give the source of "-1 = Phishing" (D-003) or state it as an assumption.

## Priority 3 — reproducibility hardening (optional, small)

7. Add pins for the three directly imported packages: `threadpoolctl==3.8.0`, `lxml==6.2.1`, `pillow==13.0.0`.
   Optionally add a full `pip freeze` lock file.
8. Do not re-run `run_phase1` … `run_phase5` in the active project: they have no guard and would rewrite
   hash-recorded outputs. Optionally add refuse-guards (code change, student decision).
9. Optional erratum notes (historical records left unchanged by the assistant):
   - D-040 cites `src/selection/timing.py`; the code is in `src/selection/compare.py`;
   - the independent audit's `oof_predictions.csv` means `tuning/cv_selected_oof_predictions.csv`.
10. The 8 Phase 1–3 figures exist only as 300-dpi PNG without captions JSON. This is acceptable for LaTeX; produce
    vector versions only if wanted (this would regenerate Phase 1–3 outputs; do it only in a copy, see item 8).

## Priority 4 — report content that only the student can write

11. All interpretation and discussion in the 25 sub-questions (column `student_authored` in
    `requirements_matrix_q1_q5.csv`), including:
    - Q1(d): disclose that demo 2 was added after demo 1 (D-015);
    - Q5(d): justify the weights and present both the approved-weight ranking and the global Dirichlet summary;
    - Q5(e): report the GB vs RF test Macro-F1 difference of 0.0001 with the selection unchanged;
    - Q3: present the negative test R² values unaltered; discuss the Train / Validation / Test differences
      (observations only were recorded).
12. Decide the remaining open items in `docs/experimental_decisions.md`: 1–3, 5, 7–8, 10–13, 15–21, 25. They
    include "Student to confirm" technical defaults such as D-001, D-002 and D-014.
13. **LLM disclosure.** Fill the "Student review / changes" fields (Sessions 4–13) and list any other AI tools. Write
    report section 8 (placeholders in `llm_disclosure_completeness.md`).
14. **Hardware / software summary** in the report (facts in `reproducibility_audit.md`). Add software citations.
15. **Packaging** (after the report): `CENG463_Midterm_<StudentID>.zip` without `.venv` and caches (see
    `submission_package_dry_run.md`). Then run a fresh-venv `python -m pytest` in an unpacked copy.
