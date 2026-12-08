# LLM records review (Phase 9B, 2026-12-08)

Reviewed files:
- `docs/llm_usage_log.md`: 13 sessions before Phase 9B; Session 14 (Phase 9B) is appended at the end of this phase;
- `docs/prompts/`: 14 prompt files;
- `docs/experimental_decisions.md`: D-001 – D-052, 26 open questions, errata E-1 and E-2.

Rule being disclosed (assignment PDF, "Academic Integrity"):
> "LLMs may be used solely for coding, debugging, and environment setup assistance. Do not use them to fabricate
> results or write the report's scientific interpretation. Describe permitted assistance and the corresponding
> prompts/tools in an LLM Usage Disclosure section."

This review only organizes what the records say. It invents no student statement and makes no judgment of
compliance; those are the student's.

## 1. Per-session record

Tool in every session: **Claude Code (Anthropic), model Claude Opus 5.5**, in a local terminal on the project folder.

| # | Date | Purpose | Prompt file | Main files created / changed | Type of assistance | What was executed | Missing information |
|---|---|---|---|---|---|---|---|
| 1 | 2026-12-02 | Phase 1: environment, data loading, dataset audit | `phase1_prompt.md` | `.venv`, `requirements.txt`, `.gitignore`, `pytest.ini`, `README.md`, `src/data/*`, `tests/`, `results/01_dataset_audit/`, `docs/dataset_feature_dictionary.md` | Environment setup, coding, testing; web-fetch of the UCI page (facts only); documentation-issue notes in `feature_metadata.py` | Conversion and audit pipeline; tests (71 passed) | No "Student review / changes" statement (only "Student review required") |
| 2 | 2026-12-02 | Phase 2: frozen split protocol | `phase2_prompt.md` | `src/protocol/*`, `data/splits/*`, `results/02_experimental_protocol/`, 49 tests | Coding, testing. Student supplied the class mapping (D-003) | Split freezing; tests (120 passed) | As in session 1 |
| 3 | 2026-12-02 | Phase 3: preprocessing, Q1(d) leakage demo | `phase3_prompt.md` | `src/preprocessing/*`, `src/evaluation/metrics.py`, `src/experiments/q1d_leakage.py`, `src/run_phase3.py`, `results/03_…` | Coding, debugging, testing. Experiment settings proposed by the assistant (D-011 etc., "student to confirm") | Q1(d) run once; tests (176) | As in session 1 |
| 4 | 2026-12-02 | Second Q1(d) demonstration (target leakage) | `phase3b_target_leakage_prompt.md` | `src/experiments/q1d_target_leakage.py`, step 3b, figure, tests | Coding, testing; environment fix (iCloud-evicted files) | Demonstration run; tests (195) | No student-review field |
| 5 | 2026-12-02 | Phase 4: Q2 classifiers | `phase4_prompt.md` | `src/classification/*`, `src/run_phase4.py`, `results/04_classification/` | Coding, debugging, figure layout, testing. Search spaces and protocol proposed (D-016 – D-020) | 185 CV fits plus validation; tests (250) | No student-review field |
| 6 | 2026-12-03 | Phase 5: Q4 trees and ensembles | `phase5_prompt.md` | `src/trees/*`, `src/run_phase5.py`, `results/05_trees_and_ensembles/` | Coding, debugging, testing. Grids and protocol proposed (D-022 – D-027) | Two full runs (~12 min each); tests (313) | No student-review field |
| 7 | 2026-12-03 | Phase 6: Q3 regression | `phase6_prompt.md` | `src/regression/*`, `src/run_phase6.py`, `results/06_gym_regression/`, Gym CSV copied (D-029) | Coding, debugging, testing. Task definition and protocol proposed (D-029 – D-036) | Runs 2 and 3 (~3.4 min each); tests (360) | No student-review field. The Gym data source was not documented at the time (resolved in 9B) |
| 8 | 2026-12-03 | Independent regression audit | `phase6_audit_prompt.md` | `src/regression/independent_audit.py`, `src/run_phase6_audit.py`, `results/06_…/independent_audit/` | Technical audit code, testing | Audit run (~17 s); tests | No student-review field |
| 9 | 2026-12-03 | Phase 7A: Q5(a–d), provisional MCDA | `phase7a_prompt.md` | `src/selection/*`, `src/run_phase7a.py`, guarded `src/run_phase7b.py`, `results/07_…` | Coding, debugging, testing. Rubric and PROVISIONAL qualitative scores derived from rubric descriptors (labelled not approved) | Two full runs; tests (402) | No student-review field |
| 10 | 2026-12-05 | Pre-test selection review | `phase7a_pretest_selection_review_prompt.md` | `src/selection/review*.py`, `src/run_phase7a_review.py`, `selection_review/` | Coding, testing. **At the student's request the assistant drafted the qualitative-score justification text** (marked PENDING STUDENT APPROVAL). Student decided the weights (D-047) | Selection stage rerun; review run; tests (414) | No student-review field. The student's review of the drafted justifications is not recorded |
| 11 | 2026-12-05 | Phase 7B: freeze and one-time classification Test | `phase7b_prompt.md` | `src/run_phase7b.py`, `src/run_phase7b_report.py`, `src/selection/final_*.py`, `results/07_…/final_test_phase7b/` | Coding, testing, guarded execution. Student approvals recorded (D-048) | Pre-test checks; **one** Test evaluation; report scripts; tests (424) | The student's approval was given in the conversation; the conversation text itself is not stored (only the prompt) |
| 12 | 2026-12-06 | Phase 8: one-time regression Test | `phase8_gym_final_test_prompt.md` | `src/regression/final_*.py`, `src/run_phase8*.py`, `results/06_…/final_test/` | Coding, debugging, guarded execution. Student selection rule (D-050) | Pre-test checks; **one** Test evaluation; report scripts; tests (435) | Prompt file has no header line (date / "verbatim"); no student-review field |
| 13 | 2026-12-08 | Phase 9: readiness audit and cache cleanup | `phase9_project_readiness_audit_prompt.md` | `src/run_phase9_audit.py`, `src/audit/phase9_evidence.py`, `results/09_project_readiness_audit/`, `docs/assignment/` (PDF copy), README | Technical audit, cleanup, documentation of technical facts; two generic web searches | Audit modes `--pre`, `--evidence`, `--apply-cleanup`, `--post`; tests (435) | Prompt file has no header line; "Student review / changes: [student to complete]" |
| 14 | 2026-12-08 | Phase 9B: technical readiness, GitHub, submission tooling | `phase9b_final_technical_preparation_prompt.md` | See `phase9b_summary.md` | Coding, environment, dependency pinning, provenance and licence verification (public web/APIs), documentation of technical facts, the authorized Q3(c) post-hoc diagnostic | Q3(c) diagnostic (Train / Validation only); figure-index generator; safe tests | Prompt file has no header line; contains the student ID (see section 6) |

## 2. The "Student review / changes" fields

The field is a **statement written by the student after a session**. It records:
- what the student checked in the assistant's output;
- what they accepted;
- what they changed themselves, or asked to be changed;
- what they rejected.

It is what makes the disclosure show human oversight, and only the student can write it. Status in the log:

| Sessions | What the log contains | Meaning |
|---|---|---|
| 1, 2, 3 | "Student review required: …" | A to-do note written by the assistant. **Not** a record of a review |
| 4 – 12 | No field | Nothing recorded |
| 13 | "Student review / changes: [student to complete]" | Placeholder |
| 14 | Placeholder (added at the end of Phase 9B) | Placeholder |

Recommended (student's choice): append one dated "Student review / changes" line per session, or a single
consolidated section at the end of the log. Do not edit the earlier entries.

### Student actions that need a description (to be written by the student; nothing is filled in here)

| # | Action / decision | Where recorded | What the student should state |
|---|---|---|---|
| 1 | Class mapping `Result = -1` = Phishing (D-003) | Session 2; `src/protocol/config.py` | The source of the mapping ("separate documentation review") |
| 2 | Positive class −1 for metrics | Session 3 | Confirmation |
| 3 | Split ratios, seeds, CV design given in prompts | Prompts 2, 6 | That these came from the student |
| 4 | 30 decisions marked "Student to confirm" (D-001, 002, 006, 011, 012, 014, 015, 016, 018, 019, 020, 022 – 027, 029 – 035, 039 – 042, 044, 052) | `docs/experimental_decisions.md` | Which were reviewed, accepted or changed |
| 5 | 26 open questions | `docs/experimental_decisions.md` | The answers, which belong in the report |
| 6 | Feature documentation-issue notes | Session 1 | Whether they were checked against the DOCX |
| 7 | Request for the second Q1(d) demonstration | Session 4 | That the student requested it after reviewing the first result |
| 8 | MCDA weights (D-047) | Session 10 | That the weights are the student's decision |
| 9 | Qualitative scores and the drafted justification text | Sessions 9, 10, 11 | How the scores and texts were reviewed / changed before approval (D-048) |
| 10 | Approval of the RF selection before Test (D-048) | Session 11 | The approval, in the student's words |
| 11 | Regression selection rule (D-050) | Session 12 | The decision |
| 12 | Authorization of the Q3(c) post-hoc diagnostic; Q3(a) wording | Session 14 | Confirmation |
| 13 | GitHub account, visibility, Gym CSV and student-ID publication choices | Session 14 | The choices made |
| 14 | Report text, interpretation and conclusions | — | That they were written by the student without LLM help (if true) |

## 3. Kısa açıklamalar (Türkçe)

- **`docs/llm_usage_log.md`:**
  - Projede LLM'in (Claude Code) hangi oturumda ne yaptığını ve ne yapmadığını tarih sırasıyla kaydeden açıklama
    dosyasıdır.
  - Her oturum için kullanılan araç, prompt dosyası, yazılan kod, çalıştırılan işlemler ve doğrulamalar yer alır.
  - Raporun "LLM Usage Disclosure" bölümünün kanıt dayanağıdır; "Student review / changes" satırlarını yalnızca
    öğrenci doldurabilir.
- **`docs/prompts/`:**
  - Öğrencinin her aşamada Claude Code'a verdiği talimatların birebir (verbatim) kopyalarını içerir; dosya başına
    bir aşama düşer (14 dosya).
  - Ödevin istediği "corresponding prompts/tools" açıklamasını karşılar.
  - Asistanın neyi, hangi kısıtlarla yapmasının istendiğini gösterir.
- **`docs/experimental_decisions.md`:**
  - Deneysel tasarım kararlarının kaydıdır. Her kararın tarihi, aşaması, alternatifleri, gerekçesi, kanıt dosyası
    ve kimin önerdiği / onayladığı burada tutulur.
  - "Student to confirm" ile işaretli kararlar asistan önerisidir ve öğrenci onayı bekler.
  - Açık sorular raporda öğrencinin yanıtlaması gereken konulardır.

## 4. Prompt summaries (factual)

| # | File | Summary |
|---|---|---|
| 1 | `phase1_prompt.md` | Set up the environment; load the UCI ARFF and DOCX unchanged; convert to CSV with provenance; produce a descriptive dataset audit and feature dictionary; no modelling |
| 2 | `phase2_prompt.md` | Define and freeze a leakage-aware 70/15/15 split (group-aware stratified, seed 42) and 5-fold CV inside Train; compare split strategies descriptively; record the class mapping |
| 3 | `phase3_prompt.md` | Build Pipeline-based preprocessing; implement the Q1(d) valid vs deliberately invalid (selection-before-CV) leakage comparison on Train only; Q1 evidence |
| 4 | `phase3b_target_leakage_prompt.md` | Add a second, clearly labelled target-leakage demonstration after the first showed no difference |
| 5 | `phase4_prompt.md` | Q2: tune and compare Dummy, Logistic Regression, Naive Bayes, k-NN with CV; one validation evaluation; class-weight intervention, threshold and error analysis |
| 6 | `phase5_prompt.md` | Q4: Decision Tree, Random Forest, AdaBoost, Gradient Boosting; complexity curves, diversity, feature importance, timing |
| 7 | `phase6_prompt.md` | Q3: regression on Gym Crowdedness with a chronological split; Dummy / OLS / Ridge / Lasso / DT / RF; complexity and regularization analysis; residuals; no Test |
| 8 | `phase6_audit_prompt.md` | Independent audit of the Phase 6 regression (alignment, metrics, leakage, shift) without Test access or changes |
| 9 | `phase7a_prompt.md` | Q5(a–d): robustness to missing features, bootstrap comparison, timing, multi-criteria framework; prepare but do not run the final Test |
| 10 | `phase7a_pretest_selection_review_prompt.md` | Record the student's weights; review the selection with sensitivity analyses before any Test access |
| 11 | `phase7b_prompt.md` | Freeze the classification candidates and the selection; run the single classification Test evaluation; report-only analyses |
| 12 | `phase8_gym_final_test_prompt.md` | Freeze the regression selection rule (lowest CV MAE → RF); run the single regression Test evaluation; report-only analyses |
| 13 | `phase9_project_readiness_audit_prompt.md` | Audit the whole project against the PDF; safe cache cleanup; no reruns, no Test access, no scientific text |
| 14 | `phase9b_final_technical_preparation_prompt.md` | Final technical readiness: Q3 follow-ups (authorized post-hoc Q3(c) diagnostic), dependencies, provenance and licences, README, figure index, GitHub publication, submission tooling; no report writing |

## 5. Observations for the student's disclosure (facts, not judgments)

1. Most recorded assistance is coding, debugging, testing and environment setup. The records also show:
   - **experimental-design proposals**: decision-log entries marked "assistant proposal / technical default /
     student to confirm";
   - **technical audits and documentation of computed facts**: summaries, README, audit reports;
   - **one drafted text** in Session 10: justifications for the qualitative MCDA scores, written at the student's
     request and marked pending approval.

   How to describe these against the PDF rule is the student's decision. The records are complete enough to describe
   them accurately.
2. Web access: Session 1 (UCI page), Session 13 (two generic searches), Session 14 (UCI, DataCite, Crossref, Kaggle,
   OpenML, Medium and project citation pages). Only public metadata was read; no personal or project data was sent.
3. The prompt files are stored, but the rest of each conversation (clarifications, the D-048 approval) is not.
4. Prompt files 12, 13 and 14 have no header line (date / "verbatim") like files 1 – 11. Their content is the prompt
   as pasted. They were left unchanged to preserve them as evidence; the date of each is in the log.
5. Every session is dated 2026-12-02 … 2026-12-08. The assignment PDF states the deadline as December 1, 2026, 23:59
   (Phase 9 finding). This is recorded, not resolved.

## 6. Publication decision for the LLM records

| Option | Content | Assessment |
|---|---|---|
| **A** | Publish all records unchanged | Only one item is sensitive: the student ID in the Phase 9B prompt (line 18 and the ZIP name in lines 537 / 577). Nothing else personal or secret was found (scan for IDs, e-mails, usernames, tokens, keys, passwords) |
| **B** | Public copy with the student ID replaced by `<STUDENT_ID>`; unredacted original kept locally in `private/originals/` (git-ignored) and used in the submission ZIP; redaction log in `docs/prompts/REDACTION_LOG.md` | Keeps the ID out of the public repository; the instructor still receives the verbatim prompt in the ZIP |

**Recommendation: B** (the ID is not needed publicly; the repository name already avoids it). It is the student's
choice (asked before publication). See `github_publication_review.md` for the decision taken.
