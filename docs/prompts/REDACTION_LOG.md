# Redaction log — public copies of the prompt files

Decision by the student (Phase 9B, 2026-12-08): the public repository shows a redacted copy of one prompt file. The
unredacted original is preserved locally and goes into the submission archive.

| File | Lines | Original text | Public text | Reason |
|---|---|---|---|---|
| `docs/prompts/phase9b_final_technical_preparation_prompt.md` | 18, 537, 577 | the student ID (9 digits) | `<STUDENT_ID>` | personal identifier; not needed in a public repository |

- No other change was made: same lines, same text otherwise. `diff` shows exactly the three lines above.
- Original: `private/originals/docs/prompts/phase9b_final_technical_preparation_prompt.md`. It is git-ignored, kept
  locally and byte-identical to the file as first saved.
  - SHA-256 of the original: `ce3a784e4a0d71a5380ff6019cd4c0076dea98ef65d60bb1d7f69bfe9318563b`
  - SHA-256 of the public copy: `8131807596d6b01f6a2a3e6a01d035ff891cce23021e83cea3c0e058ba6e7c36`
- The submission archive: `scripts/build_submission.py` replaces every file that has a counterpart under
  `private/originals/` with that original. The instructor therefore receives the verbatim prompt. The archive listing
  marks such files as "unredacted original from private/originals/".
- No other prompt file, log entry or decision record contains personal data (Phase 9B scan for IDs, e-mail
  addresses, local usernames, tokens, keys and passwords: `results/09b_final_preparation/llm_records_review.md`,
  section 6).
