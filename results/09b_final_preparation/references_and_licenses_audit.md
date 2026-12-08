# References and licences audit (Phase 9B, 2026-12-08)

Phase 9 finding: "Gym dataset source and licence undocumented". Phase 9B resolved it with primary sources. Details
are in `docs/references/`:
- `datasets.md`: metadata, citation, re-acquisition;
- `source_verification.md`: claims S1–S20 with their sources;
- `license_and_redistribution.md`: per-item licence and decision;
- `bibliography.bib`: verified fields only.

| Item | Before 9B | After 9B | Evidence |
|---|---|---|---|
| UCI Phishing Websites source, DOI, creators, licence | in README | verified again; BibTeX copied verbatim from UCI | S1–S3 |
| UCI files are the official files | hashes recorded at Phase 1 start | official archive downloaded: all 3 SHA-256 values identical | S4 |
| UCI class-code meaning | not stated (D-003) | still not stated by any official source: documented as the student's interpretation | S5 |
| Gym original publisher | unknown | Kaggle "Crowdedness at the Campus Gym", Nick Rose (`nsrose7224`), version 2 (2017-03-19) | S6 |
| Gym licence | unknown | Kaggle label "Database: Open Database, Contents: Database Contents" (machine-readable: DbCL-1.0) | S7 |
| Gym file identity | unknown | Kaggle file size identical (3,447,605 B). The OpenML 43752 mirror reproduces the local CSV byte for byte (SHA-256 identical) | S8, S11 |
| Gym re-acquisition | none | `scripts/fetch_gym_dataset.py` (OpenML; md5 and SHA-256 verified; tested offline against the downloaded ARFF) | S11 |
| Dataset papers | not cited | 3 entries (ICITST 2012 without DOI; NCA 2014 and IET 2014 with Crossref-verified DOIs) | S13–S15 |
| Software citations | not cited | scikit-learn (verbatim JMLR BibTeX), NumPy, pandas, SciPy, Matplotlib | S16–S20 |
| Course PDF | copied to `docs/assignment/` in Phase 9 | excluded from the public repository and the ZIP (no redistribution licence; the instructor already has it) | `.gitignore`, `submission_common.py` |

**Redistribution decisions.**
- Both datasets may be redistributed with attribution: CC BY 4.0, and ODbL / DbCL under the Kaggle label.
- The student chose to include the raw Gym CSV publicly, with attribution in `data/DATA_LICENSES.md`.
- No licence was invented, and no bibliographic field was guessed. Unverified items (the ICITST 2012 DOI and the Kaggle
  byte identity) are listed as open in `source_verification.md`.

**For the report (student):** cite `phishing_websites_327` and `rose2017crowdedness`. Optionally also cite
`mohammad2012assessment` (introductory paper) and the software entries. State the class-mapping provenance and the
Gym licence label.
