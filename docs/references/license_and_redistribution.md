# Licences and redistribution (Phase 9B, 2026-12-08)

This file records what each third-party item allows and what the project does with it. It is a documentation
record, not legal advice. Download permission is not assumed to imply redistribution permission.

| Item | Path in project | Licence (source) | Redistribution allowed? | Conditions | Decision |
|---|---|---|---|---|---|
| UCI Phishing Websites raw files (ARFF, DOCX, `.old.arff`) | `phishing+websites/` | CC BY 4.0 (UCI dataset page, S1) | Yes | Attribution: creators, title, link, licence. Indicate changes | Include unchanged, with attribution in `data/DATA_LICENSES.md` and README |
| Processed UCI CSV | `data/processed/phishing_websites.csv` | Adapted from the CC BY 4.0 material | Yes | As above. The changes (ARFF → CSV, byte strings → integer literals, no row or column changes) are documented in `data/processed/provenance.json` | Include, with a change notice |
| Frozen Phishing split manifests | `data/splits/` | Project-generated metadata (row ids, partitions) | Yes | — | Include |
| Gym Crowdedness CSV | `data/raw/gym_crowdedness/data.csv` | Kaggle label "Database: Open Database, Contents: Database Contents" (S7) | Yes, under the label as served | ODbL 1.0 (the "Open Database" part): attribution, keep the licence notice, share-alike for adapted databases. DbCL 1.0 (contents): permissive | Redistribution is permitted. **Whether to publish the raw CSV in the public repository is a student decision** (see "Gym CSV options" below). `scripts/fetch_gym_dataset.py` gives a verified alternative |
| Derived Gym outputs (splits, predictions, tables, figures) | `results/06_gym_regression/` (incl. `final_test/`), `results/09b_…` | Produced works and derived data of the Gym database | Yes | ODbL treats published "produced works" as needing a notice of the source database. Prediction files contain row ids and targets copied from the database: treat them as derived data under the same attribution / share-alike terms | Include, with attribution in README and `data/DATA_LICENSES.md` |
| Assignment PDF | `docs/assignment/CENG463_Fall_2026_27_TakeHome.pdf` | Course material, no licence | **Not established** | — | **Excluded** from the public repository (`.gitignore`) and from the ZIP (the instructor already has it). Referenced by title only |
| Python packages | `.venv/` (not distributed) | BSD-3 / MIT / PSF, etc. | Not redistributed | Cite where required (scikit-learn, NumPy, pandas, SciPy, Matplotlib) | `.venv` excluded; versions listed in `requirements*.txt` |
| Project code and documentation | `src/`, `tests/`, `scripts/`, `docs/` | Student's work. No open-source licence has been chosen | Public visibility does not grant reuse rights | — | No LICENSE file was added: choosing one is the student's decision. Without one, default copyright applies |

## Reading the Kaggle label

- Kaggle shows the human-readable label "Database: Open Database, Contents: Database Contents". The machine-readable
  fields (JSON-LD URL and API `licenses`) name only **DbCL-1.0**.
- The project reads the label as the Open Data Commons combination: **ODbL 1.0** for the database and **DbCL 1.0**
  for the individual contents.
- To be safe, the project follows the **stricter** of the two (ODbL):
  - attribute the source and licence wherever the data or a derived database is redistributed;
  - keep the licence notice;
  - offer any adapted database under the same terms.
- The project does not adapt the database (the CSV is unchanged). Derived prediction tables are released with the
  same notice.

## Gym CSV options (student decision before public release)

1. **Include the raw CSV** (unchanged, read-only), with attribution and the ODbL / DbCL notice in
   `data/DATA_LICENSES.md`.
   - Fresh clones run all tests directly.
   - The licence label permits this.
2. **Exclude the raw CSV from the public repository** and rely on `python scripts/fetch_gym_dataset.py`, which
   rebuilds the identical file from OpenML.
   - Tests that read the CSV need the fetch step first.
   - The submission ZIP still contains the CSV, so the instructor needs no download.

## Other privacy / redistribution notes

- The only machine-specific absolute path in tracked files, which includes the local macOS username, is in the
  frozen one-time record `results/07_robustness_model_selection/final_test_phase7b/EXECUTION_STARTED.json` (field
  "command"). The file is read-only and hash-recorded as evidence of the single Test evaluation, so it is **not
  edited**.
- `~/Desktop/…` style paths in some documentation are home-relative and do not contain the username.
- The student ID appears only in the verbatim Phase 9B prompt and in the local, git-ignored
  `submission.local.json`. See `results/09b_final_preparation/github_publication_review.md`.
