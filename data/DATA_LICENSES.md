# Data sources, licences and attribution

## UCI Phishing Websites (`phishing+websites/`, `data/processed/`, `data/splits/`)

- Mohammad, R. & McCluskey, L. (2012). *Phishing Websites* [Dataset]. UCI Machine Learning Repository.
  https://doi.org/10.24432/C51W2X
- Licence: Creative Commons Attribution 4.0 International (CC BY 4.0),
  https://creativecommons.org/licenses/by/4.0/
- The files in `phishing+websites/` are unchanged copies of the files in the official UCI archive (SHA-256 identical).
- **Changes in `data/processed/phishing_websites.csv`:**
  - converted from ARFF to CSV;
  - nominal byte strings written as integer literals;
  - no rows or columns changed (`data/processed/provenance.json`).
- `data/splits/` contains project-generated row-id manifests.

## Gym Crowdedness (`data/raw/gym_crowdedness/data.csv`)

- Rose, N. (2017). *Crowdedness at the Campus Gym* (Version 2) [Dataset]. Kaggle.
  https://www.kaggle.com/datasets/nsrose7224/crowdedness-at-the-campus-gym
- Licence as stated by Kaggle: "Database: Open Database, Contents: Database Contents". This is read as:
  - the Open Database License (ODbL) v1.0, https://opendatacommons.org/licenses/odbl/1-0/, for the database;
  - the Database Contents License (DbCL) v1.0, https://opendatacommons.org/licenses/dbcl/1-0/, for its contents.
- The file is unchanged: SHA-256 `490412204d0d90c58036788adaaba1a16968dfab525fad3fefe78a18bc998ff4`. The identical
  file can be rebuilt from the OpenML mirror (dataset 43752) with `python scripts/fetch_gym_dataset.py`.
- Derived data in `results/06_gym_regression/` (including `final_test/`) and
  `results/09b_final_preparation/` were produced from this database:
  - split manifests;
  - predictions, which contain the original row ids and targets;
  - tables and figures.
  They are provided under the same ODbL / DbCL terms, with this attribution.

Details and verification: `docs/references/datasets.md`, `docs/references/source_verification.md`,
`docs/references/license_and_redistribution.md`.
