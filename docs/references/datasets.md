# Datasets

Verified in Phase 9B on 2026-12-08. Evidence and URLs: `source_verification.md`. Licences and redistribution:
`license_and_redistribution.md`. BibTeX: `bibliography.bib`.

## A. UCI Phishing Websites (Questions 1, 2, 4, 5)

| Field | Value |
|---|---|
| Name / ID | Phishing Websites, UCI Machine Learning Repository dataset id 327 |
| URL | https://archive.ics.uci.edu/dataset/327/phishing+websites |
| DOI | 10.24432/C51W2X (resolves to the UCI page; DataCite: publisher UCI Machine Learning Repository, year 2012) |
| Creators (UCI) | Rami Mohammad, Lee McCluskey |
| Year / donated | 2012 (dataset creation year on UCI); donated 2015-03-25; UCI page last updated 2024-03-05 |
| Licence | Creative Commons Attribution 4.0 International (CC BY 4.0), as stated on the UCI page |
| Introductory paper (UCI) | R. Mohammad, F. Thabtah, L. McCluskey, "An assessment of features related to phishing websites using an automated technique", ICITST 2012, pp. 492–497 |
| Size | 11,055 instances, 30 integer features, target `Result` ∈ {−1, 1} |
| Files used (unchanged, `phishing+websites/`) | `Training Dataset.arff` (800,920 B, SHA-256 `3bcf93b1…cb3e6`); `Phishing Websites Features.docx` (38,995 B, `f6f9326f…ca43c`); `.old.arff` (170,897 B, `18841a0b…19b51`, documented but not used, D-001) |
| Processed copy | `data/processed/phishing_websites.csv` (SHA-256 `685e9fbd…0d72`; faithful conversion, `data/processed/provenance.json`) |
| Download | https://archive.ics.uci.edu/static/public/327/phishing+websites.zip (contains the three files above) |

**Label semantics: documentation uncertainty.** Neither the UCI page, nor its variable table, nor the ARFF header
(`@attribute Result { -1,1 }`), nor the DOCX states which value of `Result` means "phishing". The same holds for the
numeric codes of the features: the DOCX describes the rules in words (Legitimate / Suspicious / Phishing) without a
numeric mapping. The project uses `Result = -1` = Phishing and `1` = Legitimate. That mapping was **supplied by the
student after a separate documentation review (D-003) and is not stated in the official sources**. The report must
present it as the project's interpretation or cite its source.

**Citation (UCI's suggested APA text):** Mohammad, R. & McCluskey, L. (2012). Phishing Websites [Dataset]. UCI
Machine Learning Repository. https://doi.org/10.24432/C51W2X. BibTeX key: `phishing_websites_327`.

## B. Gym Crowdedness (Question 3)

| Field | Value |
|---|---|
| Original publisher | Kaggle dataset "Crowdedness at the Campus Gym" by **Nick Rose** (Kaggle user `nsrose7224`) |
| URL | https://www.kaggle.com/datasets/nsrose7224/crowdedness-at-the-campus-gym |
| Version | 2 (2017-03-19, "New dataset, now with Date column!"); version 1 2016-12-14 |
| File | `data.csv`, 3,447,605 bytes (Kaggle metadata) |
| Licence (as served by Kaggle) | "Database: Open Database, Contents: Database Contents". The Kaggle page metadata links the Open Data Commons Database Contents License (DbCL) v1.0, and the metadata API lists `DbCL-1.0`. The label denotes ODbL 1.0 for the database and DbCL 1.0 for its contents |
| Collection (owner's statements) | Kaggle description: people counts "about every 10 minutes over the last year", plus weather and semester information; "collected with the consent of the university and the gym in question". Author's Medium post (2016-12-20): UC Berkeley RSF weight room; counts collected through an app (packd.org) with O. O'Donnell; weather from the DarkSky API. The measurement method itself is not described |
| Public mirror | OpenML dataset 43752 "Crowdedness-at-the-Campus-Gym", version 1 (uploaded 2022-03-24, collection date 19-03-2017), ARFF file 22102577, md5 `0419bb31…cb9f`, 62,184 instances × 11 features, same licence label |
| Project file | `data/raw/gym_crowdedness/data.csv`: 3,447,605 B, SHA-256 `49041220…98ff4`, read-only. Copied on 2026-12-03 from a local copy (D-029) |
| Relationship to public versions | **OpenML 43752 v1:** the downloaded ARFF has all 62,184 × 11 values equal to the project CSV in the same order, and pandas conversion reproduces the project CSV **byte for byte** (SHA-256 identical), verified in Phase 9B. **Kaggle v2:** same file name and identical byte size (3,447,605). Byte identity was not checked directly, because Kaggle downloads require an account |
| Row-count note | Kaggle description: "26,000 people counts"; Medium post: "more than 29,000"; the actual file and OpenML: 62,184 rows. The descriptions are older than, or differ from, the published file; the project uses the file as published |
| Re-acquisition | `python scripts/fetch_gym_dataset.py` downloads the OpenML copy, verifies md5 and SHA-256 and writes the identical CSV (read-only). Alternatively, download `data.csv` from the Kaggle page (Kaggle account required) and check `shasum -a 256 data.csv` = `490412204d0d90c58036788adaaba1a16968dfab525fad3fefe78a18bc998ff4` |

**Target.** `number_people` is an integer count (0–145, 128 distinct values); see `docs/q3_target_metadata.md`.

**Citation:** Rose, N. (2017). *Crowdedness at the Campus Gym* (Version 2) [Dataset]. Kaggle.
https://www.kaggle.com/datasets/nsrose7224/crowdedness-at-the-campus-gym. Licence: ODbL 1.0 / DbCL 1.0 (Kaggle
label). Accessed 2026-12-08. BibTeX keys: `rose2017crowdedness`; optional mirror `openml43752`; collection
background `rose2016training`.

## Local provenance of the copied files

- The UCI files were downloaded by the student before Phase 1. Their hashes were recorded at the start of Phase 1
  and are unchanged.
- The Gym CSV was found in a local tutorial-notebook folder (`MachineLearningNotebooks-main/15-gym_crowdedness.csv`)
  that has no README or licence file. Phase 9B identified its public origin (Kaggle / OpenML, above).
- No code, notebook or text from that folder is used by the project.
