# Source verification log (Phase 9B, 2026-12-08)

Each row records:
- a claim used in `datasets.md`, `bibliography.bib` or `license_and_redistribution.md`;
- the primary source checked, and what was compared.

All checks used public pages or public APIs. No account login was used and no personal data was sent.
"Not verified" means not verified; nothing was guessed.

## Datasets

| # | Claim | Source checked | Method / result |
|---|---|---|---|
| S1 | UCI dataset 327: title, creators (Rami Mohammad, Lee McCluskey), year 2012, donation date 2015-03-25, 11,055 instances, 30 features, licence CC BY 4.0, introductory paper | https://archive.ics.uci.edu/dataset/327/phishing+websites (HTML page and its embedded metadata) | Fields read from the page. The licence link points to https://creativecommons.org/licenses/by/4.0/legalcode |
| S2 | UCI DOI 10.24432/C51W2X | DataCite API https://api.datacite.org/dois/10.24432/C51W2X | Record found: publisher UCI Machine Learning Repository, publication year 2012, URL = the UCI page |
| S3 | UCI BibTeX and APA citation text | The citation box on the UCI page | Copied verbatim into `bibliography.bib` (`phishing_websites_327`) and `datasets.md` |
| S4 | The local UCI files are the official files | https://archive.ics.uci.edu/static/public/327/phishing+websites.zip | Downloaded to a temporary folder. The archive holds `Training Dataset.arff`, `Phishing Websites Features.docx`, `.old.arff`, and all three SHA-256 values equal the local files (`3bcf93b1…`, `f6f9326f…`, `18841a0b…`) |
| S5 | The −1/1 meaning of `Result` is not stated by UCI | UCI page variable table; ARFF header; DOCX text | No statement found: the ARFF declares `@attribute Result { -1,1 }` only. Unchanged from Phase 1 (D-003) |
| S6 | Kaggle dataset: title, owner `nsrose7224` (Nick Rose), dataset id 527, versions (v1 2016-12-14, v2 2017-03-19) | https://www.kaggle.com/datasets/nsrose7224/crowdedness-at-the-campus-gym (public page and JSON-LD) and Kaggle's public dataset metadata endpoints (no login) | The fields match. The version list shows two versions; the latest is 2 |
| S7 | Kaggle licence | Same page: JSON-LD `license.name` = "Database: Open Database, Contents: Database Contents", `license.url` = http://opendatacommons.org/licenses/dbcl/1.0/. Kaggle metadata `licenses` = `DbCL-1.0`. Version view `licenseName` = the same label | Recorded as served. See `license_and_redistribution.md` for how the label is read |
| S8 | Kaggle file `data.csv`, 3,447,605 bytes | Kaggle public file-list metadata | `totalBytes` = 3,447,605, equal to the local file size. Content hash **not verified**, because downloads require an account |
| S9 | Kaggle description ("26,000 people counts", "about every 10 minutes", consent statement) | Kaggle page description (also reproduced on OpenML) | Quoted as written |
| S10 | OpenML 43752 v1: name, upload date 2022-03-24, 62,184 × 11, licence label, file id 22102577, md5 | https://www.openml.org/api/v1/json/data/43752 and the qualities endpoint | Fields read. No creator or citation field is filled in |
| S11 | The OpenML copy reproduces the local CSV byte for byte | ARFF downloaded from https://openml.org/data/v1/download/22102577/Crowdedness-at-the-Campus-Gym.arff | md5 equals the API value. Parsed with pandas, all 11 columns equal the local CSV (maximum absolute difference 0; dates equal). Written back with `to_csv(index=False, lineterminator="\n")`, the SHA-256 equals the local `490412204d0d…98ff4`. This is the same conversion as `scripts/fetch_gym_dataset.py` |
| S12 | Collection background (UC Berkeley RSF weight room, packd.org app with O. O'Donnell, DarkSky weather, "more than 29,000" counts, 2016-12-20) | Author's Medium RSS feed https://medium.com/feed/@nicksrose72 (post "Training with Weights: Machine Learning at the Gym") | Read from the feed text. The post has no licence statement; it is used only as background |

## Papers and software

| # | Entry | Source checked | Result |
|---|---|---|---|
| S13 | `mohammad2012assessment` (ICITST 2012, pp. 492–497, London, IEEE, IEEE Xplore 6470857) | University of Huddersfield research portal record and the Semantic Scholar API | Authors, title, venue, pages, location, IEEE Xplore id agree. **DOI not verified**: no Crossref record was found, so no DOI is given. ISBNs were seen in the record but are omitted from the BibTeX |
| S14 | `mohammad2014predicting` | Crossref API, DOI 10.1007/s00521-013-1490-z | Title, authors, journal, 25(2), 443–458, 2014 (online 2013-11-21) agree |
| S15 | `mohammad2014intelligent` | Crossref API, DOI 10.1049/iet-ifs.2013.0202 | Title, authors, journal, 8(3), 153–160, 2014 agree |
| S16 | `JMLR:v12:pedregosa11a` | https://jmlr.org/papers/v12/pedregosa11a.bib (linked from scikit-learn's "citing" section) | Copied verbatim |
| S17 | `harris2020array` | Crossref API, DOI 10.1038/s41586-020-2649-2; numpy.org citing page | Title, journal, 585(7825), 357–362, 2020 agree; first author only, plus "and others" |
| S18 | `mckinney2010data` | Crossref API, DOI 10.25080/Majora-92bf1922-00a; pandas.pydata.org citing page (editors) | Agrees |
| S19 | `virtanen2020scipy` | Crossref API, DOI 10.1038/s41592-019-0686-2; scipy.org citing page | Agrees; first author only, plus "and others" |
| S20 | `hunter2007matplotlib` | Crossref API, DOI 10.1109/MCSE.2007.55; matplotlib.org citing page | Agrees |

## Not verified (open items for the student)

- Byte identity of the local Gym CSV with the Kaggle file. Only the size was compared; a Kaggle login is required.
- The DOI of the 2012 ICITST paper.
- The meaning of the class codes in the UCI dataset, from an official source (D-003).
- The course's citation style (IEEE / APA / other) is not specified in the assignment PDF. `bibliography.bib`
  works with any BibTeX style.
