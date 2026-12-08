# Phase 9 — source and citation audit

No citation was invented. Each item states what is recorded in the project and what was checked externally in
Phase 9 (two generic web searches; no project or personal data was sent). Anything not verified is marked as such.

## 1. UCI Phishing Websites (Q1, Q2, Q4, Q5)

| Item | Recorded in the project | Phase 9 check |
|---|---|---|
| URL | `https://archive.ics.uci.edu/dataset/327/phishing+websites` (`data/processed/provenance.json`, README) | UCI dataset page id 327 found by web search |
| DOI | `10.24432/C51W2X` | matches the UCI page |
| Licence | "CC BY 4.0 (as stated on the UCI page)" | UCI page states CC BY 4.0 |
| Creators | R. Mohammad, L. McCluskey (README; the DOCX also names F. Thabtah) | UCI suggested citation credits Rami Mohammad and Lee McCluskey (2012) |
| Instances / features | 11,055 rows, 30 features | UCI page: 11,055 instances, 30 features (integer) |
| Original files | `phishing+websites/` (ARFF, DOCX, `.old.arff`) | SHA-256 equal to provenance (Phase 9) |

**Citation the student must format:** the UCI dataset entry with DOI 10.24432/C51W2X and its CC BY 4.0
attribution. The suggested citation text on the UCI page should be copied by the student.

**Label semantics (flag).** The meaning of `Result` = -1 / 1 and of the feature codes is not stated in the DOCX
or on the UCI page (Phase 1 audit). -1 = Phishing is a student-supplied interpretation (D-003). The report must
give its source or state it as an assumption.

## 2. Original feature documentation (`Phishing Websites Features.docx`)

- Preserved unchanged; a verbatim extraction is in `docs/source_extracts/docx_full_extraction.md` / `.json`.
- The DOCX embeds bibliography entries (`customXml/item1.xml`, listed in the extraction), including:
  - Mohammad, Thabtah, McCluskey (2012), "An Assessment of Features Related to Phishing Websites using an
    Automated Technique", ICITST, London;
  - Mohammad, Thabtah, McCluskey (2013), "Intelligent Rule based Phishing Websites Classification", *IET
    Information Security* 7(3);
  - Pan & Ding (2006), "Anomaly Based Web Phishing Page Detection", ACSAC (DOI 10.1109/ACSAC.2006.13);
  - web sources (WhoIs, Alexa, Google Webmaster Tools, Backlinko, PhishTank, StopBadware).
- Whether to cite the two Mohammad et al. papers as the dataset's methodological source is the student's decision.
  The metadata above is copied from the DOCX, not verified against publisher pages.

## 3. Gym Crowdedness (Q3) — **citation gap**

| Item | Recorded in the project | Phase 9 check |
|---|---|---|
| Local origin | `~/Desktop/MachineLearningNotebooks-main/15-gym_crowdedness.csv`; byte-identical copy at `~/Desktop/ml projects/gym_crowdedness/data/15-gym_crowdedness.csv` (`audit/audit_summary.json`) | The local folder is a tutorial notebook collection (numbered CSV + notebook pairs). It has **no README or LICENSE file** |
| Upstream publisher / URL | **not recorded** (D-029: "student to confirm and cite") | Web search finds a public dataset with matching column names: "Crowdedness at the Campus Gym" (Kaggle, posted by Nick Rose; mirrored on OpenML as dataset 43752). **Byte identity with the local file was NOT verified.** The public description mentions about 26,000 counts, while the local file has 62,184 rows. The student must confirm which version was used |
| Licence / usage rights | **not recorded** | Not found in the Phase 9 search. **Missing** |
| Collection method | not recorded (the public description says counts were logged about every 10 minutes) | Not verified |

**Required student action.** Identify the actual upstream source of the CSV (and version), and record its URL,
author, licence and access date. Then cite it, or state clearly that the source could not be confirmed.

## 4. Kaggle notebooks / external code / research material

- No Kaggle notebook, external code or research paper is referenced in `src/`, `tests/` or `docs/` (search for
  "kaggle", "github.com", "colab").
- The Gym CSV came from a local tutorial notebook collection. **Whether any of its notebooks influenced the
  student's work is for the student to state.** The project code does not import or copy from it.
- Software that should be cited or acknowledged: scikit-learn 1.9.1, NumPy 2.5.5, pandas 3.1.2, SciPy 1.18.1,
  matplotlib 3.11.2, python-docx 1.2.0, joblib 1.6.0, pytest 9.2.0.
- LLM assistance: Claude Code (Anthropic), model Claude Opus 5.5, Sessions 1–13 (`docs/llm_usage_log.md`).

## 5. Repository link

- The project is **not** a git repository and has **not** been published. There is no GitHub or Colab link.
- The PDF requires "a public or access-granted GitHub/Colab repository link in the report".
- Remaining requirement (student). Before publishing, decide whether the instructor's assignment PDF
  (`docs/assignment/`) and the raw datasets may be redistributed: UCI data is CC BY 4.0; the Gym licence is unknown.
- Nothing was published in Phase 9.

## Sources consulted in Phase 9

- [UCI ML Repository — Phishing Websites (id 327)](https://archive.ics.uci.edu/dataset/327/phishing+websites)
- [OpenML dataset 43752 (Crowdedness at the Campus Gym mirror)](https://api.openml.org/d/43752)
- [Kaggle dataset mirror listing: nsrose7224 / crowdedness at the campus gym](https://baselight.app/u/kaggle/dataset/nsrose7224_crowdedness_at_the_campus_gym)
- [Author's write-up (Medium): "Training with Weights: Machine Learning at the Gym"](https://medium.com/@nicksrose72/training-with-weights-machine-learning-at-the-gym-356c643b402f)
