# Phase 1 prompt given to Claude Code (verbatim)

Session date: 2026-12-02. Tool: Claude Code (model: Claude Opus 5.5). The text below is the
complete instruction the student gave for Phase 1, kept here for the LLM-usage disclosure.

---

We are starting a university Machine Learning take-home midterm project (CENG463 – Machine Learning). I want you to act as a careful Python/ML engineering assistant.

We will work incrementally. **Your task in this session is ONLY Phase 1: Project Setup, Dataset Inspection, Data Understanding, and Dataset Audit.**

Do not start training models, performing feature engineering, constructing preprocessing pipelines, or splitting the dataset yet.

## 1. Project context

The working directory is `ML Take Home Midterm`.

Inside this directory, I have placed the original UCI Phishing Websites dataset folder, named something similar to `phishing+websites`.

It contains:

- `Training Dataset.arff`
- `Phishing Websites Features.docx` (possibly a longer filename)

Do not assume exact filenames or paths. Inspect the directory and locate the actual files first.

Original dataset source:
https://archive.ics.uci.edu/dataset/327/phishing+websites

This dataset will be used for classification experiments across Questions 1, 2, 4, and 5 of the midterm. Question 3 will use a separate regression dataset later.

Our priorities are:

1. Correctness and data integrity
2. Reproducibility
3. Clean, maintainable project architecture
4. Complete dataset understanding
5. Proper artifact generation for later reporting
6. Avoiding data leakage

The assignment allows LLM assistance for coding, debugging, and environment setup, but not for writing the scientific interpretation of the report. Respect this distinction. Produce factual inspection outputs and technical documentation, not fabricated results or scientific conclusions.

## 2. Inspect the existing environment

First inspect:

- Current project directory and files
- Available Python version
- Existing virtual environments, if any
- Installed dependencies
- Existing Git repository, if any

Set up a local `.venv` if needed, without modifying global Python packages.

Create a minimal and maintainable `requirements.txt`.

Prefer:

- Python
- pandas
- numpy
- scipy
- python-docx
- scikit-learn (needed in later phases)
- matplotlib (for basic exploratory plots)
- pytest for validation tests

Avoid installing unnecessary libraries.

Use relative paths and `pathlib` so the project works on other computers.

## 3. Establish the project structure

Create a clean project structure suitable for all five questions.

Suggested organization:

```text
ML Take Home Midterm/
├── phishing+websites/       # Original UCI files, untouched
├── data/
│   └── processed/
├── src/
│   └── data/
├── experiments/
├── notebooks/
├── results/
│   └── 01_dataset_audit/
├── docs/
├── report/
├── tests/
├── requirements.txt
├── README.md
└── .gitignore
```

You may adjust this architecture if there is a technically justified reason, but keep it straightforward.

Important:

- Do not modify or delete the original UCI files.
- Keep raw data separate from generated or transformed data.
- Add a `.gitignore` for virtual environments, caches, temporary files, and unnecessary generated artifacts.
- Ensure important source code and reproducibility information remain trackable.
- Do not create unnecessary abstractions or overengineer this small project.
- Do not write the final academic report yet.

## 4. Thoroughly inspect the DOCX documentation

This is an especially important task.

The Word document contains the dataset's feature descriptions. I need a COMPLETE and accurate understanding of the dataset.

Read the entire DOCX document programmatically, including:

- All paragraphs
- All tables
- Feature names
- Feature definitions
- Attribute value meanings
- Encoded categorical values
- Target variable definitions
- Dataset-specific terminology
- Relevant notes or limitations

Use `python-docx` or an appropriate document extraction method.

If content cannot be extracted reliably, explicitly identify what is missing rather than inventing descriptions.

Create:

`docs/dataset_feature_dictionary.md`

This must include a comprehensive table with:

- Original feature name
- Human-readable meaning
- Raw encoded values
- Meaning of each encoded value
- Expected data type
- Any ambiguity or documentation issue

Ensure every feature in the actual dataset is accounted for.

Carefully distinguish:

- What the original DOCX explicitly states
- What is directly observed in the ARFF data
- What remains unknown or ambiguous

Do not invent mappings.

Also provide a factual explanation of the target variable and class encodings.

## 5. Load and inspect the ARFF dataset

Build a reusable Python data-loading module.

Use an appropriate ARFF parser, such as `scipy.io.arff`, accounting for nominal attributes and encoded values.

Inspect the raw dataset carefully.

Determine:

- Number of rows and columns
- Feature count
- Exact feature names
- Target column
- Target classes
- Class distribution (counts and percentages)
- Raw data types
- Unique values per feature
- Minimum/maximum values where meaningful
- Missing values
- Duplicate records
- Duplicate feature vectors with conflicting labels, if any
- Constant or near-constant features
- Suspicious values outside documented domains
- Potentially problematic predictors
- Any issues that may affect later preprocessing

Do not assume that numeric-looking category codes are continuous numeric features.

In particular, carefully examine values such as `-1`, `0`, and `1` against their descriptions in the DOCX.

Do not automatically interpret a category code as missing unless the source documentation supports that interpretation.

## 6. Convert ARFF to CSV safely

Produce:

`data/processed/phishing_websites.csv`

The CSV must:

- Preserve all original feature columns
- Preserve the target column
- Preserve original feature values and target codes
- Preserve row order
- Avoid introducing an unnecessary pandas index column
- Use UTF-8 encoding
- Be suitable for pandas/scikit-learn processing

Do not apply scaling, one-hot encoding, feature selection, imputation, target remapping, or any other modeling transformation during this conversion.

The CSV should be a faithful tabular conversion of the ARFF.

Verify the conversion programmatically:

- Row count matches
- Column count matches
- Column names match
- Target values match
- Feature values match
- No unexpected missing values were introduced

Create automated tests for these checks.

If conversion involves any unavoidable type change, document it explicitly.

Also record the original and processed file hashes or another reliable provenance mechanism.

## 7. Produce a complete dataset audit

Generate factual audit artifacts in:

`results/01_dataset_audit/`

Required outputs:

- `dataset_audit.md` — readable inspection findings
- `dataset_summary.json` — machine-readable summary
- `feature_profile.csv` — per-feature types, domains, unique counts, missingness, etc.
- `class_distribution.csv` — class counts and percentages
- `missing_values.csv` — missing-value profile
- `duplicate_summary.csv` — duplicate inspection results
- `domain_violations.csv` — unexpected or invalid values, if any
- `class_distribution.png` — class distribution visualization

Additionally, document possible data leakage risks or suspicious predictors as items for manual investigation, without treating them as confirmed leakage unless the evidence supports that conclusion.

Make visualizations professional, readable, appropriately labeled, and suitable for later academic reporting.

Save plots at high resolution.

All results must be calculated from the actual data. Never invent measurements.

If an output contains no findings, produce a clearly documented empty result instead of inventing issues.

## 8. Reproducibility and documentation

Update `README.md` with:

- Project purpose
- Original dataset source
- Directory structure
- Environment setup instructions
- Exact commands for reproducing Phase 1
- Descriptions of generated files
- What is completed
- What remains for future phases

Create a concise `docs/experimental_decisions.md` where later experiment design decisions can be recorded.

Create `docs/llm_usage_log.md` to document that Claude Code assisted with environment setup, data loading, conversion, testing, and factual dataset inspection. Preserve this task's prompt or a traceable reference to it for the required disclosure.

Do not write scientific interpretations or academic report conclusions on my behalf.

## 9. Important scope restrictions

For this phase:

DO NOT:

- Perform train/validation/test splitting
- Run cross-validation
- Train classifiers
- Perform hyperparameter tuning
- Apply preprocessing transformations to the modeling data
- Create or engineer new predictive features
- Delete dataset columns
- Modify target labels
- Generate synthetic data
- Write the scientific interpretation of the exam report
- Start Questions 2–5

The goal is to understand and verify the original dataset before making modeling decisions.

## 10. Validation and completion

After implementing everything:

1. Run the dataset conversion.
2. Run the complete audit.
3. Run the automated validation tests.
4. Verify that all expected artifacts exist.
5. Check that the original dataset remains untouched.
6. Resolve any execution errors.

Do not simply write code and assume it works. Actually execute the Phase 1 pipeline and verify the results.

If any operation fails or the documentation cannot be parsed completely, report that transparently.

## 11. Final response — Very important

When Phase 1 is complete, give me a structured summary IN TURKISH.

This summary will be shared with another assistant for discussion before starting Phase 2.

Include:

**A. Project environment**
- Created directories/files
- Python version
- Dependencies
- Reproduction command

**B. Dataset overview**
- Number of rows, features, and classes
- Target variable and exact class meanings
- Class distribution
- Feature types
- Missing values
- Duplicates
- Anomalies

**C. Feature documentation**
- Confirm whether the entire DOCX was successfully read
- Present a compact but complete feature dictionary containing ALL features
- Explain the documented feature encodings and category meanings
- Clearly flag ambiguous definitions

**D. Conversion verification**
- ARFF → CSV conversion result
- Data-integrity test results
- Processed CSV location

**E. Data-quality observations**
- Observed data-quality issues
- Potential leakage risks requiring further review
- Features requiring careful handling in preprocessing
- Questions we should investigate before Phase 2

**F. Generated artifacts**
- Exact paths to all important output files

**G. Next phase**
- What is ready
- What decisions remain open for train/validation/test splitting
- Do not implement Phase 2 yet

Make the final summary substantial enough that we can understand the dataset without having to inspect every source file ourselves.

Do not claim anything was verified unless it was actually checked.

Start by inspecting the existing files and environment, then carry out Phase 1 completely.
