# Phase 3 — technical summary (factual)

Generated 2026-12-02T20:27:24+00:00 by `python -m src.run_phase3`. No interpretation; numbers are copied from this run.

## 1. Inputs

- Processed CSV SHA-256 `685e9fbdbe08c8b23fdb82e06cf5e154a8516e93f7b07f8a67328f17f86d0d72` (matches Phase 1 provenance).
- Frozen split files unchanged (hashes match `data/splits/split_provenance.json`). Not re-split.
- Data used: training partition (7,731 rows) and its frozen 5 CV folds. Validation partition: feature values only, in the unseen-level check. Test partition: not accessed.

## 2. Preprocessing components (`src/preprocessing/`)

- `build_preprocessor('onehot')`: 30 categorical columns -> NaN-only mode imputer -> OneHotEncoder(handle_unknown='ignore') -> 68 columns, sparse CSR by default.
- `build_preprocessor('ordinal')`: codes -> 0..k-1, unknown -> 3 (CategoricalNB, `min_categories=4`).
- Numeric branch (median imputer + StandardScaler) exists but is inactive: no numeric predictors.
- `ColumnTransformer(remainder='drop')`: target and metadata columns are dropped even if present.
- Verification checks: 11/11 passed (`preprocessing_validation.json`).

## 3. Q1(d) controlled leakage comparison

- Estimator (fixed, not tuned): LogisticRegression(C=1.0, l1_ratio=0.0, solver=lbfgs, max_iter=1000, random_state=42).
- Selector: SelectKBest(chi2, k=10) on 68 one-hot columns. k fixed before the first run (D-011).
- VALID: encoder, selector and model fitted on each fold's fit rows only.
- DELIBERATELY INVALID — DATA LEAKAGE: selector fitted once on all training rows (includes every held-out fold's labels) before CV.
- Encoding identical between conditions in every fold: True. Identical held-out rows: True.

### Per-fold results

| fold | accuracy_valid | accuracy_invalid | macro_f1_valid | macro_f1_invalid |
|---|---|---|---|---|
| 0 | 0.9203 | 0.9203 | 0.9193 | 0.9193 |
| 1 | 0.9180 | 0.9180 | 0.9169 | 0.9169 |
| 2 | 0.9049 | 0.9049 | 0.9026 | 0.9026 |
| 3 | 0.9174 | 0.9174 | 0.9165 | 0.9165 |
| 4 | 0.9274 | 0.9274 | 0.9257 | 0.9257 |

### Mean ± SD over 5 folds (SD with ddof = 1)

| metric | valid_mean | valid_sd | invalid_mean | invalid_sd | diff_invalid_minus_valid_mean | diff_min_over_folds | diff_max_over_folds |
|---|---|---|---|---|---|---|---|
| accuracy | 0.9176 | 0.0081 | 0.9176 | 0.0081 | 0.0000 | 0.0000 | 0.0000 |
| macro_f1 | 0.9162 | 0.0085 | 0.9162 | 0.0085 | 0.0000 | 0.0000 | 0.0000 |
| phishing_precision | 0.9199 | 0.0236 | 0.9199 | 0.0236 | 0.0000 | 0.0000 | 0.0000 |
| phishing_recall | 0.8928 | 0.0303 | 0.8928 | 0.0303 | 0.0000 | 0.0000 | 0.0000 |
| phishing_f1 | 0.9056 | 0.0105 | 0.9056 | 0.0105 | 0.0000 | 0.0000 | 0.0000 |
| legitimate_f1 | 0.9269 | 0.0069 | 0.9269 | 0.0069 | 0.0000 | 0.0000 | 0.0000 |

### Selection diagnostics (descriptive; added after the first run, conditions unchanged)

- Folds whose fold-internal selected set equals the global (leaky) set: 5/5.
- Held-out rows with a different prediction between conditions: 0 of 7,731; max |Δ p(phishing)| = 0.
- chi² score at rank k and k+1 per fit set:

| fit_set | n_rows | rank10_column | rank10_chi2 | rank11_column | rank11_chi2 | gap_chi2 | ratio |
|---|---|---|---|---|---|---|---|
| fold_0_fit_rows | 6187 | URL_of_Anchor_0 | 285.029 | SFH_1 | 237.071 | 47.958 | 1.202 |
| fold_1_fit_rows | 6183 | web_traffic_0 | 303.777 | Links_in_tags_-1 | 273.056 | 30.721 | 1.113 |
| fold_2_fit_rows | 6185 | web_traffic_0 | 275.494 | having_Sub_Domain_0 | 269.061 | 6.433 | 1.024 |
| fold_3_fit_rows | 6181 | URL_of_Anchor_0 | 278.727 | having_Sub_Domain_0 | 277.671 | 1.056 | 1.004 |
| fold_4_fit_rows | 6188 | web_traffic_0 | 300.540 | having_Sub_Domain_0 | 257.565 | 42.975 | 1.167 |
| global_all_training_rows | 7731 | URL_of_Anchor_0 | 374.745 | having_Sub_Domain_0 | 318.780 | 55.966 | 1.176 |

## 3b. Q1(d) demonstration 2 — direct target leakage (added after demonstration 1, D-015)

- Added after the student reviewed the first Q1(d) demonstration (global chi2 feature selection), whose measured difference was exactly zero. First demonstration unchanged.
- DELIBERATELY INVALID — TARGET LEAKAGE: one appended column `leaked_target_is_phishing = (Result == -1).astype(int)` built from fit AND held-out labels.
- Details: `target_leakage_demo/target_leakage_methodology.md`. Both demonstrations: `target_leakage_demo/q1d_demonstrations_comparison.md`.

| metric | valid_mean | valid_sd | invalid_mean | invalid_sd | diff_invalid_minus_valid_mean |
|---|---|---|---|---|---|
| accuracy | 0.9386 | 0.0084 | 1.0000 | 0.0000 | 0.0614 |
| macro_f1 | 0.9377 | 0.0085 | 1.0000 | 0.0000 | 0.0623 |
| phishing_precision | 0.9373 | 0.0150 | 1.0000 | 0.0000 | 0.0627 |
| phishing_recall | 0.9232 | 0.0075 | 1.0000 | 0.0000 | 0.0768 |
| phishing_f1 | 0.9302 | 0.0092 | 1.0000 | 0.0000 | 0.0698 |
| legitimate_f1 | 0.9451 | 0.0077 | 1.0000 | 0.0000 | 0.0549 |

- Held-out rows with changed prediction: 475 of 7,731.

## 4. Q1 evidence

- `q1_requirements_checklist.md`: artifacts per Q1 sub-question.
- `q1_dataset_audit_table.csv`: compact dataset audit table (18 items, values read from Phase 1/2 artifacts).
- `validity_threats.csv`: 11 threats with status CONFIRMED / DEMONSTRATED / HYPOTHETICAL.
- Protocol diagrams: `results/02_experimental_protocol/experimental_protocol_diagram.png` (split/CV, unchanged) and `preprocessing_leakage_diagram.png` (this phase).

## 5. Environment

- Python 3.12.4 on macOS-27.0.1-arm64-arm-64bit
- numpy 2.5.5, pandas 3.1.2, scipy 1.18.1, scikit-learn 1.9.1, matplotlib 3.11.2, pytest 9.2.0, python-docx 1.2.0
- Runtime of this script: 1.7 s
