# Q1(d) demonstration 2 — direct target leakage (methodology and results, factual)

> **Chronology:** Added after the student reviewed the first Q1(d) demonstration (global chi2 feature selection), whose measured difference was exactly zero. First demonstration unchanged. Decision log: D-015 (settings fixed before this experiment's first run).

> **DELIBERATELY INVALID — TARGET LEAKAGE** — artificial educational construction, not a deployable classifier.

## Design

- Data: training partition only (7,731 rows), frozen 5 CV folds (manifest column `cv_fold`). Validation and test partitions are not accessed.
- VALID BASELINE (features only): per fold, production `build_preprocessor('onehot')` fitted on the fit rows (68 columns) -> LogisticRegression(C=1.0, l1_ratio=0.0, solver=lbfgs, max_iter=1000, random_state=42). Labels: fit rows for fitting, held-out rows for scoring only.
- DELIBERATELY INVALID — TARGET LEAKAGE: identical preprocessor object, rows, folds and estimator, plus one appended column `leaked_target_is_phishing = (Result == -1).astype(int)` built from the true labels of the fit rows **and of the held-out rows** (forbidden use of held-out labels). 69 input columns.
- No feature selection in either condition, so the appended column is the only difference. The estimator parameters are those of demonstration 1.
- The artificial column is created only inside `src/experiments/q1d_target_leakage.py`. It is not written to the dataset CSV and cannot pass the production preprocessor (`remainder='drop'`).

## Per-fold results

| fold | accuracy_valid | accuracy_invalid | macro_f1_valid | macro_f1_invalid |
|---|---|---|---|---|
| 0 | 0.9365 | 1.0000 | 0.9356 | 1.0000 |
| 1 | 0.9328 | 1.0000 | 0.9320 | 1.0000 |
| 2 | 0.9340 | 1.0000 | 0.9329 | 1.0000 |
| 3 | 0.9361 | 1.0000 | 0.9353 | 1.0000 |
| 4 | 0.9533 | 1.0000 | 0.9525 | 1.0000 |

## Mean ± SD over 5 folds (ddof = 1)

| metric | valid_mean | valid_sd | invalid_mean | invalid_sd | diff_invalid_minus_valid_mean | diff_min_over_folds | diff_max_over_folds |
|---|---|---|---|---|---|---|---|
| accuracy | 0.9386 | 0.0084 | 1.0000 | 0.0000 | 0.0614 | 0.0467 | 0.0672 |
| macro_f1 | 0.9377 | 0.0085 | 1.0000 | 0.0000 | 0.0623 | 0.0475 | 0.0680 |
| phishing_precision | 0.9373 | 0.0150 | 1.0000 | 0.0000 | 0.0627 | 0.0378 | 0.0770 |
| phishing_recall | 0.9232 | 0.0075 | 1.0000 | 0.0000 | 0.0768 | 0.0688 | 0.0891 |
| phishing_f1 | 0.9302 | 0.0092 | 1.0000 | 0.0000 | 0.0698 | 0.0536 | 0.0757 |
| legitimate_f1 | 0.9451 | 0.0077 | 1.0000 | 0.0000 | 0.0549 | 0.0413 | 0.0604 |

## Prediction-level checks

- Leaked column equals the phishing indicator of the true label on every held-out row: True.
- Held-out rows whose prediction changed between conditions: 475 of 7,731.
- Held-out rows where the invalid prediction equals the leaked column: 7,731 of 7,731.
- Coefficient of `leaked_target_is_phishing` per fold: -9.144, -9.129, -9.154, -9.061, -9.160; rank by |coefficient| among 69 columns: 1, 1, 1, 1, 1.

## Pooled out-of-fold confusion matrices (rows = true, columns = predicted; order -1, 1)

| condition | true_label | predicted_label | count |
|---|---|---|---|
| valid | -1 | -1 | 3162 |
| valid | -1 | 1 | 263 |
| valid | 1 | -1 | 212 |
| valid | 1 | 1 | 4094 |
| invalid | -1 | -1 | 3425 |
| invalid | -1 | 1 | 0 |
| invalid | 1 | -1 | 0 |
| invalid | 1 | 1 | 4306 |

## Files

- `target_leakage_cv_results.csv`, `target_leakage_summary.csv`, `target_leakage_confusion_matrices.csv`, `target_leakage_cv_predictions.csv`, `target_leakage_comparison.png`, `target_leakage_config.json`, `target_leakage_provenance.json`, `q1d_demonstrations_comparison.csv/.md`.
