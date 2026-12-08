# Q1(d) — both controlled leakage demonstrations (training partition, frozen 5-fold CV)

Every invalid condition is deliberately invalid and used only for demonstration. Demonstration 2 was added after demonstration 1 showed a zero difference.

| demonstration | invalid_condition_label | what_leaked | added_after_first_result | valid_accuracy_mean | invalid_accuracy_mean | diff_accuracy | valid_macro_f1_mean | invalid_macro_f1_mean | diff_macro_f1 | n_heldout_rows_prediction_changed |
|---|---|---|---|---|---|---|---|---|---|---|
| 1. Global supervised feature selection | DELIBERATELY INVALID — DATA LEAKAGE | labels of held-out CV rows used to fit SelectKBest(chi2, k=10) on all 7,731 training rows | no (pre-registered, D-011) | 0.9176 | 0.9176 | 0.0000 | 0.9162 | 0.9162 | 0.0000 | 0 |
| 2. Artificial target-derived feature | DELIBERATELY INVALID — TARGET LEAKAGE | held-out labels encoded directly as predictor 'leaked_target_is_phishing' | yes: added after demonstration 1 showed a zero difference (D-015) | 0.9386 | 1.0000 | 0.0614 | 0.9377 | 1.0000 | 0.0623 | 475 |
