# Phase 7B — technical summary (factual; no interpretation)

One-time test evaluation completed 2026-12-05T20:10:41+00:00 (UTC); 1,664 test rows; five candidates evaluated once. **Pre-test selected model: Random Forest** (score 0.7123; selection frozen 2026-12-05T20:06:49+00:00). Not changed after the test results.

## Unified comparison

| model | pretest_selected | selection_rank_pretest | cv_accuracy_mean | cv_macro_f1_mean | val_accuracy | val_macro_f1 | test_accuracy | test_macro_f1 | test_roc_auc | test_average_precision |
|---|---|---|---|---|---|---|---|---|---|---|
| Logistic Regression | False | 3 | 0.9388 | 0.9380 | 0.9301 | 0.9293 | 0.9525 | 0.9520 | 0.9889 | 0.9871 |
| k-NN | False | 5 | 0.9409 | 0.9399 | 0.9211 | 0.9199 | 0.9465 | 0.9459 | 0.9878 | 0.9855 |
| Decision Tree | False | 4 | 0.9342 | 0.9333 | 0.9247 | 0.9239 | 0.9387 | 0.9380 | 0.9850 | 0.9802 |
| Random Forest | True | 1 | 0.9546 | 0.9539 | 0.9373 | 0.9366 | 0.9621 | 0.9616 | 0.9936 | 0.9923 |
| Gradient Boosting | False | 2 | 0.9569 | 0.9563 | 0.9458 | 0.9451 | 0.9621 | 0.9617 | 0.9936 | 0.9927 |

Selection ranking (pre-test, official) and the descriptive test ranking by Macro-F1 are separate columns in `unified_cv_val_test_comparison.csv`; the latter is not used for any choice.

## Test metrics (all candidates)

| model | test_accuracy | test_macro_f1 | test_phishing_precision | test_phishing_recall | test_phishing_f1 | test_legitimate_precision | test_legitimate_recall | test_legitimate_f1 | TP | FN | FP | TN | test_roc_auc | test_average_precision | predict_time_s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Logistic Regression | 0.9525 | 0.9520 | 0.9398 | 0.9539 | 0.9468 | 0.9629 | 0.9515 | 0.9571 | 703 | 34 | 45 | 882 | 0.9889 | 0.9871 | 0.0032 |
| k-NN | 0.9465 | 0.9459 | 0.9332 | 0.9471 | 0.9401 | 0.9574 | 0.9461 | 0.9517 | 698 | 39 | 50 | 877 | 0.9878 | 0.9855 | 0.0709 |
| Decision Tree | 0.9387 | 0.9380 | 0.9205 | 0.9430 | 0.9316 | 0.9538 | 0.9353 | 0.9444 | 695 | 42 | 60 | 867 | 0.9850 | 0.9802 | 0.0030 |
| Random Forest | 0.9621 | 0.9616 | 0.9591 | 0.9552 | 0.9572 | 0.9645 | 0.9676 | 0.9661 | 704 | 33 | 30 | 897 | 0.9936 | 0.9923 | 0.0130 |
| Gradient Boosting | 0.9621 | 0.9617 | 0.9469 | 0.9688 | 0.9577 | 0.9747 | 0.9569 | 0.9657 | 714 | 23 | 40 | 887 | 0.9936 | 0.9927 | 0.0092 |

## Descriptive group-bootstrap 95 % intervals (test)

| model | test_accuracy | accuracy_ci_2.5 | accuracy_ci_97.5 | test_macro_f1 | macro_f1_ci_2.5 | macro_f1_ci_97.5 | n_groups |
|---|---|---|---|---|---|---|---|
| Logistic Regression | 0.9525 | 0.9366 | 0.9669 | 0.9520 | 0.9358 | 0.9665 | 865 |
| k-NN | 0.9465 | 0.9291 | 0.9622 | 0.9459 | 0.9280 | 0.9617 | 865 |
| Decision Tree | 0.9387 | 0.9198 | 0.9557 | 0.9380 | 0.9189 | 0.9551 | 865 |
| Random Forest | 0.9621 | 0.9469 | 0.9755 | 0.9616 | 0.9461 | 0.9751 | 865 |
| Gradient Boosting | 0.9621 | 0.9468 | 0.9757 | 0.9617 | 0.9461 | 0.9754 | 865 |

## Random Forest — error analysis (observations)

- Test: 704 phishing rows detected (TP), 33 missed (FN), 30 legitimate rows flagged (FP), 897 TN; phishing precision 0.9591, recall 0.9552; legitimate precision 0.9645, recall 0.9676.
- Validation (same model): TP 685, FN 51, FP 53, TN 871; phishing precision 0.9282, recall 0.9307.
- CV Macro-F1 0.9539 ± 0.0080; validation 0.9366; test 0.9616 (test − validation +0.0251; test − CV +0.0077).

Errors by group structure:

| partition | structure | n_rows | n_groups | n_errors | error_rate | FN | FP | min_unavoidable_errors_any_deterministic_classifier |
|---|---|---|---|---|---|---|---|---|
| validation | duplicate group, consistent labels | 1118 | 382 | 44 | 0.0394 | 10 | 34 |  |
| validation | singleton | 474 | 474 | 27 | 0.0570 | 16 | 11 |  |
| validation | conflicting-label group | 68 | 12 | 33 | 0.4853 | 25 | 8 | 21.0000 |
| test | duplicate group, consistent labels | 1144 | 383 | 21 | 0.0184 | 2 | 19 |  |
| test | conflicting-label group | 47 | 9 | 22 | 0.4681 | 16 | 6 | 18.0000 |
| test | singleton | 473 | 473 | 20 | 0.0423 | 15 | 5 |  |

Errors by predicted probability (test):

| partition | p_phishing_bin | n_rows | n_true_phishing | FN | FP | error_rate |
|---|---|---|---|---|---|---|
| test | [0.0, 0.1) | 691 | 0 | 0 | 0 | 0.0000 |
| test | [0.1, 0.2) | 100 | 7 | 7 | 0 | 0.0700 |
| test | [0.2, 0.3) | 61 | 5 | 5 | 0 | 0.0820 |
| test | [0.3, 0.4) | 37 | 9 | 9 | 0 | 0.2432 |
| test | [0.4, 0.5) | 41 | 12 | 12 | 0 | 0.2927 |
| test | [0.5, 0.6) | 12 | 8 | 0 | 4 | 0.3333 |
| test | [0.6, 0.7) | 28 | 17 | 0 | 11 | 0.3929 |
| test | [0.7, 0.8) | 45 | 41 | 0 | 4 | 0.0889 |
| test | [0.8, 0.9) | 71 | 60 | 0 | 11 | 0.1549 |
| test | [0.9, 1.0] | 578 | 578 | 0 | 0 | 0.0000 |

Errors by minimum Hamming distance to the training rows:

| partition | min_hamming_to_train | n_rows | n_errors | error_rate | FN | FP |
|---|---|---|---|---|---|---|
| validation | 1 | 1153 | 77 | 0.0668 | 41 | 36 |
| validation | 2 | 352 | 22 | 0.0625 | 7 | 15 |
| validation | 3 | 106 | 2 | 0.0189 | 0 | 2 |
| validation | 4+ | 49 | 3 | 0.0612 | 3 | 0 |
| test | 1 | 1154 | 49 | 0.0425 | 26 | 23 |
| test | 2 | 306 | 11 | 0.0359 | 4 | 7 |
| test | 3 | 154 | 1 | 0.0065 | 1 | 0 |
| test | 4+ | 50 | 2 | 0.0400 | 2 | 0 |

Labels of the nearest training rows (share whose majority label equals the prediction / the true label):

| partition | outcome | n_rows | share_nearest_train_majority_equals_prediction | share_nearest_train_majority_equals_true_label | share_nearest_train_tie | mean_min_hamming_to_train |
|---|---|---|---|---|---|---|
| validation | TP | 685 | 0.9591 | 0.9591 | 0.0088 | 1.4453 |
| validation | FN | 51 | 0.7255 | 0.2549 | 0.0196 | 1.3725 |
| validation | FP | 53 | 0.7736 | 0.1132 | 0.1132 | 1.3585 |
| validation | TN | 871 | 0.9679 | 0.9679 | 0.0011 | 1.4581 |
| test | TP | 704 | 0.9702 | 0.9702 | 0.0028 | 1.5043 |
| test | FN | 33 | 0.5152 | 0.4545 | 0.0303 | 1.3939 |
| test | FP | 30 | 0.9333 | 0.0667 | 0.0000 | 1.2333 |
| test | TN | 897 | 0.9688 | 0.9688 | 0.0134 | 1.4493 |

Overlap with the other candidates' errors (test):

| n_other_models_also_wrong | n_selected_model_errors |
|---|---|
| 0 | 5 |
| 1 | 4 |
| 2 | 6 |
| 3 | 13 |
| 4 | 35 |

| other_model | other_model_errors | shared_errors_with_selected | selected_errors_not_made_by_other | other_errors_not_made_by_selected |
|---|---|---|---|---|
| Logistic Regression | 79 | 47 | 16 | 32 |
| k-NN | 89 | 49 | 14 | 40 |
| Decision Tree | 102 | 55 | 8 | 47 |
| Gradient Boosting | 63 | 44 | 19 | 19 |
| all five wrong | 35 | 35 |  |  |

Feature codes with the highest FN rate (≥ 20 true-phishing rows):

| feature | code | n_true_phishing | FN | FN_rate | train_phishing_share_for_code |
|---|---|---|---|---|---|
| SSLfinal_State | 1 | 80 | 28 | 0.3500 | 0.1126 |
| URL_of_Anchor | 0 | 208 | 32 | 0.1538 | 0.2857 |
| Links_pointing_to_page | -1 | 33 | 5 | 0.1515 | 0.3377 |
| web_traffic | 1 | 209 | 22 | 0.1053 | 0.2681 |
| Request_URL | 1 | 330 | 26 | 0.0788 | 0.3396 |
| age_of_domain | 1 | 373 | 26 | 0.0697 | 0.3835 |
| Links_in_tags | 1 | 132 | 9 | 0.0682 | 0.2906 |
| having_Sub_Domain | 1 | 123 | 8 | 0.0650 | 0.2032 |

Feature codes with the highest FP rate (≥ 20 true-legitimate rows):

| feature | code | n_true_legitimate | FP | FP_rate | train_phishing_share_for_code |
|---|---|---|---|---|---|
| SSLfinal_State | -1 | 77 | 18 | 0.2338 | 0.8700 |
| Domain_registeration_length | 1 | 241 | 21 | 0.0871 | 0.6086 |
| web_traffic | 0 | 122 | 10 | 0.0820 | 0.6706 |
| Links_in_tags | -1 | 234 | 17 | 0.0726 | 0.6055 |
| Request_URL | -1 | 287 | 20 | 0.0697 | 0.5940 |
| having_Sub_Domain | -1 | 215 | 14 | 0.0651 | 0.5406 |
| having_Sub_Domain | 0 | 201 | 11 | 0.0547 | 0.6182 |
| URL_of_Anchor | 0 | 575 | 30 | 0.0522 | 0.2857 |

Largest validation-vs-test distribution differences (total variation distance):

| feature | tvd_train_vs_validation | tvd_train_vs_test | tvd_validation_vs_test |
|---|---|---|---|
| Links_in_tags | 0.0384 | 0.0239 | 0.0502 |
| Favicon | 0.0327 | 0.0126 | 0.0453 |
| popUpWidnow | 0.0368 | 0.0079 | 0.0447 |
| Submitting_to_email | 0.0364 | 0.0041 | 0.0405 |
| age_of_domain | 0.0011 | 0.0373 | 0.0384 |
| port | 0.0323 | 0.0044 | 0.0280 |
| web_traffic | 0.0111 | 0.0161 | 0.0265 |
| having_Sub_Domain | 0.0190 | 0.0156 | 0.0242 |

Observations vs hypotheses: the tables above are observations on this dataset. Any explanation (e.g. that errors concentrate where the nearest training rows carry the other label) is a hypothesis for the student to assess; feature codes have uncertain historical semantics and no website identities are available.

## Figures

- `analysis/figures/fig_7b_confusion_matrices` (.png 300 dpi, .pdf): Confusion matrices of the five frozen candidates on the test partition (one-time evaluation). Rows = true class, columns = predicted class. Values: evaluation/test_confusion_matrices.csv.
- `analysis/figures/fig_7b_roc_pr_curves` (.png 300 dpi, .pdf): ROC and precision–recall curves on P(Phishing) for the five frozen candidates (test partition). AP = average precision (step-wise). Values: evaluation/test_predictions.csv.
- `analysis/figures/fig_7b_cv_val_test_comparison` (.png 300 dpi, .pdf): CV (mean ± SD over 5 folds of the training partition), validation and one-time test accuracy / Macro-F1 per candidate. Values: analysis/unified_cv_val_test_comparison.csv.
- `analysis/figures/fig_7b_rf_error_analysis` (.png 300 dpi, .pdf): Random Forest (pre-test selected) error analysis. Left: test rows by predicted P(Phishing) and outcome (TP/FN/FP/TN; dotted line = 0.5). Right: error rate by minimum Hamming distance to the training rows, validation and test. Values: analysis/rf_errors_by_*.csv.
- `analysis/figures/fig_7b_rf_feature_error_rates` (.png 300 dpi, .pdf): Random Forest: feature codes with the highest test FN rate (left) and FP rate (right), restricted to codes with at least 20 test rows of the true class; counts errors/rows and the phishing share of the code in the training partition. Observational, not causal. Values: analysis/rf_feature_value_error_rates.csv.
