# Phase 8 — technical summary (measurements; no interpretation)

One-time regression test evaluation completed 2026-12-06T07:19:17+00:00 (UTC): 9,304 rows, six models evaluated once. **Official pre-test model: Random Forest** (selected by Train CV MAE before test access; unchanged).

## Unified CV / Validation / Test comparison (people; R² dimensionless)

| model | official_pretest_selected | selection_rank_by_cv_mae | cv_mae | cv_rmse | cv_r2 | val_mae | val_rmse | val_r2 | test_mae | test_rmse | test_r2 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Dummy (mean) | False | 6 | 20.0946 | 24.4335 | -0.5843 | 14.9158 | 19.1285 | -0.3610 | 18.6621 | 22.3375 | -1.4471 |
| OLS | False | 5 | 12.0492 | 15.7546 | 0.3575 | 20.0588 | 21.9977 | -0.7999 | 15.3567 | 18.2791 | -0.6387 |
| Ridge | False | 4 | 11.6019 | 15.1369 | 0.4115 | 19.9592 | 21.8895 | -0.7822 | 15.2616 | 18.1894 | -0.6226 |
| Lasso | False | 3 | 11.2807 | 14.7955 | 0.4389 | 19.7642 | 21.7052 | -0.7523 | 15.3646 | 18.2329 | -0.6304 |
| Decision Tree | False | 2 | 11.2252 | 15.9087 | 0.3645 | 16.8820 | 21.9338 | -0.7894 | 12.8610 | 18.6781 | -0.7110 |
| Random Forest | True | 1 | 10.9753 | 15.6161 | 0.3765 | 16.9110 | 22.1146 | -0.8190 | 12.3769 | 17.7866 | -0.5515 |

Official selection ranking = `selection_rank_by_cv_mae`. `test_rank_by_mae_DESCRIPTIVE` and `validation_rank_by_mae_DESCRIPTIVE` in the CSV are descriptive and not used for any choice.

## Supplementary test metrics

| model | mae | rmse | r2 | mean_error_actual_minus_predicted | median_absolute_error | pct_within_5_people | pct_within_10_people | pct_overpredicted | n_negative_predictions | min_prediction | mean_predicted | mean_actual |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Dummy (mean) | 18.6621 | 22.3375 | -1.4471 | -17.1774 | 17.1199 | 18.4652 | 33.3942 | 87.1668 | 0 | 33.1199 | 33.1199 | 15.9425 |
| OLS | 15.3567 | 18.2791 | -0.6387 | -13.3046 | 14.1215 | 14.5099 | 34.2541 | 87.1023 | 747 | -28.0708 | 29.2471 | 15.9425 |
| Ridge | 15.2616 | 18.1894 | -0.6226 | -13.4301 | 14.0438 | 14.3379 | 34.0714 | 87.8869 | 703 | -26.4515 | 29.3726 | 15.9425 |
| Lasso | 15.3646 | 18.2329 | -0.6304 | -13.5680 | 14.2579 | 14.1015 | 32.4592 | 87.9622 | 717 | -26.6991 | 29.5105 | 15.9425 |
| Decision Tree | 12.8610 | 18.6781 | -0.7110 | -11.6466 | 8.9248 | 41.2833 | 52.1066 | 84.7592 | 0 | 0.0000 | 27.5891 | 15.9425 |
| Random Forest | 12.3769 | 17.7866 | -0.5515 | -11.4282 | 8.7744 | 40.3482 | 52.7085 | 87.0163 | 0 | 0.1085 | 27.3707 | 15.9425 |

## Random Forest (official selection) — measurements

- Test MAE 12.3769, RMSE 17.7866, R² -0.5515; mean error (actual − predicted) -11.4282; median absolute error 8.7744; 40.35 % within ±5, 52.71 % within ±10 people; 87.02 % of rows overpredicted; negative predictions 0.
- MAE: CV 10.9753 → Validation 16.9110 (+5.9357) → Test 12.3769 (-4.5341 vs Validation).
- R² arithmetic (test): SSE 2943457.0, SST 1897112.2, SSE/SST 1.5515 → R² = 1 − 1.5515 = -0.5515. MSE 316.36 = mean error² 130.60 + residual variance 185.76 (mean-error share 41.3 %). R² with the mean error removed would be 0.0890 (arithmetic only; no model was changed).
- Dummy (constant 33.1199 = Train mean): R² -1.4471 = −(ȳ_test − c)² / Var(y_test).
- Overprediction accounts for 96.2 % of the total absolute error and 98.2 % of the SSE.

R² decomposition (Validation and Test):

| partition | family | model | n | r2 | sse | sst | sse_over_sst | mse | mean_error | bias_squared | residual_variance | bias_share_of_mse | target_mean | target_variance | r2_if_mean_error_removed |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| validation | dummy | Dummy (mean) | 9325 | -0.3610 | 3412005.4361 | 2507058.5377 | 1.3610 | 365.8987 | -9.8512 | 97.0452 | 268.8535 | 0.2652 | 23.2687 | 268.8535 | 0.0000 |
| validation | ols | OLS | 9325 | -0.7999 | 4512365.0607 | 2507058.5377 | 1.7999 | 483.8997 | -19.8523 | 394.1122 | 89.7875 | 0.8145 | 23.2687 | 268.8535 | 0.6660 |
| validation | ridge | Ridge | 9325 | -0.7822 | 4468078.1375 | 2507058.5377 | 1.7822 | 479.1505 | -19.7375 | 389.5674 | 89.5831 | 0.8130 | 23.2687 | 268.8535 | 0.6668 |
| validation | lasso | Lasso | 9325 | -0.7523 | 4393152.6340 | 2507058.5377 | 1.7523 | 471.1156 | -19.5287 | 381.3701 | 89.7455 | 0.8095 | 23.2687 | 268.8535 | 0.6662 |
| validation | decision_tree | Decision Tree | 9325 | -0.7894 | 4486198.3302 | 2507058.5377 | 1.7894 | 481.0937 | -16.3454 | 267.1731 | 213.9205 | 0.5553 | 23.2687 | 268.8535 | 0.2043 |
| validation | random_forest | Random Forest | 9325 | -0.8190 | 4560453.5813 | 2507058.5377 | 1.8190 | 489.0567 | -16.4787 | 271.5484 | 217.5082 | 0.5552 | 23.2687 | 268.8535 | 0.1910 |
| test | dummy | Dummy (mean) | 9304 | -1.4471 | 4642377.9395 | 1897112.2363 | 2.4471 | 498.9658 | -17.1774 | 295.0630 | 203.9029 | 0.5913 | 15.9425 | 203.9029 | 0.0000 |
| test | ols | OLS | 9304 | -0.6387 | 3108716.0510 | 1897112.2363 | 1.6387 | 334.1268 | -13.3046 | 177.0133 | 157.1136 | 0.5298 | 15.9425 | 203.9029 | 0.2295 |
| test | ridge | Ridge | 9304 | -0.6226 | 3078270.7948 | 1897112.2363 | 1.6226 | 330.8546 | -13.4301 | 180.3683 | 150.4862 | 0.5452 | 15.9425 | 203.9029 | 0.2620 |
| test | lasso | Lasso | 9304 | -0.6304 | 3093020.1889 | 1897112.2363 | 1.6304 | 332.4398 | -13.5680 | 184.0897 | 148.3502 | 0.5538 | 15.9425 | 203.9029 | 0.2724 |
| test | decision_tree | Decision Tree | 9304 | -0.7110 | 3245913.1878 | 1897112.2363 | 1.7110 | 348.8729 | -11.6466 | 135.6436 | 213.2293 | 0.3888 | 15.9425 | 203.9029 | -0.0457 |
| test | random_forest | Random Forest | 9304 | -0.5515 | 2943456.9579 | 1897112.2363 | 1.5515 | 316.3647 | -11.4282 | 130.6027 | 185.7620 | 0.4128 | 15.9425 | 203.9029 | 0.0890 |

Date-block bootstrap (descriptive, unit = local date):

| family | model | test_mae | ci_2.5 | ci_97.5 | n_dates | n_resamples | seed |
|---|---|---|---|---|---|---|---|
| dummy | Dummy (mean) | 18.6621 | 17.0431 | 20.2830 | 77 | 10000 | 42 |
| ols | OLS | 15.3567 | 14.2523 | 16.5981 | 77 | 10000 | 42 |
| ridge | Ridge | 15.2616 | 14.1618 | 16.4995 | 77 | 10000 | 42 |
| lasso | Lasso | 15.3646 | 14.2853 | 16.5850 | 77 | 10000 | 42 |
| decision_tree | Decision Tree | 12.8610 | 11.3815 | 14.4403 | 77 | 10000 | 42 |
| random_forest | Random Forest | 12.3769 | 10.9475 | 13.8679 | 77 | 10000 | 42 |

| comparison | mae_difference | ci_2.5 | ci_97.5 | share_resamples_selected_lower_mae | n_dates | n_resamples | seed |
|---|---|---|---|---|---|---|---|
| Random Forest - Dummy (mean) | -6.2852 | -8.9095 | -3.6671 | 1.0000 | 77 | 10000 | 42 |
| Random Forest - OLS | -2.9797 | -4.2144 | -1.7839 | 1.0000 | 77 | 10000 | 42 |
| Random Forest - Ridge | -2.8847 | -4.1553 | -1.6452 | 1.0000 | 77 | 10000 | 42 |
| Random Forest - Lasso | -2.9877 | -4.2239 | -1.7955 | 1.0000 | 77 | 10000 | 42 |
| Random Forest - Decision Tree | -0.4841 | -1.1168 | 0.0938 | 0.9450 | 77 | 10000 | 42 |

Residual summary (Random Forest):

| partition | mae | rmse | r2 | mean_error_actual_minus_predicted | median_absolute_error | pct_within_5_people | pct_within_10_people | residual_q05 | residual_median | residual_q95 | abs_error_q90 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| validation | 16.9110 | 22.1146 | -0.8190 | -16.4787 | 16.6221 | 31.2279 | 38.4879 | -40.7944 | -16.5360 | 0.7942 | 36.0297 |
| test | 12.3769 | 17.7866 | -0.5515 | -11.4282 | 8.7744 | 40.3482 | 52.7085 | -36.3571 | -8.1595 | 2.3150 | 29.8690 |

Errors by subgroup (test):

*by hour*

| group | n | mae | rmse | mean_residual | median_residual | pct_overpredicted | mean_actual | mean_predicted |
|---|---|---|---|---|---|---|---|---|
| 0 | 368 | 6.599 | 10.771 | -5.616 | -0.546 | 79.076 | 6.755 | 12.371 |
| 1 | 366 | 1.237 | 2.517 | -0.398 | -0.224 | 73.224 | 0.986 | 1.385 |
| 2 | 366 | 0.355 | 0.485 | -0.052 | -0.215 | 83.880 | 0.194 | 0.246 |
| 3 | 363 | 0.323 | 0.436 | -0.110 | -0.215 | 89.532 | 0.135 | 0.245 |
| 4 | 366 | 0.413 | 0.512 | -0.103 | -0.274 | 82.787 | 0.210 | 0.314 |
| 5 | 366 | 0.734 | 0.968 | -0.310 | -0.454 | 75.137 | 0.683 | 0.993 |
| 6 | 373 | 2.745 | 3.917 | -0.392 | -0.404 | 63.271 | 6.539 | 6.931 |
| 7 | 383 | 4.753 | 6.984 | -3.423 | -1.628 | 76.240 | 9.815 | 13.238 |
| 8 | 390 | 7.765 | 9.859 | -6.786 | -5.899 | 85.385 | 15.218 | 22.004 |
| 9 | 406 | 11.060 | 13.402 | -9.871 | -9.338 | 86.700 | 18.768 | 28.639 |
| 10 | 414 | 14.513 | 17.471 | -14.145 | -13.052 | 95.894 | 21.401 | 35.546 |
| 11 | 416 | 16.889 | 19.266 | -16.511 | -16.942 | 96.875 | 23.147 | 39.658 |
| 12 | 417 | 17.114 | 19.703 | -16.460 | -16.986 | 93.285 | 24.101 | 40.560 |
| 13 | 426 | 16.993 | 19.033 | -16.669 | -16.922 | 96.244 | 23.570 | 40.239 |
| 14 | 417 | 16.974 | 19.127 | -16.783 | -16.895 | 97.362 | 23.300 | 40.082 |
| 15 | 412 | 17.120 | 19.725 | -16.938 | -16.397 | 95.874 | 23.998 | 40.936 |
| 16 | 402 | 24.963 | 28.203 | -24.265 | -24.433 | 95.025 | 25.950 | 50.215 |
| 17 | 395 | 21.362 | 24.442 | -19.024 | -19.557 | 90.127 | 30.210 | 49.234 |
| 18 | 398 | 21.364 | 24.855 | -18.957 | -20.093 | 89.698 | 29.043 | 47.999 |
| 19 | 387 | 19.804 | 24.858 | -18.435 | -17.603 | 88.372 | 23.607 | 42.042 |
| 20 | 363 | 20.145 | 26.048 | -19.073 | -18.504 | 86.501 | 19.565 | 38.638 |
| 21 | 339 | 18.426 | 24.157 | -17.286 | -16.257 | 89.086 | 18.000 | 35.286 |
| 22 | 348 | 17.444 | 23.190 | -16.503 | -13.946 | 91.379 | 17.037 | 33.540 |
| 23 | 423 | 12.843 | 20.673 | -10.999 | -3.640 | 81.087 | 11.598 | 22.597 |

*by weekday_weekend*

| group | n | mae | rmse | mean_residual | median_residual | pct_overpredicted | mean_actual | mean_predicted |
|---|---|---|---|---|---|---|---|---|
| weekday (Mon-Fri) | 6841 | 13.237 | 18.884 | -12.076 | -8.515 | 86.289 | 17.494 | 29.570 |
| weekend (Sat-Sun) | 2463 | 9.988 | 14.303 | -9.629 | -6.238 | 89.038 | 11.633 | 21.262 |

*by day_name*

| group | n | mae | rmse | mean_residual | median_residual | pct_overpredicted | mean_actual | mean_predicted |
|---|---|---|---|---|---|---|---|---|
| Mon | 1344 | 13.611 | 18.527 | -13.027 | -11.064 | 90.327 | 18.093 | 31.120 |
| Tue | 1413 | 14.986 | 20.900 | -14.337 | -11.828 | 87.827 | 18.403 | 32.740 |
| Wed | 1391 | 14.678 | 21.000 | -12.480 | -9.291 | 85.191 | 18.469 | 30.950 |
| Thu | 1422 | 12.373 | 18.233 | -11.650 | -7.510 | 87.693 | 14.714 | 26.363 |
| Fri | 1271 | 10.287 | 14.709 | -8.592 | -5.145 | 79.937 | 17.893 | 26.485 |
| Sat | 1272 | 10.069 | 14.851 | -9.752 | -4.139 | 87.343 | 11.164 | 20.917 |
| Sun | 1191 | 9.902 | 13.693 | -9.496 | -8.838 | 90.848 | 12.134 | 21.631 |

*by year_month*

| group | n | mae | rmse | mean_residual | median_residual | pct_overpredicted | mean_actual | mean_predicted |
|---|---|---|---|---|---|---|---|---|
| 2016-11 | 1786 | 14.871 | 20.697 | -13.226 | -10.092 | 87.514 | 16.992 | 30.217 |
| 2016-12 | 4450 | 10.379 | 15.999 | -9.639 | -4.018 | 85.461 | 12.257 | 21.896 |
| 2017-01 | 1018 | 16.493 | 22.560 | -16.314 | -14.490 | 96.071 | 12.973 | 29.288 |
| 2017-02 | 727 | 13.213 | 17.143 | -12.451 | -12.772 | 87.620 | 23.470 | 35.921 |
| 2017-03 | 1323 | 12.102 | 15.246 | -10.699 | -10.657 | 84.278 | 25.070 | 35.769 |

*by actual_range*

| group | n | mae | rmse | mean_residual | median_residual | pct_overpredicted | mean_actual | mean_predicted |
|---|---|---|---|---|---|---|---|---|
| 0 | 2307 | 3.199 | 8.826 | -3.199 | -0.299 | 100.000 | 0.000 | 3.199 |
| 1-10 | 1613 | 7.842 | 14.476 | -6.977 | -0.872 | 59.330 | 3.161 | 10.139 |
| 11-25 | 2536 | 16.660 | 20.374 | -15.484 | -15.406 | 87.539 | 18.998 | 34.483 |
| 26-50 | 2811 | 18.570 | 21.943 | -17.155 | -16.447 | 92.102 | 33.082 | 50.237 |
| 51-75 | 35 | 18.081 | 23.087 | -6.967 | -6.796 | 65.714 | 54.000 | 60.967 |
| >75 | 2 | 21.071 | 21.377 | 21.071 | 21.071 | 0.000 | 83.500 | 62.429 |

*by is_during_semester*

| group | n | mae | rmse | mean_residual | median_residual | pct_overpredicted | mean_actual | mean_predicted |
|---|---|---|---|---|---|---|---|---|
| 0 | 2811 | 6.784 | 10.553 | -6.105 | -1.845 | 87.691 | 6.025 | 12.130 |
| 1 | 6493 | 14.798 | 20.127 | -13.733 | -11.896 | 86.724 | 20.236 | 33.969 |

*by is_holiday*

| group | n | mae | rmse | mean_residual | median_residual | pct_overpredicted | mean_actual | mean_predicted |
|---|---|---|---|---|---|---|---|---|
| 0 | 9144 | 12.358 | 17.806 | -11.396 | -8.053 | 86.822 | 16.090 | 27.486 |
| 1 | 160 | 13.481 | 16.646 | -13.254 | -13.039 | 98.125 | 7.519 | 20.772 |

Largest absolute errors (test, top 20 rows):

| rank | row_id | date | local_date | y_true | y_pred | residual | abs_residual | hour | day_of_week | is_weekend | is_holiday | temperature | is_start_of_semester | is_during_semester | month | timestamp |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 59885 | 2017-01-17 21:48:16-08:00 | 2017-01-17 | 5 | 89.17 | -84.17 | 84.17 | 21 | 1 | 0 | 0 | 47.17 | 1 | 1 | 1 | 78496 |
| 2 | 59999 | 2017-01-18 16:32:45-08:00 | 2017-01-18 | 26 | 95.97 | -69.97 | 69.97 | 16 | 2 | 0 | 0 | 51.70 | 1 | 1 | 1 | 59565 |
| 3 | 60011 | 2017-01-18 18:52:45-08:00 | 2017-01-18 | 26 | 95.11 | -69.11 | 69.11 | 18 | 2 | 0 | 0 | 52.06 | 1 | 1 | 1 | 67965 |
| 4 | 53706 | 2016-11-23 19:18:29-08:00 | 2016-11-23 | 0 | 67.89 | -67.89 | 67.89 | 19 | 2 | 0 | 0 | 54.72 | 0 | 1 | 11 | 69509 |
| 5 | 53708 | 2016-11-23 19:38:32-08:00 | 2016-11-23 | 0 | 67.89 | -67.89 | 67.89 | 19 | 2 | 0 | 0 | 54.72 | 0 | 1 | 11 | 70712 |
| 6 | 53710 | 2016-11-23 19:58:34-08:00 | 2016-11-23 | 0 | 67.89 | -67.89 | 67.89 | 19 | 2 | 0 | 0 | 54.72 | 0 | 1 | 11 | 71914 |
| 7 | 53711 | 2016-11-23 20:08:35-08:00 | 2016-11-23 | 0 | 67.46 | -67.46 | 67.46 | 20 | 2 | 0 | 0 | 53.67 | 0 | 1 | 11 | 72515 |
| 8 | 53715 | 2016-11-23 20:48:39-08:00 | 2016-11-23 | 0 | 67.46 | -67.46 | 67.46 | 20 | 2 | 0 | 0 | 53.67 | 0 | 1 | 11 | 74919 |
| 9 | 53709 | 2016-11-23 19:48:33-08:00 | 2016-11-23 | 1 | 67.89 | -66.89 | 66.89 | 19 | 2 | 0 | 0 | 54.72 | 0 | 1 | 11 | 71313 |
| 10 | 53713 | 2016-11-23 20:28:37-08:00 | 2016-11-23 | 1 | 67.46 | -66.46 | 66.46 | 20 | 2 | 0 | 0 | 53.67 | 0 | 1 | 11 | 73717 |
| 11 | 53714 | 2016-11-23 20:38:38-08:00 | 2016-11-23 | 1 | 67.46 | -66.46 | 66.46 | 20 | 2 | 0 | 0 | 53.67 | 0 | 1 | 11 | 74318 |
| 12 | 60001 | 2017-01-18 16:52:58-08:00 | 2017-01-18 | 30 | 96.39 | -66.39 | 66.39 | 16 | 2 | 0 | 0 | 51.70 | 1 | 1 | 1 | 60778 |
| 13 | 53702 | 2016-11-23 18:38:22-08:00 | 2016-11-23 | 2 | 67.89 | -65.89 | 65.89 | 18 | 2 | 0 | 0 | 54.72 | 0 | 1 | 11 | 67102 |
| 14 | 53703 | 2016-11-23 18:48:23-08:00 | 2016-11-23 | 2 | 67.89 | -65.89 | 65.89 | 18 | 2 | 0 | 0 | 54.72 | 0 | 1 | 11 | 67703 |
| 15 | 53705 | 2016-11-23 19:08:25-08:00 | 2016-11-23 | 2 | 67.89 | -65.89 | 65.89 | 19 | 2 | 0 | 0 | 54.72 | 0 | 1 | 11 | 68905 |
| 16 | 53707 | 2016-11-23 19:28:30-08:00 | 2016-11-23 | 2 | 67.89 | -65.89 | 65.89 | 19 | 2 | 0 | 0 | 54.72 | 0 | 1 | 11 | 70110 |
| 17 | 53712 | 2016-11-23 20:18:36-08:00 | 2016-11-23 | 2 | 67.46 | -65.46 | 65.46 | 20 | 2 | 0 | 0 | 53.67 | 0 | 1 | 11 | 73116 |
| 18 | 56525 | 2016-12-13 23:22:21-08:00 | 2016-12-13 | 2 | 67.06 | -65.06 | 65.06 | 23 | 1 | 0 | 0 | 54.42 | 0 | 1 | 12 | 84141 |
| 19 | 53704 | 2016-11-23 18:58:24-08:00 | 2016-11-23 | 3 | 67.89 | -64.89 | 64.89 | 18 | 2 | 0 | 0 | 54.72 | 0 | 1 | 11 | 68304 |
| 20 | 60028 | 2017-01-18 22:00:22-08:00 | 2017-01-18 | 22 | 86.66 | -64.66 | 64.66 | 22 | 2 | 0 | 0 | 52.66 | 1 | 1 | 1 | 79222 |

Largest absolute error per distinct date (test, top 10):

| rank | row_id | date | local_date | y_true | y_pred | residual | abs_residual | hour | day_of_week | is_weekend | is_holiday | temperature | is_start_of_semester | is_during_semester | month | timestamp |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 59885 | 2017-01-17 21:48:16-08:00 | 2017-01-17 | 5 | 89.17 | -84.17 | 84.17 | 21 | 1 | 0 | 0 | 47.17 | 1 | 1 | 1 | 78496 |
| 2 | 59999 | 2017-01-18 16:32:45-08:00 | 2017-01-18 | 26 | 95.97 | -69.97 | 69.97 | 16 | 2 | 0 | 0 | 51.70 | 1 | 1 | 1 | 59565 |
| 3 | 53706 | 2016-11-23 19:18:29-08:00 | 2016-11-23 | 0 | 67.89 | -67.89 | 67.89 | 19 | 2 | 0 | 0 | 54.72 | 0 | 1 | 11 | 69509 |
| 4 | 56525 | 2016-12-13 23:22:21-08:00 | 2016-12-13 | 2 | 67.06 | -65.06 | 65.06 | 23 | 1 | 0 | 0 | 54.42 | 0 | 1 | 12 | 84141 |
| 5 | 56659 | 2016-12-14 23:21:04-08:00 | 2016-12-14 | 3 | 66.92 | -63.92 | 63.92 | 23 | 2 | 0 | 0 | 56.74 | 0 | 1 | 12 | 84064 |
| 6 | 53834 | 2016-11-24 16:31:06-08:00 | 2016-11-24 | 0 | 62.54 | -62.54 | 62.54 | 16 | 3 | 0 | 0 | 54.94 | 0 | 1 | 11 | 59466 |
| 7 | 54432 | 2016-11-28 20:16:11-08:00 | 2016-11-28 | 13 | 72.21 | -59.21 | 59.21 | 20 | 0 | 0 | 0 | 52.87 | 0 | 1 | 11 | 72971 |
| 8 | 56801 | 2016-12-15 23:25:04-08:00 | 2016-12-15 | 2 | 58.77 | -56.77 | 56.77 | 23 | 3 | 0 | 0 | 51.15 | 0 | 1 | 12 | 84304 |
| 9 | 53583 | 2016-11-22 22:55:02-08:00 | 2016-11-22 | 18 | 71.76 | -53.76 | 53.76 | 22 | 1 | 0 | 0 | 54.67 | 0 | 1 | 11 | 82502 |
| 10 | 55807 | 2016-12-08 23:39:52-08:00 | 2016-12-08 | 9 | 62.08 | -53.08 | 53.08 | 23 | 3 | 0 | 0 | 55.72 | 0 | 1 | 12 | 85192 |

## Train / Validation / Test distributions (measured)

| partition | n_rows | n_dates | mean | median | sd | pct_zero | q90 | hour_balanced_mean_hours_6_22 | comparable_subset_mean_weekday_semester_hours_6_22 | rows_per_date_mean | hours_covered_per_date_mean | temperature_mean | pct_during_semester | pct_holiday_flag |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| train | 43555 | 393 | 33.120 | 32.000 | 23.947 | 11.167 | 65.000 | 38.914 | 50.198 | 110.827 | 21.514 | 59.237 | 57.943 | 0.000 |
| validation | 9325 | 68 | 23.269 | 26.000 | 16.398 | 17.201 | 43.000 | 30.381 | 32.862 | 137.132 | 23.221 | 62.162 | 100.000 | 0.000 |
| test | 9304 | 77 | 15.942 | 16.000 | 14.280 | 24.796 | 35.000 | 20.780 | 27.578 | 120.831 | 20.818 | 51.760 | 69.787 | 1.720 |

- Mean number of people: Train 33.12, Validation 23.27, Test 15.94; median 32 / 26 / 16; SD 23.95 / 16.40 / 14.28; zero share 11.17 % / 17.20 % / 24.80 %.

Feature values not seen in Train:

| feature | partition | values_not_in_train | n_rows_with_unseen_value |
|---|---|---|---|
| hour | validation | [] | 0 |
| hour | test | [] | 0 |
| day_of_week | validation | [] | 0 |
| day_of_week | test | [] | 0 |
| month | validation | [] | 0 |
| month | test | [] | 0 |
| is_holiday | validation | [] | 0 |
| is_holiday | test | [1] | 160 |
| is_start_of_semester | validation | [] | 0 |
| is_start_of_semester | test | [] | 0 |
| is_during_semester | validation | [] | 0 |
| is_during_semester | test | [] | 0 |
| is_weekend | validation | [] | 0 |
| is_weekend | test | [] | 0 |
| temperature | validation | outside Train range [38.14, 87.17] | 0 |
| temperature | test | outside Train range [38.14, 87.17] | 0 |

Observations vs hypotheses: every number above is a measurement. Whether the level changes reflect sensor or counting changes, the academic calendar, holidays, weather or real use of the gym is not verifiable from these data and is left to the student.

## Figures

- `analysis/figures/fig_8_cv_val_test_comparison` (.png 300 dpi, .pdf): MAE, RMSE and R² of the six frozen Phase 6 models: Train expanding-window CV (mean ± SD), Validation and the one-time Test evaluation. All models fitted on Train only. Dotted line: R² = 0. Values: analysis/unified_cv_val_test_comparison.csv.
- `analysis/figures/fig_8_all_models_actual_vs_predicted` (.png 300 dpi, .pdf): Predicted vs actual number of people on the test partition for all six frozen models (hexagonal bins, log count; red line = perfect prediction; dotted line = 0, predictions below it are negative and unclipped). Values: evaluation/test_predictions.csv.
- `analysis/figures/fig_8_rf_actual_vs_predicted_residuals` (.png 300 dpi, .pdf): Random Forest (official pre-test selection) on the test partition (9,304 rows). Left: predicted vs actual number of people (hexagonal bins, log count; red line = perfect prediction). Right: residual (actual − predicted) vs prediction; negative residual = overprediction. Values: evaluation/test_predictions.csv.
- `analysis/figures/fig_8_rf_residual_distributions` (.png 300 dpi, .pdf): Random Forest: distribution of residuals (left; dashed = mean, dotted = 0) and of absolute errors (right) on Validation and Test, normalized to density because the partitions differ slightly in size. Values: analysis/rf_residual_summary.csv.
- `analysis/figures/fig_8_rf_temporal_residuals` (.png 300 dpi, .pdf): Random Forest: daily mean of actual and predicted number of people (top) and daily mean residual (bottom) over Validation and Test dates (local calendar dates; breaks in the lines and missing bars = dates without observations, e.g. most of late January to late February 2017). Values: analysis/rf_daily_residual_trend.csv.
- `analysis/figures/fig_8_rf_error_subgroups` (.png 300 dpi, .pdf): Random Forest: test MAE (bars) and mean residual (line; negative = overprediction) by hour, day of week, calendar month and observed-occupancy bin. Group sizes (n) are in the CSV tables; the bins 51-75 (35 rows) and >75 (2 rows) are small. Values: analysis/rf_errors_by_*.csv.
- `analysis/figures/fig_8_target_distribution_shift` (.png 300 dpi, .pdf): Observed number of people in the three chronological partitions: distribution (top left), mean by local hour (top right), monthly mean over the whole period (bottom left) and mean by day of week (bottom right). Descriptive; differences are measured, not explained. Values: analysis/target_distribution_comparison.csv, target_by_hour.csv, target_by_month.csv, target_by_day_of_week.csv.
