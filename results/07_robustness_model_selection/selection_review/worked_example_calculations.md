# Worked calculations (approved weights; qualitative scores PENDING STUDENT APPROVAL)

Recomputed from `model_selection/model_selection_evidence.csv` without `mcda.score_table`; each total equals the score table (|difference| <= 1e-12, checked).

```
Candidate: random_forest
Performance (min-max over the 5 candidates, higher is better; sub-weights cv_macro_f1_mean 0.25, cv_accuracy_mean 0.25, val_macro_f1 0.25, val_accuracy 0.25, val_phishing_recall 0):
  n_cv_macro_f1_mean = (0.953925 - 0.933322) / (0.956311 - 0.933322) = 0.896195;  x 0.25 = 0.224049
  n_cv_accuracy_mean = (0.954599 - 0.934165) / (0.956929 - 0.934165) = 0.897673;  x 0.25 = 0.224418
  n_val_macro_f1 = (0.936553 - 0.919934) / (0.945138 - 0.919934) = 0.659375;  x 0.25 = 0.164844
  n_val_accuracy = (0.937349 - 0.921084) / (0.945783 - 0.921084) = 0.658537;  x 0.25 = 0.164634
  n_performance = 0.777945
Robustness (RS_macro_f1, higher = smaller drop): n = (-0.021471 - (-0.030641)) / (-0.021471 - (-0.030641)) = 1.000000
training_cost (fit_time_s_median = 0.188387 s; log10 then min-max, lower is better): n = (0.404300 - (-0.724950)) / (0.404300 - (-1.903949)) = 0.489223
inference_cost (predict_time_s_median = 0.013018 s; log10 then min-max, lower is better): n = (-0.699375 - (-1.885461)) / (-0.699375 - (-2.547606)) = 0.641741
interpretability: rubric score 2 -> n = (2 - 1) / 4 = 0.250000
implementation_complexity: rubric score 3 -> n = (3 - 1) / 4 = 0.500000
Weighted sum:
  0.40 x 0.777945 = 0.311178   (performance)
  0.25 x 1.000000 = 0.250000   (robustness)
  0.15 x 0.250000 = 0.037500   (interpretability)
  0.05 x 0.489223 = 0.024461   (training_cost)
  0.10 x 0.641741 = 0.064174   (inference_cost)
  0.05 x 0.500000 = 0.025000   (implementation_complexity)
  composite score = 0.712313
```

```
Candidate: gradient_boosting
Performance (min-max over the 5 candidates, higher is better; sub-weights cv_macro_f1_mean 0.25, cv_accuracy_mean 0.25, val_macro_f1 0.25, val_accuracy 0.25, val_phishing_recall 0):
  n_cv_macro_f1_mean = (0.956311 - 0.933322) / (0.956311 - 0.933322) = 1.000000;  x 0.25 = 0.250000
  n_cv_accuracy_mean = (0.956929 - 0.934165) / (0.956929 - 0.934165) = 1.000000;  x 0.25 = 0.250000
  n_val_macro_f1 = (0.945138 - 0.919934) / (0.945138 - 0.919934) = 1.000000;  x 0.25 = 0.250000
  n_val_accuracy = (0.945783 - 0.921084) / (0.945783 - 0.921084) = 1.000000;  x 0.25 = 0.250000
  n_performance = 1.000000
Robustness (RS_macro_f1, higher = smaller drop): n = (-0.025508 - (-0.030641)) / (-0.021471 - (-0.030641)) = 0.559739
training_cost (fit_time_s_median = 2.536878 s; log10 then min-max, lower is better): n = (0.404300 - (0.404300)) / (0.404300 - (-1.903949)) = 0.000000
inference_cost (predict_time_s_median = 0.009447 s; log10 then min-max, lower is better): n = (-0.699375 - (-2.024702)) / (-0.699375 - (-2.547606)) = 0.717079
interpretability: rubric score 2 -> n = (2 - 1) / 4 = 0.250000
implementation_complexity: rubric score 3 -> n = (3 - 1) / 4 = 0.500000
Weighted sum:
  0.40 x 1.000000 = 0.400000   (performance)
  0.25 x 0.559739 = 0.139935   (robustness)
  0.15 x 0.250000 = 0.037500   (interpretability)
  0.05 x 0.000000 = 0.000000   (training_cost)
  0.10 x 0.717079 = 0.071708   (inference_cost)
  0.05 x 0.500000 = 0.025000   (implementation_complexity)
  composite score = 0.674143
```
