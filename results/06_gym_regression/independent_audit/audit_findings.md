# Phase 6 independent regression audit: findings

Generated 2026-12-03 by `python -m src.run_phase6_audit` (code: `src/regression/independent_audit.py`,
`src/run_phase6_audit.py`). Prompt: `docs/prompts/phase6_audit_prompt.md`.

This file reports **computations and checks only**. It contains no scientific interpretation and no conclusions about
the causes of the shift; any statement about causes is listed as a hypothesis in section 6. All numbers come from the
CSV files named in brackets.

Scope:
- Only Train (43,555 rows) and Validation (9,325 rows) targets were read.
- Test targets are dropped when the CSV is loaded. Test feature columns (no target) were used only for the per-row
  temporal checks in section 2.
- No Test predictions were made.
- No Phase 6 output was overwritten. `audit_provenance.json` lists 0 changed protected files and 0 mismatching
  `phase6_provenance.json` outputs.

Classification used in this file:
- **CONFIRMED BUG**: an implementation error that changes saved results. None was found.
- **VERIFIED OBSERVATION**: measured directly from the data or code.
- **HYPOTHESIS**: a possible explanation that the data cannot confirm.

---

## 1. Metric verification [independent_metric_verification.csv, r2_sse_sst_breakdown.csv]

### 1.1 Do the saved metrics match?

- **Validation:** MAE, RMSE and R² were recomputed with NumPy and with sklearn, using the saved predictions and the
  raw targets.
  - All three sources agree exactly (`max_abs_diff_numpy_vs_saved` = 0 for all six models).
  - They also match the values in `model_comparison.csv`.
- **CV:** the same holds for every CV fold, recomputed from `oof_predictions.csv`.
- **Targets:** `y_true` in the saved prediction files equals the raw `number_people` value for the same `row_id` (all
  9,325 rows, all models).
- **Other checks:**
  - No target transformation exists, so there is no inverse transformation.
  - Predictions are on the original people scale.
  - No rounding happens before evaluation; only DT has integer predictions (11 values, which are leaf means).
  - No prediction is negative (no clipping was needed or applied).
  - The R² denominator is the Validation SST, i.e. the spread around the Validation mean.

### 1.2 SSE / SST breakdown (Validation)

SST = Σ(y − ȳ_val)² = 2,507,058.5 is the same for every model. ȳ_val = 23.269 and Var(y) = 268.85.

| Model | mean prediction | mean residual (y − ŷ) | SSE | SSE/SST | R² = 1 − SSE/SST |
|---|---:|---:|---:|---:|---:|
| Dummy (mean) | 33.120 | −9.851 | 3,412,005 | 1.361 | −0.361 |
| OLS | 43.121 | −19.852 | 4,512,365 | 1.800 | −0.800 |
| Ridge | 43.006 | −19.738 | 4,468,078 | 1.782 | −0.782 |
| Lasso | 42.797 | −19.529 | 4,393,153 | 1.752 | −0.752 |
| Decision Tree | 39.614 | −16.345 | 4,486,198 | 1.789 | −0.789 |
| Random Forest | 39.748 | −16.479 | 4,560,454 | 1.819 | −0.819 |

### 1.3 Why each R² has its value (arithmetic identity)

Identity used:
R² = 1 − MSE / Var(y), with MSE = (mean residual)² + Var(residual).

**Dummy**
- The prediction is the constant c = 33.120. Var(residual) = Var(y), so R² = −(ȳ_val − c)² / Var(y).
- That gives −(9.851²) / 268.85 = −97.05 / 268.85 = −0.361.
- Any constant prediction other than ȳ_val has negative R².

**Linear models**
- (mean residual)² ≈ 390, which is about 81% of MSE (`bias_sq_share_of_mse` ≈ 0.81).
- Pearson r(y, ŷ) is about 0.84.
- Diagnostic only, because it uses Validation data: subtracting the mean residual would give R² ≈ 0.666.

**Trees**
- (mean residual)² ≈ 268, about 55% of MSE.
- Pearson r is about 0.88.
- The same diagnostic gives R² ≈ 0.19–0.20.

**Common feature:** the negative R² values come from SSE > SST. In all models a large share of SSE comes from a
systematic over-prediction: the mean residual is negative.

### 1.4 R² vs "accuracy" vs MAE (measured values)

| Measure | What it is | Dummy | Ridge | RF |
|---|---|---:|---:|---:|
| MAE | mean of absolute residuals, in people | 14.92 | 19.96 | 16.91 |
| R² | 1 − SSE/SST; squared error relative to predicting ȳ_val | −0.361 | −0.782 | −0.819 |
| share of rows with \|residual\| ≤ 5 (diagnostic "tolerance accuracy") | | 0.265 | ≈0.05 | ≈0.31 |
| share of rows with \|residual\| ≤ 10 | | 0.477 | ≈0.13 | ≈0.385 |

Notes:
- "Accuracy" is not defined for a continuous target. The tolerance shares above are diagnostic only and are not part of
  the Phase 6 protocol.
- MAE and R² can rank models differently. RF has a lower MAE than Ridge but a lower R², because R² uses squared errors.
- RF has more rows within ±5 people than Dummy, but a higher MAE and SSE.

---

## 2. Data and temporal-feature integrity [temporal_feature_validation.csv, manual_record_checks.csv, holiday_check.json, calendar_flag_ranges.csv]

### 2.1 Columns

- The CSV has 11 columns. The target is `number_people`. The 9 predictors are timestamp, hour, day_of_week,
  is_weekend, is_holiday, temperature, is_start_of_semester, is_during_semester and month.
- `date` is used only for sorting and splitting. It is not a predictor (`feature_names_in_` equals the 9 predictors for
  all six saved models).

### 2.2 Per-row checks on all 62,184 rows (feature columns only)

**Zero violations** for each of these:
- ISO-8601 parsing with an offset.
- UTC offset valid for America/Los_Angeles.
- `timestamp` = seconds since local midnight (h·3600 + m·60 + s).
  - The range is 0..86,399. Unix time would be about 1.44e9 to 1.49e9, so **timestamp is not Unix time**.
  - The secondary README also says "seconds since the beginning of the day".
- `hour` equals the wall-clock hour and equals timestamp // 3600.
- `month` equals the wall-clock month.
- `day_of_week` uses Monday = 0.
- `is_weekend` = (day_of_week ∈ {5, 6}).
- Calendar flags are constant within each local date and binary.
- `temperature` has no missing values (range 38.14–87.17).
- No duplicate UTC instants.
- The manifest `chron_order` is strictly increasing in UTC.

**Counts that are information, not violations:**
- 13 rows fall in the DST-ambiguous hour; the offset in the string resolves them.
- 166 consecutive gaps are shorter than 60 s (minimum 2 s).
- 1 row in the raw file is out of order: row 51178, 2016-11-06 01:01:52-08:00, during the DST fall-back. The manifest
  order is correct.

**Manual record checks:** 14 raw records were checked by hand; all derived fields match.

### 2.3 is_holiday (VERIFIED OBSERVATION)

- It equals 1 only on 2017-01-02 and 2017-01-16, both in Test.
- 15 US federal holidays that have data are not flagged, for example 2015-09-07, 2016-07-04 and 2016-11-24.
- In Train and Validation it is constant 0, so linear coefficients for it are 0 and trees never split on it.

### 2.4 Semester flags (VERIFIED OBSERVATION)

- `is_during_semester` is 1 for 100% of Validation rows and 58% of Train rows.
- `is_start_of_semester` never equals 1 in Validation.

### 2.5 Numerical stability [numerical_stability_condition_numbers.csv, ols_raw_timestamp_hour_coefficients.csv, polynomial_fold_prediction_extremes.csv, ols_solver_sensitivity.csv]

**Rank deficiency**
- linear_onehot has 49 columns plus an intercept but rank 45 (5 exact collinearities).
- The condition number of the non-zero part is 49.2.
- With raw `hour` and `timestamp` together (linear_raw), the rank is 9 of 10. Dropping either column gives a condition
  number of 2.95.

**Raw OLS coefficients (people per SD)**
- Timestamp and hour together: timestamp −9.78, hour +21.51.
- Hour alone: 11.74. Timestamp alone: 11.70.
- The other coefficients are unchanged.

**Polynomial features**
- The non-zero condition number grows from 1.9e4 (degree 2) to 2.6e9 (degree 4).
- In CV folds 0 and 1, degrees 3–4 give held-out predictions from −2,389 to 4,541 people. Held-out MAE reaches 867.
- Polynomial models were not selected; the selected linear representation is linear_onehot.

**OLS solver sensitivity (VERIFIED OBSERVATION, not a bug)**
- The Validation component in the Train null space is 1.1e-13, so Validation predictions are unique in exact
  arithmetic.
- `numpy.linalg.lstsq`, and `pinv` with rcond = eps·max(n, p), reproduce the saved predictions to within 4e-13.
- `pinv` with numpy's default rcond = 1e-15 keeps near-zero singular values. It gives a coefficient norm of 1.4e13 and
  differences of up to 0.156 people (MAE 20.0546 instead of 20.0588).

### 2.6 Category coverage [category_and_range_coverage.csv]

**Train → Validation:** no unseen categories and no out-of-range numeric values.

**Inside the expanding CV:** held-out folds contain category levels absent from their fit rows. OneHotEncoder uses
`handle_unknown="ignore"`, so unseen levels become all-zero columns.

| fold | unseen levels in held-out rows | rows affected (of held-out rows) |
|---|---|---:|
| 0 | month 1, 11, 12 | 6,929 / 7,226 |
| 1 | month 2, 3 | 5,186 / 7,221 |
| 2 | month 4, 5 | 6,691 / 7,375 |
| 2 | hour 2, 3, 4 | 449 / 7,375 |
| 3 | month 6, 7 | 6,951 / 7,237 |

- Fold 0 also has 5,349 rows with temperature outside the fit range.

---

## 3. Leakage-safe preprocessing and row alignment [row_alignment_checks.csv (42 PASS), preprocessing_integrity_checks.csv (46 PASS)]

- **Scaler statistics:** the means equal Train-only means. Train+Validation means would differ by up to 666 (the
  timestamp mean).
- **Validation transforms:** the Validation transform matches an independent re-implementation (`OneHotScaled`).
- **CV preprocessing:** per-fold Ridge and RF refits reproduce the saved OOF predictions to within 3.6e-14, so the
  preprocessing is refitted inside each fold.
- **Dummy per fold:** the prediction equals the fit-fold mean.
- **CV boundaries:** correct. The fit rows are blocks ≤ k and the held-out rows are block k+1.
- **Target and features:** the target is not among the input features, and no feature is derived from `number_people`.
- **Column order:** passing the same DataFrame with columns in a different order gives identical predictions (columns
  are selected by name). A NumPy array in the wrong order changes RF predictions by more than 1 person. The tests use
  this to detect a corrupted feature order.
- **Test rows:** no Test row ID appears in any saved prediction file.

---

## 4. Distribution shift (VERIFIED OBSERVATIONS) [train_validation_distribution_comparison.csv, monthly_occupancy_comparison.csv, hourly_occupancy_comparison.csv, day_of_week_comparison.csv, hour_weekday_cell_comparison.csv, sampling_frequency_analysis.csv, missing_interval_analysis.csv]

### 4.1 Overall statistics

| group | rows | rows/date | mean | median | SD | share 0 | share rows hours 0–5 | in semester | temperature mean |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Train | 43,555 | 110.8 | 33.12 | 32 | 23.95 | 0.11 | 0.16 | 0.58 | 59.2 |
| Validation | 9,325 | 137.1 | 23.27 | 26 | 16.40 | 0.17 | 0.26 | 1.00 | 62.2 |
| Train before 2016-05-01 | 25,214 | 97.0 | 41.73 | 44 | 25.08 | 0.07 | 0.10 | 0.84 | 59.0 |
| Train from 2016-05-01 | 18,341 | 137.9 | 21.28 | 22 | 15.96 | 0.17 | 0.25 | 0.22 | 59.5 |
| 2015-09-11..11-17 (same calendar window one year earlier) | 6,602 | 97.1 | 50.31 | 53 | 24.72 | 0.04 | 0.10 | 1.00 | 63.2 |

### 4.2 Year-over-year change

- Weekday mean for hours 6–22 by month:
  - Sep: 62.96 (2015) vs 37.85 (2016)
  - Oct: 58.49 (2015) vs 31.87 (2016)
  - Nov: 48.32 (2015) vs 29.42 (2016)

### 4.3 Comparable subset (weekdays, during semester, hours 6–22)

- 2015 window: 58.41.
- Validation: 32.86.
- Train from 2016-05-01: 37.23.

### 4.4 Hour × weekday cells (119 cells shared by both periods)

- Validation is lower than all Train in 116 cells (mean difference −8.70).
- It is lower than the 2015 window in 117 cells (−24.31, ratio 0.586).
- Compared with Train from 2016-05: Validation is lower in only 25 cells (+2.11, ratio 1.093).
- The profile shapes are similar: Pearson r between cell profiles is 0.95–0.97.

### 4.5 Sampling change in May 2016

- Rows per date: about 95–99 per month up to 2016-04, then 131–144 from 2016-05.
- Median gap within a date: 10.02 min throughout. The 90th-percentile gap falls from about 19.95 min to about 10.1–10.2
  min.
- Hours 2–4 first appear on 2016-05-05 (0 rows before; 477–556 per month after).
- The mean number of distinct hours per date rises from about 20.5 to about 23–24.

### 4.6 Sampling vs level (does the extra sampling distort the target?)

- The hour-balanced mean for hours 6–22 (each hour weighted equally, night hours excluded) also drops:
  41.67 (2016-04) → 25.85 (2016-05).
- The row-weighted mean drops 38.54 → 19.84.
- So the level change remains after removing the effect of the extra night rows and the denser sampling.
- The night rows lower the row-weighted mean further: for example, Validation is 23.27 row-weighted and 30.38
  hour-balanced for hours 6–22.

### 4.7 Semester × period

| subset | mean | mean, hours 6–22 |
|---|---:|---:|
| Train, in semester, before 2016-05 | 45.26 | 49.24 |
| Train, in semester, from 2016-05 | 27.30 | 35.06 |
| Train, not in semester | 20.38 | 26.14 |
| Validation (all in semester) | 23.27 | 30.51 |

### 4.8 Day of week (hours 6–22)

- The weekday-above-weekend pattern appears in Train, in the 2015 window and in Validation:
  - Validation: Mon 34.85 … Sun 23.41.
  - 2015 window: 58.80 … 43.28.

### 4.9 Gaps longer than 2 h

- 288 gaps; 252 of them start at hour 1, i.e. overnight before May 2016.
- Non-overnight gaps include 44.0 h (2016-04-15 to 04-17), 22.6 h (2016-06-16) and 17.5 h (2016-10-09 to 10-10, in
  Validation).

### 4.10 Expanding-CV held-out means vs fit means

| fold | held-out mean | fit mean | Dummy CV R² |
|---|---:|---:|---:|
| 0 | 34.28 | 49.63 | −0.380 |
| 1 | 43.51 | 42.01 | −0.004 |
| 2 | 27.82 | 42.51 | −0.614 |
| 3 | 20.55 | 38.79 | −1.382 |
| 4 | 22.72 | 35.17 | −0.543 |

### 4.11 Where the linear models' mean-prediction shift comes from [linear_model_prediction_shift_attribution.csv]

This is an exact decomposition for the frozen models:
mean ŷ_val − mean ŷ_train = Σ_j w_j·Δz̄_j.

**Ridge**
- Mean ŷ_val − mean ŷ_train = **+9.89** (observed Δȳ = −9.85).
- Contributions by predictor group:
  - is_during_semester +7.10
  - month +3.33
  - temperature +1.72
  - hour −1.65
  - timestamp −0.84
  - others under 0.1 in absolute value

**OLS and Lasso**
- Totals: +10.00 (OLS) and +9.68 (Lasso).
- is_during_semester contributes +7.80 and +7.47.

### 4.12 Calendar features from Train to Validation

- Validation needs no category level that is missing in Train.
- Validation has the opposite sign of mean shift from the one the frozen linear models predict from those features
  (section 4.11).

---

## 5. Independent model reconstruction [independently_retrained_models.csv, rf_row_order_sensitivity.csv, ols_solver_sensitivity.csv]

| Model | independent method | max \|Δprediction\| vs saved | MAE | R² |
|---|---|---:|---:|---:|
| Dummy | NumPy mean of the 43,555 Train targets (= 33.119894; Train+Val mean would be 31.3827) | 0 | 14.9158 | −0.3610 |
| OLS | NumPy lstsq on an independently built design | 0 | 20.0588 | −0.7999 |
| Ridge | NumPy closed form (Z'Z + 1000·I)w = Z'y | 2.8e-14 | 19.9592 | −0.7822 |
| Lasso | sklearn Lasso(α = 0.1) on an independently built design | 0 | 19.7642 | −0.7523 |
| DT | sklearn DecisionTreeRegressor on raw NumPy predictors | 0 | 16.8820 | −0.7894 |
| RF | sklearn RandomForestRegressor, n_jobs = 1, on raw NumPy predictors | 0 | 16.9110 | −0.8190 |

**RF row-order sensitivity (VERIFIED OBSERVATION; diagnostic only)**
- With `random_state = 42` fixed, randomly permuting the Train rows (seeds 1–3) changes individual predictions by up to
  8.19 people (mean absolute change about 0.43).
- Validation MAE becomes 16.94, 16.85 and 16.87 (saved 16.91).
- Raw-file order equals chronological order for Train rows and reproduces the saved values exactly.

---

## 6. Diagnostic baselines (DIAGNOSTIC ONLY, not selected models) [diagnostic_baselines.csv, diagnostic_baselines_cv_folds.csv]

| baseline | uses only information available at prediction time | Validation MAE | Validation R² | CV MAE (mean ± SD) | CV R² mean |
|---|---|---:|---:|---:|---:|
| constant Train mean | yes | 14.916 | −0.361 | 20.10 ± 2.42 | −0.584 |
| constant Train median | yes | 14.528 | −0.284 | 20.63 ± 3.04 | −0.672 |
| constant mean of the last 28 Train dates | yes | 13.692 | −0.018 | 19.65 ± 6.78 | −0.353 |
| hour × weekday mean profile, all Train | yes | 7.923 | 0.545 | 13.48 ± 3.29 | 0.134 |
| hour × weekday mean profile, last 56 Train dates | yes | 5.148 | 0.769 | 12.79 ± 6.19 | 0.249 |
| constant Validation mean (R² reference) | **no — NOT DEPLOYABLE** | 13.923 | 0.000 | — | — |
| constant Validation median | **no — NOT DEPLOYABLE** | 13.665 | −0.028 | — | — |

Notes:
- These baselines were chosen as simple diagnostics. Their window lengths (28 and 56 dates) were fixed before they were
  computed, and none was tuned on Validation.
- They are not part of the frozen Phase 6 comparison and must not be used for model selection without a protocol
  decision.
- The CV columns use the same expanding folds as Phase 6, computed from fit rows only.

---

## 7. Classification of findings

### 7.1 Confirmed bugs

None found in the saved Phase 6 predictions, metrics, split, preprocessing or row alignment.

### 7.2 Verified observations / methodological limitations

1. **Level change.**
   - The Train→Validation mean level changes (33.12 → 23.27).
   - It remains in the comparable subset (58.41 in 2015 vs 32.86) and in hour-balanced means.
   - It coincides in time with the May 2016 sampling change (about 97 → about 138 rows per date, hours 2–4 appear,
     shorter p90 gap).
2. **Frozen models over-predict on Validation.**
   - Linear models: mean residual about −19.7. Trees: about −16.4.
   - For the linear models, the exact decomposition attributes most of the predicted increase to `is_during_semester`,
     `month` and `temperature`.
3. **is_holiday** is constant 0 in Train and Validation, and misses 15 federal holidays.
4. **The expanding CV contains unseen month and hour levels in held-out folds.** This happens because the folds are
   chronological blocks inside about 13 months of data.
5. **Selected hyperparameters at grid edges:** Ridge α = 1000 (upper edge) and RF n_estimators = 50 (lower edge).
   Already recorded as open question 17.
6. **RF predictions depend on the order of the Train rows**, even with a fixed seed.
7. **OLS predictions are unique, but rank deficiency makes some solvers numerically unstable** (default `pinv`).
8. **Wording of Q3(c).** Phase 6 complexity curves compare Train vs CV held-out, while the assignment wording is
   "training-versus-validation". This was not recorded before the audit; it is now open question 20.
9. **The target is a count.** Already recorded as open question 19.

### 7.3 Hypotheses (not testable from this file alone)

- **H1.** The May 2016 change reflects a change in data collection or recording: sensor, logging interval, opening
  hours, or the counting method.
- **H2.** The level change reflects a real change in gym use, such as a facility, membership or policy change.
- **H3.** `is_during_semester` and `is_holiday` were derived from a calendar that differs from the real one.

The data shows the timing of the changes but not their cause. The secondary README (about 26,000 records, one year)
does not describe this file (62,184 rows, about 19 months), so it cannot settle H1–H3.
