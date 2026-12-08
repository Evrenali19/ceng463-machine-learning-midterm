# Phase 9B — Q3 compliance follow-up (Q3(a) and Q3(c))

Both items were PARTIAL in the Phase 9 audit (`results/09_project_readiness_audit/requirements_audit.md`). This file
records what Phase 9B did. It contains no interpretation of the curves: the bias–variance explanation the PDF asks
for is student-authored.

## Q3(a) — integer count target

- **Done:** documented as a methodological qualification in `docs/q3_target_metadata.md`.
  - The target is numeric and is a count of people.
  - It has 128 distinct observed values on 0–145 and is int64.
  - It is used unchanged and is suitable for numerical regression.
  - It is discrete / count-valued, not a mathematically continuous measurement.
- **Not done (by design):** no change to the dataset, target, split, models or results. The note does not claim to
  satisfy the instructor's wording "continuous response"; that judgment remains open question 19.
- **Status after Phase 9B:** documented qualification. The final compliance judgment belongs to the student and,
  if needed, the instructor.

## Q3(c) — training-versus-validation curves

### Step A — existing figures, preserved unchanged

| Figure | Check | Result |
|---|---|---|
| `results/06_gym_regression/figures/fig_complexity_dt_depth.png/.pdf` | metric on the vertical axis | MAE (people), RMSE (people), R² (dimensionless), one panel each |
| | training and held-out CV metric on the same plot | yes: "training fold (mean)" dashed and "held-out CV fold (mean ± SD)" solid |
| | complexity on the horizontal axis | `max_depth` 1–25 and None (`min_samples_leaf = 1`, `ccp_alpha = 0`) |
| | labels, legend, units, provenance | present; the caption in `figure_captions.json` cites `complexity/complexity_curve_data.csv` and D-033 |
| | same configurations for both curves | yes: both curves come from the same `config_id` rows (5 expanding-window folds inside Train) |
| `results/06_gym_regression/figures/fig_complexity_polynomial.png/.pdf` | all of the above | yes: degree 1–4 with column counts; held-out CV mean and individual folds; log / symlog axes as captioned |

- Both files are unchanged: their SHA-256 equals the pre-Phase-9B snapshot (`final_integrity_report.md`).
- They meet the literal wording "training-versus-validation … complexity curves" only if CV held-out folds are
  read as validation data. The report should therefore describe them as **training-fold vs held-out-CV-fold**
  curves.

### Step B — supplementary Train vs Validation-partition curves (POST-HOC DESCRIPTIVE DIAGNOSTIC)

- **Archived measurements checked first.** Phase 6 evaluated the Validation partition only once per model family,
  at the selected configuration (`validation/regression_validation_metrics.csv`; the decision tree's selected
  configuration is `max_depth=8, min_samples_leaf=10`). No multi-level Validation measurements existed, so a curve
  could not be rebuilt from saved predictions.
- **Limited supplementary diagnostic run** (`python -m src.run_phase9b_q3c_diagnostic`, about 7 s):

| Condition from the Phase 9B prompt | How it was met |
|---|---|
| Train and Validation only; never read Test | Only `get_xy("train")` and `get_xy("validation")` were called. A wrapper around the partition accessor raises for "test" regardless of `allow_test` and logs every request: `partitions_requested = ["train", "validation"]`, `test_partition_read = false` (`q3c_supplementary_provenance.json`). An assertion checks that no Test `row_id` (from the frozen manifest) is among the loaded rows |
| Never modify existing models or outputs | No model is saved. The script writes only to `results/09b_final_preparation/supplementary_figures/` and refuses to overwrite its own outputs |
| Only documented families and complexity values; no new search space | The configurations come from `src/regression/complexity.py` (D-033): DecisionTreeRegressor `max_depth` 1–25 and None (tree_raw, `min_samples_leaf = 1`, `ccp_alpha = 0`, `random_state = 42`), and OLS on PolynomialFeatures degree 1–4 |
| No selection use; official RF selection unchanged | Recorded as `used_for_model_selection = false`. The frozen manifests and models are unchanged (`final_integrity_report.md`) |
| Label and timing | Figure titles start with "POST-HOC DESCRIPTIVE DIAGNOSTIC (Phase 9B)". Captions and provenance state "created after the final Test evaluation" (Phase 7B 2026-12-05, Phase 8 2026-12-06) and "not used for model selection" |
| Separate directory | `results/09b_final_preparation/supplementary_figures/` (no Phase 6 directory touched) |

**Protocol.** Each configuration is fitted once on the full Train partition (43,555 rows). It is evaluated on Train
(resubstitution) and on the Validation partition (9,325 rows), using MAE, RMSE (people) and R² (dimensionless).

**Consistency check** (`q3c_consistency_check.csv`). The archived selected Phase 6 decision tree
(`max_depth=8, min_samples_leaf=10`) was refitted the same way. Its Validation MAE is 16.881975094044734, RMSE
21.93384723921559 and R² −0.7894270368041625. All three are identical to the saved Phase 6 values (absolute
difference 0.0). This confirms that the same data access and pipeline were used.

**Outputs:**
- `fig_9b_q3c_dt_depth_train_vs_validation.png` (300 dpi) / `.pdf`: primary supplementary figure.
- `fig_9b_q3c_polynomial_train_vs_validation.png` (300 dpi) / `.pdf`: secondary. It was added because Q3(c) names
  polynomial degree as an example complexity axis and Phase 6 already has a CV version. It costs 4 fits of
  documented configurations.
- `q3c_train_vs_validation_curve_data.csv`: 30 rows (26 depth + 4 degree) with Train and Validation MAE / RMSE / R²,
  gaps, fitted depth / leaves, and model columns.
- `figure_captions.json`, `q3c_supplementary_provenance.json` (input and output hashes, environment),
  `q3c_consistency_check.csv`.

**Rendering correction (disclosed).** The first run drew the polynomial R² panel on a symlog axis, because the
Validation R² minimum was below −1. The panel was hard to read. The R² rule was changed to use symlog only below −10,
the run's outputs were deleted, and the script was re-run. The data CSV and the consistency-check CSV are
byte-identical between the two runs (SHA-256 `7e03483d…b79a` and `98705b52…4c8b`). Only the figures differ.

**Status after Phase 9B:** both kinds of curve exist:
1. the original training-fold vs held-out-CV-fold curves (Phase 6, pre-test);
2. the supplementary Train vs Validation-partition curves (Phase 9B, post-hoc, descriptive).

How to present them, and the bias–variance explanation, is the student's task. If the supplementary figure is used,
the report must state that it was created after the final Test evaluation and played no role in selection.
