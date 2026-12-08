# Q3 target metadata note — `number_people` (methodological qualification)

Added in Phase 9B (2026-12-08). This note documents the nature of the regression target. It does **not** change the
dataset, the target, the split, the models or any result. It also does **not** claim to settle how the
instructor interprets the assignment wording; that remains open question 19 in `docs/experimental_decisions.md`.

## Assignment wording (quoted from `CENG463_Fall_2026_27_TakeHome.pdf`)

- General instructions: "Question 3 requires a numerical regression target and may use a separate dataset."
- Question 3 objective: "Explain how model complexity and regularization affect the prediction of continuous outcomes."
- Q3(a): "Select a real dataset with a continuous response."

## Facts about the target (saved Phase 6 audit, `results/06_gym_regression/audit/audit_summary.json`)

| Property | Value |
|---|---|
| Column | `number_people` (Gym Crowdedness, 62,184 rows; descriptive audit over all rows before the split) |
| Meaning | number of people counted in the gym at the observation time (dataset description: counts about every 10 minutes) |
| Storage type | `int64`; every value is an integer (`all_integer_valued: true`); no negative values |
| Observed range | 0 – 145 people |
| Distinct observed values | 128 |
| Mean / median / SD | 29.07 / 28 / 22.69 people |
| Zero counts | 8,775 rows (14.11 %) |
| Unit | people (MAE and RMSE are reported in people; R² is dimensionless) |

## Qualification

- The target is **numeric** and represents a **count of people**. It is used unchanged as a numerical regression
  target: no transformation, rounding, interpolation or added noise (D-029).
- It is **discrete / count-valued**, not a mathematically continuous measurement: it takes 128 distinct integer
  values on a bounded range (0–145).
- Regression with squared-error or absolute-error losses can be applied to such a target. The models in Q3
  (Dummy, OLS, Ridge, Lasso, Decision Tree, Random Forest) predict real numbers, which may be non-integer or
  negative. They are reported unclipped and unrounded (D-032, D-050).
- Count-specific alternatives (for example Poisson or log-link models) were listed as alternatives in D-029 and were
  not used.
- **Whether this target meets the wording "continuous response" is not decided here.** It is recorded as a
  documented methodological qualification for the student to state in the report, and to confirm with the
  instructor if needed.
