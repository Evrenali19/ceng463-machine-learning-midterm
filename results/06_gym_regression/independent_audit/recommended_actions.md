# Phase 6 independent audit: recommended actions

None of these actions has been carried out. Every change marked **PROTOCOL CHANGE** needs explicit student approval
before it is implemented. It would also have to be run as a new, separately documented experiment that leaves the
frozen Phase 6 results unchanged, never uses Validation results for tuning, and never touches Test before the final
evaluation. Evidence for each item is in `audit_findings.md`.

Ranking: by how much the item affects whether the Phase 6 results are correctly reported and usable for Q3.

| # | Action | Type | Evidence (audit_findings.md) |
|---|---|---|---|
| 1 | **Report the Train→Validation level change with the measured numbers, kept separate from any explanation.** The numbers: overall 33.12 → 23.27; comparable subset (weekdays, in semester, hours 6–22) 58.41 (2015) vs 32.86; hour-balanced monthly means; the May 2016 sampling change (about 97 → 138 rows per date, hours 2–4 appear). State that no implementation error was found (sections 1, 3, 5). Label H1–H3 as hypotheses. | DOCUMENTATION ONLY | §4, §7 |
| 2 | **Explain the negative R² values arithmetically:** SSE > SST, a large share of MSE from the mean residual (linear ≈ 81%, trees ≈ 55%), and the identity R²(constant c) = −(ȳ − c)²/Var(y). Also explain why MAE and R² rank models differently. | DOCUMENTATION ONLY | §1.2–1.4 |
| 3 | **Document how the frozen linear models move their mean prediction from Train to Validation.** The exact decomposition gives +9.89 for Ridge, mostly from `is_during_semester` (+7.10), `month` (+3.33) and `temperature` (+1.72), while the observed change is −9.85. | DOCUMENTATION ONLY | §4.11 |
| 4 | **Q3(c) wording.** The complexity curves compare training-fold vs CV held-out error, not Train vs the Validation partition. Either describe them that way in the report, or (with approval) add a descriptive Train-vs-Validation curve for the already-selected families. The curve must not be used for selection. | DOCUMENTATION ONLY, or PROTOCOL ADDITION (descriptive) | §7.2 item 8; open question 20 |
| 5 | **Decide whether a separately documented, time-aware experiment is wanted.** Examples: training only on rows from 2016-05-01, a recency-weighted fit, or adding a profile or lag-free recency feature. The diagnostic baselines show that simple profile baselines built from the last Train dates reach Validation MAE 5.15 and CV MAE 12.79, but they were not part of the protocol. Any such experiment needs its design fixed and documented before running, CV-only selection, and a separate results folder. | PROTOCOL CHANGE (needs approval) | §6 |
| 6 | **is_holiday:** document that it is constant 0 in Train and Validation and does not flag 15 federal holidays. Do not recode it without approval; recoding would change the dataset definition. | DOCUMENTATION ONLY (recode = PROTOCOL CHANGE) | §2.3 |
| 7 | **Unseen category levels in the expanding CV** (months in folds 0–3, hours 2–4 in fold 2) are encoded as all-zero one-hot columns. Document this as a limitation of chronological CV on about 13 months of Train data. | DOCUMENTATION ONLY | §2.6 |
| 8 | **Grid edges** (Ridge α = 1000, RF n_estimators = 50): report them as a limitation (open question 17), or with approval run an extended CV-only search. | DOCUMENTATION ONLY, or PROTOCOL CHANGE | §7.2 item 5 |
| 9 | **RF row-order sensitivity:** state that with a fixed seed, permuting the Train rows changes individual predictions by up to 8.2 people. Validation MAE then lies in 16.85–16.94 (saved 16.91). Optionally (with approval) report a spread over several seeds or row orders as a descriptive addition. | DOCUMENTATION ONLY (multi-seed = PROTOCOL ADDITION) | §5 |
| 10 | **OLS numerical note:** the one-hot design is rank-deficient (45 of 50). The saved predictions are unique and stable with lstsq, but `numpy.linalg.pinv` with its default rcond is unstable on this design. Mention this only if solver details are discussed. | DOCUMENTATION ONLY | §2.5 |
| 11 | **Count target:** keep open question 19 (integer count used as a continuous response) for the student / instructor. | DOCUMENTATION ONLY | §7.2 item 9 |

Not recommended without a confirmed bug: replacing the chronological split, changing the frozen configurations,
re-selecting with Validation, or overwriting `results/06_gym_regression/`. The audit found no confirmed bug.
