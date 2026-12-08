# Gym Crowdedness — feature dictionary (Phase 6A)

Evidence tags: [VERIFIED] checked against other columns in every row; [OBSERVED] description of the values only; [INFERRED] plausible but not documented; [UNKNOWN] no documentation available; [PROMPT] stated in the Phase 6 prompt. No source documentation file accompanies the CSV.

| column | type | observed range | meaning | evidence | role |
|---|---|---|---|---|---|
| `number_people` | int64 | 0 – 145 | Number of people in the gym at the observation time (meaning as given in the task prompt; measurement method undocumented). TARGET. | [PROMPT] | target |
| `date` | string | 2015-08-14 17:00:11-0700 … 2017-03-18 19:22:51-0700 | Local wall-clock date-time with UTC offset (-07:00 / -08:00). Consistent with America/Los_Angeles DST rules; one DST fall-back block is out of file order (audit §5). Used for ordering/splitting only. | [VERIFIED] / [INFERRED tz] | ordering / split only |
| `timestamp` | int64 | 0 – 86399 | Seconds since local midnight of `date` (NOT Unix time). | [VERIFIED] | predictor |
| `day_of_week` | int64 | 0 – 6 | Weekday of the local date, Monday = 0 … Sunday = 6. | [VERIFIED] | predictor |
| `is_weekend` | int64 (0/1) | 0 – 1 | 1 exactly when day_of_week ∈ {5, 6}. | [VERIFIED] | predictor |
| `is_holiday` | int64 (0/1) | 0 – 1 | Holiday flag; 1 only on 2017-01-02, 2017-01-16. Definition undocumented; other federal holidays in the range are 0. | [OBSERVED]; definition [UNKNOWN] | predictor |
| `temperature` | float64 | 38.14 – 87.17 | Temperature recorded with the observation; changes about every 6 rows. Unit undocumented (°F consistent with range). | [INFERRED unit] | predictor |
| `is_start_of_semester` | int64 (0/1) | 0 – 1 | Academic-calendar flag; constant within a date; always within is_during_semester = 1. Definition undocumented (date ranges: calendar_flag_date_ranges.csv). | [OBSERVED]; definition [UNKNOWN] | predictor |
| `is_during_semester` | int64 (0/1) | 0 – 1 | Academic-calendar flag; constant within a date. Definition undocumented. | [OBSERVED]; definition [UNKNOWN] | predictor |
| `month` | int64 | 1 – 12 | Month of the local date. | [VERIFIED] | predictor |
| `hour` | int64 | 0 – 23 | Hour of the local wall-clock time; = floor(timestamp / 3600). | [VERIFIED] | predictor |

Missing values: none in any column (`missing_values.csv`).
