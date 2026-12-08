"""Phase 6A: descriptive audit of the Gym Crowdedness CSV (all rows, BEFORE any split or model).

Everything here is descriptive. Nothing is removed, clipped, corrected or imputed. Tables are written to
``results/06_gym_regression/audit/``; the report states facts only (no interpretation).
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
from pandas.tseries.holiday import USFederalHolidayCalendar

from src.regression.data import (BINARY_PREDICTORS, GYM_ORIGIN, GYM_SHA256, LOCAL_TZ, PREDICTORS, RAW_COLUMNS,
                                 TARGET, time_columns)

NUMERIC_COLUMNS = [c for c in RAW_COLUMNS if c != "date"]
HIGH_CORR = 0.7


# ----------------------------------------------------------------------------- basic profile
def column_profile(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for c in df.columns:
        s = df[c]
        rec = {"column": c, "dtype": str(s.dtype), "n_missing": int(s.isna().sum()), "n_unique": int(s.nunique())}
        if pd.api.types.is_numeric_dtype(s):
            rec.update(min=s.min(), max=s.max(), mean=s.mean(), median=s.median(), sd=s.std(ddof=1),
                       all_integer_valued=bool(np.all(np.mod(s, 1) == 0)))
            if s.nunique() <= 24:
                rec["observed_values"] = " ".join(str(v) for v in sorted(s.unique()))
        else:
            rec.update(example_first=s.iloc[0], example_last=s.iloc[-1])
        rows.append(rec)
    return pd.DataFrame(rows)


def target_summary(y: pd.Series) -> dict:
    q = y.quantile([0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99, 0.999])
    return {
        "column": TARGET, "n": int(y.size), "dtype": str(y.dtype),
        "all_integer_valued": bool(np.all(np.mod(y, 1) == 0)), "n_distinct_values": int(y.nunique()),
        "min": float(y.min()), "max": float(y.max()), "mean": float(y.mean()), "median": float(y.median()),
        "sd": float(y.std(ddof=1)), "skewness": float(y.skew()),
        "quantiles": {f"q{int(k * 1000) / 10:g}": float(v) for k, v in q.items()},
        "n_zero": int((y == 0).sum()), "pct_zero": float((y == 0).mean() * 100),
        "n_negative": int((y < 0).sum()),
    }


def missing_values(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for c in df.columns:
        s = df[c]
        empty = int((s.astype(str).str.strip() == "").sum()) if s.dtype == object or str(s.dtype) == "str" else 0
        rows.append({"column": c, "n_nan": int(s.isna().sum()), "n_empty_string": empty,
                     "pct_missing": float(s.isna().mean() * 100)})
    return pd.DataFrame(rows)


def duplicate_summary(df: pd.DataFrame, t: pd.DataFrame) -> pd.DataFrame:
    pred_dup = df.duplicated(subset=PREDICTORS, keep=False)
    conflicting = df[pred_dup].groupby(PREDICTORS)[TARGET].nunique().gt(1).sum()
    rows = [
        ("exact duplicate rows (all 11 columns, beyond first)", int(df.duplicated().sum())),
        ("duplicate 'date' strings (beyond first)", int(df["date"].duplicated().sum())),
        ("duplicate observation instants in UTC (beyond first)", int(t.obs_time_utc.duplicated().sum())),
        ("duplicate local wall-clock times (beyond first)", int(t.local_wallclock.duplicated().sum())),
        ("rows whose 9-predictor vector occurs more than once", int(pred_dup.sum())),
        ("repeated 9-predictor vectors with more than one target value", int(conflicting)),
    ]
    return pd.DataFrame(rows, columns=["check", "count"])


# ----------------------------------------------------------------------------- time consistency
def _expected_offsets(wall: pd.Series) -> pd.DataFrame:
    """Valid America/Los_Angeles UTC offset(s) for each local wall-clock time."""
    amb = wall.dt.tz_localize(LOCAL_TZ, ambiguous="NaT", nonexistent="NaT")
    dst = wall.dt.tz_localize(LOCAL_TZ, ambiguous=np.ones(len(wall), dtype=bool), nonexistent="NaT")
    std = wall.dt.tz_localize(LOCAL_TZ, ambiguous=np.zeros(len(wall), dtype=bool), nonexistent="NaT")
    fmt = lambda s: s.dt.strftime("%z").str.replace(r"(\d\d)(\d\d)$", r"\1:\2", regex=True)  # noqa: E731
    return pd.DataFrame({"ambiguous": amb.isna() & dst.notna(), "nonexistent": dst.isna(),
                         "offset_dst": fmt(dst), "offset_std": fmt(std)}, index=wall.index)


def time_consistency(df: pd.DataFrame, t: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    wall = t.local_wallclock
    secs = wall.dt.hour * 3600 + wall.dt.minute * 60 + wall.dt.second
    exp = _expected_offsets(wall)
    offset_valid = (t.utc_offset == exp.offset_dst) | (t.utc_offset == exp.offset_std)
    utc_dec = t.obs_time_utc.diff().dt.total_seconds() < 0
    checks = [
        ("timestamp == seconds since local midnight of 'date'", (secs != df.timestamp).sum()),
        ("hour == hour of local wall-clock time", (wall.dt.hour != df.hour).sum()),
        ("month == month of local wall-clock time", (wall.dt.month != df.month).sum()),
        ("day_of_week == weekday of local date (Monday = 0)", (wall.dt.day_of_week != df.day_of_week).sum()),
        ("is_weekend == (day_of_week in {5, 6})", (df.day_of_week.isin([5, 6]).astype(int) != df.is_weekend).sum()),
        ("UTC offset is a valid America/Los_Angeles offset for the wall-clock time", (~offset_valid).sum()),
        ("wall-clock time falls in a DST-ambiguous hour (fall back)", exp.ambiguous.sum()),
        ("wall-clock time does not exist (spring forward gap)", exp.nonexistent.sum()),
        ("file order: UTC time decreases w.r.t. the previous row", utc_dec.sum()),
        ("is_start_of_semester = 1 while is_during_semester = 0", ((df.is_start_of_semester == 1) & (df.is_during_semester == 0)).sum()),
    ]
    for c in ["is_holiday", "is_start_of_semester", "is_during_semester", "is_weekend", "day_of_week", "month"]:
        n_days = (df.groupby(t.local_date)[c].nunique() > 1).sum()
        checks.append((f"'{c}' not constant within a local date (number of dates)", n_days))
    checks_df = pd.DataFrame([(c, int(n)) for c, n in checks], columns=["check", "n_violations_or_rows"])
    checks_df["n_rows_checked"] = len(df)
    # rows around every UTC decrease (file-order inconsistency) and all DST-ambiguous rows
    idx = set(np.flatnonzero(exp.ambiguous.to_numpy()))
    for i in np.flatnonzero(utc_dec.to_numpy()):
        idx.update(range(max(0, i - 7), min(len(df), i + 7)))
    sel = sorted(idx)
    dst = pd.DataFrame({"row_id": df.index[sel], "date": df["date"].iloc[sel].to_numpy(),
                        "timestamp": df.timestamp.iloc[sel].to_numpy(), TARGET: df[TARGET].iloc[sel].to_numpy(),
                        "utc": t.obs_time_utc.iloc[sel].dt.strftime("%Y-%m-%d %H:%M:%S").to_numpy(),
                        "dst_ambiguous_hour": exp.ambiguous.iloc[sel].to_numpy(),
                        "utc_decreases_vs_previous_row": utc_dec.iloc[sel].to_numpy()})
    return checks_df, dst


# ----------------------------------------------------------------------------- sampling / coverage
def sampling_intervals(t: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    s = t.sort_values(["obs_time_utc"]).obs_time_utc
    gap = s.diff().dt.total_seconds().div(60).iloc[1:]
    bins = [0, 9, 11, 19, 21, 60, 180, 1440, np.inf]
    labels = ["< 9 min", "9-11 min", "11-19 min", "19-21 min", "21-60 min", "1-3 h", "3-24 h", "> 24 h"]
    dist = pd.cut(gap, bins=bins, labels=labels, right=False).value_counts().reindex(labels).rename_axis("interval")
    dist = dist.reset_index(name="n_intervals")
    dist["pct"] = dist.n_intervals / dist.n_intervals.sum() * 100
    loc = s.dt.tz_convert(LOCAL_TZ)
    big = pd.DataFrame({"gap_start_local": loc.shift().iloc[1:].dt.strftime("%Y-%m-%d %H:%M:%S%z").to_numpy(),
                        "gap_end_local": loc.iloc[1:].dt.strftime("%Y-%m-%d %H:%M:%S%z").to_numpy(),
                        "gap_hours": gap.to_numpy() / 60})
    big = big[big.gap_hours > 3].sort_values("gap_hours", ascending=False).reset_index(drop=True)
    stats = {f"q{int(k * 100)}": float(v) for k, v in gap.quantile([0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99]).items()}
    stats.update(n_intervals=int(gap.size), mean_min=float(gap.mean()), min_min=float(gap.min()),
                 max_min=float(gap.max()), n_gaps_over_1h=int((gap > 60).sum()), n_gaps_over_3h=int((gap > 180).sum()),
                 n_gaps_over_1day=int((gap > 1440).sum()))
    return dist, big, stats


def daily_coverage(df: pd.DataFrame, t: pd.DataFrame) -> pd.DataFrame:
    g = df.assign(local_date=t.local_date, wall=t.local_wallclock).groupby("local_date")
    out = pd.DataFrame({"n_rows": g.size(), "first_obs": g.wall.min().dt.strftime("%H:%M:%S"),
                        "last_obs": g.wall.max().dt.strftime("%H:%M:%S"), "n_distinct_hours": g.hour.nunique(),
                        "n_rows_hours_2_to_4": g.hour.agg(lambda h: int(h.between(2, 4).sum())),
                        "is_during_semester": g.is_during_semester.first(), "is_holiday": g.is_holiday.first(),
                        "day_of_week": g.day_of_week.first()})
    return out.reset_index()


def monthly_coverage(df: pd.DataFrame, t: pd.DataFrame) -> pd.DataFrame:
    ym = t.local_date.str[:7]
    g = df.assign(ym=ym, local_date=t.local_date).groupby("ym")
    out = pd.DataFrame({"n_rows": g.size(), "n_days_with_data": g.local_date.nunique(),
                        "n_rows_hours_2_to_4": g.hour.agg(lambda h: int(h.between(2, 4).sum()))})
    days_in_month = pd.PeriodIndex(out.index, freq="M").days_in_month
    out["n_calendar_days"] = days_in_month
    return out.reset_index().rename(columns={"ym": "month"})


def flag_date_ranges(df: pd.DataFrame, t: pd.DataFrame) -> pd.DataFrame:
    """Contiguous runs (over dates with data) of each binary calendar flag = 1."""
    day = df.assign(local_date=t.local_date).groupby("local_date")[BINARY_PREDICTORS].first().sort_index()
    rows = []
    for c in ["is_holiday", "is_start_of_semester", "is_during_semester"]:
        v = day[c].to_numpy()
        dates = day.index.to_numpy()
        start = None
        for i, x in enumerate(v):
            if x == 1 and start is None:
                start = i
            if (x == 0 or i == len(v) - 1) and start is not None:
                end = i if x == 1 else i - 1
                rows.append({"flag": c, "first_date": dates[start], "last_date": dates[end],
                             "n_dates_with_data": end - start + 1})
                start = None
    return pd.DataFrame(rows)


def federal_holiday_check(df: pd.DataFrame, t: pd.DataFrame) -> pd.DataFrame:
    """US federal holidays (pandas USFederalHolidayCalendar, observed dates) in the data range vs is_holiday."""
    day = df.assign(local_date=t.local_date).groupby("local_date").is_holiday.first()
    hol = USFederalHolidayCalendar().holidays(start=day.index.min(), end=day.index.max(), return_name=True)
    rows = [{"date": d.strftime("%Y-%m-%d"), "federal_holiday": name,
             "date_has_data": d.strftime("%Y-%m-%d") in day.index,
             "is_holiday_flag": (int(day[d.strftime("%Y-%m-%d")]) if d.strftime("%Y-%m-%d") in day.index else None)}
            for d, name in hol.items()]
    flagged = set(day[day == 1].index)
    for d in sorted(flagged - {r["date"] for r in rows}):
        rows.append({"date": d, "federal_holiday": "(not a federal holiday)", "date_has_data": True, "is_holiday_flag": 1})
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------- dependence / outliers
def correlations(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    cols = [TARGET] + PREDICTORS
    pear = df[cols].corr(method="pearson")
    spear = df[cols].corr(method="spearman")
    pairs = []
    for i, a in enumerate(PREDICTORS):
        for b in PREDICTORS[i + 1:]:
            pairs.append({"feature_a": a, "feature_b": b, "pearson_r": pear.loc[a, b], "spearman_rho": spear.loc[a, b],
                          "abs_pearson_ge_0.7": abs(pear.loc[a, b]) >= HIGH_CORR})
    pairs = pd.DataFrame(pairs).sort_values("pearson_r", key=np.abs, ascending=False).reset_index(drop=True)
    return pear, spear, pairs


def deterministic_dependencies(df: pd.DataFrame) -> pd.DataFrame:
    rows = [
        ("hour", "timestamp", "hour == floor(timestamp / 3600)", int((df.timestamp // 3600 != df.hour).sum())),
        ("is_weekend", "day_of_week", "is_weekend == 1 exactly when day_of_week in {5, 6}",
         int((df.day_of_week.isin([5, 6]).astype(int) != df.is_weekend).sum())),
        ("is_start_of_semester", "is_during_semester", "is_start_of_semester = 1 implies is_during_semester = 1",
         int(((df.is_start_of_semester == 1) & (df.is_during_semester == 0)).sum())),
    ]
    return pd.DataFrame(rows, columns=["feature", "determined_by", "relation", "n_rows_violating"])


def outlier_summary(df: pd.DataFrame, t: pd.DataFrame, daily: pd.DataFrame) -> pd.DataFrame:
    y = df[TARGET]
    q1, q3 = y.quantile([0.25, 0.75])
    iqr = q3 - q1
    med_h = y.groupby(df.hour).transform("median")
    mad_h = (y - med_h).abs().groupby(df.hour).transform("median")
    robust_z = (y - med_h) / (1.4826 * mad_h.replace(0, np.nan))
    tq1, tq3 = df.temperature.quantile([0.25, 0.75])
    tiqr = tq3 - tq1
    rows = [
        (TARGET, f"> Q3 + 1.5 IQR (= {q3 + 1.5 * iqr:g}) over all rows", int((y > q3 + 1.5 * iqr).sum())),
        (TARGET, f"> Q3 + 3 IQR (= {q3 + 3 * iqr:g}) over all rows", int((y > q3 + 3 * iqr).sum())),
        (TARGET, "|robust z| > 3.5 within the same hour (median / MAD per hour; hours with MAD 0 skipped)",
         int((robust_z.abs() > 3.5).sum())),
        (TARGET, "== 0 between 08:00 and 21:59 local time", int(((y == 0) & df.hour.between(8, 21)).sum())),
        (TARGET, "== 0 (all hours)", int((y == 0).sum())),
        ("temperature", f"outside [Q1 - 1.5 IQR, Q3 + 1.5 IQR] = [{tq1 - 1.5 * tiqr:.2f}, {tq3 + 1.5 * tiqr:.2f}]",
         int(((df.temperature < tq1 - 1.5 * tiqr) | (df.temperature > tq3 + 1.5 * tiqr)).sum())),
        ("local dates", "dates with fewer than 20 rows", int((daily.n_rows < 20).sum())),
    ]
    return pd.DataFrame(rows, columns=["column", "rule", "n_rows"])


def temperature_updates(df: pd.DataFrame, t: pd.DataFrame) -> dict:
    o = df.assign(t=t.obs_time_utc).sort_values("t")
    change = o.temperature.diff().fillna(1) != 0
    run = change.cumsum()
    return {"n_value_changes_in_time_order": int(change.sum() - 1), "n_rows": int(len(o)),
            "median_rows_per_constant_run": float(o.groupby(run).size().median()),
            "median_distinct_values_per_local_date": float(o.groupby(t.local_date).temperature.nunique().median()),
            "n_distinct_values": int(o.temperature.nunique()), "min": float(o.temperature.min()), "max": float(o.temperature.max())}


def autocorrelation(df: pd.DataFrame, t: pd.DataFrame) -> pd.DataFrame:
    """Day-level dependence: daily mean occupancy (08:00-22:59) minus the mean of its weekday, autocorrelation by lag."""
    o = df.assign(t=t.obs_time_utc, local_date=pd.to_datetime(t.local_date)).sort_values("t")
    d = o[o.hour.between(8, 22)].groupby("local_date")[TARGET].mean().asfreq("D")
    dev = d - d.groupby(d.index.day_of_week).transform("mean")
    rows = [{"series": "daily mean 08-22h minus weekday mean (calendar-day lags, missing days skipped pairwise)",
             "lag": f"{k} day(s)", "autocorrelation": float(dev.autocorr(k))} for k in (1, 2, 3, 7, 14, 28)]
    rows.append({"series": "consecutive observations in time order", "lag": "1 observation",
                 "autocorrelation": float(o[TARGET].autocorr(1))})
    return pd.DataFrame(rows)


def leakage_risk_table() -> pd.DataFrame:
    rows = [
        ("number_people", "target", "-", "target; never a predictor; no lagged / rolling / future occupancy features are built"),
        ("date", "absolute observation time", "yes", "used ONLY to order and split (local date); not a predictor (identifier-like; "
         "an absolute-time trend would extrapolate beyond the training period)"),
        ("timestamp", "seconds since local midnight", "yes", "predictor (time of day)"),
        ("hour", "local hour", "yes", "predictor; deterministic function of timestamp"),
        ("day_of_week", "weekday (Monday = 0)", "yes", "predictor"),
        ("is_weekend", "weekend flag", "yes", "predictor; deterministic function of day_of_week"),
        ("month", "calendar month", "yes", "predictor"),
        ("is_holiday", "holiday flag", "yes, if derived from a calendar", "predictor; only 2 dates flagged (see federal_holiday_check.csv)"),
        ("is_start_of_semester", "academic calendar flag", "yes, if derived from the academic calendar", "predictor; meaning undocumented"),
        ("is_during_semester", "academic calendar flag", "yes, if derived from the academic calendar", "predictor; meaning undocumented"),
        ("temperature", "temperature recorded with the observation", "only as a contemporaneous measurement (or a forecast)",
         "predictor for the defined task (estimate occupancy at time t from information recorded at t); for "
         "forecasting ahead it would have to be replaced by a forecast"),
    ]
    return pd.DataFrame(rows, columns=["column", "meaning", "available_at_prediction_time", "risk_and_handling"])


# ----------------------------------------------------------------------------- main entry
def run_audit(df: pd.DataFrame, out_dir) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    t = time_columns(df)
    prof = column_profile(df)
    tsum = target_summary(df[TARGET])
    miss = missing_values(df)
    dup = duplicate_summary(df, t)
    checks, dst = time_consistency(df, t)
    dist, big, gstats = sampling_intervals(t)
    daily = daily_coverage(df, t)
    monthly = monthly_coverage(df, t)
    flags = flag_date_ranges(df, t)
    fed = federal_holiday_check(df, t)
    pear, spear, pairs = correlations(df)
    deps = deterministic_dependencies(df)
    outl = outlier_summary(df, t, daily)
    temp = temperature_updates(df, t)
    acf = autocorrelation(df, t)
    leak = leakage_risk_table()
    by_hour = df.groupby("hour")[TARGET].describe().reset_index()
    by_hour["n_zero"] = df.groupby("hour")[TARGET].apply(lambda s: int((s == 0).sum())).to_numpy()
    files = {
        "column_profile.csv": prof, "missing_values.csv": miss, "duplicate_summary.csv": dup,
        "temporal_consistency_checks.csv": checks, "dst_and_order_anomalies.csv": dst,
        "sampling_interval_distribution.csv": dist, "large_sampling_gaps.csv": big, "daily_coverage.csv": daily,
        "monthly_coverage.csv": monthly, "calendar_flag_date_ranges.csv": flags, "federal_holiday_check.csv": fed,
        "correlation_matrix_pearson.csv": pear.reset_index(names="column"),
        "correlation_matrix_spearman.csv": spear.reset_index(names="column"),
        "predictor_correlation_pairs.csv": pairs, "deterministic_dependencies.csv": deps,
        "outlier_summary.csv": outl, "autocorrelation.csv": acf, "leakage_risk_summary.csv": leak,
        "target_by_hour.csv": by_hour,
    }
    for name, frame in files.items():
        frame.to_csv(out_dir / name, index=False)
    times = t.obs_time_utc
    loc = times.dt.tz_convert(LOCAL_TZ)
    first_night = daily[daily.n_rows_hours_2_to_4 > 0].local_date.min()
    summary = {
        "source": {**GYM_ORIGIN, "sha256": GYM_SHA256},
        "shape": {"rows": int(len(df)), "columns": int(df.shape[1]), "predictors_defined": PREDICTORS},
        "target": tsum,
        "missing_cells_total": int(miss.n_nan.sum()),
        "duplicates": dict(zip(dup.check, dup["count"].astype(int))),
        "time_range": {"first_local": loc.min().strftime("%Y-%m-%d %H:%M:%S%z"),
                       "last_local": loc.max().strftime("%Y-%m-%d %H:%M:%S%z"),
                       "first_utc": times.min().strftime("%Y-%m-%d %H:%M:%SZ"),
                       "last_utc": times.max().strftime("%Y-%m-%d %H:%M:%SZ"),
                       "n_local_dates_with_data": int(t.local_date.nunique()),
                       "utc_offsets": t.utc_offset.value_counts().to_dict(), "timezone_inferred": LOCAL_TZ,
                       "file_sorted_by_time": bool(times.is_monotonic_increasing),
                       "first_local_date_with_rows_in_hours_2_to_4": first_night},
        "sampling_intervals_minutes": gstats,
        "temperature_updates": temp,
        "time_consistency_checks": dict(zip(checks.check, checks.n_violations_or_rows.astype(int))),
        "high_correlation_predictor_pairs": pairs[pairs["abs_pearson_ge_0.7"]][["feature_a", "feature_b", "pearson_r"]]
        .to_dict(orient="records"),
        "is_holiday_flagged_dates": sorted(daily[daily.is_holiday == 1].local_date.tolist()),
        "federal_holidays_with_data_not_flagged": int(((fed.date_has_data) & (fed.is_holiday_flag == 0)).sum()),
        "outliers": dict(zip(outl.rule, outl.n_rows.astype(int))),
        "autocorrelation": dict(zip(acf.lag, acf.autocorrelation.round(4))),
    }
    (out_dir / "audit_summary.json").write_text(json.dumps(summary, indent=2, default=str) + "\n", encoding="utf-8")
    (out_dir / "dataset_audit.md").write_text(audit_report(summary, files), encoding="utf-8")
    (out_dir / "feature_dictionary.md").write_text(feature_dictionary(prof, summary, flags), encoding="utf-8")
    return {"summary": summary, "tables": files, "time": t}


def _md(df: pd.DataFrame, fmt="{:.4f}") -> str:
    cols = list(df.columns)
    out = ["| " + " | ".join(map(str, cols)) + " |", "|" + "---|" * len(cols)]
    for r in df.astype(object).itertuples(index=False):
        out.append("| " + " | ".join("" if (isinstance(x, float) and np.isnan(x)) else
                                     (fmt.format(x) if isinstance(x, float) else str(x)) for x in r) + " |")
    return "\n".join(out)


def audit_report(s: dict, f: dict) -> str:
    tg, tr, gi = s["target"], s["time_range"], s["sampling_intervals_minutes"]
    lines = [
        "# Gym Crowdedness — dataset audit (Phase 6A, factual)",
        "",
        "Generated by `python -m src.run_phase6`. All rows, before any split or model. Descriptive only: nothing was "
        "removed, corrected, clipped or imputed. No interpretation.",
        "",
        "## 1. Source",
        "",
        f"- File: `{s['source']['project_path']}`, SHA-256 `{s['source']['sha256']}`.",
        f"- {s['source']['note']}",
        "",
        "## 2. Shape and columns",
        "",
        f"- {s['shape']['rows']:,} rows x {s['shape']['columns']} columns; {s['missing_cells_total']} missing cells.",
        "",
        _md(f["column_profile.csv"].drop(columns=[c for c in ("example_first", "example_last") if c in f["column_profile.csv"]])),
        "",
        "## 3. Target `number_people`",
        "",
        f"- Integer-valued: {tg['all_integer_valued']} ({tg['n_distinct_values']} distinct values); min {tg['min']:g}, "
        f"max {tg['max']:g}, mean {tg['mean']:.4f}, median {tg['median']:g}, SD {tg['sd']:.4f}, skewness {tg['skewness']:.4f}.",
        f"- Zeros: {tg['n_zero']:,} rows ({tg['pct_zero']:.2f}%); negative values: {tg['n_negative']}.",
        "- Quantiles: " + ", ".join(f"{k} = {v:g}" for k, v in tg["quantiles"].items()) + ".",
        "- **Assignment wording:** Question 3 asks for a continuous response. `number_people` is a non-negative "
        "integer count. It is used unchanged as a numerical regression target (no transformation, interpolation or "
        "noise); this is recorded as a possible assignment-compliance limitation (D-029).",
        "",
        "## 4. Duplicates",
        "",
        _md(f["duplicate_summary.csv"]),
        "",
        "## 5. Time columns and consistency",
        "",
        f"- Local time range: {tr['first_local']} to {tr['last_local']} ({tr['first_utc']} to {tr['last_utc']}); "
        f"{tr['n_local_dates_with_data']} local dates with data. UTC offsets in `date`: {tr['utc_offsets']}; "
        f"consistent with {tr['timezone_inferred']} (checked below).",
        "- `timestamp` is NOT a Unix timestamp: it equals the seconds since local midnight of `date` in every row.",
        f"- File sorted by observation time: {tr['file_sorted_by_time']}.",
        "",
        _md(f["temporal_consistency_checks.csv"]),
        "",
        "Rows around the single file-order decrease and all rows in DST-ambiguous hours: `dst_and_order_anomalies.csv`.",
        "",
        "## 6. Sampling intervals and coverage",
        "",
        f"- Intervals between consecutive observations (time order): median {gi['q50']:.2f} min, 5th percentile "
        f"{gi['q5']:.2f}, 95th percentile {gi['q95']:.2f}, max {gi['max_min'] / 1440:.2f} days; gaps > 1 h: "
        f"{gi['n_gaps_over_1h']}, > 3 h: {gi['n_gaps_over_3h']}, > 1 day: {gi['n_gaps_over_1day']}.",
        f"- First local date with rows in hours 02-04: {tr['first_local_date_with_rows_in_hours_2_to_4']}.",
        "",
        _md(f["sampling_interval_distribution.csv"], "{:.2f}"),
        "",
        "Gaps longer than 3 h (top 15; all in `large_sampling_gaps.csv`):",
        "",
        _md(f["large_sampling_gaps.csv"].head(15), "{:.2f}"),
        "",
        "Rows per month:",
        "",
        _md(f["monthly_coverage.csv"]),
        "",
        "## 7. Calendar flags",
        "",
        _md(f["calendar_flag_date_ranges.csv"]),
        "",
        f"- `is_holiday` = 1 on: {', '.join(s['is_holiday_flagged_dates'])}. US federal holidays (pandas "
        f"USFederalHolidayCalendar, observed dates) with data but `is_holiday` = 0: "
        f"{s['federal_holidays_with_data_not_flagged']} (`federal_holiday_check.csv`).",
        f"- Temperature: {s['temperature_updates']['n_distinct_values']} distinct values in "
        f"[{s['temperature_updates']['min']}, {s['temperature_updates']['max']}]; the value changes "
        f"{s['temperature_updates']['n_value_changes_in_time_order']:,} times in time order (median "
        f"{s['temperature_updates']['median_rows_per_constant_run']:g} consecutive rows per value). Unit not documented "
        "(the range is consistent with degrees Fahrenheit: INFERRED).",
        "",
        "## 8. Correlations and dependent predictors (all rows, descriptive)",
        "",
        _md(f["predictor_correlation_pairs.csv"].head(10)),
        "",
        _md(f["deterministic_dependencies.csv"]),
        "",
        "Full matrices: `correlation_matrix_pearson.csv`, `correlation_matrix_spearman.csv`.",
        "",
        "## 9. Possible outliers / suspicious values (flagged, NOT removed)",
        "",
        _md(f["outlier_summary.csv"]),
        "",
        "## 10. Temporal dependence",
        "",
        _md(f["autocorrelation.csv"]),
        "",
        "## 11. Leakage and availability at prediction time",
        "",
        _md(f["leakage_risk_summary.csv"]),
        "",
    ]
    return "\n".join(lines)


def feature_dictionary(prof: pd.DataFrame, s: dict, flags: pd.DataFrame) -> str:
    p = prof.set_index("column")
    rng = lambda c: f"{p.loc[c, 'min']:g} – {p.loc[c, 'max']:g}"  # noqa: E731
    entries = [
        ("number_people", "int64", rng("number_people"), "Number of people in the gym at the observation time "
         "(meaning as given in the task prompt; measurement method undocumented). TARGET.", "[PROMPT]"),
        ("date", "string", f"{s['time_range']['first_local']} … {s['time_range']['last_local']}",
         "Local wall-clock date-time with UTC offset (-07:00 / -08:00). Consistent with America/Los_Angeles DST rules; "
         "one DST fall-back block is out of file order (audit §5). Used for ordering/splitting only.", "[VERIFIED] / [INFERRED tz]"),
        ("timestamp", "int64", rng("timestamp"), "Seconds since local midnight of `date` (NOT Unix time).", "[VERIFIED]"),
        ("day_of_week", "int64", rng("day_of_week"), "Weekday of the local date, Monday = 0 … Sunday = 6.", "[VERIFIED]"),
        ("is_weekend", "int64 (0/1)", rng("is_weekend"), "1 exactly when day_of_week ∈ {5, 6}.", "[VERIFIED]"),
        ("is_holiday", "int64 (0/1)", rng("is_holiday"), f"Holiday flag; 1 only on {', '.join(s['is_holiday_flagged_dates'])}. "
         "Definition undocumented; other federal holidays in the range are 0.", "[OBSERVED]; definition [UNKNOWN]"),
        ("temperature", "float64", rng("temperature"), "Temperature recorded with the observation; changes about every "
         f"{s['temperature_updates']['median_rows_per_constant_run']:g} rows. Unit undocumented (°F consistent with range).",
         "[INFERRED unit]"),
        ("is_start_of_semester", "int64 (0/1)", rng("is_start_of_semester"), "Academic-calendar flag; constant within a "
         "date; always within is_during_semester = 1. Definition undocumented (date ranges: calendar_flag_date_ranges.csv).",
         "[OBSERVED]; definition [UNKNOWN]"),
        ("is_during_semester", "int64 (0/1)", rng("is_during_semester"), "Academic-calendar flag; constant within a date. "
         "Definition undocumented.", "[OBSERVED]; definition [UNKNOWN]"),
        ("month", "int64", rng("month"), "Month of the local date.", "[VERIFIED]"),
        ("hour", "int64", rng("hour"), "Hour of the local wall-clock time; = floor(timestamp / 3600).", "[VERIFIED]"),
    ]
    lines = ["# Gym Crowdedness — feature dictionary (Phase 6A)", "",
             "Evidence tags: [VERIFIED] checked against other columns in every row; [OBSERVED] description of the values "
             "only; [INFERRED] plausible but not documented; [UNKNOWN] no documentation available; [PROMPT] stated in "
             "the Phase 6 prompt. No source documentation file accompanies the CSV.", "",
             "| column | type | observed range | meaning | evidence | role |", "|---|---|---|---|---|---|"]
    for c, typ, r, meaning, ev in entries:
        role = "target" if c == TARGET else ("ordering / split only" if c == "date" else "predictor")
        lines.append(f"| `{c}` | {typ} | {r} | {meaning} | {ev} | {role} |")
    lines += ["", "Missing values: none in any column (`missing_values.csv`).", ""]
    return "\n".join(lines)
