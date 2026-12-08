"""Phase 8 post-hoc analysis (plan fixed in D-050 before test access).

Pure computations on SAVED outputs: the one-time test predictions / rows (``final_test/evaluation``), the saved Phase 6
tables and validation predictions, and the TRAIN / VALIDATION rows. No model is loaded, nothing is predicted.
Every table produced here contains measurements only; residual = actual - predicted (people).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.regression.final_test import final_metrics
from src.regression.models import FAMILIES, FAMILY_NAMES

N_BOOT = 10_000
SEED = 42
ACTUAL_BINS = [(-0.5, 0.5, "0"), (0.5, 10.5, "1-10"), (10.5, 25.5, "11-25"), (25.5, 50.5, "26-50"),
               (50.5, 75.5, "51-75"), (75.5, np.inf, ">75")]
DOW = {0: "Mon", 1: "Tue", 2: "Wed", 3: "Thu", 4: "Fri", 5: "Sat", 6: "Sun"}
COMPARABLE_HOURS = list(range(6, 23))  # as in the independent audit (D-038)
PARTS = ("train", "validation", "test")


# --------------------------------------------------------------------------- comparison tables
def unified_table(comp: pd.DataFrame, test: pd.DataFrame, ranking: list[dict], selected: str) -> pd.DataFrame:
    c, t = comp.set_index("family"), test.set_index("family")
    rk = {r["family"]: r["selection_rank"] for r in ranking}
    rows = []
    for f in FAMILIES:
        rows.append({
            "family": f, "model": FAMILY_NAMES[f], "official_pretest_selected": f == selected,
            "selection_rank_by_cv_mae": rk[f], "config_id": c.loc[f, "config_id"],
            "cv_mae": c.loc[f, "cv_mae_mean"], "cv_mae_sd": c.loc[f, "cv_mae_sd"],
            "cv_rmse": c.loc[f, "cv_rmse_mean"], "cv_rmse_sd": c.loc[f, "cv_rmse_sd"],
            "cv_r2": c.loc[f, "cv_r2_mean"], "cv_r2_sd": c.loc[f, "cv_r2_sd"],
            "val_mae": c.loc[f, "val_mae"], "val_rmse": c.loc[f, "val_rmse"], "val_r2": c.loc[f, "val_r2"],
            "test_mae": t.loc[f, "mae"], "test_rmse": t.loc[f, "rmse"], "test_r2": t.loc[f, "r2"],
            "test_mean_error": t.loc[f, "mean_error_actual_minus_predicted"],
            "test_median_absolute_error": t.loc[f, "median_absolute_error"],
            "test_pct_within_5": t.loc[f, "pct_within_5_people"], "test_pct_within_10": t.loc[f, "pct_within_10_people"],
            "test_n_negative_predictions": int(t.loc[f, "n_negative_predictions"]),
            "test_min_prediction": t.loc[f, "min_prediction"],
            "val_minus_cv_mae": c.loc[f, "val_mae"] - c.loc[f, "cv_mae_mean"],
            "test_minus_val_mae": t.loc[f, "mae"] - c.loc[f, "val_mae"],
            "test_minus_cv_mae": t.loc[f, "mae"] - c.loc[f, "cv_mae_mean"]})
    df = pd.DataFrame(rows)
    # descriptive only; the selection was frozen before test access and is not changed
    df["test_rank_by_mae_DESCRIPTIVE"] = df.test_mae.rank(method="min").astype(int)
    df["validation_rank_by_mae_DESCRIPTIVE"] = df.val_mae.rank(method="min").astype(int)
    return df


def r2_decomposition(preds: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """preds: partition -> predictions (family, y_true, y_pred). MSE = bias^2 + residual variance; R2 = 1 - SSE/SST."""
    rows = []
    for part, p in preds.items():
        for f in FAMILIES:
            g = p[p.family == f]
            m = final_metrics(g.y_true, g.y_pred)
            y = g.y_true.to_numpy(float)
            rows.append({"partition": part, "family": f, "model": FAMILY_NAMES[f], "n": m["n"], "r2": m["r2"],
                         "sse": m["sse"], "sst": m["sst"], "sse_over_sst": m["sse"] / m["sst"], "mse": m["mse"],
                         "mean_error": m["mean_error_actual_minus_predicted"], "bias_squared": m["bias_squared"],
                         "residual_variance": m["residual_variance"], "bias_share_of_mse": m["bias_share_of_mse"],
                         "target_mean": float(y.mean()), "target_variance": float(y.var()),
                         "r2_if_mean_error_removed": 1 - m["residual_variance"] / float(y.var())})
    return pd.DataFrame(rows)


def date_block_bootstrap(pred: pd.DataFrame, selected: str, n_boot: int = N_BOOT, seed: int = SEED):
    """Descriptive percentile intervals; unit = local date (same resampled dates for every model)."""
    dates = np.sort(pred.local_date.unique())
    rng = np.random.default_rng(seed)
    W = np.zeros((n_boot, len(dates)))
    draws = rng.integers(0, len(dates), size=(n_boot, len(dates)))
    np.add.at(W, (np.repeat(np.arange(n_boot), len(dates)), draws.ravel()), 1)
    sums, n = {}, None
    for f in FAMILIES:
        g = pred[pred.family == f].groupby("local_date").abs_residual.agg(["sum", "size"]).reindex(dates)
        sums[f] = g["sum"].to_numpy()
        n = g["size"].to_numpy()
    den = W @ n
    mae = {f: (W @ sums[f]) / den for f in FAMILIES}
    point = {f: sums[f].sum() / n.sum() for f in FAMILIES}
    per = pd.DataFrame([{"family": f, "model": FAMILY_NAMES[f], "test_mae": point[f],
                         "ci_2.5": np.percentile(mae[f], 2.5), "ci_97.5": np.percentile(mae[f], 97.5),
                         "n_dates": len(dates), "n_resamples": n_boot, "seed": seed} for f in FAMILIES])
    diff = pd.DataFrame([{"comparison": f"{FAMILY_NAMES[selected]} - {FAMILY_NAMES[f]}",
                          "mae_difference": point[selected] - point[f],
                          "ci_2.5": np.percentile(mae[selected] - mae[f], 2.5),
                          "ci_97.5": np.percentile(mae[selected] - mae[f], 97.5),
                          "share_resamples_selected_lower_mae": float(np.mean(mae[selected] < mae[f])),
                          "n_dates": len(dates), "n_resamples": n_boot, "seed": seed}
                         for f in FAMILIES if f != selected])
    return per, diff


# --------------------------------------------------------------------------- residual analysis (one model)
def attach(pred: pd.DataFrame, rows: pd.DataFrame) -> pd.DataFrame:
    """pred (one model) + original feature columns of the same rows (by row_id)."""
    cols = ["row_id", "hour", "day_of_week", "is_weekend", "is_holiday", "temperature", "is_start_of_semester",
            "is_during_semester", "month", "timestamp"]
    d = pred.merge(rows[cols], on="row_id", how="left", validate="one_to_one")
    d["year_month"] = d.local_date.str[:7]
    d["weekday_weekend"] = np.where(d.is_weekend == 1, "weekend (Sat-Sun)", "weekday (Mon-Fri)")
    d["actual_range"] = pd.cut(d.y_true, [b[0] for b in ACTUAL_BINS] + [np.inf],
                               labels=[b[2] for b in ACTUAL_BINS]).astype(str)
    d["day_name"] = d.day_of_week.map(DOW)
    return d


def residual_summary(d: dict[str, pd.DataFrame]) -> pd.DataFrame:
    rows = []
    for part, g in d.items():
        m = final_metrics(g.y_true, g.y_pred)
        r = g.residual.to_numpy()
        rows.append({"partition": part, **m, "residual_q05": np.percentile(r, 5), "residual_q25": np.percentile(r, 25),
                     "residual_median": np.median(r), "residual_q75": np.percentile(r, 75),
                     "residual_q95": np.percentile(r, 95), "residual_sd": float(r.std()),
                     "abs_error_q90": np.percentile(np.abs(r), 90), "abs_error_q99": np.percentile(np.abs(r), 99)})
    return pd.DataFrame(rows)


def group_errors(d: pd.DataFrame, by: str, partition: str, order=None) -> pd.DataFrame:
    rows = []
    keys = order if order is not None else sorted(d[by].dropna().unique(), key=lambda v: (str(type(v)), v))
    for k in keys:
        g = d[d[by] == k]
        if not len(g):
            continue
        r = g.residual.to_numpy()
        rows.append({"partition": partition, "group_by": by, "group": k, "n": len(g),
                     "mae": float(np.abs(r).mean()), "rmse": float(np.sqrt((r ** 2).mean())),
                     "mean_residual": float(r.mean()), "median_residual": float(np.median(r)),
                     "pct_overpredicted": float(100 * np.mean(r < 0)), "mean_actual": float(g.y_true.mean()),
                     "mean_predicted": float(g.y_pred.mean())})
    return pd.DataFrame(rows)


def daily_trend(d: pd.DataFrame, partition: str) -> pd.DataFrame:
    g = d.groupby("local_date")
    out = pd.DataFrame({"n": g.size(), "mean_actual": g.y_true.mean(), "mean_predicted": g.y_pred.mean(),
                        "mean_residual": g.residual.mean(), "mae": g.abs_residual.mean()}).reset_index()
    out.insert(0, "partition", partition)
    return out


def largest_errors(d: pd.DataFrame, n_rows: int = 20, n_dates: int = 10) -> tuple[pd.DataFrame, pd.DataFrame]:
    cols = ["row_id", "date", "local_date", "y_true", "y_pred", "residual", "abs_residual", "hour", "day_of_week",
            "is_weekend", "is_holiday", "temperature", "is_start_of_semester", "is_during_semester", "month", "timestamp"]
    top = d.sort_values(["abs_residual", "row_id"], ascending=[False, True]).head(n_rows)[cols].reset_index(drop=True)
    top.insert(0, "rank", range(1, len(top) + 1))
    dd = d.sort_values(["abs_residual", "row_id"], ascending=[False, True]).drop_duplicates("local_date").head(n_dates)
    dd = dd[cols].reset_index(drop=True)
    dd.insert(0, "rank", range(1, len(dd) + 1))
    return top, dd


def overprediction_share_of_error(d: pd.DataFrame) -> dict:
    r = d.residual.to_numpy()
    return {"share_of_total_absolute_error_from_overprediction": float(np.abs(r[r < 0]).sum() / np.abs(r).sum()),
            "share_of_sse_from_overprediction": float((r[r < 0] ** 2).sum() / (r ** 2).sum())}


# --------------------------------------------------------------------------- distribution comparison
def target_stats(parts: dict[str, pd.DataFrame]) -> pd.DataFrame:
    rows = []
    for p, df in parts.items():
        y = df.number_people.to_numpy(float)
        comp = df[(df.is_weekend == 0) & (df.is_during_semester == 1) & df.hour.isin(COMPARABLE_HOURS)].number_people
        hb = df[df.hour.isin(COMPARABLE_HOURS)].groupby("hour").number_people.mean()
        rows.append({"partition": p, "n_rows": len(df), "n_dates": df.local_date.nunique(),
                     "first_date": df.local_date.min(), "last_date": df.local_date.max(),
                     "mean": y.mean(), "median": float(np.median(y)), "sd": float(y.std(ddof=1)),
                     "q10": np.percentile(y, 10), "q25": np.percentile(y, 25), "q75": np.percentile(y, 75),
                     "q90": np.percentile(y, 90), "max": y.max(), "pct_zero": float(100 * np.mean(y == 0)),
                     "hour_balanced_mean_hours_6_22": float(hb.mean()),
                     "comparable_subset_mean_weekday_semester_hours_6_22": float(comp.mean()) if len(comp) else np.nan,
                     "comparable_subset_n": int(len(comp)),
                     "rows_per_date_mean": float(df.groupby("local_date").size().mean()),
                     "hours_covered_per_date_mean": float(df.groupby("local_date").hour.nunique().mean()),
                     "pct_rows_hours_2_4": float(100 * df.hour.isin([2, 3, 4]).mean()),
                     "temperature_mean": float(df.temperature.mean()), "temperature_sd": float(df.temperature.std(ddof=1)),
                     "pct_weekend": float(100 * df.is_weekend.mean()), "pct_during_semester": float(100 * df.is_during_semester.mean()),
                     "pct_start_of_semester": float(100 * df.is_start_of_semester.mean()),
                     "pct_holiday_flag": float(100 * df.is_holiday.mean())})
    return pd.DataFrame(rows)


def target_by(parts: dict[str, pd.DataFrame], by: str) -> pd.DataFrame:
    rows = []
    for p, df in parts.items():
        g = df.groupby(by).number_people
        t = pd.DataFrame({"n": g.size(), "mean": g.mean(), "median": g.median(), "pct_zero": g.apply(lambda v: 100 * (v == 0).mean()),
                          "share_of_rows_pct": 100 * g.size() / len(df)}).reset_index()
        t.insert(0, "partition", p)
        rows.append(t)
    return pd.concat(rows, ignore_index=True)


def feature_distribution(parts: dict[str, pd.DataFrame]) -> pd.DataFrame:
    rows = []
    for f in ("hour", "day_of_week", "month", "is_weekend", "is_holiday", "is_start_of_semester", "is_during_semester"):
        for p, df in parts.items():
            vc = df[f].value_counts(normalize=True).sort_index()
            for k, v in vc.items():
                rows.append({"feature": f, "value": int(k), "partition": p, "share_pct": 100 * v})
    t = pd.DataFrame(rows)
    return t.pivot_table(index=["feature", "value"], columns="partition", values="share_pct", fill_value=0.0)[list(PARTS)].reset_index()


def temperature_distribution(parts: dict[str, pd.DataFrame]) -> pd.DataFrame:
    return pd.DataFrame([{"partition": p, "mean": df.temperature.mean(), "sd": df.temperature.std(ddof=1),
                          "min": df.temperature.min(), "q25": df.temperature.quantile(0.25), "median": df.temperature.median(),
                          "q75": df.temperature.quantile(0.75), "max": df.temperature.max()} for p, df in parts.items()])


def unseen_values(parts: dict[str, pd.DataFrame]) -> pd.DataFrame:
    rows = []
    tr = parts["train"]
    for f in ("hour", "day_of_week", "month", "is_holiday", "is_start_of_semester", "is_during_semester", "is_weekend"):
        for p in ("validation", "test"):
            new = sorted(int(x) for x in set(parts[p][f].unique()) - set(tr[f].unique()))
            rows.append({"feature": f, "partition": p, "values_not_in_train": str(new),
                         "n_rows_with_unseen_value": int(parts[p][f].isin(new).sum())})
    tmin, tmax = tr.temperature.min(), tr.temperature.max()
    for p in ("validation", "test"):
        rows.append({"feature": "temperature", "partition": p, "values_not_in_train": f"outside Train range [{tmin}, {tmax}]",
                     "n_rows_with_unseen_value": int(((parts[p].temperature < tmin) | (parts[p].temperature > tmax)).sum())})
    return pd.DataFrame(rows)
