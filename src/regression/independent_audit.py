"""Phase 6 independent audit: computations (2026-12-03, docs/prompts/phase6_audit_prompt.md).

Independence rules
- Data are read directly from the raw CSV and the frozen manifest CSV with pandas; nothing from
  ``src.regression.data`` / ``metrics`` / ``preprocessing`` / ``models`` / ``tuning`` is used for recomputation
  (only the path of the frozen outputs, which are read as files).
- Metrics are computed with NumPy formulas. Models are rebuilt from scikit-learn estimators (or NumPy closed form)
  on design matrices built here.
- Test rows: their target column is dropped immediately after loading (``load_rows``). Only the 11 raw columns
  WITHOUT ``number_people`` are ever used for test rows (temporal-feature checks). No test prediction is made.
"""

from __future__ import annotations

import json
from datetime import datetime
from zoneinfo import ZoneInfo

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Lasso
from sklearn.tree import DecisionTreeRegressor

from src.data.paths import PROJECT_ROOT

GYM_CSV = PROJECT_ROOT / "data" / "raw" / "gym_crowdedness" / "data.csv"
P6 = PROJECT_ROOT / "results" / "06_gym_regression"
MANIFEST = P6 / "splits" / "regression_split_manifest.csv"
AUD = P6 / "independent_audit"
TARGET = "number_people"
# re-declared here on purpose (checked against the saved models' feature_names_in_)
PREDICTORS = ["timestamp", "hour", "day_of_week", "is_weekend", "is_holiday", "temperature",
              "is_start_of_semester", "is_during_semester", "month"]
ONEHOT = ["hour", "day_of_week", "month"]
NUMERIC = ["timestamp", "temperature"]
FLAGS = ["is_weekend", "is_holiday", "is_start_of_semester", "is_during_semester"]
FAMILIES = ["dummy", "ols", "ridge", "lasso", "decision_tree", "random_forest"]
TZ = ZoneInfo("America/Los_Angeles")
COMPARABLE_HOURS = list(range(6, 23))  # hours 6-22: present on (almost) every date in all periods


# ----------------------------------------------------------------------------- loading (no test labels)
def load_rows():
    """Returns (tv, feats_all, manifest).

    tv: Train + Validation rows (all 11 raw columns + partition, chron_order, local_date), chronological order.
    feats_all: ALL rows with the 10 non-target raw columns + partition (target column removed for every row).
    """
    raw = pd.read_csv(GYM_CSV)
    raw.index.name = "row_id"
    man = pd.read_csv(MANIFEST, dtype={"cv_block": "Int64"})
    m = man.set_index("row_id")
    raw["partition"] = m.partition.reindex(raw.index).to_numpy()
    raw["chron_order"] = m.chron_order.reindex(raw.index).to_numpy()
    raw["cv_block"] = m.cv_block.reindex(raw.index).to_numpy()
    feats_all = raw.drop(columns=[TARGET]).copy()
    tv = raw[raw.partition.isin(["train", "validation"])].copy()
    del raw  # test-row targets are not kept
    tv = tv.sort_values("chron_order", kind="mergesort")
    tv["local_date"] = tv["date"].str[:10]
    feats_all["local_date"] = feats_all["date"].str[:10]
    return tv, feats_all, man


def split_xy(tv):
    tr, va = tv[tv.partition == "train"], tv[tv.partition == "validation"]
    return tr, va


# ----------------------------------------------------------------------------- numpy metrics
def np_metrics(y, p) -> dict:
    y, p = np.asarray(y, float), np.asarray(p, float)
    r = y - p
    sse = float(np.sum(r ** 2))
    sst = float(np.sum((y - y.mean()) ** 2))
    return {"n": int(y.size), "mae": float(np.mean(np.abs(r))), "rmse": float(np.sqrt(np.mean(r ** 2))),
            "sse": sse, "sst": sst, "sse_over_sst": sse / sst, "r2": 1.0 - sse / sst,
            "mean_y": float(y.mean()), "mean_pred": float(p.mean()), "mean_residual": float(r.mean()),
            "var_y_pop": float(y.var()), "var_residual_pop": float(r.var()), "bias_sq": float(r.mean() ** 2),
            "mse": float(np.mean(r ** 2))}


def r2_decomposition(y, p) -> dict:
    """MSE = bias^2 + Var(residual); SST/n = Var(y)  =>  R^2 = 1 - (bias^2 + Var(res)) / Var(y)."""
    d = np_metrics(y, p)
    d["r2_from_decomposition"] = 1 - (d["bias_sq"] + d["var_residual_pop"]) / d["var_y_pop"]
    d["bias_sq_share_of_mse"] = d["bias_sq"] / d["mse"]
    d["pearson_r_y_pred"] = float(np.corrcoef(y, p)[0, 1]) if np.std(p) > 0 else np.nan
    d["spearman_rho_y_pred"] = (float(pd.Series(np.asarray(y)).rank().corr(pd.Series(np.asarray(p)).rank()))
                                if np.std(p) > 0 else np.nan)
    d["r2_if_mean_residual_removed_DIAGNOSTIC"] = 1 - d["var_residual_pop"] / d["var_y_pop"]
    return d


# ----------------------------------------------------------------------------- independent design matrices
class OneHotScaled:
    """Independent re-implementation of the linear_onehot representation (Train statistics only)."""

    def fit(self, X: pd.DataFrame):
        self.cats = {c: np.sort(X[c].unique()) for c in ONEHOT}
        Z = self._raw(X)
        self.mean = Z.mean(axis=0)
        sd = Z.std(axis=0)  # population SD, as StandardScaler
        self.sd = np.where(sd == 0, 1.0, sd)
        return self

    def _raw(self, X):
        blocks = [(X[c].to_numpy()[:, None] == self.cats[c][None, :]).astype(float) for c in ONEHOT]
        blocks += [X[NUMERIC].to_numpy(float), X[FLAGS].to_numpy(float)]
        return np.hstack(blocks)

    def transform(self, X):
        return (self._raw(X) - self.mean) / self.sd

    def names(self):
        return [f"{c}_{v}" for c in ONEHOT for v in self.cats[c]] + NUMERIC + FLAGS


def ridge_closed_form(Z, y, alpha):
    """sklearn Ridge(fit_intercept=True): centre Z and y, solve (Z'Z + aI) w = Z'(y - ybar)."""
    zm, ym = Z.mean(axis=0), y.mean()
    Zc = Z - zm
    w = np.linalg.solve(Zc.T @ Zc + alpha * np.eye(Z.shape[1]), Zc.T @ (y - ym))
    return w, ym - zm @ w


def ols_min_norm(Z, y):
    zm, ym = Z.mean(axis=0), y.mean()
    w, *_ = np.linalg.lstsq(Z - zm, y - ym, rcond=None)
    return w, ym - zm @ w


def reconstruct_models(tr, va, selected: dict) -> tuple[pd.DataFrame, dict]:
    """Refit the six frozen selected configurations independently on Train; predict Validation."""
    y = tr[TARGET].to_numpy(float)
    preds, how = {}, {}
    preds["dummy"] = np.full(len(va), y.mean())
    how["dummy"] = "numpy mean of the 43,555 Train targets"
    enc = OneHotScaled().fit(tr[PREDICTORS])
    Ztr, Zva = enc.transform(tr[PREDICTORS]), enc.transform(va[PREDICTORS])
    w, b = ols_min_norm(Ztr, y)
    preds["ols"] = Zva @ w + b
    how["ols"] = "numpy lstsq (minimum norm) on independently built one-hot + standardized design, centred"
    a = float(selected["ridge"]["params"]["alpha"])
    w, b = ridge_closed_form(Ztr, y, a)
    preds["ridge"] = Zva @ w + b
    how["ridge"] = f"numpy closed form (Z'Z + {a:g} I) w = Z'y on independently built design"
    la = float(selected["lasso"]["params"]["alpha"])
    las = Lasso(alpha=la, max_iter=100_000, tol=1e-4, selection="cyclic").fit(Ztr, y)
    preds["lasso"] = las.predict(Zva)
    how["lasso"] = f"sklearn Lasso(alpha={la:g}) on independently built design (coordinate descent)"
    Xtr, Xva = tr[PREDICTORS].to_numpy(float), va[PREDICTORS].to_numpy(float)
    dp = selected["decision_tree"]["params"]
    dt = DecisionTreeRegressor(**dp, random_state=42).fit(Xtr, y)
    preds["decision_tree"] = dt.predict(Xva)
    how["decision_tree"] = f"sklearn DecisionTreeRegressor({dp}, random_state=42) on raw numpy predictors (chronological row order)"
    rp = selected["random_forest"]["params"]
    rf = RandomForestRegressor(**rp, max_features=1.0, bootstrap=True, random_state=42, n_jobs=1).fit(Xtr, y)
    preds["random_forest"] = rf.predict(Xva)
    how["random_forest"] = (f"sklearn RandomForestRegressor({rp}, max_features=1.0, bootstrap=True, random_state=42, "
                            "n_jobs=1) on raw numpy predictors (chronological row order)")
    out = pd.DataFrame({"row_id": va.index.to_numpy()})
    for f in FAMILIES:
        out[f] = preds[f]
    return out, how


def rf_row_order_sensitivity(tr, va, selected, saved_pred) -> pd.DataFrame:
    """Same frozen RF settings with the Train rows presented in different orders (diagnostic, not a new model).

    The bootstrap draws row positions, so the fitted forest depends on row order. Train rows in the raw file are
    already in chronological order (checked), so 'file order' equals the Phase 6 order.
    """
    rp = selected["random_forest"]["params"]
    yv = va[TARGET].to_numpy(float)
    rows = []
    variants = [("Train rows in raw-file (row_id) order", tr.sort_index(),
                 "identical to chronological order for Train rows" if np.array_equal(tr.index, np.sort(tr.index)) else "differs")]
    for seed in (1, 2, 3):
        variants.append((f"Train rows randomly permuted (numpy seed {seed})",
                         tr.iloc[np.random.default_rng(seed).permutation(len(tr))], ""))
    for name, t2, note in variants:
        rf = RandomForestRegressor(**rp, max_features=1.0, bootstrap=True, random_state=42, n_jobs=1)
        rf.fit(t2[PREDICTORS].to_numpy(float), t2[TARGET].to_numpy(float))
        p = rf.predict(va[PREDICTORS].to_numpy(float))
        m = np_metrics(yv, p)
        rows.append({"variant": name, "max_abs_pred_diff_vs_saved": float(np.max(np.abs(p - saved_pred))),
                     "mean_abs_pred_diff_vs_saved": float(np.mean(np.abs(p - saved_pred))), "mae": m["mae"],
                     "rmse": m["rmse"], "r2": m["r2"], "mae_saved": np_metrics(yv, saved_pred)["mae"], "note": note,
                     "label": "DIAGNOSTIC ONLY (row-order sensitivity of the frozen configuration)"})
    return pd.DataFrame(rows)


def ols_solver_sensitivity(tr, va, saved_pred) -> pd.DataFrame:
    """OLS on the rank-deficient one-hot design: are validation predictions unique, and how solver-sensitive?"""
    enc = OneHotScaled().fit(tr[PREDICTORS])
    Z, Zv, y = enc.transform(tr[PREDICTORS]), enc.transform(va[PREDICTORS]), tr[TARGET].to_numpy(float)
    zm, ym = Z.mean(0), y.mean()
    _, s, Vt = np.linalg.svd(Z - zm, full_matrices=False)
    tol = s.max() * max(Z.shape) * np.finfo(float).eps
    null = Vt[s <= tol]
    comp = np.abs((Zv - zm) @ null.T).max() if len(null) else 0.0
    rows = [{"variant": "null-space check", "n_null_directions": len(null),
             "singular_values_at_or_below_tolerance": " ".join(f"{v:.2e}" for v in s[s <= tol]),
             "tolerance": tol, "max_abs_validation_component_in_null_space": comp,
             "max_abs_pred_diff_vs_saved": np.nan,
             "note": "0 => validation predictions are unique in exact arithmetic despite non-unique coefficients"}]
    for name, solve in (("numpy lstsq (default rcond)", lambda A, b: np.linalg.lstsq(A, b, rcond=None)[0]),
                        ("numpy pinv, rcond=1e-15 (numpy default)", lambda A, b: np.linalg.pinv(A) @ b),
                        ("numpy pinv, rcond = eps * max(n, p)", lambda A, b: np.linalg.pinv(A, rcond=max(Z.shape) * np.finfo(float).eps) @ b)):
        w = solve(Z - zm, y - ym)
        p = Zv @ w + (ym - zm @ w)
        rows.append({"variant": name, "n_null_directions": len(null), "coef_l2_norm": float(np.linalg.norm(w)),
                     "max_abs_pred_diff_vs_saved": float(np.max(np.abs(p - saved_pred))),
                     "mae": np_metrics(va[TARGET], p)["mae"]})
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------- temporal feature checks
def temporal_checks(feats_all: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Independent parsing with datetime.fromisoformat + zoneinfo; uses no target values."""
    d = feats_all
    wall = [datetime.fromisoformat(s[:19]) for s in d["date"]]
    aware = [datetime.fromisoformat(s) for s in d["date"]]
    offs = d["date"].str[-6:].to_numpy()
    secs = np.array([w.hour * 3600 + w.minute * 60 + w.second for w in wall])
    hour = np.array([w.hour for w in wall])
    month = np.array([w.month for w in wall])
    wd = np.array([w.weekday() for w in wall])
    utc = np.array([a.timestamp() for a in aware])

    def tz_ok(w, off):
        cands = {TZ.utcoffset(w.replace(fold=f)) for f in (0, 1)}
        h, mi = int(off[1:3]), int(off[4:6])
        sign = -1 if off[0] == "-" else 1
        return any(c.total_seconds() == sign * (h * 3600 + mi * 60) for c in cands)

    tzok = np.array([tz_ok(w, o) for w, o in zip(wall, offs)])
    ambiguous = np.array([TZ.utcoffset(w.replace(fold=0)) != TZ.utcoffset(w.replace(fold=1)) for w in wall])
    order = np.argsort(utc, kind="mergesort")
    du = np.diff(utc[order])
    same_day = (d["local_date"].to_numpy()[order][1:] == d["local_date"].to_numpy()[order][:-1])
    ch = d.sort_values("chron_order")
    utc_chron = np.array([datetime.fromisoformat(s).timestamp() for s in ch["date"]])
    rows = [
        ("all 'date' strings parse as ISO-8601 with offset", len(d), 0, ""),
        ("UTC offset valid for America/Los_Angeles at the wall-clock time", len(d), int((~tzok).sum()), "zoneinfo"),
        ("wall-clock time in a DST-ambiguous hour (fall back; offset disambiguates)", len(d), int(ambiguous.sum()),
         "informational (not a violation)"),
        ("timestamp == seconds since local midnight (h*3600+m*60+s)", len(d), int((secs != d.timestamp.to_numpy()).sum()), ""),
        ("timestamp within [0, 86399] (Unix time would be ~1.44e9-1.49e9)", len(d),
         int(((d.timestamp < 0) | (d.timestamp > 86399)).sum()), f"observed {d.timestamp.min()}..{d.timestamp.max()}"),
        ("hour == local wall-clock hour", len(d), int((hour != d.hour.to_numpy()).sum()), ""),
        ("hour == timestamp // 3600", len(d), int((d.timestamp.to_numpy() // 3600 != d.hour.to_numpy()).sum()), ""),
        ("month == local wall-clock month", len(d), int((month != d.month.to_numpy()).sum()), ""),
        ("day_of_week == weekday of local date (Monday = 0)", len(d), int((wd != d.day_of_week.to_numpy()).sum()), ""),
        ("is_weekend == (day_of_week in {5, 6})", len(d), int(((wd >= 5).astype(int) != d.is_weekend.to_numpy()).sum()), ""),
        ("each flag constant within a local date: is_holiday", d.local_date.nunique(),
         int((d.groupby("local_date").is_holiday.nunique() > 1).sum()), "dates with >1 value"),
        ("each flag constant within a local date: is_start_of_semester", d.local_date.nunique(),
         int((d.groupby("local_date").is_start_of_semester.nunique() > 1).sum()), "dates with >1 value"),
        ("each flag constant within a local date: is_during_semester", d.local_date.nunique(),
         int((d.groupby("local_date").is_during_semester.nunique() > 1).sum()), "dates with >1 value"),
        ("binary flags only take values {0, 1}", len(d),
         int((~d[FLAGS].isin([0, 1])).any(axis=1).sum()), ""),
        ("temperature missing", len(d), int(d.temperature.isna().sum()),
         f"range {d.temperature.min()}..{d.temperature.max()} (deg F per secondary README)"),
        ("duplicate UTC instants", len(d), int(len(utc) - len(np.unique(utc))), ""),
        ("consecutive observations < 60 s apart (near duplicates)", len(d) - 1, int((du < 60).sum()),
         f"min gap {du.min():.0f} s"),
        ("consecutive same-date observations < 120 s apart", int(same_day.sum()), int(((du < 120) & same_day).sum()), ""),
        ("raw file in chronological order (row i+1 not earlier than row i)", len(d) - 1,
         int((np.diff(utc) < 0).sum()), "rows out of order in the raw file (the manifest re-orders them)"),
        ("manifest chron_order strictly increasing in UTC", len(d) - 1, int((np.diff(utc_chron) <= 0).sum()),
         "0 => no ties, so the sort is unambiguous (stable)"),
        ("manifest local dates non-decreasing in chron_order", len(d) - 1,
         int((ch.local_date.to_numpy()[1:] < ch.local_date.to_numpy()[:-1]).sum()), ""),
    ]
    tab = pd.DataFrame(rows, columns=["check", "n_checked", "n_violations", "note"])
    # manual record checks: boundary rows, DST rows, near-midnight rows, fixed random rows (seed 0, features only)
    idx = []
    for p in ("train", "validation", "test"):
        g = ch[ch.partition == p]
        idx += [g.index[0], g.index[-1]]
    idx += list(d.index[ambiguous][:2])
    idx += list(d.index[d.timestamp.to_numpy() < 120][:1]) + list(d.index[d.timestamp.to_numpy() > 86280][:1])
    idx += list(pd.Series(d.index).sample(4, random_state=0))
    manual = []
    for i in dict.fromkeys(idx):
        k = d.index.get_loc(i)
        w = wall[k]
        manual.append({"row_id": int(i), "partition": d.partition.iloc[k], "raw_date": d["date"].iloc[k],
                       "parsed_wallclock": w.isoformat(), "utc_offset": offs[k],
                       "derived_seconds_since_midnight": int(secs[k]), "raw_timestamp": int(d.timestamp.iloc[k]),
                       "derived_hour": int(hour[k]), "raw_hour": int(d.hour.iloc[k]),
                       "derived_weekday_mon0": int(wd[k]), "raw_day_of_week": int(d.day_of_week.iloc[k]),
                       "derived_month": int(month[k]), "raw_month": int(d.month.iloc[k]),
                       "raw_is_weekend": int(d.is_weekend.iloc[k]), "raw_is_holiday": int(d.is_holiday.iloc[k]),
                       "raw_is_start_of_semester": int(d.is_start_of_semester.iloc[k]),
                       "raw_is_during_semester": int(d.is_during_semester.iloc[k]),
                       "raw_temperature": float(d.temperature.iloc[k]),
                       "all_derived_match": bool(secs[k] == d.timestamp.iloc[k] and hour[k] == d.hour.iloc[k]
                                                 and wd[k] == d.day_of_week.iloc[k] and month[k] == d.month.iloc[k]
                                                 and tzok[k])})
    # holidays vs US federal calendar
    from pandas.tseries.holiday import USFederalHolidayCalendar
    days = pd.to_datetime(sorted(d.local_date.unique()))
    fed = set(USFederalHolidayCalendar().holidays(days.min(), days.max()).strftime("%Y-%m-%d"))
    flagged = set(d.loc[d.is_holiday == 1, "local_date"])
    present = set(d.local_date)
    part_of = d.drop_duplicates("local_date").set_index("local_date").partition
    hol = {"flagged_dates": sorted(flagged), "flagged_partitions": sorted({part_of[x] for x in flagged}),
           "federal_holidays_with_data": sorted(fed & present),
           "federal_holidays_with_data_not_flagged": sorted((fed & present) - flagged),
           "flagged_not_federal": sorted(flagged - fed)}
    return tab, pd.DataFrame(manual), hol


def semester_ranges(feats_all) -> pd.DataFrame:
    d = feats_all.drop_duplicates("local_date").sort_values("local_date")
    rows = []
    for flag in ("is_start_of_semester", "is_during_semester", "is_holiday"):
        v = d[flag].to_numpy()
        start = None
        for i, val in enumerate(v):
            if val == 1 and start is None:
                start = i
            if (val == 0 or i == len(v) - 1) and start is not None:
                end = i if val == 1 else i - 1
                rows.append({"flag": flag, "first_date": d.local_date.iloc[start], "last_date": d.local_date.iloc[end],
                             "n_dates_with_data": end - start + 1,
                             "partitions": " ".join(sorted(set(d.partition.iloc[start:end + 1])))})
                start = None
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------- numerical stability / coverage
def condition_numbers(tr) -> pd.DataFrame:
    rows = []
    X = tr[PREDICTORS].astype(float)

    def cond(Z, name, note=""):
        Zs = (Z - Z.mean(0)) / np.where(Z.std(0) == 0, 1, Z.std(0))
        Zc = np.column_stack([np.ones(len(Zs)), Zs])
        s = np.linalg.svd(Zc, compute_uv=False)
        rank = int(np.sum(s > s.max() * max(Zc.shape) * np.finfo(float).eps))
        rows.append({"design": name, "n_columns_incl_intercept": Zc.shape[1], "rank": rank,
                     "largest_singular_value": s.max(), "smallest_singular_value": s.min(),
                     "smallest_nonzero_singular_value": s[s > s.max() * max(Zc.shape) * np.finfo(float).eps].min(),
                     "condition_number": s.max() / s.min() if s.min() > 0 else np.inf,
                     "condition_number_nonzero_part": s.max() / s[:rank].min(), "note": note})

    cond(X.to_numpy(), "linear_raw (9 standardized predictors)", "timestamp and hour both included")
    cond(X.drop(columns=["hour"]).to_numpy(), "linear_raw without hour (diagnostic)")
    cond(X.drop(columns=["timestamp"]).to_numpy(), "linear_raw without timestamp (diagnostic)")
    enc = OneHotScaled().fit(tr[PREDICTORS])
    cond(enc._raw(tr[PREDICTORS]), "linear_onehot (49 columns)", "one-hot blocks + intercept are collinear; is_holiday constant")
    from sklearn.preprocessing import PolynomialFeatures
    for deg in (1, 2, 3, 4):
        Z = PolynomialFeatures(degree=deg, include_bias=False).fit_transform(X.to_numpy())
        cond(Z, f"polynomial degree {deg} of the 9 raw predictors (standardized)")
    return pd.DataFrame(rows)


def ols_raw_coefficients(tr) -> pd.DataFrame:
    """OLS on standardized raw predictors with and without hour/timestamp: coefficients (people per SD)."""
    out = []
    y = tr[TARGET].to_numpy(float)
    for name, cols in (("all 9", PREDICTORS), ("without hour", [c for c in PREDICTORS if c != "hour"]),
                       ("without timestamp", [c for c in PREDICTORS if c != "timestamp"])):
        Z = tr[cols].to_numpy(float)
        sd = Z.std(0)
        Zs = (Z - Z.mean(0)) / np.where(sd == 0, 1, sd)
        w, b = ols_min_norm(Zs, y)
        for c, v in zip(cols, w):
            out.append({"design": name, "column": c, "coefficient_people_per_sd": v})
    return pd.DataFrame(out)


def polynomial_fold_extremes(tr) -> pd.DataFrame:
    """Degree 1-4 OLS (expanded + scaled per fit set) on each CV fold: extreme held-out predictions."""
    from sklearn.linear_model import LinearRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import PolynomialFeatures, StandardScaler
    rows = []
    blocks = tr.cv_block.to_numpy(dtype=int)
    X, y = tr[PREDICTORS].to_numpy(float), tr[TARGET].to_numpy(float)
    for k in range(int(blocks.max())):
        fit, held = blocks <= k, blocks == k + 1
        for deg in (1, 2, 3, 4):
            p = make_pipeline(PolynomialFeatures(deg, include_bias=False), StandardScaler(), LinearRegression())
            p.fit(X[fit], y[fit])
            ph = p.predict(X[held])
            rows.append({"fold": k, "degree": deg, "n_heldout": int(held.sum()), "heldout_pred_min": ph.min(),
                         "heldout_pred_max": ph.max(), "n_pred_below_minus_50": int((ph < -50).sum()),
                         "n_pred_above_200": int((ph > 200).sum()), "heldout_mae": float(np.mean(np.abs(y[held] - ph))),
                         "fit_target_max": y[fit].max()})
    return pd.DataFrame(rows)


def category_coverage(tr, va) -> pd.DataFrame:
    """Levels present in held-out data but absent from the corresponding fit data (CV folds and Train->Validation)."""
    rows = []
    blocks = tr.cv_block.to_numpy(dtype=int)
    sets = [(f"CV fold {k}", tr[blocks <= k], tr[blocks == k + 1]) for k in range(int(blocks.max()))]
    sets.append(("Train -> Validation", tr, va))
    for name, f, h in sets:
        for c in ONEHOT + FLAGS:
            unseen = sorted(set(h[c]) - set(f[c]))
            rows.append({"comparison": name, "column": c, "fit_levels": " ".join(map(str, sorted(set(f[c])))),
                         "heldout_levels": " ".join(map(str, sorted(set(h[c])))),
                         "heldout_levels_unseen_in_fit": " ".join(map(str, unseen)),
                         "n_heldout_rows_with_unseen_level": int(h[c].isin(unseen).sum()), "n_heldout_rows": len(h)})
        for c in NUMERIC:
            lo, hi = f[c].min(), f[c].max()
            rows.append({"comparison": name, "column": c, "fit_levels": f"range {lo}..{hi}",
                         "heldout_levels": f"range {h[c].min()}..{h[c].max()}", "heldout_levels_unseen_in_fit": "",
                         "n_heldout_rows_with_unseen_level": int(((h[c] < lo) | (h[c] > hi)).sum()),
                         "n_heldout_rows": len(h)})
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------- distribution shift
def _stats(g, label, note=""):
    y = g[TARGET]
    q = y.quantile([0.05, 0.25, 0.5, 0.75, 0.95])
    hb = g[g.hour.isin(COMPARABLE_HOURS)].groupby("hour")[TARGET].mean()
    return {"group": label, "note": note, "n_rows": len(g), "n_local_dates": g.local_date.nunique(),
            "rows_per_date": len(g) / max(g.local_date.nunique(), 1), "first_date": g.local_date.min(),
            "last_date": g.local_date.max(), "mean": y.mean(), "median": y.median(), "sd": y.std(),
            "q05": q[0.05], "q25": q[0.25], "q75": q[0.75], "q95": q[0.95], "max": y.max(),
            "share_zero": (y == 0).mean(), "mean_hours_6_22": g[g.hour.isin(COMPARABLE_HOURS)][TARGET].mean(),
            "hour_balanced_mean_6_22": hb.mean(), "share_rows_hours_0_5": g.hour.isin(range(0, 6)).mean(),
            "share_weekend": g.is_weekend.mean(), "share_during_semester": g.is_during_semester.mean(),
            "share_start_of_semester": g.is_start_of_semester.mean(), "share_holiday": g.is_holiday.mean(),
            "temp_mean": g.temperature.mean(), "temp_sd": g.temperature.std(), "temp_q05": g.temperature.quantile(.05),
            "temp_q50": g.temperature.median(), "temp_q95": g.temperature.quantile(.95)}


def distribution_comparison(tv) -> pd.DataFrame:
    tr, va = split_xy(tv)
    rows = [_stats(tr, "Train (all)"), _stats(va, "Validation (all)"),
            _stats(tr[tr.local_date < "2016-05-01"], "Train before 2016-05-01", "~100 rows/date period"),
            _stats(tr[tr.local_date >= "2016-05-01"], "Train from 2016-05-01", "~144 rows/date period"),
            _stats(tv[(tv.local_date >= "2015-09-11") & (tv.local_date <= "2015-11-17")],
                   "2015-09-11..2015-11-17 (Train; same calendar window as Validation one year earlier)"),
            _stats(va, "2016-09-11..2016-11-17 (Validation)")]
    for b in sorted(tr.cv_block.dropna().unique()):
        rows.append(_stats(tr[tr.cv_block == b], f"Train CV block {int(b)}"))
    sub = lambda g: g[(g.is_weekend == 0) & (g.is_during_semester == 1) & g.hour.isin(COMPARABLE_HOURS)]
    rows.append(_stats(sub(tv[(tv.local_date >= "2015-09-11") & (tv.local_date <= "2015-11-17")]),
                       "COMPARABLE 2015 window: weekdays, during semester, hours 6-22"))
    rows.append(_stats(sub(va), "COMPARABLE Validation: weekdays, during semester, hours 6-22"))
    rows.append(_stats(sub(tr[tr.local_date >= "2016-05-01"]), "COMPARABLE Train from 2016-05-01: weekdays, during semester, hours 6-22"))
    return pd.DataFrame(rows)


def monthly_comparison(tv) -> pd.DataFrame:
    g = tv.assign(ym=tv.local_date.str[:7])
    rows = []
    for ym, x in g.groupby("ym", sort=True):
        hb = x[x.hour.isin(COMPARABLE_HOURS)].groupby("hour")[TARGET].mean()
        wk = x[(x.is_weekend == 0) & x.hour.isin(COMPARABLE_HOURS)]
        rows.append({"year_month": ym, "partitions": " ".join(sorted(set(x.partition))), "n_rows": len(x),
                     "n_local_dates": x.local_date.nunique(), "rows_per_date": len(x) / x.local_date.nunique(),
                     "mean_distinct_hours_per_date": x.groupby("local_date").hour.nunique().mean(),
                     "mean": x[TARGET].mean(), "median": x[TARGET].median(), "sd": x[TARGET].std(),
                     "share_zero": (x[TARGET] == 0).mean(), "mean_hours_6_22": x[x.hour.isin(COMPARABLE_HOURS)][TARGET].mean(),
                     "hour_balanced_mean_6_22": hb.mean(), "weekday_mean_hours_6_22": wk[TARGET].mean(),
                     "share_during_semester": x.is_during_semester.mean(), "share_start_of_semester": x.is_start_of_semester.mean(),
                     "temp_mean": x.temperature.mean()})
    m = pd.DataFrame(rows)
    # same month one year earlier (where available)
    prev = m.set_index("year_month")
    for col in ("mean", "hour_balanced_mean_6_22", "weekday_mean_hours_6_22"):
        m[f"{col}_same_month_prev_year"] = [prev[col].get(f"{int(ym[:4]) - 1}{ym[4:]}", np.nan) for ym in m.year_month]
    return m


def hourly_comparison(tv) -> pd.DataFrame:
    tr, va = split_xy(tv)
    groups = {"Train before 2016-05-01": tr[tr.local_date < "2016-05-01"],
              "Train from 2016-05-01": tr[tr.local_date >= "2016-05-01"],
              "2015-09-11..2015-11-17 (Train)": tv[(tv.local_date >= "2015-09-11") & (tv.local_date <= "2015-11-17")],
              "Validation": va}
    rows = []
    for name, g in groups.items():
        for wk_label, wk in (("weekday", 0), ("weekend", 1)):
            s = g[g.is_weekend == wk].groupby("hour")[TARGET].agg(["size", "mean", "median"])
            for h, r in s.iterrows():
                rows.append({"group": name, "day_type": wk_label, "hour": int(h), "n_rows": int(r["size"]),
                             "mean": r["mean"], "median": r["median"]})
    return pd.DataFrame(rows)


def dow_comparison(tv) -> pd.DataFrame:
    rows = []
    groups = {"Train (all)": tv[tv.partition == "train"],
              "2015-09-11..2015-11-17 (Train)": tv[(tv.local_date >= "2015-09-11") & (tv.local_date <= "2015-11-17")],
              "Validation": tv[tv.partition == "validation"]}
    for name, g in groups.items():
        gg = g[g.hour.isin(COMPARABLE_HOURS)]
        for d, x in gg.groupby("day_of_week"):
            rows.append({"group": name, "day_of_week_mon0": int(d), "is_weekend": int(x.is_weekend.iloc[0]),
                         "n_rows": len(x), "mean_hours_6_22": x[TARGET].mean(), "median_hours_6_22": x[TARGET].median()})
    return pd.DataFrame(rows)


def cell_comparison(tv) -> pd.DataFrame:
    """Hour x weekday cell means (hours 6-22): Validation vs Train and vs the same window one year earlier."""
    tr, va = split_xy(tv)
    w15 = tv[(tv.local_date >= "2015-09-11") & (tv.local_date <= "2015-11-17")]
    cell = lambda g: g[g.hour.isin(COMPARABLE_HOURS)].groupby(["day_of_week", "hour"])[TARGET].mean()
    c = pd.DataFrame({"train_all": cell(tr), "same_window_2015": cell(w15), "validation": cell(va),
                      "train_from_2016_05": cell(tr[tr.local_date >= "2016-05-01"])}).dropna()
    rows = []
    for ref in ("train_all", "same_window_2015", "train_from_2016_05"):
        diff = c.validation - c[ref]
        rows.append({"reference": ref, "n_cells": len(c), "mean_cell_difference_val_minus_ref": diff.mean(),
                     "median_cell_difference": diff.median(), "n_cells_val_lower": int((diff < 0).sum()),
                     "mean_ratio_val_over_ref": (c.validation / c[ref]).replace(np.inf, np.nan).mean(),
                     "pearson_r_cell_profiles": c.validation.corr(c[ref])})
    return pd.DataFrame(rows)


def sampling_analysis(tv) -> tuple[pd.DataFrame, pd.DataFrame]:
    t = tv.copy()
    t["utc"] = [datetime.fromisoformat(s).timestamp() for s in t["date"]]
    t = t.sort_values("utc")
    t["gap_s"] = t.utc.diff()
    t["ym"] = t.local_date.str[:7]
    same = t.local_date.eq(t.local_date.shift())
    rows = []
    for ym, x in t.groupby("ym"):
        g = x.gap_s[same.loc[x.index]]
        rows.append({"year_month": ym, "partitions": " ".join(sorted(set(x.partition))), "n_rows": len(x),
                     "rows_per_date": len(x) / x.local_date.nunique(),
                     "median_gap_within_date_min": g.median() / 60, "p10_gap_min": g.quantile(.1) / 60,
                     "p90_gap_min": g.quantile(.9) / 60, "share_gaps_9_to_11_min": ((g >= 540) & (g <= 660)).mean(),
                     "mean_distinct_hours_per_date": x.groupby("local_date").hour.nunique().mean(),
                     "share_rows_hours_0_5": x.hour.isin(range(0, 6)).mean(),
                     "n_rows_hours_2_4": int(x.hour.isin([2, 3, 4]).sum()),
                     "n_gaps_over_1h": int((x.gap_s > 3600).sum()), "n_gaps_over_24h": int((x.gap_s > 86400).sum()),
                     "row_weighted_mean": x[TARGET].mean(),
                     "hour_balanced_mean_all_hours": x.groupby("hour")[TARGET].mean().mean(),
                     "hour_balanced_mean_6_22": x[x.hour.isin(COMPARABLE_HOURS)].groupby("hour")[TARGET].mean().mean()})
    s = pd.DataFrame(rows)
    gaps = t[t.gap_s > 2 * 3600].copy()
    prev_date = t.date.shift().loc[gaps.index]
    gl = pd.DataFrame({"gap_start_local": prev_date.to_numpy(), "gap_end_local": gaps.date.to_numpy(),
                       "gap_hours": gaps.gap_s.to_numpy() / 3600,
                       "start_hour": [int(x[11:13]) for x in prev_date],
                       "end_hour": gaps.hour.to_numpy(), "partition_after_gap": gaps.partition.to_numpy()})
    return s, gl


# ----------------------------------------------------------------------------- diagnostic baselines
def diagnostic_baselines(tr, va) -> pd.DataFrame:
    y, yv = tr[TARGET].to_numpy(float), va[TARGET].to_numpy(float)
    rows = []

    def add(name, p, deployable, info):
        m = np_metrics(yv, p)
        rows.append({"baseline": name, "uses_only_information_available_at_prediction_time": deployable,
                     "information_used": info, "mae": m["mae"], "rmse": m["rmse"], "r2": m["r2"],
                     "mean_pred": m["mean_pred"], "mean_residual": m["mean_residual"],
                     "label": "DIAGNOSTIC ONLY - not a selected or tuned model"
                     + ("" if deployable else "; NOT DEPLOYABLE (uses Validation targets)")})

    add("constant Train mean", np.full(len(va), y.mean()), True, "all Train targets")
    add("constant Train median", np.full(len(va), np.median(y)), True, "all Train targets")
    last = tr[tr.local_date > (pd.Timestamp(tr.local_date.max()) - pd.Timedelta(days=28)).strftime("%Y-%m-%d")]
    add("constant mean of the last 28 Train dates", np.full(len(va), last[TARGET].mean()), True,
        f"Train dates {last.local_date.min()}..{last.local_date.max()}")
    for label, src in (("hour x weekday mean profile, all Train", tr),
                       ("hour x weekday mean profile, last 56 Train dates",
                        tr[tr.local_date > (pd.Timestamp(tr.local_date.max()) - pd.Timedelta(days=56)).strftime("%Y-%m-%d")])):
        prof = src.groupby(["day_of_week", "hour"])[TARGET].mean()
        key = pd.MultiIndex.from_arrays([va.day_of_week, va.hour])
        p = prof.reindex(key).to_numpy()
        p = np.where(np.isnan(p), src[TARGET].mean(), p)
        add(label, p, True, f"Train dates {src.local_date.min()}..{src.local_date.max()} (cells missing -> source mean)")
    add("constant Validation mean (R^2 reference)", np.full(len(va), yv.mean()), False, "Validation targets")
    add("constant Validation median", np.full(len(va), np.median(yv)), False, "Validation targets")
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------- saved-artefact checks
def load_saved():
    preds = pd.read_csv(P6 / "validation" / "validation_predictions.csv")
    met = pd.read_csv(P6 / "validation" / "regression_validation_metrics.csv")
    comp = pd.read_csv(P6 / "regression_model_comparison.csv")
    sel = json.loads((P6 / "configs" / "selected_regression_hyperparameters.json").read_text())
    models = {f: joblib.load(P6 / "models" / f"{f}.joblib") for f in FAMILIES}
    return preds, met, comp, sel, models

def linear_shift_attribution(tr, va, models) -> pd.DataFrame:
    """Frozen linear models: mean(pred_val) - mean(pred_train) = sum_j w_j (mean z_val,j - mean z_train,j), exactly.

    Uses the saved Phase 6 pipelines (no refit); grouped by original predictor.
    """
    rows = []
    for f in ("ols", "ridge", "lasso"):
        pipe = models[f]
        pre, est = pipe.named_steps["pre"], pipe.named_steps["model"]
        names = [str(n) for n in pre.get_feature_names_out()]
        dz = pre.transform(va[PREDICTORS]).mean(0) - pre.transform(tr[PREDICTORS]).mean(0)
        contrib = est.coef_ * dz
        total = float(pipe.predict(va[PREDICTORS]).mean() - pipe.predict(tr[PREDICTORS]).mean())
        grp = pd.Series(contrib, index=[next(c for c in sorted(PREDICTORS, key=len, reverse=True)
                                             if n == c or n.startswith(c + "_")) for n in names]).groupby(level=0).sum()
        for g, v in grp.sort_values().items():
            rows.append({"family": f, "predictor_group": g, "contribution_to_mean_prediction_shift": float(v)})
        rows.append({"family": f, "predictor_group": "TOTAL (sum of contributions)", "contribution_to_mean_prediction_shift": float(contrib.sum())})
        rows.append({"family": f, "predictor_group": "CHECK: mean pred Validation - mean pred Train",
                     "contribution_to_mean_prediction_shift": total})
        rows.append({"family": f, "predictor_group": "REFERENCE: mean y Validation - mean y Train",
                     "contribution_to_mean_prediction_shift": float(va[TARGET].mean() - tr[TARGET].mean())})
    return pd.DataFrame(rows)


def baseline_cv(tr) -> pd.DataFrame:
    """Deployable diagnostic baselines on the 5 expanding-window CV folds (fit rows only; DIAGNOSTIC ONLY)."""
    blocks = tr.cv_block.to_numpy(dtype=int)
    rows = []
    for k in range(int(blocks.max())):
        fit, held = tr[blocks <= k], tr[blocks == k + 1]
        yh = held[TARGET].to_numpy(float)
        last_day = pd.Timestamp(fit.local_date.max())
        cands = {"constant Train mean": np.full(len(held), fit[TARGET].mean()),
                 "constant Train median": np.full(len(held), fit[TARGET].median())}
        l28 = fit[fit.local_date > (last_day - pd.Timedelta(days=28)).strftime("%Y-%m-%d")]
        cands["constant mean of the last 28 Train dates"] = np.full(len(held), l28[TARGET].mean())
        for label, src in (("hour x weekday mean profile, all Train", fit),
                           ("hour x weekday mean profile, last 56 Train dates",
                            fit[fit.local_date > (last_day - pd.Timedelta(days=56)).strftime("%Y-%m-%d")])):
            prof = src.groupby(["day_of_week", "hour"])[TARGET].mean()
            pp = prof.reindex(pd.MultiIndex.from_arrays([held.day_of_week, held.hour])).to_numpy()
            cands[label] = np.where(np.isnan(pp), src[TARGET].mean(), pp)
        for name, pp in cands.items():
            m = np_metrics(yh, pp)
            rows.append({"baseline": name, "fold": k, "mae": m["mae"], "rmse": m["rmse"], "r2": m["r2"]})
    return pd.DataFrame(rows)

