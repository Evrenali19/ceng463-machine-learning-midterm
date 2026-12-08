"""Q3(e) validation residual analysis (D-035). residual = actual - predicted (people). Facts only."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.regression.data import PREDICTORS
from src.regression.metrics import regression_metrics

OCCUPANCY_BINS = [-0.5, 0.5, 10.5, 25.5, 50.5, 75.5, np.inf]
OCCUPANCY_LABELS = ["0", "1-10", "11-25", "26-50", "51-75", ">75"]
N_TOP = 20
N_DISTINCT_DATES = 10


def attach_features(preds: pd.DataFrame, X_val: pd.DataFrame) -> pd.DataFrame:
    feats = X_val.reset_index().rename(columns={"index": "row_id"})
    if "row_id" not in feats:
        feats = feats.rename(columns={feats.columns[0]: "row_id"})
    return preds.merge(feats, on="row_id", how="left", validate="many_to_one")


def large_residuals(p: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    cols = ["family", "row_id", "date", "local_date", "y_true", "y_pred", "residual", "abs_residual"] + PREDICTORS
    top, distinct = [], []
    for fam, g in p.groupby("family", sort=False):
        g = g.sort_values(["abs_residual", "row_id"], ascending=[False, True], kind="mergesort")
        t = g.head(N_TOP)[cols].copy()
        t.insert(1, "rank", np.arange(1, len(t) + 1))
        top.append(t)
        d = g.drop_duplicates("local_date").head(N_DISTINCT_DATES)[cols].copy()
        d.insert(1, "rank_distinct_dates", np.arange(1, len(d) + 1))
        distinct.append(d)
    return pd.concat(top, ignore_index=True), pd.concat(distinct, ignore_index=True)


def pattern_tables(p: pd.DataFrame) -> pd.DataFrame:
    q = p.assign(actual_bin=pd.cut(p.y_true, OCCUPANCY_BINS, labels=OCCUPANCY_LABELS).astype(str))
    rows = []
    for by in ("hour", "day_of_week", "month", "is_during_semester", "actual_bin"):
        g = q.groupby(["family", by], sort=True, observed=True)
        t = g.agg(n=("residual", "size"), mae=("abs_residual", "mean"), mean_residual=("residual", "mean"),
                  median_residual=("residual", "median"), max_abs_residual=("abs_residual", "max"),
                  mean_actual=("y_true", "mean"), mean_predicted=("y_pred", "mean")).reset_index()
        t = t.rename(columns={by: "group_value"})
        t.insert(1, "group_by", by)
        t["group_value"] = t.group_value.astype(str)
        rows.append(t)
    return pd.concat(rows, ignore_index=True)


def top_share(p: pd.DataFrame, top_n: int = 100) -> pd.DataFrame:
    """For the top-N |residual| rows per model: distribution over hour and actual-occupancy bin (counts)."""
    out = []
    for fam, g in p.groupby("family", sort=False):
        t = g.nlargest(top_n, "abs_residual")
        out.append({"family": fam, "top_n": top_n, "n_positive_residual": int((t.residual > 0).sum()),
                    "n_negative_residual": int((t.residual < 0).sum()), "n_distinct_dates": int(t.local_date.nunique()),
                    "most_common_hours": " ".join(str(h) for h in t.hour.value_counts().head(5).index),
                    "most_common_dates": " ".join(t.local_date.value_counts().head(5).index),
                    "n_during_semester": int(t.is_during_semester.sum())})
    return pd.DataFrame(out)


def clipping_intervention(p: pd.DataFrame) -> pd.DataFrame:
    """Separate, labelled intervention: predictions clipped at 0 (not used for selection or main results)."""
    rows = []
    for fam, g in p.groupby("family", sort=False):
        raw = regression_metrics(g.y_true, g.y_pred)
        clip = regression_metrics(g.y_true, np.clip(g.y_pred, 0, None))
        rows.append({"family": fam, "n_negative_predictions": raw["n_negative_predictions"],
                     "min_prediction": raw["min_prediction"], "mae_unclipped": raw["mae"], "mae_clipped_at_0": clip["mae"],
                     "rmse_unclipped": raw["rmse"], "rmse_clipped_at_0": clip["rmse"], "r2_unclipped": raw["r2"],
                     "r2_clipped_at_0": clip["r2"], "note": "INTERVENTION (D-035): not used for selection or main tables"})
    return pd.DataFrame(rows)
