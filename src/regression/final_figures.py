"""Phase 8 figures (PNG 300 dpi + vector PDF) from SAVED outputs only. Colours / markers as in Phase 6
(``src/regression/figures.py``); partitions: Train blue, Validation orange, Test aqua (with different markers)."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from src.protocol.figures import GRID, TEXT, TEXT2, _style  # noqa: E402
from src.regression.figures import COLORS, MARKERS, PART_COLORS, _grid, _save  # noqa: E402
from src.regression.models import FAMILIES, FAMILY_NAMES  # noqa: E402

PART_MARKERS = {"train": "o", "validation": "s", "test": "D"}
PART_LABEL = {"train": "Train (2015-08-14 – 2016-09-10)", "validation": "Validation (2016-09-11 – 2016-11-17)",
              "test": "Test (2016-11-18 – 2017-03-18)"}


def _name(f, selected):
    return FAMILY_NAMES[f] + (" (official selection)" if f == selected else "")


def model_comparison(uni: pd.DataFrame, selected: str, base, captions):
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.0), sharey=True)
    u = uni.set_index("family").loc[FAMILIES[::-1]]
    y = np.arange(len(u))
    for ax, m, lab in zip(axes, ("mae", "rmse", "r2"), ("MAE (people)", "RMSE (people)", "R² (dimensionless)")):
        for i, f in enumerate(u.index):
            ax.errorbar(u.loc[f, f"cv_{m}"], y[i] + 0.25, xerr=u.loc[f, f"cv_{m}_sd"], fmt="o", color=TEXT2, ms=4,
                        capsize=2.5, lw=1)
            ax.plot(u.loc[f, f"val_{m}"], y[i], marker="s", ls="none", mfc="white", mec=COLORS[f], mew=1.5, ms=6.5)
            ax.plot(u.loc[f, f"test_{m}"], y[i] - 0.25, marker=MARKERS[f], ls="none", color=COLORS[f], ms=7.5)
        if m == "r2":
            ax.axvline(0, color=TEXT2, lw=0.9, ls=":")
        ax.set_xlabel(lab, fontsize=8.5, color=TEXT2)
        ax.set_title({"mae": "MAE (lower is better)", "rmse": "RMSE (lower is better)", "r2": "R² (higher is better)"}[m],
                     loc="left", fontsize=10, color=TEXT)
        _grid(ax, "x")
    axes[0].set_yticks(y, [_name(f, selected).replace(" (", "\n(") for f in u.index], fontsize=8)
    h = [plt.Line2D([], [], marker="o", color=TEXT2, lw=1, ms=4, label="Train CV: mean ± SD over 5 expanding-window folds"),
         plt.Line2D([], [], marker="s", mfc="white", mec=TEXT2, ls="none", label="Validation (9,325 rows)"),
         plt.Line2D([], [], marker="D", color=TEXT2, ls="none", label="Test (9,304 rows, one-time)")]
    fig.legend(handles=h, frameon=False, fontsize=8, ncols=3, loc="lower center", bbox_to_anchor=(0.5, -0.05))
    fig.suptitle("Q3 regression: cross-validation, validation and test error of the six frozen models", x=0.01,
                 ha="left", fontsize=10.5, color=TEXT)
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    _save(fig, base, captions, "MAE, RMSE and R² of the six frozen Phase 6 models: Train expanding-window CV (mean ± SD), "
                               "Validation and the one-time Test evaluation. All models fitted on Train only. Dotted line: "
                               "R² = 0. Values: analysis/unified_cv_val_test_comparison.csv.")


def _hex(ax, x, y, lim, label_x, label_y):
    hb = ax.hexbin(x, y, gridsize=55, bins="log", cmap="Greys", mincnt=1, extent=(lim[0], lim[1], lim[0], lim[1]),
                   linewidths=0)
    return hb


def rf_scatter(t: pd.DataFrame, name: str, base, captions):
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11.0, 4.6))
    lim = (-2, max(t.y_true.max(), t.y_pred.max()) + 3)
    hb = a1.hexbin(t.y_true, t.y_pred, gridsize=55, bins="log", cmap="Greys", mincnt=1, linewidths=0)
    a1.plot(lim, lim, color="#c8312c", lw=1.2, label="perfect prediction (predicted = actual)")
    a1.set_xlim(lim)
    a1.set_ylim(lim)
    a1.set_xlabel("actual number of people", fontsize=8.5, color=TEXT2)
    a1.set_ylabel("predicted number of people", fontsize=8.5, color=TEXT2)
    a1.set_title(f"{name}: actual vs predicted (test)", loc="left", fontsize=10, color=TEXT)
    a1.legend(frameon=False, fontsize=7.5, loc="upper left")
    a2.hexbin(t.y_pred, t.residual, gridsize=55, bins="log", cmap="Greys", mincnt=1, linewidths=0)
    a2.axhline(0, color="#c8312c", lw=1.2, label="zero residual")
    a2.axhline(t.residual.mean(), color="#1b64be", lw=1.2, ls="--", label=f"mean residual {t.residual.mean():.2f}")
    a2.set_xlabel("predicted number of people", fontsize=8.5, color=TEXT2)
    a2.set_ylabel("residual = actual − predicted (people)", fontsize=8.5, color=TEXT2)
    a2.set_title(f"{name}: residual vs predicted (test)", loc="left", fontsize=10, color=TEXT)
    a2.legend(frameon=False, fontsize=7.5, loc="upper left")
    for ax in (a1, a2):
        _grid(ax, "both")
    cb = fig.colorbar(hb, ax=[a1, a2], fraction=0.025, pad=0.02)
    cb.set_label("rows per hexagon (log scale)", fontsize=8, color=TEXT2)
    _save(fig, base, captions, f"{name} (official pre-test selection) on the test partition (9,304 rows). Left: predicted "
                               "vs actual number of people (hexagonal bins, log count; red line = perfect prediction). "
                               "Right: residual (actual − predicted) vs prediction; negative residual = overprediction. "
                               "Values: evaluation/test_predictions.csv.")


def rf_distributions(t: pd.DataFrame, v: pd.DataFrame, name: str, base, captions):
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11.0, 3.9))
    rb = np.arange(np.floor(min(t.residual.min(), v.residual.min()) / 2) * 2,
                   np.ceil(max(t.residual.max(), v.residual.max()) / 2) * 2 + 2, 2)
    ab = np.arange(0, np.ceil(max(t.abs_residual.max(), v.abs_residual.max())) + 2, 2)
    for d, part in ((v, "validation"), (t, "test")):
        a1.hist(d.residual, bins=rb, density=True, histtype="step", lw=1.6, color=PART_COLORS[part],
                label=f"{part}: mean {d.residual.mean():.2f}, median {d.residual.median():.2f}")
        a2.hist(d.abs_residual, bins=ab, density=True, histtype="step", lw=1.6, color=PART_COLORS[part],
                label=f"{part}: MAE {d.abs_residual.mean():.2f}, median {d.abs_residual.median():.2f}")
        a1.axvline(d.residual.mean(), color=PART_COLORS[part], ls="--", lw=1)
    a1.axvline(0, color=TEXT2, lw=0.9, ls=":")
    a1.set_xlabel("residual = actual − predicted (people; 2-people bins)", fontsize=8.5, color=TEXT2)
    a2.set_xlabel("absolute error |actual − predicted| (people; 2-people bins)", fontsize=8.5, color=TEXT2)
    for ax, title in ((a1, "Residual distribution"), (a2, "Absolute-error distribution")):
        ax.set_ylabel("density (fraction of rows per person)", fontsize=8.5, color=TEXT2)
        ax.set_title(f"{name}: {title.lower()}", loc="left", fontsize=10, color=TEXT)
        ax.legend(frameon=False, fontsize=7.5)
        _grid(ax)
    fig.tight_layout()
    _save(fig, base, captions, f"{name}: distribution of residuals (left; dashed = mean, dotted = 0) and of absolute "
                               "errors (right) on Validation and Test, normalized to density because the partitions differ "
                               "slightly in size. Values: analysis/rf_residual_summary.csv.")


def temporal(daily: pd.DataFrame, name: str, base, captions):
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(12.0, 6.2), sharex=True)
    for part in ("validation", "test"):
        g = daily[daily.partition == part].copy()
        g.index = pd.to_datetime(g.local_date)
        g = g.reindex(pd.date_range(g.index.min(), g.index.max(), freq="D"))  # missing dates -> NaN: lines break at gaps
        x = g.index
        a1.plot(x, g.mean_actual, color=PART_COLORS[part], lw=1.4, marker=".", ms=4, label=f"{part}: daily mean actual")
        a1.plot(x, g.mean_predicted, color=PART_COLORS[part], lw=1.2, ls="--", label=f"{part}: daily mean predicted")
        a2.bar(x, g.mean_residual, color=PART_COLORS[part], width=0.8, label=f"{part}: daily mean residual")
    b = pd.to_datetime(daily[daily.partition == "test"].local_date.min())
    for ax in (a1, a2):
        ax.axvline(b - pd.Timedelta(hours=12), color=TEXT2, lw=0.9, ls=":")
        _grid(ax)
    a1.text(b, a1.get_ylim()[1] * 0.97, "  test period starts", fontsize=7.5, color=TEXT2, va="top")
    a2.axhline(0, color=TEXT2, lw=0.8)
    a1.set_ylabel("number of people\n(daily mean over observations)", fontsize=8.5, color=TEXT2)
    a2.set_ylabel("mean residual (people)\nactual − predicted", fontsize=8.5, color=TEXT2)
    a1.set_title(f"{name}: daily mean actual vs predicted occupancy", loc="left", fontsize=10, color=TEXT)
    a2.set_title(f"{name}: daily mean residual (negative = overprediction)", loc="left", fontsize=10, color=TEXT)
    a1.legend(frameon=False, fontsize=7.5, ncols=2, loc="upper right")
    a2.legend(frameon=False, fontsize=7.5, loc="lower right")
    fig.tight_layout()
    _save(fig, base, captions, f"{name}: daily mean of actual and predicted number of people (top) and daily mean residual "
                               "(bottom) over Validation and Test dates (local calendar dates; breaks in the lines and missing "
                               "bars = dates without observations, e.g. most of late January to late February 2017). Values: analysis/rf_daily_residual_trend.csv.")


def subgroups(grp: pd.DataFrame, name: str, base, captions):
    specs = [("hour", "local hour of day", None), ("day_name", "day of week", ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]),
             ("year_month", "calendar month (test period)", None),
             ("actual_range", "observed number of people (bin)", ["0", "1-10", "11-25", "26-50", "51-75", ">75"])]
    fig, axes = plt.subplots(2, 2, figsize=(12.0, 7.0))
    g = grp[grp.partition == "test"]
    for ax, (by, lab, order) in zip(axes.ravel(), specs):
        s = g[g.group_by == by].copy()
        if order:
            s = s.set_index("group").reindex([o for o in order if o in set(s.group)]).reset_index()
        x = np.arange(len(s))
        ax.bar(x, s.mae, color="#6a4ce2", width=0.7, label="MAE")
        ax.plot(x, s.mean_residual, marker="o", color="#f47230", lw=1.3, ms=4, label="mean residual (actual − predicted)")
        ax.axhline(0, color=TEXT2, lw=0.8)
        ax.set_xticks(x, [str(v) for v in s.group], fontsize=7.5, rotation=0 if by != "year_month" else 0)
        ax.set_xlabel(lab, fontsize=8.5, color=TEXT2)
        ax.set_ylabel("people", fontsize=8.5, color=TEXT2)
        ax.set_title(f"by {lab}", loc="left", fontsize=9.5, color=TEXT)
        _grid(ax)
    axes[0, 0].legend(frameon=False, fontsize=7.5, loc="upper left")
    fig.suptitle(f"{name}: test error by subgroup (bars = MAE; line = mean residual, negative = overprediction)", x=0.01,
                 ha="left", fontsize=10.5, color=TEXT)
    fig.tight_layout()
    _save(fig, base, captions, f"{name}: test MAE (bars) and mean residual (line; negative = overprediction) by hour, day of "
                               "week, calendar month and observed-occupancy bin. Group sizes (n) are in the CSV tables; the bins 51-75 "
                               "(35 rows) and >75 (2 rows) are small. "
                               "Values: analysis/rf_errors_by_*.csv.")


def distribution_shift(parts: dict, by_hour: pd.DataFrame, by_dow: pd.DataFrame, monthly: pd.DataFrame, base, captions):
    fig, axes = plt.subplots(2, 2, figsize=(12.0, 7.4))
    a1, a2, a3, a4 = axes.ravel()
    bins = np.arange(0, max(df.number_people.max() for df in parts.values()) + 5, 5)
    for p, df in parts.items():
        a1.hist(df.number_people, bins=bins, density=True, histtype="step", lw=1.6, color=PART_COLORS[p],
                label=f"{p}: mean {df.number_people.mean():.2f}, median {df.number_people.median():.0f}, "
                      f"zero {100 * (df.number_people == 0).mean():.1f} %")
        h = by_hour[by_hour.partition == p]
        a2.plot(h.hour, h["mean"], marker=PART_MARKERS[p], color=PART_COLORS[p], lw=1.4, ms=4, label=p)
        d = by_dow[by_dow.partition == p]
        a4.plot(d.day_of_week, d["mean"], marker=PART_MARKERS[p], color=PART_COLORS[p], lw=1.4, ms=5, label=p)
    for p in ("train", "validation", "test"):
        m = monthly[monthly.partition == p]
        a3.plot(pd.to_datetime(m.year_month + "-15"), m["mean"], marker=PART_MARKERS[p], color=PART_COLORS[p], lw=1.4,
                ms=5, label=p)
    a1.set_xlabel("number of people (5-people bins)", fontsize=8.5, color=TEXT2)
    a1.set_ylabel("density", fontsize=8.5, color=TEXT2)
    a1.set_title("Target distribution", loc="left", fontsize=10, color=TEXT)
    a2.set_xlabel("local hour of day", fontsize=8.5, color=TEXT2)
    a2.set_title("Mean number of people by hour", loc="left", fontsize=10, color=TEXT)
    import matplotlib.dates as mdates
    a3.xaxis.set_major_locator(mdates.MonthLocator(bymonth=[1, 4, 7, 10]))
    a3.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
    a3.set_xlabel("calendar month", fontsize=8.5, color=TEXT2)
    a3.set_title("Monthly mean number of people (all dates)", loc="left", fontsize=10, color=TEXT)
    a4.set_xticks(range(7), ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"])
    a4.set_xlabel("day of week", fontsize=8.5, color=TEXT2)
    a4.set_title("Mean number of people by day of week", loc="left", fontsize=10, color=TEXT)
    for ax in (a2, a3, a4):
        ax.set_ylabel("mean number of people", fontsize=8.5, color=TEXT2)
    for ax in (a1, a2, a3, a4):
        ax.legend(frameon=False, fontsize=7.3)
        _grid(ax)
    fig.suptitle("Gym Crowdedness: Train / Validation / Test target distributions (observed; no cause asserted)", x=0.01,
                 ha="left", fontsize=10.5, color=TEXT)
    fig.tight_layout()
    _save(fig, base, captions, "Observed number of people in the three chronological partitions: distribution (top left), "
                               "mean by local hour (top right), monthly mean over the whole period (bottom left) and mean by "
                               "day of week (bottom right). Descriptive; differences are measured, not explained. Values: "
                               "analysis/target_distribution_comparison.csv, target_by_hour.csv, target_by_month.csv, "
                               "target_by_day_of_week.csv.")


def all_models_test(pred: pd.DataFrame, metrics: pd.DataFrame, selected: str, base, captions):
    fig, axes = plt.subplots(2, 3, figsize=(12.6, 7.8), sharex=True, sharey=True)
    lo = min(pred.y_pred.min(), 0) - 3
    hi = max(pred.y_true.max(), pred.y_pred.max()) + 3
    m = metrics.set_index("family")
    for ax, f in zip(axes.ravel(), FAMILIES):
        g = pred[pred.family == f]
        ax.hexbin(g.y_true, g.y_pred, gridsize=45, bins="log", cmap="Greys", mincnt=1, linewidths=0,
                  extent=(lo, hi, lo, hi))
        ax.plot([lo, hi], [lo, hi], color="#c8312c", lw=1)
        ax.axhline(0, color=TEXT2, lw=0.6, ls=":")
        ax.set_title(f"{_name(f, selected)}\nMAE {m.loc[f, 'mae']:.2f} · RMSE {m.loc[f, 'rmse']:.2f} · R² {m.loc[f, 'r2']:.3f}",
                     loc="left", fontsize=8.5, color=TEXT, fontweight="bold" if f == selected else "normal")
        _grid(ax, "both")
    for ax in axes[-1]:
        ax.set_xlabel("actual number of people", fontsize=8.5, color=TEXT2)
    for ax in axes[:, 0]:
        ax.set_ylabel("predicted number of people", fontsize=8.5, color=TEXT2)
    fig.tight_layout()
    _save(fig, base, captions, "Predicted vs actual number of people on the test partition for all six frozen models "
                               "(hexagonal bins, log count; red line = perfect prediction; dotted line = 0, predictions "
                               "below it are negative and unclipped). Values: evaluation/test_predictions.csv.")
