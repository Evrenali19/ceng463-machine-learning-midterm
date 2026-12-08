"""Phase 6 figures (PNG 300 dpi + vector PDF), generated from the saved result tables.

Model colours (validated all-pairs, light mode): OLS aqua, Ridge yellow, Lasso green, Decision Tree red,
Random Forest violet (DT / RF as in Phase 5); Dummy = neutral grey. Aqua and yellow are below 3:1 contrast, so
markers differ per model and values are printed where needed. Representations use the first three slots
(blue / orange / aqua) with different markers. Training curves are grey.
"""

from __future__ import annotations

import matplotlib
import matplotlib.ticker

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

from src.protocol.figures import GRID, TEXT, TEXT2, _style  # noqa: E402
from src.regression.models import FAMILIES, FAMILY_NAMES  # noqa: E402

COLORS = {"dummy": "#4d4d4d", "ols": "#00b894", "ridge": "#f2a600", "lasso": "#008a17",
          "decision_tree": "#ec4647", "random_forest": "#6a4ce2"}
MARKERS = {"dummy": "X", "ols": "o", "ridge": "s", "lasso": "^", "decision_tree": "D", "random_forest": "v"}
REP_COLORS = {"linear_raw": "#257de0", "linear_onehot": "#f47230", "linear_cyclical": "#00b894"}
REP_MARKERS = {"linear_raw": "o", "linear_onehot": "s", "linear_cyclical": "^"}
REP_LABELS = {"linear_raw": "linear_raw (9 scaled columns)", "linear_onehot": "linear_onehot (one-hot hour / weekday / month)",
              "linear_cyclical": "linear_cyclical (sin / cos)"}
PART_COLORS = {"train": "#257de0", "validation": "#f47230", "test": "#00b894"}
GROUP_COLORS = {"hour (one-hot)": "#257de0", "day_of_week (one-hot)": "#00b894", "month (one-hot)": "#f2a600",
                "timestamp, temperature, flags": "#008a17"}
TRAIN_GREY = "#8c8c8c"
METRIC_LABEL = {"mae": "MAE (people)", "rmse": "RMSE (people)", "r2": "R² (dimensionless)"}
DIVERGING = LinearSegmentedColormap.from_list("blue_grey_red", ["#1b64be", "#f0f0f0", "#c8312c"])


def _save(fig, base, captions: list, caption: str):
    fig.savefig(base.with_suffix(".png"), dpi=300, bbox_inches="tight")
    fig.savefig(base.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(fig)
    captions.append({"figure": base.name, "files": [base.with_suffix(".png").name, base.with_suffix(".pdf").name],
                     "caption": caption})


def _grid(ax, axis="y"):
    ax.grid(True, axis=axis, color=GRID, lw=0.7, zorder=0)
    ax.set_axisbelow(True)
    _style(ax)


def _log_x(ax):
    ax.set_xscale("log")
    ax.xaxis.set_major_locator(matplotlib.ticker.LogLocator(numticks=12))
    ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())


def coef_group(feature: str) -> str:
    return {"hour": "hour (one-hot)", "day_of_week": "day_of_week (one-hot)", "month": "month (one-hot)"}.get(
        feature, "timestamp, temperature, flags")


# --------------------------------------------------------------------------- audit / protocol
def target_distribution(y: pd.Series, by_hour: pd.DataFrame, base, captions):
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 3.8), layout="constrained")
    a1.hist(y, bins=np.arange(-0.5, y.max() + 1.5, 1), color="#257de0", edgecolor="none", zorder=3)
    a1.axvline(y.mean(), color=TEXT, lw=1, ls="--")
    a1.axvline(y.median(), color=TEXT, lw=1, ls=":")
    a1.text(y.mean() + 1.5, a1.get_ylim()[1] * 0.92, f"mean {y.mean():.2f}", fontsize=7.5, color=TEXT)
    a1.text(y.median() + 1.5, a1.get_ylim()[1] * 0.84, f"median {y.median():g}", fontsize=7.5, color=TEXT)
    a1.set_xlabel("number_people (people; one bar per integer value)", fontsize=8.5, color=TEXT)
    a1.set_ylabel("rows", fontsize=8.5, color=TEXT)
    a1.set_title(f"Target distribution (all {len(y):,} rows)", fontsize=10, color=TEXT, loc="left")
    _grid(a1)
    h = by_hour
    a2.fill_between(h.hour, h["25%"], h["75%"], color="#257de0", alpha=0.18, lw=0, label="interquartile range")
    a2.plot(h.hour, h["mean"], color="#257de0", marker="o", ms=3.5, lw=1.6, label="mean")
    a2.plot(h.hour, h["50%"], color="#1b64be", ls=":", lw=1.2, label="median")
    a2.set_xticks(range(0, 24, 2))
    a2.set_xlabel("hour of day (local time)", fontsize=8.5, color=TEXT)
    a2.set_ylabel("number_people (people)", fontsize=8.5, color=TEXT)
    a2.set_title("Target by hour of day (all rows)", fontsize=10, color=TEXT, loc="left")
    a2.legend(frameon=False, fontsize=7.5, loc="upper left")
    _grid(a2)
    _save(fig, base, captions, "Left: distribution of the target number_people over all rows (integer counts; dashed = "
          "mean, dotted = median). Right: mean, median and interquartile range of number_people by local hour of day. "
          "Descriptive audit before the split (audit/target_by_hour.csv).")


def correlation_heatmap(corr: pd.DataFrame, base, captions):
    cols = list(corr.columns)
    fig, ax = plt.subplots(figsize=(7.6, 6.4), layout="constrained")
    im = ax.imshow(corr.to_numpy(), cmap=DIVERGING, vmin=-1, vmax=1)
    for i in range(len(cols)):
        for j in range(len(cols)):
            v = corr.iloc[i, j]
            ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=6.8, color="white" if abs(v) > 0.6 else TEXT)
    ax.set_xticks(range(len(cols)), cols, rotation=45, ha="right", fontsize=7.5)
    ax.set_yticks(range(len(cols)), cols, fontsize=7.5)
    ax.tick_params(colors=TEXT2, length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    cb = fig.colorbar(im, ax=ax, shrink=0.8)
    cb.set_label("Pearson r", fontsize=8, color=TEXT)
    cb.ax.tick_params(labelsize=7, colors=TEXT2)
    ax.set_title("Pearson correlation: target and predictors (all rows)", fontsize=10, color=TEXT, loc="left")
    _save(fig, base, captions, "Pearson correlation matrix of number_people and the 9 predictors over all rows "
          "(descriptive audit; Spearman values in audit/correlation_matrix_spearman.csv). Diverging scale: blue negative, "
          "grey 0, red positive.")


def temporal_coverage(daily: pd.DataFrame, manifest: pd.DataFrame, gaps: pd.DataFrame, base, captions):
    part = manifest.drop_duplicates("local_date").set_index("local_date").partition
    d = daily.assign(partition=daily.local_date.map(part), day=pd.to_datetime(daily.local_date))
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(11, 5.4), sharex=True, layout="constrained",
                                 gridspec_kw={"height_ratios": [2, 1]})
    for p, col in PART_COLORS.items():
        g = d[d.partition == p]
        a1.bar(g.day, g.n_rows, width=1.0, color=col, lw=0, label=f"{p} ({int(g.n_rows.sum()):,} rows, {len(g)} dates)", zorder=3)
        a2.bar(g.day, g.n_distinct_hours, width=1.0, color=col, lw=0, zorder=3)
    for gp in gaps[gaps.gap_hours > 24].itertuples():
        s, e = pd.to_datetime(gp.gap_start_local[:10]), pd.to_datetime(gp.gap_end_local[:10])
        a1.axvspan(s, e, color="#e7e7e7", zorder=1, lw=0)
        a1.text(s + (e - s) / 2, 205, f"{gp.gap_hours / 24:.0f} d gap",
                ha="center", fontsize=6.5, color=TEXT2, rotation=90, va="top")
    a1.set_ylim(0, 215)
    a1.set_ylabel("rows per local date", fontsize=8.5, color=TEXT)
    a1.set_title("Observations per local date and chronological partitions (row counts only)", fontsize=10,
                 color=TEXT, loc="left")
    a1.legend(frameon=False, fontsize=7.5, loc="upper left", ncols=3)
    a2.set_ylabel("distinct hours\nwith rows", fontsize=8.5, color=TEXT)
    a2.set_ylim(0, 25)
    for a in (a1, a2):
        _grid(a)
    _save(fig, base, captions, "Top: number of observations per local date, coloured by the frozen chronological "
          "partition (D-030); grey bands = gaps longer than 24 h. Bottom: number of distinct hours of day with at least "
          "one observation per date. Row counts only (no target values). Values: audit/daily_coverage.csv.")


def cv_scheme(manifest: pd.DataFrame, base, captions):
    m = manifest.drop_duplicates("local_date").copy()
    m["day"] = pd.to_datetime(m.local_date)
    roles = {"fit": "#257de0", "heldout": "#f47230", "unused": "#e7e7e7"}
    fig, ax = plt.subplots(figsize=(11, 3.4), layout="constrained")
    n_f = len([c for c in m.columns if c.endswith("_role")])
    for k in range(n_f):
        tr = m[m.partition == "train"]
        for role, col in roles.items():
            g = tr[tr[f"fold{k}_role"] == role]
            ax.bar(g.day, 0.7, bottom=n_f - k - 0.35, width=1.0, color=col, lw=0, label=role if k == 0 else None)
    for p, col in (("validation", PART_COLORS["validation"]), ("test", PART_COLORS["test"])):
        g = m[m.partition == p]
        ax.bar(g.day, 0.7, bottom=-0.35, width=1.0, color=col, lw=0, alpha=0.55 if p == "validation" else 0.35)
        ax.text(g.day.min() + (g.day.max() - g.day.min()) / 2, 0, p, ha="center", va="center", fontsize=7.5, color=TEXT)
    ax.set_yticks([n_f - k for k in range(n_f)] + [0], [f"fold {k}" for k in range(n_f)] + ["partitions"], fontsize=8)
    ax.legend(handles=[plt.Rectangle((0, 0), 1, 1, color=c) for c in ("#257de0", "#f47230")],
              labels=["fit rows (Train)", "held-out rows (Train)"], frameon=False, fontsize=7.5, loc="upper right",
              bbox_to_anchor=(1, 1.18), ncols=2)
    ax.set_title("Expanding-window CV inside Train (whole local dates)", fontsize=10, color=TEXT, loc="left")
    _grid(ax, "x")
    _save(fig, base, captions, "Day-aligned expanding-window cross-validation in the training partition (D-030): fold k "
          "fits on blocks 0..k (blue) and is evaluated on block k+1 (orange); later Train dates are unused in that fold. "
          "Validation and Test are never used for tuning. Values: splits/cv_fold_summary.csv.")


# --------------------------------------------------------------------------- model comparison
def model_comparison(comp: pd.DataFrame, base, captions):
    fams = [f for f in FAMILIES if f in set(comp.family)][::-1]
    c = comp.set_index("family").loc[fams]
    y = np.arange(len(fams))
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.9), sharey=True, layout="constrained")
    for ax, m in zip(axes, ("mae", "rmse", "r2")):
        for i, f in enumerate(fams):
            col = COLORS[f]
            ax.errorbar(c.loc[f, f"cv_{m}_mean"], i + 0.15, xerr=c.loc[f, f"cv_{m}_sd"], fmt=MARKERS[f], color=col,
                        ms=6, capsize=3, lw=1.3, zorder=3)
            ax.plot(c.loc[f, f"val_{m}"], i - 0.17, MARKERS[f], mfc="white", mec=col, mew=1.6, ms=7, zorder=3)
            ax.plot(c.loc[f, f"train_resub_{m}"], i, "|", color=TRAIN_GREY, ms=11, mew=2, zorder=2)
        ax.set_title(METRIC_LABEL[m], fontsize=10, color=TEXT, loc="left")
        _grid(ax, "x")
    for ax, m in zip(axes, ("mae", "rmse", "r2")):
        lo, hi = ax.get_xlim()
        for i, f in enumerate(fams):
            ax.text(hi, i, f"CV {c.loc[f, f'cv_{m}_mean']:.3f}\nval {c.loc[f, f'val_{m}']:.3f}", fontsize=6.5,
                    color=TEXT, va="center", ha="left")
    axes[0].set_yticks(y, [FAMILY_NAMES[f] for f in fams], fontsize=8.5)
    h = [plt.Line2D([], [], color=TEXT2, marker="o", ls="none", label="training CV, mean ± SD (5 expanding folds)"),
         plt.Line2D([], [], color=TEXT2, marker="o", mfc="white", ls="none", label="validation (refit on all Train)"),
         plt.Line2D([], [], color=TRAIN_GREY, marker="|", ms=10, mew=2, ls="none", label="training resubstitution (same refit)")]
    fig.legend(handles=h, loc="outside upper center", ncols=3, frameon=False, fontsize=8)
    _save(fig, base, captions, "MAE and RMSE (people) and R² of the selected configuration of each model: mean ± SD over "
          "the 5 expanding-window training CV folds (filled), validation after refitting on all training rows (open), "
          "training resubstitution of that refit (grey bar). Lower MAE / RMSE and higher R² are better. Values printed "
          "at the right (regression_model_comparison.csv).")


# --------------------------------------------------------------------------- regularization
def ridge_lasso_cv(summary: pd.DataFrame, selected: pd.DataFrame, base, captions):
    fig, axes = plt.subplots(2, 3, figsize=(13, 6.6), layout="constrained")
    sel = selected.set_index("family")
    for r, fam in enumerate(("ridge", "lasso")):
        s = summary[summary.family == fam]
        for c, m in enumerate(("mae", "rmse", "r2")):
            ax = axes[r, c]
            for rep in REP_COLORS:
                g = s[s.representation == rep].assign(a=lambda d: d.param_alpha.astype(float)).sort_values("a")
                ax.errorbar(g.a, g[f"{m}_mean"], yerr=g[f"{m}_sd"], color=REP_COLORS[rep], marker=REP_MARKERS[rep],
                            ms=4.5, lw=1.5, capsize=2.5, label=REP_LABELS[rep] + " — held-out")
                ax.plot(g.a, g[f"train_{m}_mean"], color=REP_COLORS[rep], ls="--", lw=1, alpha=0.8)
            if sel.loc[fam, "representation"] in REP_COLORS:
                ax.plot(float(sel.loc[fam, "param_alpha"]), sel.loc[fam, f"{m}_mean"], marker="*", ms=15,
                        color=COLORS[fam], mec=TEXT, mew=0.6, ls="none", zorder=5)
            _log_x(ax)
            ax.set_title(f"{FAMILY_NAMES[fam]}: {METRIC_LABEL[m]}", fontsize=9.5, color=TEXT, loc="left")
            if r == 1:
                ax.set_xlabel("alpha (log scale)", fontsize=8.5, color=TEXT)
            _grid(ax)
    h, l = axes[0, 0].get_legend_handles_labels()
    h += [plt.Line2D([], [], color=TEXT2, ls="--", label="training fold (mean)"),
          plt.Line2D([], [], color=TEXT2, marker="*", ms=12, ls="none", label="selected (lowest CV MAE)")]
    fig.legend(handles=h, loc="outside upper center", ncols=3, frameon=False, fontsize=7.8)
    _save(fig, base, captions, "Ridge (top) and Lasso (bottom): mean ± SD over the 5 training CV folds of held-out "
          "MAE, RMSE and R² (solid) and mean training-fold value (dashed) against alpha, one colour per representation. "
          "Star = configuration selected by mean CV MAE (D-032). Values: tuning/regression_cv_summary.csv.")


def coefficient_paths(paths: pd.DataFrame, psum: pd.DataFrame, rep: str, sel_alpha: dict, base, captions):
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.4), layout="constrained", gridspec_kw={"width_ratios": [1, 1, 0.8]})
    for ax, fam in zip(axes[:2], ("ridge", "lasso")):
        p = paths[(paths.model == fam) & (paths.representation == rep)]
        for col, g in p.groupby("column", sort=False):
            grp = coef_group(g.original_feature.iloc[0])
            ax.plot(g.alpha, g.coefficient, color=GROUP_COLORS[grp], lw=0.9, alpha=0.85)
        ax.axhline(0, color=TEXT2, lw=0.6)
        ax.axvline(sel_alpha[fam], color=COLORS[fam], lw=1.2, ls="--")
        ax.text(sel_alpha[fam], ax.get_ylim()[1], f" CV-selected\n alpha = {sel_alpha[fam]:g}", fontsize=7, color=TEXT,
                va="top")
        _log_x(ax)
        ax.set_xlabel("alpha (log scale)", fontsize=8.5, color=TEXT)
        ax.set_ylabel("coefficient (people per SD of encoded column)", fontsize=8.5, color=TEXT)
        ax.set_title(f"{FAMILY_NAMES[fam]} coefficient paths ({rep})", fontsize=9.5, color=TEXT, loc="left")
        _grid(ax)
    ax = axes[2]
    l = psum[(psum.model == "lasso") & (psum.representation == rep)].sort_values("alpha")
    ax.plot(l.alpha, l.n_nonzero, color=COLORS["lasso"], marker="^", ms=3.5, lw=1.5)
    ax.axvline(sel_alpha["lasso"], color=COLORS["lasso"], lw=1.2, ls="--")
    _log_x(ax)
    ax.set_xlabel("alpha (log scale)", fontsize=8.5, color=TEXT)
    ax.set_ylabel("non-zero coefficients", fontsize=8.5, color=TEXT)
    ax.set_title(f"Lasso: non-zero coefficients (of {int(l.n_coefficients.iloc[0])})", fontsize=9.5, color=TEXT, loc="left")
    _grid(ax)
    h = [plt.Line2D([], [], color=c, lw=2, label=g) for g, c in GROUP_COLORS.items()]
    fig.legend(handles=h, loc="outside upper center", ncols=4, frameon=False, fontsize=8, title="encoded columns of",
               title_fontsize=8)
    _save(fig, base, captions, f"Ridge and Lasso coefficients of every encoded column ({rep}, standardized columns) "
          "against alpha, each fitted on all training rows; colour = original predictor group; dashed line = alpha "
          "selected by CV MAE. Right: number of non-zero Lasso coefficients. Values: "
          "regularization/ridge_lasso_coefficient_paths.csv, regularization/coefficient_path_summary.csv.")


def coefficient_comparison(cmp: pd.DataFrame, info: dict, base, captions):
    c = cmp.copy()
    c["order"] = np.arange(len(c))
    c = c.iloc[::-1]
    y = np.arange(len(c))
    fig, ax = plt.subplots(figsize=(7.5, max(5, 0.17 * len(c) + 1.2)), layout="constrained")
    for fam, off in (("ols", 0.25), ("ridge", 0.0), ("lasso", -0.25)):
        ax.plot(c[f"{fam}_coefficient"], y + off, MARKERS[fam], color=COLORS[fam], ms=4, ls="none",
                label=f"{FAMILY_NAMES[fam]}" + (f" (alpha = {info[fam]['alpha']:g})" if fam != "ols" else
                                                (" (minimum-norm; not unique)" if not info["ols_coefficients_unique"] else "")))
    ax.axvline(0, color=TEXT2, lw=0.6)
    ax.set_yticks(y, c.column, fontsize=6.3)
    ax.set_xlabel("coefficient (people per SD of encoded column)", fontsize=8.5, color=TEXT)
    ax.set_title(f"OLS vs Ridge vs Lasso coefficients ({c.representation.iloc[0]}, all Train rows)", fontsize=9.5,
                 color=TEXT, loc="left")
    ax.legend(frameon=True, facecolor="white", edgecolor="none", fontsize=7.5, loc="upper right")
    _grid(ax, "x")
    _save(fig, base, captions, "Coefficients of OLS, Ridge and Lasso (CV-selected alpha) on the same standardized encoded "
          f"columns, each fitted on all training rows. Design rank with intercept {info['design']['rank_with_intercept']} of "
          f"{info['design']['n_columns_plus_intercept']} columns: OLS coefficients are the minimum-norm least-squares "
          "solution when the rank is deficient. Values: regularization/ridge_lasso_coefficient_analysis.csv.")


# --------------------------------------------------------------------------- complexity
def complexity_curve(s: pd.DataFrame, experiment: str, base, captions, folds: pd.DataFrame | None = None):
    g = s[s.experiment == experiment].copy()
    is_dt = experiment == "decision_tree_max_depth"
    g["x"] = g.complexity_value.map(lambda v: 27 if str(v) in ("None", "nan") else int(float(v)))
    g = g.sort_values("x")
    col = COLORS["decision_tree"] if is_dt else COLORS["ols"]
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.9), layout="constrained")
    for ax, m in zip(axes, ("mae", "rmse", "r2")):
        if is_dt or folds is None:
            ax.fill_between(g.x, g[f"{m}_mean"] - g[f"{m}_sd"], g[f"{m}_mean"] + g[f"{m}_sd"], color=col, alpha=0.15, lw=0)
            lab = "held-out CV fold (mean ± SD)"
        else:  # polynomial: individual folds (an SD band would cross zero on the log axis)
            fv = folds[folds.config_id.isin(g.config_id)].merge(g[["config_id", "x"]], on="config_id")
            ax.plot(fv.x, fv[m], "o", mfc="none", mec=col, ms=4, alpha=0.8, ls="none",
                    label="held-out, individual folds" if m == "mae" else None)
            lab = "held-out CV fold (mean)"
        ax.plot(g.x, g[f"{m}_mean"], color=col, marker="o", ms=3.5, lw=1.6, label=lab)
        ax.plot(g.x, g[f"train_{m}_mean"], color=TRAIN_GREY, marker="s", ms=3, lw=1.3, ls="--", label="training fold (mean)")
        ax.set_title(METRIC_LABEL[m], fontsize=10, color=TEXT, loc="left")
        if is_dt:
            ticks = [1, 3, 5, 8, 10, 12, 15, 20, 25, 27]
            ax.set_xticks(ticks, [str(t) if t != 27 else "None" for t in ticks])
            ax.set_xlabel("max_depth (min_samples_leaf = 1, ccp_alpha = 0)", fontsize=8.5, color=TEXT)
        else:
            ax.set_xticks(g.x, [f"{int(v)}\n({int(n)} cols)" for v, n in zip(g.x, g.n_model_columns)])
            ax.set_xlabel("polynomial degree (columns after expansion)", fontsize=8.5, color=TEXT)
            if m != "r2" and g[f"{m}_mean"].max() > 5 * g[f"train_{m}_mean"].max():
                ax.set_yscale("log")
            if m == "r2" and g["r2_mean"].min() < -1:
                ax.set_yscale("symlog", linthresh=1)
        _grid(ax)
    axes[0].legend(frameon=False, fontsize=7.5)
    what = ("Decision tree regressor (tree_raw), max_depth 1–25 and None" if is_dt else
            "OLS on polynomial features (degree 1–4) of the 9 raw predictors, expanded and scaled inside each fit set")
    spread = "mean ± SD" if is_dt else "mean and individual folds; log y-axis for MAE / RMSE, symlog for R²"
    _save(fig, base, captions, f"{what}: held-out CV error ({spread}; 5 expanding-window folds) and mean "
          "training-fold error. The vertical distance is the train–CV gap (complexity/complexity_curve_data.csv). "
          "Descriptive (D-033); not used for selection.")


# --------------------------------------------------------------------------- residuals
def _panels(n):
    return plt.subplots(2, 3, figsize=(12.5, 7.4), layout="constrained")


def actual_vs_predicted(preds: pd.DataFrame, comp: pd.DataFrame, base, captions):
    fams = [f for f in FAMILIES if f in set(preds.family)]
    lim = (min(preds.y_pred.min(), 0) - 3, max(preds.y_true.max(), preds.y_pred.max()) + 3)
    fig, axes = _panels(len(fams))
    c = comp.set_index("family")
    for ax, f in zip(axes.ravel(), fams):
        g = preds[preds.family == f]
        ax.hexbin(g.y_true, g.y_pred, gridsize=45, extent=(*lim, *lim), mincnt=1, cmap="Greys", bins="log", linewidths=0)
        ax.plot(lim, lim, color=COLORS[f], lw=1.2)
        ax.set_xlim(lim), ax.set_ylim(lim)
        ax.set_title(f"{FAMILY_NAMES[f]}  (val MAE {c.loc[f, 'val_mae']:.2f}, R² {c.loc[f, 'val_r2']:.3f})", fontsize=9,
                     color=TEXT, loc="left")
        ax.set_xlabel("actual (people)", fontsize=8, color=TEXT)
        ax.set_ylabel("predicted (people)", fontsize=8, color=TEXT)
        ax.set_aspect("equal")
        _grid(ax, "both")
    _save(fig, base, captions, "Validation: predicted vs actual number of people for each selected model refitted on all "
          "training rows (hexagonal bins, grey scale = log count of rows; line = perfect prediction). Negative "
          "predictions are shown unclipped. Values: validation/validation_predictions.csv.")


def residuals_vs_predicted(preds: pd.DataFrame, base, captions):
    fams = [f for f in FAMILIES if f in set(preds.family)]
    xl = (preds.y_pred.min() - 3, preds.y_pred.max() + 3)
    yl = (preds.residual.min() - 3, preds.residual.max() + 3)
    fig, axes = _panels(len(fams))
    for ax, f in zip(axes.ravel(), fams):
        g = preds[preds.family == f]
        ax.hexbin(g.y_pred, g.residual, gridsize=45, extent=(*xl, *yl), mincnt=1, cmap="Greys", bins="log", linewidths=0)
        ax.axhline(0, color=COLORS[f], lw=1.2)
        ax.set_xlim(xl), ax.set_ylim(yl)
        ax.set_title(FAMILY_NAMES[f], fontsize=9, color=TEXT, loc="left")
        ax.set_xlabel("predicted (people)", fontsize=8, color=TEXT)
        ax.set_ylabel("residual = actual − predicted (people)", fontsize=8, color=TEXT)
        _grid(ax, "both")
    _save(fig, base, captions, "Validation residuals (actual − predicted, people) against predictions for each selected "
          "model (hexagonal bins, log count); line = zero residual. Values: validation/validation_predictions.csv.")


def residual_distribution(preds: pd.DataFrame, base, captions):
    fams = [f for f in FAMILIES if f in set(preds.family)]
    lo, hi = np.floor(preds.residual.min()), np.ceil(preds.residual.max())
    bins = np.arange(lo - 1, hi + 2, 2)
    fig, axes = _panels(len(fams))
    for ax, f in zip(axes.ravel(), fams):
        g = preds[preds.family == f]
        ax.hist(g.residual, bins=bins, color=COLORS[f], edgecolor="none", zorder=3)
        ax.axvline(0, color=TEXT, lw=0.8)
        ax.axvline(g.residual.mean(), color=TEXT, lw=0.8, ls="--")
        ax.set_title(f"{FAMILY_NAMES[f]}  (mean {g.residual.mean():+.2f}, SD {g.residual.std():.2f})", fontsize=9,
                     color=TEXT, loc="left")
        ax.set_xlabel("residual (people)", fontsize=8, color=TEXT)
        ax.set_ylabel("validation rows", fontsize=8, color=TEXT)
        _grid(ax)
    _save(fig, base, captions, "Distribution of validation residuals (actual − predicted, 2-people bins) per selected "
          "model; solid = 0, dashed = mean residual.")


def residual_patterns(patterns: pd.DataFrame, base, captions):
    fams = [f for f in FAMILIES if f in set(patterns.family)]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(13, 4.2), layout="constrained", gridspec_kw={"width_ratios": [1.6, 1]})
    for f in fams:
        h = patterns[(patterns.family == f) & (patterns.group_by == "hour")].assign(x=lambda d: d.group_value.astype(int))
        h = h.sort_values("x")
        a1.plot(h.x, h.mae, color=COLORS[f], marker=MARKERS[f], ms=3.5, lw=1.3, label=FAMILY_NAMES[f])
        b = patterns[(patterns.family == f) & (patterns.group_by == "actual_bin")]
        order = ["0", "1-10", "11-25", "26-50", "51-75", ">75"]
        b = b.set_index("group_value").reindex(order)
        a2.plot(range(len(order)), b.mae, color=COLORS[f], marker=MARKERS[f], ms=4, lw=1.3)
    a1.set_xticks(range(0, 24, 2))
    a1.set_xlabel("hour of day (local)", fontsize=8.5, color=TEXT)
    a1.set_ylabel("validation MAE (people)", fontsize=8.5, color=TEXT)
    a1.set_title("Validation MAE by hour", fontsize=10, color=TEXT, loc="left")
    a2.set_xticks(range(6), order)
    a2.set_xlabel("actual number of people (bin)", fontsize=8.5, color=TEXT)
    a2.set_title("Validation MAE by actual occupancy", fontsize=10, color=TEXT, loc="left")
    for a in (a1, a2):
        _grid(a)
    fig.legend(*a1.get_legend_handles_labels(), loc="outside upper center", ncols=6, frameon=False, fontsize=8)
    _save(fig, base, captions, "Validation mean absolute residual (people) by local hour of day (left) and by bin of the "
          "actual number of people (right) for each selected model. Group sizes and mean residuals: "
          "residual_analysis/residual_patterns.csv.")


def timing(raw: pd.DataFrame, base, captions):
    fams = [f for f in FAMILIES if f in set(raw.family)][::-1]
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.6), sharey=True, layout="constrained")
    for ax, col, title in zip(axes, ("fit_time_s", "predict_time_s"),
                              ("Fit on all Train rows, seconds", "predict() on Validation, seconds")):
        for i, f in enumerate(fams):
            v = raw[raw.family == f][col]
            ax.plot(v, np.full(len(v), i), MARKERS[f], color=COLORS[f], alpha=0.5, ms=5, ls="none")
            ax.plot([v.median()] * 2, [i - 0.3, i + 0.3], color=COLORS[f], lw=3)
            ax.text(v.max() * 1.25, i, f"{v.median():.3g} s", va="center", fontsize=7.5, color=TEXT)
        ax.set_xscale("log")
        ax.set_title(title, fontsize=10, color=TEXT, loc="left")
        _grid(ax, "x")
    axes[0].set_yticks(range(len(fams)), [FAMILY_NAMES[f] for f in fams], fontsize=8.5)
    for ax in axes:
        ax.set_xlim(right=ax.get_xlim()[1] * 4)
    _save(fig, base, captions, "Wall-clock cost of the selected pipelines (incl. preprocessing): 5 sequential "
          "single-threaded repeats (dots) and median (bar, value printed). Log-scaled x-axis. Timings vary between runs.")
