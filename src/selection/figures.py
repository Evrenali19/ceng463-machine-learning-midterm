"""Phase 7A figures from the saved result tables (PNG 300 dpi + vector PDF).

Model colours follow Phases 4/5 (LR blue, k-NN aqua, DT red, RF violet, GB green). The palette passes the
adjacent-pair checks in this order; markers and direct end labels are a second encoding (aqua is below 3:1
contrast, so values are also given in the CSV tables).
"""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from src.protocol.figures import GRID, TEXT, TEXT2, _style  # noqa: E402
from src.selection.data import KEYS, NAMES  # noqa: E402
from src.selection.mcda import CRITERIA  # noqa: E402

COLORS = {"logistic_regression": "#257de0", "knn": "#00b894", "decision_tree": "#ec4647",
          "random_forest": "#6a4ce2", "gradient_boosting": "#008a17"}
MARKERS = {"logistic_regression": "o", "knn": "^", "decision_tree": "s", "random_forest": "P", "gradient_boosting": "D"}
CRIT_LABEL = {"performance": "Performance", "robustness": "Robustness", "interpretability": "Interpretability",
              "training_cost": "Training cost", "inference_cost": "Inference cost",
              "implementation_complexity": "Implementation\ncomplexity"}
CRIT_COLORS = ["#0e3d7e", "#1b64be", "#338ced", "#84b9f3", "#b9d7f8", "#8c8c8c"]


def _save(fig, base, captions, caption):
    fig.savefig(base.with_suffix(".png"), dpi=300, bbox_inches="tight")
    fig.savefig(base.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(fig)
    captions.append({"figure": base.name, "files": [base.with_suffix(".png").name, base.with_suffix(".pdf").name],
                     "caption": caption})


def cv_validation(comp: pd.DataFrame, base, captions):
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.6), sharey=True)
    keys = KEYS[::-1]
    c = comp.set_index("key").loc[keys]
    y = np.arange(len(keys))
    for ax, m, title in ((axes[0], "accuracy", "Accuracy"), (axes[1], "macro_f1", "Macro-F1")):
        for i, k in enumerate(keys):
            ax.errorbar(c.loc[k, f"cv_{m}_mean"], y[i] + 0.12, xerr=c.loc[k, f"cv_{m}_sd"], fmt=MARKERS[k],
                        color=COLORS[k], ms=6, capsize=3, lw=1.4)
            ax.plot(c.loc[k, f"val_{m}"], y[i] - 0.12, marker=MARKERS[k], mfc="white", mec=COLORS[k], mew=1.6,
                    ms=6.5, ls="none")
            ax.annotate(f"CV {c.loc[k, f'cv_{m}_mean']:.4f} ± {c.loc[k, f'cv_{m}_sd']:.4f}   val {c.loc[k, f'val_{m}']:.4f}",
                        (0.9665, y[i]), xycoords=("data", "data"), fontsize=6.6, color=TEXT2, va="center", ha="left")
        ax.set_title(title, loc="left", fontsize=10, color=TEXT)
        ax.set_xlim(0.912, 1.012)
        ax.set_xticks([0.92, 0.93, 0.94, 0.95, 0.96])
        ax.set_xlabel(f"{title} (fraction)", fontsize=8.5, color=TEXT2)
        ax.grid(True, axis="x", color=GRID, lw=0.7)
        _style(ax)
    axes[0].set_yticks(y, [NAMES[k] for k in keys])
    h = [plt.Line2D([], [], marker="o", color=TEXT2, ls="-", label="5-fold CV mean ± SD (training partition)"),
         plt.Line2D([], [], marker="o", mfc="white", mec=TEXT2, ls="none", label="validation (1,660 rows)")]
    fig.legend(handles=h, frameon=False, fontsize=8, ncols=2, loc="outside lower center", bbox_to_anchor=(0.5, -0.06))
    fig.suptitle("Finalized candidates: cross-validation and validation", x=0.01, ha="left", fontsize=11, color=TEXT)
    fig.tight_layout()
    _save(fig, base, captions, "CV mean ± SD (filled marker, 5 frozen group-aware folds, ddof=1) and validation value "
                               "(open marker) of accuracy and Macro-F1 for the five frozen candidates. "
                               "Values: cv_comparison/cv_model_comparison.csv, validation_comparison/validation_model_comparison.csv.")


def robustness(summary: pd.DataFrame, metric: str, label: str, base, captions):
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    x_all = sorted(summary.severity.unique())
    for k in KEYS:
        g = summary[summary.key == k].sort_values("severity")
        x = 100 * g.severity.to_numpy()
        ax.errorbar(x, g[f"{metric}_mean"], yerr=g[f"{metric}_sd"], color=COLORS[k], marker=MARKERS[k], ms=5.5,
                    lw=1.8, capsize=3, label=NAMES[k])
    ends = summary[summary.severity == max(x_all)].set_index("key")[f"{metric}_mean"].sort_values()
    pos, last = {}, -np.inf
    span = summary[f"{metric}_mean"].max() - summary[f"{metric}_mean"].min()
    for k, v in ends.items():
        p = max(v, last + 0.055 * span)
        pos[k], last = p, p
    for k, p in pos.items():
        ax.annotate(f"{NAMES[k]} {ends[k]:.3f}", (100 * max(x_all), ends[k]), xytext=(100 * max(x_all) + 0.8, p),
                    fontsize=7.5, color=TEXT, va="center", arrowprops=dict(arrowstyle="-", color=GRID, lw=0.6))
    ax.set_xticks([100 * s for s in x_all], [f"{100 * s:g}%" for s in x_all])
    ax.set_xlim(-1, 100 * max(x_all) + 7.5)
    ax.set_xlabel("share of predictor cells set to missing (NaN), validation partition", fontsize=8.5, color=TEXT2)
    ax.set_ylabel(f"{label} (fraction)", fontsize=8.5, color=TEXT2)
    ax.set_title(f"{label} versus missing-feature severity", loc="left", fontsize=11, color=TEXT)
    ax.grid(True, axis="y", color=GRID, lw=0.7)
    ax.legend(frameon=False, fontsize=7.5, loc="lower left")
    _style(ax)
    _save(fig, base, captions, f"{label} of the five frozen pipelines on validation with 0/5/10/20 % of predictor cells "
                               "replaced by NaN (MCAR; 10 masks per nonzero severity, identical for all models; NaN "
                               "imputed by each pipeline's training-fitted mode imputer). Points = mean over masks, bars = "
                               "SD (ddof=1); 0 % = clean validation. Values: robustness/robustness_summary.csv.")


def bootstrap(group: pd.DataFrame, row: pd.DataFrame, summ: dict, base, captions):
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), sharex=True)
    for ax, df, key, title, col in ((axes[0], group, "group_bootstrap", "Primary: paired GROUP bootstrap\n(unit = feature-vector group)", "#1b64be"),
                                    (axes[1], row, "row_bootstrap", "Secondary: paired ROW bootstrap\n(unit = validation row; different independence assumption)", "#8c8c8c")):
        s = summ[key]["macro_f1_diff"]
        lo, hi = s["percentile_2.5"], s["percentile_97.5"]
        ax.axvspan(lo, hi, color=col, alpha=0.12, lw=0)
        ax.hist(df.macro_f1_diff, bins=60, color=col, alpha=0.85)
        ax.axvline(0, color=TEXT, lw=1.0, ls=":")
        ax.axvline(s["observed"], color="#ec4647", lw=1.6)
        ax.axvline(lo, color=col, lw=1.0, ls="--")
        ax.axvline(hi, color=col, lw=1.0, ls="--")
        ax.set_title(title, loc="left", fontsize=9.5, color=TEXT)
        ax.set_axisbelow(True)
        ax.text(0.98, 0.96, f"observed {s['observed']:+.4f}\n95% percentile interval\n[{lo:+.4f}, {hi:+.4f}]\n"
                            f"B = {len(df):,}", transform=ax.transAxes, fontsize=7.5, color=TEXT, va="top", ha="right")
        ax.set_xlabel("Macro-F1(Gradient Boosting) − Macro-F1(Logistic Regression)", fontsize=8.5, color=TEXT2)
        ax.grid(True, axis="y", color=GRID, lw=0.7)
        _style(ax)
    axes[0].set_ylabel("number of resamples", fontsize=8.5, color=TEXT2)
    h = [plt.Line2D([], [], color="#ec4647", lw=1.6, label="observed difference"),
         plt.Line2D([], [], color=TEXT, lw=1.0, ls=":", label="zero (no difference)"),
         plt.Line2D([], [], color=TEXT2, lw=1.0, ls="--", label="2.5th / 97.5th percentiles")]
    fig.legend(handles=h, frameon=False, fontsize=8, ncols=3, loc="outside lower center", bbox_to_anchor=(0.5, -0.08))
    fig.tight_layout()
    _save(fig, base, captions, "Bootstrap distributions of the validation Macro-F1 difference (GB − LR) with the saved "
                               "predictions of both models on the same 1,660 rows. Left (primary): 868 feature-vector "
                               "groups resampled with replacement (seed 42). Right (secondary): rows resampled (seed 43). "
                               "Both condition on the fixed trained models. Values: bootstrap/paired_bootstrap_summary.json.")


def timing(t: pd.DataFrame, base, captions):
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.2), sharey=True)
    keys = KEYS[::-1]
    t = t.set_index("key").loc[keys]
    y = np.arange(len(keys))
    for ax, m, title in ((axes[0], "fit_time_s", "Training (fit on 7,731 rows)"),
                         (axes[1], "predict_time_s", "Inference (predict 1,660 rows)")):
        med = t[f"{m}_median"].to_numpy()
        ax.barh(y, med, color=[COLORS[k] for k in keys], height=0.55)
        ax.errorbar(med, y, xerr=[med - t[f"{m}_min"], t[f"{m}_max"] - med], fmt="none", ecolor=TEXT2, capsize=2, lw=0.8)
        for i, v in enumerate(med):
            ax.text(v * 1.25, y[i], f"{v:.3g} s", va="center", fontsize=7.5, color=TEXT)
        ax.set_xscale("log")
        ax.set_axisbelow(True)
        ax.set_xlim(med.min() / 3, med.max() * 12)
        ax.set_title(title, loc="left", fontsize=10, color=TEXT)
        ax.set_xlabel("median wall time (s, log scale); bars show min–max", fontsize=8, color=TEXT2)
        ax.grid(True, axis="x", color=GRID, lw=0.7)
        _style(ax)
    axes[0].set_yticks(y, [NAMES[k] for k in keys])
    fig.tight_layout()
    _save(fig, base, captions, "Standardized timing benchmark: clone of each saved pipeline, 1 warm-up + 7 sequential "
                               "repeats, one thread. Wall times vary between runs. Values: validation_comparison/model_timing_comparison.csv.")


def mcda_scores(st: pd.DataFrame, tag: str, base, captions):
    fig, ax = plt.subplots(figsize=(8.6, 3.6))
    st = st.set_index("key").loc[KEYS[::-1]]
    y = np.arange(len(st))
    left = np.zeros(len(st))
    for i, c in enumerate(CRITERIA):
        v = st[f"contribution_{c}"].to_numpy()
        ax.barh(y, v, left=left, color=CRIT_COLORS[i], height=0.6, edgecolor="white", lw=1.5,
                label=CRIT_LABEL[c].replace("\n", " "))
        left += v
    for i, k in enumerate(st.index):
        ax.text(left[i] + 0.01, y[i], f"{st.loc[k, 'score']:.3f} (rank {int(st.loc[k, 'rank'])})", va="center",
                fontsize=7.5, color=TEXT)
    ax.set_yticks(y, [NAMES[k] for k in st.index])
    ax.set_xlim(0, 1.15)
    ax.set_axisbelow(True)
    ax.set_xlabel("weighted score (sum of weight × normalized criterion value; 0–1)", fontsize=8.5, color=TEXT2)
    ax.set_title(f"Multi-criteria score by criterion — {tag}", loc="left", fontsize=10, color=TEXT)
    ax.legend(frameon=False, fontsize=7, ncols=3, loc="upper center", bbox_to_anchor=(0.45, -0.2))
    ax.grid(True, axis="x", color=GRID, lw=0.7)
    _style(ax)
    _save(fig, base, captions, f"Stacked contributions w_c × n_(m,c) to the multi-criteria score ({tag}). "
                               "Values: model_selection/model_selection_scores.csv.")


def sensitivity_oat(scen: pd.DataFrame, base_w: dict, tag: str, base, captions):
    fig, axes = plt.subplots(2, 3, figsize=(10.5, 5.6), sharey=True)
    oat = scen[scen.scenario_family == "one_at_a_time"]
    for ax, c in zip(axes.ravel(), CRITERIA):
        g = oat[oat.varied_criterion == c].sort_values("varied_weight")
        for k in KEYS:
            ax.plot(g.varied_weight, g[f"score_{k}"], color=COLORS[k], marker=MARKERS[k], ms=3.2, lw=1.4, label=NAMES[k])
        ax.axvline(base_w[c], color=TEXT2, lw=0.9, ls=":")
        ax.set_title(CRIT_LABEL[c].replace("\n", " "), loc="left", fontsize=9.5, color=TEXT)
        ax.set_xlabel(f"weight of {CRIT_LABEL[c].replace(chr(10), ' ').lower()}", fontsize=7.5, color=TEXT2)
        ax.grid(True, color=GRID, lw=0.6)
        _style(ax)
    for a in axes[:, 0]:
        a.set_ylabel("weighted score", fontsize=8, color=TEXT2)
    h, l = axes[0, 0].get_legend_handles_labels()
    h.append(plt.Line2D([], [], color=TEXT2, ls=":", lw=0.9))
    l.append("configured weight")
    fig.legend(h, l, frameon=False, fontsize=8, ncols=6, loc="outside lower center", bbox_to_anchor=(0.5, -0.04))
    fig.suptitle(f"One-at-a-time weight sensitivity ({tag}); other weights rescaled to keep the sum at 1",
                 x=0.01, ha="left", fontsize=10.5, color=TEXT)
    fig.tight_layout()
    _save(fig, base, captions, f"Score of each candidate when one criterion weight is set to 0–0.60 and the others are "
                               f"rescaled proportionally ({tag}). Values: sensitivity/sensitivity_analysis.csv.")


def sensitivity_wins(dsum: pd.DataFrame, qsum: pd.DataFrame, scen: pd.DataFrame, tag: str, base, captions):
    fams = [("one-at-a-time grid", scen[scen.scenario_family == "one_at_a_time"]),
            ("all listed scenarios", scen)]
    rows = {"Dirichlet random weights\n(20,000)": dsum.set_index("key").share_ranked_first,
            "qualitative scores ±1\n(59,049 combinations)": qsum.set_index("key").share_ranked_first}
    for lab, g in fams:
        rows[f"{lab}\n({len(g)} scenarios)"] = g.top_model.value_counts(normalize=True).reindex(KEYS).fillna(0)
    fig, ax = plt.subplots(figsize=(8.6, 3.4))
    labels = list(rows)
    y = np.arange(len(labels))[::-1]
    for yi, lab in zip(y, labels):
        left = 0.0
        for k in KEYS:
            v = float(rows[lab].get(k, 0))
            if v > 0:
                ax.barh(yi, v, left=left, color=COLORS[k], height=0.6, edgecolor="white", lw=1.5)
                if v >= 0.07:
                    ax.text(left + v / 2, yi, f"{100 * v:.0f}%", ha="center", va="center", fontsize=7, color="white")
            left += v
    ax.set_yticks(y, labels, fontsize=7.5)
    ax.set_xlim(0, 1)
    ax.set_xlabel("share of scenarios in which the model ranks first", fontsize=8.5, color=TEXT2)
    h = [plt.Rectangle((0, 0), 1, 1, color=COLORS[k]) for k in KEYS]
    ax.legend(h, [NAMES[k] for k in KEYS], frameon=False, fontsize=7.5, ncols=5, loc="upper center",
              bbox_to_anchor=(0.4, -0.22))
    ax.set_title(f"How often each candidate ranks first ({tag})", loc="left", fontsize=10, color=TEXT)
    _style(ax)
    _save(fig, base, captions, f"Share of sensitivity scenarios in which each candidate has the highest weighted score "
                               f"({tag}); labels below 7 % omitted (values in sensitivity/*.csv).")
