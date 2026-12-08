"""Phase 4 figures, generated from the SAVED result tables (PNG 300 dpi + vector PDF).

Colours: the three validated categorical slots (all-pairs) for the three tuned families; the Dummy
baseline is a reference and is drawn in neutral grey (dashed/hatched), never as a fourth hue.
Value labels are shown because several hues are below 3:1 contrast on white.
"""

from __future__ import annotations

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from src.classification.models import FAMILIES, FAMILY_NAMES  # noqa: E402
from src.protocol.figures import GRID, TEXT, TEXT2, _style, _tint  # noqa: E402

COLORS = {"logistic_regression": "#257de0", "naive_bayes": "#f47230", "knn": "#00b894", "dummy": "#8c8c8c"}
MARKERS = {"logistic_regression": "o", "naive_bayes": "s", "knn": "^", "dummy": "D"}
CLASS_NAMES = {-1: "Phishing (-1)", 1: "Legitimate (1)"}


def _save(fig, base, captions: list, caption: str):
    fig.savefig(base.with_suffix(".png"), dpi=300, bbox_inches="tight")
    fig.savefig(base.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(fig)
    captions.append({"figure": base.name, "files": [base.with_suffix(".png").name, base.with_suffix(".pdf").name],
                     "caption": caption})


def model_comparison(selected: pd.DataFrame, val: pd.DataFrame, base, captions):
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.8), sharey=True)
    fams = FAMILIES[::-1]
    y = np.arange(len(fams))
    s, v = selected.set_index("family"), val.set_index("family")
    for ax, metric, title in ((axes[0], "macro_f1", "Macro-F1"), (axes[1], "accuracy", "Accuracy")):
        for i, f in enumerate(fams):
            c = COLORS[f]
            ax.errorbar(s.loc[f, f"{metric}_mean"], i + 0.14, xerr=s.loc[f, f"{metric}_sd"], fmt="o", color=c,
                        markersize=7, capsize=3, markeredgecolor="white", zorder=3)
            ax.plot(v.loc[f, metric], i - 0.14, "s", color=c, markersize=7, markeredgecolor="white", zorder=3)
            ax.text(s.loc[f, f"{metric}_mean"] + s.loc[f, f"{metric}_sd"] + 0.012, i + 0.14, f"{s.loc[f, f'{metric}_mean']:.4f}", va="center", fontsize=7.5, color=TEXT)
            ax.text(v.loc[f, metric] + 0.012, i - 0.14, f"{v.loc[f, metric]:.4f}", va="center", fontsize=7.5, color=TEXT)
        ax.set_xlim(0.2, 1.06)
        ax.set_title(title, fontsize=10, color=TEXT, loc="left")
        ax.xaxis.grid(True, color=GRID, zorder=0)
        _style(ax)
    axes[0].set_yticks(y, [FAMILY_NAMES[f] for f in fams], fontsize=8.5)
    h = [plt.Line2D([], [], marker="o", ls="none", color=TEXT2, label="training CV, mean ± SD (5 folds)"),
         plt.Line2D([], [], marker="s", ls="none", color=TEXT2, label="validation (refit on full Train)")]
    fig.legend(handles=h, loc="upper center", ncol=2, frameon=False, fontsize=8, bbox_to_anchor=(0.5, 1.04))
    _save(fig, base, captions, "Macro-F1 and accuracy of the selected configuration of each Q2 model family: mean ± SD "
          "over the 5 frozen training CV folds (circles) and on the validation partition after refitting on the full "
          "training partition (squares). Dummy = majority-class baseline.")


def confusion_matrices(conf: pd.DataFrame, base, captions):
    fig, axes = plt.subplots(1, 4, figsize=(13, 3.6))
    for ax, f in zip(axes, FAMILIES):
        g = conf[conf.family == f]
        cm = np.array([[g[(g.true_label == t) & (g.predicted_label == p)]["count"].item() for p in (-1, 1)] for t in (-1, 1)])
        for r in range(2):
            for c in range(2):
                face = _tint(COLORS[f], 0.35) if r == c else "#f2f2f2"
                ax.add_patch(plt.Rectangle((c - 0.48, r - 0.46), 0.96, 0.92, facecolor=face, edgecolor="white", lw=2))
                pct = 100 * cm[r, c] / cm[r].sum()
                ax.text(c, r, f"{cm[r, c]:,}\n{pct:.1f}%", ha="center", va="center", fontsize=9, color=TEXT)
        ax.set_xlim(-0.6, 1.6)
        ax.set_ylim(1.6, -0.6)
        ax.set_xticks([0, 1], ["Phishing (-1)", "Legitimate (1)"], fontsize=7.8)
        ax.set_yticks([0, 1], ["Phishing (-1)", "Legitimate (1)"], fontsize=7.8)
        ax.set_xlabel("predicted class", fontsize=8, color=TEXT2)
        ax.set_ylabel("true class", fontsize=8, color=TEXT2)
        ax.tick_params(length=0, colors=TEXT2)
        for sp in ax.spines.values():
            sp.set_visible(False)
        ax.set_title(FAMILY_NAMES[f], fontsize=9.5, color=TEXT, loc="left")
    fig.tight_layout()
    _save(fig, base, captions, "Validation confusion matrices (1,660 rows) of the four finalized Q2 models. Rows = true class, "
          "columns = predicted class; percentage = share of the true-class (row) count.")


def curves(curve_df: pd.DataFrame, val: pd.DataFrame, prevalence: float, kind: str, base, captions):
    fig, ax = plt.subplots(figsize=(5.4, 4.8))
    v = val.set_index("family")
    for f in FAMILIES:
        g = curve_df[(curve_df.family == f) & (curve_df.curve == kind)]
        if kind == "roc":
            lbl = f"{FAMILY_NAMES[f]} (ROC-AUC {v.loc[f, 'roc_auc']:.4f})"
        else:
            lbl = f"{FAMILY_NAMES[f]} (AP {v.loc[f, 'average_precision']:.4f})"
        ls = "--" if f == "dummy" else "-"
        if kind == "pr" and f == "dummy":
            # constant score: its only operating point is recall 1, precision = prevalence
            ax.plot([1.0], [prevalence], marker="D", color=COLORS[f], ls="none", markersize=6,
                    label=lbl + " = prevalence", zorder=4)
        elif kind == "pr":
            ax.step(g.x, g.y, where="post", color=COLORS[f], ls=ls, lw=1.8, label=lbl)
        else:  # ROC points joined linearly (standard ROC convex interpolation of sklearn output)
            ax.plot(g.x, g.y, color=COLORS[f], ls=ls, lw=1.8, label=lbl)
    if kind == "roc":
        ax.plot([0, 1], [0, 1], color=GRID, lw=1, zorder=0)
        ax.set_xlabel("False positive rate (Legitimate predicted as Phishing)", fontsize=8.5, color=TEXT)
        ax.set_ylabel("True positive rate (Phishing recall)", fontsize=8.5, color=TEXT)
        cap = ("Validation ROC curves with Phishing (-1) as the positive class, using P(Phishing) from the column of "
               "estimator.classes_ equal to -1. The Dummy baseline outputs a constant probability.")
    else:
        ax.axhline(prevalence, color=GRID, lw=1, zorder=0)
        ax.set_xlabel("Recall (Phishing)", fontsize=8.5, color=TEXT)
        ax.set_ylabel("Precision (Phishing)", fontsize=8.5, color=TEXT)
        cap = (f"Validation precision-recall curves, Phishing (-1) positive. Legend: average precision (AP, step-wise). "
               f"Grey line: Phishing prevalence in validation ({prevalence:.4f}); the Dummy's constant score yields a single "
               "operating point (diamond) on that line.")
    ax.set_xlim(-0.01, 1.01)
    ax.set_ylim(-0.01 if kind == "roc" else 0.35, 1.01)
    ax.legend(frameon=False, fontsize=7.6, loc="lower right" if kind == "roc" else "center left")
    ax.grid(True, color=GRID, zorder=0)
    _style(ax)
    _save(fig, base, captions, cap)


def tuning(summary: pd.DataFrame, base, captions):
    """Zoomed y-axis (the Dummy baseline lies far below and is stated in the panel). Series inside a panel
    are offset horizontally so that identical values stay visible; the offsets carry no meaning."""
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.6), sharey=True)
    dummy = summary[summary.family == "dummy"].macro_f1_mean.item()
    s = summary.assign(p=summary.params.map(json.loads))
    tuned = s[s.family != "dummy"]
    lo = (tuned.macro_f1_mean - tuned.macro_f1_sd).min() - 0.004
    hi = (tuned.macro_f1_mean + tuned.macro_f1_sd).max() + 0.004

    def _series(ax, x, g, color, ls, mk, label):
        ax.errorbar(x, g.macro_f1_mean, yerr=g.macro_f1_sd, color=color, ls=ls, marker=mk, markersize=6.5,
                    capsize=3, lw=1.4, elinewidth=1, label=label, markeredgecolor="white", zorder=3)

    ax = axes[0]
    lr = s[s.family == "logistic_regression"]
    for (cw, ls, mk), f in zip(((None, "-", "o"), ("balanced", "--", "s")), (0.93, 1.07)):
        g = lr[lr.p.map(lambda d: d["class_weight"] == cw)]
        _series(ax, g.p.map(lambda d: d["C"]) * f, g, COLORS["logistic_regression"], ls, mk, f"class_weight={cw}")
    ax.set_xscale("log")
    ax.set_xticks([0.01, 0.1, 1, 10], ["0.01", "0.1", "1", "10"])
    ax.set_xlabel("C (inverse regularisation strength)", fontsize=8.5, color=TEXT)
    ax.set_title("Logistic Regression (one-hot)", fontsize=9.5, color=TEXT, loc="left")

    ax = axes[1]
    nb = s[s.family == "naive_bayes"]
    for (est, ls, mk), f in zip((("BernoulliNB", "-", "o"), ("MultinomialNB", "--", "s"), ("CategoricalNB", ":", "^")),
                                (0.86, 1.0, 1.16)):
        g = nb[nb.estimator == est]
        rep = "one-hot" if est != "CategoricalNB" else "ordinal"
        _series(ax, g.p.map(lambda d: d["alpha"]) * f, g, COLORS["naive_bayes"], ls, mk, f"{est} ({rep})")
    ax.set_xscale("log")
    ax.set_xticks([0.01, 0.1, 1, 10], ["0.01", "0.1", "1", "10"])
    ax.set_xlabel("alpha (smoothing)", fontsize=8.5, color=TEXT)
    ax.set_title("Naive Bayes (variant x alpha)", fontsize=9.5, color=TEXT, loc="left")

    ax = axes[2]
    kn = s[s.family == "knn"]
    for ((w, m), (ls, mk)), off in zip({("uniform", "euclidean"): ("-", "o"), ("uniform", "manhattan"): ("-", "D"),
                                        ("distance", "euclidean"): ("--", "s"), ("distance", "manhattan"): ("--", "^")}.items(),
                                       (-0.45, -0.15, 0.15, 0.45)):
        g = kn[kn.p.map(lambda d: d["weights"] == w and d["metric"] == m)]
        _series(ax, g.p.map(lambda d: d["n_neighbors"]) + off, g, COLORS["knn"], ls, mk, f"weights={w}, {m}")
    ax.set_xticks([3, 5, 11, 21])
    ax.set_xlabel("n_neighbors", fontsize=8.5, color=TEXT)
    ax.set_title("k-NN (dense one-hot)", fontsize=9.5, color=TEXT, loc="left")
    for ax in axes:
        ax.set_ylim(lo, hi)
        ax.yaxis.grid(True, color=GRID, zorder=0)
        ax.legend(frameon=False, fontsize=7.4, loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2)
        ax.text(0.01, 0.02, f"Dummy baseline {dummy:.4f} (below axis range)", transform=ax.transAxes,
                fontsize=7, color=TEXT2)
        _style(ax)
    axes[0].set_ylabel("mean CV Macro-F1 (± SD, 5 folds)", fontsize=8.5, color=TEXT)
    fig.tight_layout()
    _save(fig, base, captions, "Mean 5-fold training-CV Macro-F1 (error bars: SD over folds) for every tested configuration "
          f"of the three tuned families; y-axis zoomed (Dummy baseline {dummy:.4f} lies below the range). Series within a "
          "panel are offset horizontally for visibility only. MultinomialNB and CategoricalNB give identical values for "
          "alpha 0.01-1 (D-021).")


def class_weighting(folds: pd.DataFrame, base, captions):
    metrics = [("accuracy", "Accuracy"), ("macro_f1", "Macro-F1"), ("phishing_precision", "Phishing precision"),
               ("phishing_recall", "Phishing recall"), ("phishing_f1", "Phishing F1"),
               ("legitimate_precision", "Legitimate precision"), ("legitimate_recall", "Legitimate recall"),
               ("legitimate_f1", "Legitimate F1")]
    cond = {"A_class_weight_None": ("class_weight=None", "#5f5f5f", "o", -0.15),
            "B_class_weight_balanced": ("class_weight='balanced'", "#257de0", "s", 0.15)}
    fig, ax = plt.subplots(figsize=(10.5, 4.2))
    x = np.arange(len(metrics))
    for name, (lbl, c, mk, off) in cond.items():
        g = folds[folds.condition == name]
        means = [g[m].mean() for m, _ in metrics]
        sds = [g[m].std(ddof=1) for m, _ in metrics]
        for i, (m, _) in enumerate(metrics):
            ax.scatter(np.full(len(g), x[i] + off), g[m], color=c, s=10, alpha=0.45, zorder=2)
        ax.errorbar(x + off, means, yerr=sds, fmt=mk, color=c, markersize=7, capsize=3, markeredgecolor="white",
                    zorder=3, label=f"{lbl} (mean ± SD; small dots = folds)")
        for i, mval in enumerate(means):
            ax.text(x[i] + off + (0.07 if off > 0 else -0.07), mval, f"{mval:.3f}", ha="left" if off > 0 else "right",
                    va="center", fontsize=6.8, color=TEXT)
    ax.set_xticks(x, [l for _, l in metrics], fontsize=8, rotation=15)
    ax.set_ylabel("held-out fold value", fontsize=8.5, color=TEXT)
    ax.yaxis.grid(True, color=GRID, zorder=0)
    ax.legend(frameon=False, fontsize=8, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2)
    _style(ax)
    _save(fig, base, captions, "Q2(d) controlled class-weight intervention: LogisticRegression on one-hot inputs, C = 1.0, "
          "frozen 5-fold training CV; only class_weight differs. Points: per-fold values; markers: mean ± SD.")


def per_class(cm: pd.DataFrame, base, captions):
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.9), sharey=True)
    w = 0.2
    for ax, cls in zip(axes, (-1, 1)):
        g = cm[cm["class"] == cls].set_index("family")
        for j, f in enumerate(FAMILIES):
            vals = [g.loc[f, k] for k in ("precision", "recall", "f1")]
            xs = np.arange(3) + (j - 1.5) * w
            ax.bar(xs, vals, width=w * 0.92, color=COLORS[f], edgecolor="white", hatch="//" if f == "dummy" else None,
                   label=FAMILY_NAMES[f], zorder=3)
            for xx, vv in zip(xs, vals):
                ax.text(xx, vv + 0.01, f"{vv:.3f}", ha="center", fontsize=6.3, color=TEXT, rotation=90)
        ax.set_xticks(range(3), ["Precision", "Recall", "F1"], fontsize=8.5)
        ax.set_title(f"{CLASS_NAMES[cls]} (support {int(g.support.iloc[0]):,})", fontsize=9.5, color=TEXT, loc="left")
        ax.set_ylim(0, 1.13)
        ax.yaxis.grid(True, color=GRID, zorder=0)
        _style(ax)
    axes[0].set_ylabel("validation value", fontsize=8.5, color=TEXT)
    fig.tight_layout()
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, frameon=False, fontsize=8, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=4)
    _save(fig, base, captions, "Per-class precision, recall and F1 on the validation partition for the four finalized Q2 models; "
          "each class is treated as the positive class in turn.")


def threshold(oof_tab: pd.DataFrame, t_star: float, model: str, base, captions):
    fig, ax = plt.subplots(figsize=(6.4, 4.0))
    for m, lbl, ls in (("phishing_precision", "Phishing precision", "-"), ("phishing_recall", "Phishing recall", "--"),
                       ("macro_f1", "Macro-F1", ":")):
        ax.plot(oof_tab.threshold, oof_tab[m], ls=ls, color="#257de0" if m != "macro_f1" else TEXT, marker="o", markersize=3.5, label=lbl)
    ax.axvline(0.5, color=TEXT2, lw=1)
    ax.axvline(t_star, color="#f47230", lw=1.2, ls="-.")
    y0, y1 = ax.get_ylim()
    left, right = sorted([(0.5, "default t = 0.5"), (t_star, f"t* = {t_star:.2f} (max OOF Macro-F1)")])
    if left[0] == right[0]:
        ax.text(left[0], y1, " t* = default 0.5", fontsize=7.5, color=TEXT, va="top")
    else:
        ax.text(left[0] - 0.008, y0 + 0.02 * (y1 - y0), left[1], fontsize=7.5, color=TEXT, ha="right", va="bottom")
        ax.text(right[0] + 0.008, y0 + 0.02 * (y1 - y0), right[1], fontsize=7.5, color=TEXT, ha="left", va="bottom")
    ax.set_xlabel("threshold t (predict Phishing if P(Phishing) >= t)", fontsize=8.5, color=TEXT)
    ax.set_ylabel("training out-of-fold value", fontsize=8.5, color=TEXT)
    ax.grid(True, color=GRID, zorder=0)
    ax.legend(frameon=False, fontsize=8, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=3)
    _style(ax)
    _save(fig, base, captions, f"Threshold analysis for {model}: phishing precision, phishing recall and Macro-F1 of the "
          "training out-of-fold predictions (5 frozen folds) as a function of the decision threshold. t* was selected "
          "on these out-of-fold values only.")
