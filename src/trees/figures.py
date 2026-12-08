"""Phase 5 figures, generated from the SAVED result tables (PNG 300 dpi + vector PDF).

Model colours (validated all-pairs, light mode): Decision Tree red, Random Forest violet, AdaBoost yellow,
Gradient Boosting green, k-NN reference aqua (its Phase 4 colour; blue/orange stay reserved for the Phase 4
Logistic Regression / Naive Bayes). Marker shapes are a second encoding; values are printed where hues fall
below 3:1 contrast. Ordered hyperparameter series (learning rate, max_features) use one blue ordinal ramp.
"""

from __future__ import annotations

import matplotlib
import matplotlib.ticker  # noqa: F401

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from src.protocol.figures import GRID, TEXT, TEXT2, _style, _tint  # noqa: E402
from src.trees.models import FAMILIES, FAMILY_NAMES, MAX_N_ESTIMATORS  # noqa: E402
from src.trees.tuning import param_key  # noqa: E402

COLORS = {"decision_tree": "#ec4647", "random_forest": "#6a4ce2", "adaboost": "#f2a600",
          "gradient_boosting": "#008a17", "knn_reference": "#00b894"}
MARKERS = {"decision_tree": "o", "random_forest": "s", "adaboost": "^", "gradient_boosting": "D", "knn_reference": "v"}
RAMP4 = ["#84b9f3", "#338ced", "#1b64be", "#0e3d7e"]  # blue ordinal ramp, steps 250 / 400 / 550 / 700
TRAIN_GREY = "#8c8c8c"
DEPTHS = ["2", "3", "4", "5", "6", "8", "10", "12", "15", "None"]
MAX_FEATURES_ORDER = ["log2", "sqrt", "0.5", "None"]
MAX_FEATURES_LABEL = {"log2": "log2 (6 of 68 columns)", "sqrt": "sqrt (8 of 68)", "0.5": "0.5 (34 of 68)",
                      "None": "None (all 68: bagging only)"}
CLASS_TICKS = ["Phishing (-1)", "Legitimate (1)"]


def _save(fig, base, captions: list, caption: str):
    fig.savefig(base.with_suffix(".png"), dpi=300, bbox_inches="tight")
    fig.savefig(base.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(fig)
    captions.append({"figure": base.name, "files": [base.with_suffix(".png").name, base.with_suffix(".pdf").name],
                     "caption": caption})


_key = param_key  # shared normaliser (src.trees.tuning)


def _log_axis(axis):
    """Log axis with plain-number labels at 1-2-5 steps and no minor labels."""
    axis.set_major_locator(matplotlib.ticker.LogLocator(subs=(1, 2, 5)))
    axis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}"))
    axis.set_minor_formatter(matplotlib.ticker.NullFormatter())


def _depth_label(k: str) -> str:
    return "None\n(unlimited)" if k == "None" else k


# --------------------------------------------------------------------------- model comparison
def model_comparison(comp: pd.DataFrame, base, captions):
    fams = [f for f in FAMILIES if f in set(comp.family)][::-1]
    c = comp.set_index("family").loc[fams]
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.0), sharey=True)
    y = np.arange(len(fams))
    for ax, m, title in ((axes[0], "macro_f1", "Macro-F1"), (axes[1], "accuracy", "Accuracy")):
        cv, sd = c[f"cv_{m}_mean"], c[f"cv_{m}_sd"]
        val, trn = c[f"val_{m}"], c[f"train_resub_{m}"]
        lo = min((cv - sd).min(), val.min()) - 0.01
        for i, f in enumerate(fams):
            col = COLORS[f]
            ax.errorbar(cv[f], i + 0.17, xerr=sd[f], fmt=MARKERS[f], color=col, markersize=7, capsize=3,
                        markeredgecolor="white", zorder=3)
            ax.plot(val[f], i - 0.17, MARKERS[f], color=col, markersize=7, markerfacecolor="white", markeredgewidth=1.6, zorder=3)
            ax.plot(trn[f], i, "|", color=TRAIN_GREY, markersize=11, markeredgewidth=1.6, zorder=2)
            ax.text(1.008, i + 0.17, f"CV {cv[f]:.4f} ± {sd[f]:.4f}", transform=ax.get_yaxis_transform(), va="center",
                    fontsize=7.3, color=TEXT)
            ax.text(1.008, i - 0.17, f"val {val[f]:.4f}", transform=ax.get_yaxis_transform(), va="center", fontsize=7.3, color=TEXT)
        ax.set_xlim(lo, 1.0)
        ax.set_title(title, fontsize=10, color=TEXT, loc="left")
        ax.xaxis.grid(True, color=GRID, zorder=0)
        _style(ax)
    axes[0].set_yticks(y, [FAMILY_NAMES[f] for f in fams], fontsize=8.5)
    h = [plt.Line2D([], [], marker="o", ls="none", color=TEXT2, label="training CV, mean ± SD (5 frozen folds)"),
         plt.Line2D([], [], marker="o", ls="none", color=TEXT2, markerfacecolor="white", label="validation (refit on full Train)"),
         plt.Line2D([], [], marker="|", ls="none", color=TRAIN_GREY, markersize=11, markeredgewidth=1.6,
                    label="training resubstitution (full-Train refit)")]
    fig.legend(handles=h, loc="upper center", ncol=3, frameon=False, fontsize=8, bbox_to_anchor=(0.5, 1.06))
    fig.subplots_adjust(wspace=0.55)
    _save(fig, base, captions, "Macro-F1 (left) and accuracy (right) of the selected configuration of each Q4 model and "
          "the k-NN reference: mean ± SD over the 5 frozen training CV folds (filled marker), validation after refitting on "
          "the full training partition (open marker) and training resubstitution of the same refit (grey bar). x-axes "
          "start near the lowest plotted value. Values printed on the right.")


def confusion_matrices(conf: pd.DataFrame, base, captions):
    fams = [f for f in FAMILIES if f in set(conf.family)]
    fig, axes = plt.subplots(1, len(fams), figsize=(3.1 * len(fams), 3.5))
    for ax, f in zip(axes, fams):
        g = conf[conf.family == f]
        cm = np.array([[g[(g.true_label == t) & (g.predicted_label == p)]["count"].item() for p in (-1, 1)] for t in (-1, 1)])
        for r in range(2):
            for cc in range(2):
                face = _tint(COLORS[f], 0.35) if r == cc else "#f2f2f2"
                ax.add_patch(plt.Rectangle((cc - 0.48, r - 0.46), 0.96, 0.92, facecolor=face, edgecolor="white", lw=2))
                ax.text(cc, r, f"{cm[r, cc]:,}\n{100 * cm[r, cc] / cm[r].sum():.1f}%", ha="center", va="center",
                        fontsize=9, color=TEXT)
        ax.set_xlim(-0.6, 1.6)
        ax.set_ylim(1.6, -0.6)
        ax.set_xticks([0, 1], CLASS_TICKS, fontsize=7.5)
        ax.set_yticks([0, 1], CLASS_TICKS, fontsize=7.5)
        ax.set_xlabel("predicted class", fontsize=8, color=TEXT2)
        ax.set_ylabel("true class", fontsize=8, color=TEXT2)
        ax.tick_params(length=0, colors=TEXT2)
        for sp in ax.spines.values():
            sp.set_visible(False)
        ax.set_title(FAMILY_NAMES[f], fontsize=9.5, color=TEXT, loc="left")
    fig.tight_layout()
    _save(fig, base, captions, "Validation confusion matrices (rows = true class, columns = predicted class; count and "
          "row percentage) of the selected Q4 models and the k-NN reference, each refitted on the full training partition. "
          "Phishing (-1) is the positive class.")


def roc_pr(curves: pd.DataFrame, comp: pd.DataFrame, prevalence: float, base, captions):
    fams = [f for f in FAMILIES if f in set(curves.family)]
    c = comp.set_index("family")
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10.5, 4.3))
    for f in fams:
        r = curves[(curves.family == f) & (curves.curve == "roc")]
        a1.plot(r.x, r.y, color=COLORS[f], lw=1.6, label=f"{FAMILY_NAMES[f]} (ROC-AUC {c.loc[f, 'val_roc_auc']:.4f})")
        p = curves[(curves.family == f) & (curves.curve == "pr")]
        a2.step(p.x, p.y, where="post", color=COLORS[f], lw=1.6, label=f"{FAMILY_NAMES[f]} (AP {c.loc[f, 'val_average_precision']:.4f})")
    a1.plot([0, 1], [0, 1], ls=":", color=TRAIN_GREY, lw=1)
    a2.axhline(prevalence, ls=":", color=TRAIN_GREY, lw=1)
    a2.text(0.02, prevalence + 0.012, f"Phishing prevalence {prevalence:.3f}", fontsize=7.5, color=TEXT2)
    a1.set(xlabel="false positive rate", ylabel="true positive rate (Phishing recall)")
    a2.set(xlabel="recall (Phishing)", ylabel="precision (Phishing)", ylim=(0.4, 1.02))
    for ax, t in ((a1, "ROC (validation)"), (a2, "Precision–recall (validation)")):
        ax.set_title(t, fontsize=10, color=TEXT, loc="left")
        ax.grid(True, color=GRID)
        ax.legend(fontsize=7.3, frameon=False, loc="lower right" if ax is a1 else "center left")
        _style(ax)
    fig.tight_layout()
    _save(fig, base, captions, "ROC (left) and precision–recall (right, step curve) on the validation partition from "
          "P(Phishing) of the selected models refitted on the full training partition; legend values from "
          "model_comparison.csv. Dotted: chance diagonal / Phishing prevalence. Full axis ranges except the PR y-axis "
          "(starts at 0.4).")


def timing(raw: pd.DataFrame, base, captions):
    fams = [f for f in FAMILIES if f in set(raw.family)][::-1]
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.6), sharey=True)
    for ax, col, title in ((axes[0], "fit_time_s", "Fit on full Train (7,731 rows), seconds"),
                           (axes[1], "predict_time_s", "predict() on validation (1,660 rows), seconds")):
        for i, f in enumerate(fams):
            v = raw[raw.family == f][col].to_numpy()
            ax.scatter(v, np.full(len(v), i), s=18, color=_tint(COLORS[f], 0.55), edgecolor="none", zorder=2)
            med = np.median(v)
            ax.plot([med, med], [i - 0.28, i + 0.28], color=COLORS[f], lw=2.2, zorder=3)
            ax.text(med * 1.25, i + 0.3, f"{med:.4f} s", fontsize=7.3, color=TEXT, va="bottom")
        ax.set_xscale("log")
        _log_axis(ax.xaxis)
        ax.set_title(title, fontsize=9.5, color=TEXT, loc="left")
        ax.xaxis.grid(True, color=GRID, which="major")
        _style(ax)
    axes[0].set_yticks(range(len(fams)), [FAMILY_NAMES[f] for f in fams], fontsize=8.5)
    axes[0].set_ylim(-0.6, len(fams) - 0.2)
    fig.tight_layout()
    _save(fig, base, captions, "Wall-clock cost of the selected pipelines (incl. one-hot preprocessing): 5 sequential "
          "single-threaded repeats (dots) and median (bar, value printed). Log-scaled x-axes. Same machine; timings vary "
          "between runs.")


# --------------------------------------------------------------------------- decision tree
def dt_depth(depth_slice: pd.DataFrame, dt_params: dict, base, captions):
    d = depth_slice.copy()
    d["k"] = d.param_max_depth.map(_key)
    crits = ["gini", "entropy"]
    fig, axes = plt.subplots(2, 2, figsize=(10.5, 6.4), sharex=True, sharey="row")
    x = np.arange(len(DEPTHS))
    for j, crit in enumerate(crits):
        g = d[d.param_criterion == crit].set_index("k").loc[DEPTHS]
        for i, (m, lab) in enumerate((("macro_f1", "Macro-F1"), ("accuracy", "Accuracy"))):
            ax = axes[i, j]
            mu, sd, tr = g[f"{m}_mean"].to_numpy(), g[f"{m}_sd"].to_numpy(), g[f"train_{m}_mean"].to_numpy()
            ax.fill_between(x, mu - sd, mu + sd, color=_tint(COLORS["decision_tree"], 0.25), lw=0)
            ax.plot(x, mu, "-o", color=COLORS["decision_tree"], ms=4.5, lw=1.8, label="held-out CV fold (mean ± SD)")
            ax.plot(x, tr, "--s", color=TRAIN_GREY, ms=4, lw=1.4, label="training fold (fit rows, mean)")
            sel = (crit == dt_params["criterion"]) and _key(dt_params["max_depth"])
            if sel:
                xi = DEPTHS.index(sel)
                ax.plot(x[xi], mu[xi], marker="*", ms=13, color=COLORS["decision_tree"], markeredgecolor="white", zorder=4)
            ax.set_title(f"{crit}: {lab}", fontsize=9.5, color=TEXT, loc="left")
            ax.grid(True, color=GRID)
            ax.set_xticks(x, [_depth_label(k) for k in DEPTHS], fontsize=7.8)
            _style(ax)
        axes[1, j].set_xlabel("max_depth", fontsize=8.5, color=TEXT2)
    h, lab = axes[0, 0].get_legend_handles_labels()
    h.append(plt.Line2D([], [], marker="*", ls="none", ms=12, color=COLORS["decision_tree"]))
    lab.append("selected configuration")
    fig.legend(h, lab, loc="upper center", ncol=3, frameon=False, fontsize=8, bbox_to_anchor=(0.5, 1.03))
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    _save(fig, base, captions, f"Decision tree: training-fold vs held-out CV Macro-F1 (top) and accuracy (bottom) against "
          f"max_depth for gini (left) and entropy (right), with min_samples_leaf={dt_params['min_samples_leaf']} and "
          f"ccp_alpha={dt_params['ccp_alpha']} fixed at the selected values. Band = ±1 SD over the 5 folds; star = selected "
          "configuration. The vertical distance between the lines is the generalization gap (dt_depth_slice_at_selected.csv).")


def dt_hyperparameters(dt: pd.DataFrame, dt_params: dict, base, captions):
    d = dt.copy()
    d["k"] = d.param_max_depth.map(_key)
    g = d[(d.param_criterion == dt_params["criterion"]) & (d.k == _key(dt_params["max_depth"]))]
    msl = sorted(g.param_min_samples_leaf.astype(int).unique())
    ccp = sorted(g.param_ccp_alpha.astype(float).unique())
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.0), gridspec_kw={"width_ratios": [1, 1, 1.05]})
    for ax, m, lab in ((axes[0], "macro_f1_mean", "CV Macro-F1"), (axes[1], "accuracy_mean", "CV accuracy")):
        M = np.array([[g[(g.param_min_samples_leaf.astype(int) == a) & (g.param_ccp_alpha.astype(float) == b)][m].item()
                       for b in ccp] for a in msl])
        im = ax.imshow(M, cmap=matplotlib.colors.LinearSegmentedColormap.from_list("b", ["#cce3fd", "#0e3d7e"]), aspect="auto")
        thr = M.min() + 0.6 * (M.max() - M.min())
        for a in range(len(msl)):
            for b in range(len(ccp)):
                ax.text(b, a, f"{M[a, b]:.4f}", ha="center", va="center", fontsize=7.6,
                        color="white" if M[a, b] > thr else TEXT)
        ax.set_xticks(range(len(ccp)), [f"{v:g}" for v in ccp], fontsize=8)
        ax.set_yticks(range(len(msl)), msl, fontsize=8)
        ax.set_xlabel("ccp_alpha", fontsize=8.5, color=TEXT2)
        ax.set_ylabel("min_samples_leaf", fontsize=8.5, color=TEXT2)
        ax.set_title(f"{lab} (mean of 5 folds)", fontsize=9.5, color=TEXT, loc="left")
        ax.tick_params(length=0, colors=TEXT2)
        sel = (msl.index(int(dt_params["min_samples_leaf"])), ccp.index(float(dt_params["ccp_alpha"])))
        ax.add_patch(plt.Rectangle((sel[1] - 0.5, sel[0] - 0.5), 1, 1, fill=False, edgecolor=COLORS["decision_tree"], lw=2.2))
        cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
        cb.ax.tick_params(labelsize=7, colors=TEXT2)
    ax = axes[2]
    piv = d.pivot_table(index=["k", "param_min_samples_leaf", "param_ccp_alpha"], columns="param_criterion",
                        values="macro_f1_mean").reset_index()
    lo = min(piv.gini.min(), piv.entropy.min()) - 0.003
    hi = max(piv.gini.max(), piv.entropy.max()) + 0.003
    ax.plot([lo, hi], [lo, hi], ls=":", color=TRAIN_GREY, lw=1)
    shallow = piv.k.isin(["2", "3", "4"])
    ax.scatter(piv.gini[~shallow], piv.entropy[~shallow], s=12, color=COLORS["decision_tree"], alpha=0.55, edgecolor="none",
               label="max_depth ≥ 5 or None")
    ax.scatter(piv.gini[shallow], piv.entropy[shallow], s=14, facecolor="white", edgecolor=COLORS["decision_tree"], lw=0.9,
               label="max_depth 2–4")
    ax.set(xlim=(lo, hi), ylim=(lo, hi))
    ax.set_xlabel("gini: CV Macro-F1", fontsize=8.5, color=TEXT2)
    ax.set_ylabel("entropy: CV Macro-F1", fontsize=8.5, color=TEXT2)
    ax.set_title(f"Paired criteria ({len(piv)} matched settings)", fontsize=9.5, color=TEXT, loc="left")
    ax.legend(fontsize=7.3, frameon=False, loc="upper left")
    ax.grid(True, color=GRID)
    _style(ax)
    fig.tight_layout()
    _save(fig, base, captions, f"Decision tree hyperparameters. Left/centre: mean CV Macro-F1 and accuracy over "
          f"min_samples_leaf x ccp_alpha at criterion={dt_params['criterion']}, max_depth={dt_params['max_depth']} (selected "
          "values; outlined cell = selected configuration). Right: CV Macro-F1 of gini vs entropy for every matched "
          "(max_depth, min_samples_leaf, ccp_alpha) setting; dotted line = equality. Full grid: dt_hyperparameter_comparison.csv.")


def small_tree(nodes: pd.DataFrame, info: dict, base, captions):
    n = nodes.set_index("node_id")
    pos, leaves = {}, []

    def layout(i, depth):
        r = n.loc[i]
        if r.is_leaf:
            pos[i] = (len(leaves), depth)
            leaves.append(i)
            return pos[i][0]
        xl = layout(int(r.left_child), depth + 1)
        xr = layout(int(r.right_child), depth + 1)
        pos[i] = ((xl + xr) / 2, depth)
        return pos[i][0]

    layout(0, 0)
    W = max(len(leaves), 2)
    fig, ax = plt.subplots(figsize=(max(11, 1.9 * W), 6.2))
    for i, r in n.iterrows():
        x0, y0 = pos[i]
        if not r.is_leaf:
            for child, txt in ((int(r.left_child), "no"), (int(r.right_child), "yes")):
                x1, y1 = pos[child]
                ax.plot([x0, x1], [-y0 - 0.22, -y1 + 0.3], color="#bdbdbd", lw=1.2, zorder=1)
                ax.text((x0 + x1) / 2 + (-0.12 if txt == "no" else 0.12), -(y0 + y1) / 2 + 0.07, txt, fontsize=7.5,
                        color=TEXT2, ha="right" if txt == "no" else "left")
    for i, r in n.iterrows():
        x0, y0 = pos[i]
        maj = int(r.majority_class)
        face = _tint(COLORS["decision_tree"], 0.28) if maj == -1 else _tint(COLORS["gradient_boosting"], 0.22)
        if r.is_leaf:
            txt = (f"predict {'Phishing (-1)' if maj == -1 else 'Legitimate (1)'}\n"
                   f"n = {int(r.n_train_rows):,}\nP(Phishing) = {r.p_phishing:.3f}")
        else:
            txt = f"{r.split_feature} == {int(r.split_code)} ?\nn = {int(r.n_train_rows):,}\nP(Phishing) = {r.p_phishing:.3f}"
        ax.text(x0, -y0, txt, ha="center", va="center", fontsize=7.6, color=TEXT, zorder=3,
                bbox=dict(boxstyle="round,pad=0.45", facecolor=face, edgecolor="#9e9e9e" if not r.is_leaf else "none", lw=0.8))
    ax.set_xlim(-0.8, W - 0.2)
    ax.set_ylim(-(n.index.map(lambda i: pos[i][1]).max()) - 0.6, 0.6)
    ax.axis("off")
    h = [matplotlib.patches.Patch(facecolor=_tint(COLORS["decision_tree"], 0.28), label="majority Phishing (-1)"),
         matplotlib.patches.Patch(facecolor=_tint(COLORS["gradient_boosting"], 0.22), label="majority Legitimate (1)")]
    ax.legend(handles=h, loc="upper right", fontsize=7.5, frameon=False)
    _save(fig, base, captions, f"Small decision tree (criterion={info['config']['params']['criterion']}, max_depth=3, "
          f"other parameters default) fitted on the full training partition; {info['n_leaves']} leaves. Each internal node "
          "asks whether a feature equals a code (one-hot split): right branch = yes, left = no. n = training rows reaching "
          f"the node; P(Phishing) = training share of Result -1 in the node. Training CV Macro-F1 "
          f"{info['cv_macro_f1_mean']:.4f}, accuracy {info['cv_accuracy_mean']:.4f}. Code meanings are UNDOCUMENTED.")


# --------------------------------------------------------------------------- random forest
def rf_n_estimators(curves: pd.DataFrame, summary: pd.DataFrame, rf_p: dict, base, captions):
    s = summary[summary.family == "random_forest"].copy()
    s["kd"], s["kf"] = s.param_max_depth.map(_key), s.param_max_features.map(_key)
    kd, kf = _key(rf_p["max_depth"]), _key(rf_p["max_features"])
    pts = s[(s.kd == kd) & (s.kf == kf)].sort_values("param_n_estimators")
    big = pts[pts.param_n_estimators.astype(int) == MAX_N_ESTIMATORS].config_id.item()
    cv = curves[curves.config_id == big]
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.9))
    for ax, m, lab in ((axes[0], "macro_f1", "Macro-F1"), (axes[1], "accuracy", "Accuracy")):
        h = cv[cv.split == "heldout"].sort_values("n_estimators")
        t = cv[cv.split == "train_fold"].sort_values("n_estimators")
        ax.fill_between(h.n_estimators, h[f"{m}_mean"] - h[f"{m}_sd"], h[f"{m}_mean"] + h[f"{m}_sd"],
                        color=_tint(COLORS["random_forest"], 0.2), lw=0)
        ax.plot(h.n_estimators, h[f"{m}_mean"], color=COLORS["random_forest"], lw=1.6, label="held-out CV fold (mean ± SD)")
        ax.plot(t.n_estimators, t[f"{m}_mean"], "--", color=TRAIN_GREY, lw=1.3, label="training fold (fit rows, mean)")
        ax.errorbar(pts.param_n_estimators.astype(int), pts[f"{m}_mean"], yerr=pts[f"{m}_sd"], fmt="s", color=COLORS["random_forest"],
                    ms=5, capsize=2.5, markeredgecolor="white", zorder=4, label="independent grid fits")
        sel = pts[pts.param_n_estimators.astype(int) == int(rf_p["n_estimators"])]
        ax.plot(sel.param_n_estimators.astype(int), sel[f"{m}_mean"], marker="*", ms=13, color=COLORS["random_forest"],
                markeredgecolor="white", zorder=5, ls="none", label="selected")
        ax.set_xscale("log")
        ax.set_xlabel("number of trees (log scale)", fontsize=8.5, color=TEXT2)
        ax.set_title(lab, fontsize=10, color=TEXT, loc="left")
        ax.grid(True, color=GRID, which="major")
        _style(ax)
    h, lab = axes[0].get_legend_handles_labels()
    fig.legend(h, lab, loc="upper center", ncol=4, frameon=False, fontsize=8, bbox_to_anchor=(0.5, 1.05))
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    _save(fig, base, captions, f"Random forest: performance against the number of trees at max_depth={rf_p['max_depth']}, "
          f"max_features={rf_p['max_features']} (selected values). Lines: sub-forests of the first n trees of the "
          f"{MAX_N_ESTIMATORS}-tree forest in each CV fold (n = 1..{MAX_N_ESTIMATORS}; held-out mean ± SD and training-fold "
          "mean). Squares: independently fitted grid configurations (mean ± SD); star = selected. Log-scaled x-axis.")


def rf_depth(d: pd.DataFrame, rf_p: dict, base, captions):
    d = d.copy()
    d["kd"], d["kf"] = d.param_max_depth.map(_key), d.param_max_features.map(_key)
    depths = [k for k in ["5", "10", "15", "20", "None"] if k in set(d.kd)]
    x = np.arange(len(depths))
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 3.9))
    panels = (("macro_f1_mean", "Held-out CV Macro-F1"), ("accuracy_mean", "Held-out CV accuracy"),
              ("gap_macro_f1_mean", "Gap: training fold − held-out Macro-F1"))
    for ax, (col, title) in zip(axes, panels):
        for kf, c in zip(MAX_FEATURES_ORDER, RAMP4):
            g = d[d.kf == kf].set_index("kd").loc[depths]
            ax.plot(x, g[col], "-o", color=c, ms=4.5, lw=1.6, label=MAX_FEATURES_LABEL[kf])
        sel = d[(d.kd == _key(rf_p["max_depth"])) & (d.kf == _key(rf_p["max_features"]))]
        ax.plot(depths.index(_key(rf_p["max_depth"])), sel[col].item(), marker="*", ms=13, color=COLORS["random_forest"],
                markeredgecolor="white", zorder=4, ls="none", label="selected")
        ax.set_xticks(x, [_depth_label(k) for k in depths], fontsize=8)
        ax.set_xlabel("max_depth", fontsize=8.5, color=TEXT2)
        ax.set_title(title, fontsize=9.5, color=TEXT, loc="left")
        ax.grid(True, color=GRID)
        _style(ax)
    h, lab = axes[0].get_legend_handles_labels()
    fig.legend(h, lab, loc="upper center", ncol=5, frameon=False, fontsize=8, bbox_to_anchor=(0.5, 1.06),
               title="max_features (counted on the 68 one-hot columns)", title_fontsize=8)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    _save(fig, base, captions, f"Random forest with n_estimators={rf_p['n_estimators']} (selected): mean held-out CV "
          "Macro-F1 (left), accuracy (centre) and generalization gap in Macro-F1 (right) against max_depth, one line per "
          "max_features value; star = selected configuration. Values in rf_depth_by_max_features_at_selected_n.csv.")


def rf_max_features(mf: pd.DataFrame, div: pd.DataFrame, rf_p: dict, base, captions):
    mf = mf.copy()
    mf["kf"] = mf.param_max_features.map(_key)
    dv = div.copy()
    dv["kd"], dv["kf"] = dv.max_depth.map(_key), dv.max_features.map(_key)
    dv = dv[dv.kd == _key(rf_p["max_depth"])].set_index("kf").loc[MAX_FEATURES_ORDER]
    g = mf.set_index("kf").loc[MAX_FEATURES_ORDER]
    x = np.arange(len(MAX_FEATURES_ORDER))
    labels = [MAX_FEATURES_LABEL[k].replace(" (", "\n(").replace(": ", ":\n") for k in MAX_FEATURES_ORDER]
    fig, axes = plt.subplots(1, 3, figsize=(13.8, 4.2))
    ax = axes[0]
    for m, mk, off, lab in (("macro_f1", "o", -0.12, "Macro-F1"), ("accuracy", "s", 0.12, "accuracy")):
        ax.errorbar(x + off, g[f"{m}_mean"], yerr=g[f"{m}_sd"], fmt=mk, color=COLORS["random_forest"], ms=6, capsize=3,
                    markeredgecolor=COLORS["random_forest"], markeredgewidth=1.3, label=f"held-out CV {lab} (mean ± SD)",
                    markerfacecolor=COLORS["random_forest"] if m == "macro_f1" else "white")
        ax.plot(x + off, g[f"train_{m}_mean"], "_", color=TRAIN_GREY, ms=12, mew=2, ls="none",
                label="training fold (mean)" if m == "macro_f1" else None)
    ax.set_title(f"CV performance (n={rf_p['n_estimators']}, depth={rf_p['max_depth']})", fontsize=9.5, color=TEXT, loc="left")
    ax.legend(fontsize=7, frameon=False, loc="center left", bbox_to_anchor=(0.0, 0.62))
    ax2 = axes[1]
    ax2.plot(x, dv.mean_pairwise_corr_p_phishing_mean_over_folds, "-o", color=COLORS["random_forest"], ms=5,
             label="corr. of tree P(Phishing)")
    ax2.plot(x, dv.mean_pairwise_corr_errors_mean_over_folds, "--s", color=COLORS["random_forest"], ms=5,
             markerfacecolor="white", label="corr. of tree errors")
    ax2.plot(x, dv.mean_pairwise_disagreement_mean_over_folds, ":^", color=TEXT2, ms=5, label="disagreement rate")
    ax2.set_title(f"Between-tree statistics ({MAX_N_ESTIMATORS} trees)", fontsize=9.5, color=TEXT, loc="left")
    ax2.legend(fontsize=7, frameon=False)
    ax3 = axes[2]
    ax3.plot(x, dv.mean_single_tree_macro_f1_mean_over_folds, "--o", color=TRAIN_GREY, ms=5, label="mean single tree")
    ax3.plot(x, dv.forest_macro_f1_mean_over_folds, "-s", color=COLORS["random_forest"], ms=5, label=f"forest ({MAX_N_ESTIMATORS} trees)")
    ax3.set_title("Held-out Macro-F1: single trees vs forest", fontsize=9.5, color=TEXT, loc="left")
    ax3.legend(fontsize=7, frameon=False)
    for a in axes:
        a.set_xticks(x, labels, fontsize=7.4)
        a.set_xlabel("max_features", fontsize=8.5, color=TEXT2)
        a.grid(True, color=GRID)
        _style(a)
    fig.tight_layout()
    _save(fig, base, captions, f"Random forest and max_features. Left: held-out CV Macro-F1 and accuracy (mean ± SD) and "
          f"training-fold means at n_estimators={rf_p['n_estimators']}, max_depth={rf_p['max_depth']}. Centre: mean pairwise "
          f"Pearson correlation of the trees' P(Phishing) and of their error indicators, and mean pairwise disagreement of "
          f"hard predictions, on held-out CV rows ({MAX_N_ESTIMATORS}-tree forests, max_depth={rf_p['max_depth']}, mean over "
          "5 folds). Right: mean single-tree vs forest held-out Macro-F1. Training partition only (rf_diversity_summary.csv).")


# --------------------------------------------------------------------------- boosting
def boosting_complexity(curves: pd.DataFrame, summary: pd.DataFrame, selected: pd.DataFrame, base, captions):
    fams = ["adaboost", "gradient_boosting"]
    ylo = 0.84  # lower y-limit; curve values below it are listed in the panel (never silently dropped)
    fig, axes = plt.subplots(2, 2, figsize=(11, 7.2), sharex=True, sharey="row")
    for i, f in enumerate(fams):
        s = summary[summary.family == f].copy()
        s["lr"] = s.param_learning_rate.astype(float)
        sel = selected.set_index("family").loc[f]
        for j, (m, lab) in enumerate((("macro_f1", "Macro-F1"), ("accuracy", "Accuracy"))):
            ax = axes[i, j]
            for lr, c in zip(sorted(s.lr.unique()), RAMP4):
                big = s[(s.lr == lr) & (s.param_n_estimators.astype(int) == MAX_N_ESTIMATORS)].config_id.item()
                cv = curves[curves.config_id == big]
                h = cv[cv.split == "heldout"].sort_values("n_estimators")
                t = cv[cv.split == "train_fold"].sort_values("n_estimators")
                ax.plot(h.n_estimators, h[f"{m}_mean"], color=c, lw=1.6, label=f"learning_rate {lr:g}: held-out CV")
                ax.plot(t.n_estimators, t[f"{m}_mean"], ":", color=c, lw=1.2, label=f"learning_rate {lr:g}: training fold")
                pts = s[s.lr == lr].sort_values("param_n_estimators")
                ax.plot(pts.param_n_estimators.astype(int), pts[f"{m}_mean"], "o", color=c, ms=4, markeredgecolor="white", zorder=4)
            below = []
            for lr in sorted(s.lr.unique()):
                big = s[(s.lr == lr) & (s.param_n_estimators.astype(int) == MAX_N_ESTIMATORS)].config_id.item()
                cv = curves[(curves.config_id == big) & (curves.split == "heldout")]
                low = cv[cv[f"{m}_mean"] < ylo]
                if len(low):
                    a_, b_ = int(low.n_estimators.min()), int(low.n_estimators.max())
                    st = f"stage {a_}" if a_ == b_ else f"stages {a_}–{b_}"
                    below.append(f"lr {lr:g}: {st} below axis (min {low[f'{m}_mean'].min():.3f})")
            if below:
                ax.text(0.98, 0.04, "\n".join(below), transform=ax.transAxes, ha="right", va="bottom", fontsize=6.8,
                        color=TEXT2)
            fam_ids = s[s.param_n_estimators.astype(int) == MAX_N_ESTIMATORS].config_id
            top = curves[curves.config_id.isin(fam_ids)][["macro_f1_mean", "accuracy_mean"]].to_numpy().max()
            ax.set_ylim(ylo, min(1.0, top + 0.01))
            ss = s[s.config_id == sel.config_id]
            ax.plot(ss.param_n_estimators.astype(int), ss[f"{m}_mean"], marker="*", ms=14, color=COLORS[f],
                    markeredgecolor=TEXT, markeredgewidth=0.6, zorder=5, ls="none")
            ax.set_xscale("log")
            ax.set_title(f"{FAMILY_NAMES[f]}: {lab}", fontsize=9.5, color=TEXT, loc="left")
            ax.grid(True, color=GRID, which="major")
            _style(ax)
        axes[1, 0].set_xlabel("number of boosting stages (log scale)", fontsize=8.5, color=TEXT2)
        axes[1, 1].set_xlabel("number of boosting stages (log scale)", fontsize=8.5, color=TEXT2)
    lrs = sorted(summary[summary.family == "adaboost"].param_learning_rate.astype(float).unique())
    h = [plt.Line2D([], [], color=c, lw=1.8, label=f"learning_rate {lr:g}") for lr, c in zip(lrs, RAMP4)]
    h += [plt.Line2D([], [], color=TEXT2, lw=1.6, label="held-out CV fold (mean)"),
          plt.Line2D([], [], color=TEXT2, lw=1.2, ls=":", label="training fold (mean)"),
          plt.Line2D([], [], marker="o", ls="none", color=TEXT2, ms=4, label="independent grid fits"),
          plt.Line2D([], [], marker="*", ls="none", color=TEXT2, ms=11, label="selected (family colour)")]
    fig.legend(handles=h, loc="upper center", ncol=4, frameon=False, fontsize=8, bbox_to_anchor=(0.5, 1.05))
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    _save(fig, base, captions, "AdaBoost (top) and Gradient Boosting (bottom): mean Macro-F1 (left) and accuracy (right) "
          f"against the number of boosting stages, one colour per learning rate. Lines: staged predictions (stages "
          f"1..{MAX_N_ESTIMATORS}) of the {MAX_N_ESTIMATORS}-stage fit in each CV fold, held-out (solid) and training fold "
          "(dotted). Dots: independently fitted grid configurations; star = selected. Log-scaled x-axis; y-axis from "
          "0.84 — held-out stages below it are listed inside each panel. Values: cv_complexity_curves_summary.csv.")


def boosting_cost(summary: pd.DataFrame, base, captions):
    fams = ["random_forest", "adaboost", "gradient_boosting"]
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.9), sharex=True)
    for ax, col, title in ((axes[0], "fit_time_s_mean", "Fit time per CV fold (6,184–6,187 rows), s"),
                           (axes[1], "predict_time_s_mean", "predict() time per held-out fold, s")):
        for f in fams:
            s = summary[summary.family == f].copy()
            if f == "random_forest":
                s = s.groupby(s.param_n_estimators.astype(int))[col].agg(["min", "max", "median"]).reset_index()
                ax.fill_between(s.param_n_estimators, s["min"], s["max"], color=_tint(COLORS[f], 0.2), lw=0)
                ax.plot(s.param_n_estimators, s["median"], "-" + MARKERS[f], color=COLORS[f], ms=4.5, lw=1.5,
                        label="Random Forest (median; band = range over depth x max_features)")
            else:
                s = s.groupby(s.param_n_estimators.astype(int))[col].agg(["min", "max", "median"]).reset_index()
                ax.fill_between(s.param_n_estimators, s["min"], s["max"], color=_tint(COLORS[f], 0.25), lw=0)
                ax.plot(s.param_n_estimators, s["median"], "-" + MARKERS[f], color=COLORS[f], ms=4.5, lw=1.5,
                        label=f"{FAMILY_NAMES[f]} (median; band = range over learning rates)")
        ax.set_xscale("log")
        ax.set_yscale("log")
        _log_axis(ax.yaxis)
        ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
        ax.set_xticks([25, 50, 100, 200, 400], ["25", "50", "100", "200", "400"])
        ax.set_xlabel("n_estimators", fontsize=8.5, color=TEXT2)
        ax.set_title(title, fontsize=9.5, color=TEXT, loc="left")
        ax.grid(True, color=GRID, which="major")
        _style(ax)
    h, lab = axes[0].get_legend_handles_labels()
    fig.legend(h, lab, loc="upper center", ncol=1, frameon=False, fontsize=8, bbox_to_anchor=(0.5, 1.13))
    fig.tight_layout()
    _save(fig, base, captions, "Mean fit time (left) and predict() time (right) per CV fold against n_estimators for the "
          "random forest and the two boosting methods (single-threaded, incl. one-hot preprocessing). Line = median over "
          "the other grid parameters, band = their range. Log-log axes. Values: cv_model_summary.csv.")


# --------------------------------------------------------------------------- feature importance
def importance(rank: pd.DataFrame, base, captions):
    fams = [f for f in FAMILIES if f in set(rank.family)]
    fig, grid = plt.subplots(2, 5, figsize=(16.5, 13.5),
                             gridspec_kw={"wspace": 0.08, "hspace": 0.16, "width_ratios": [1, 1, 0.62, 1, 1]})
    for a in grid[:, 2]:
        a.axis("off")  # spacer column for the feature names of the right-hand pair
    for k, f in enumerate(fams):
        g = rank[rank.family == f].sort_values("permutation_importance_mean")
        y = np.arange(len(g))
        c0 = 0 if k % 2 == 0 else 3
        a1, a2 = grid[k // 2, c0], grid[k // 2, c0 + 1]
        a1.barh(y, g.builtin_importance, color=_tint(COLORS[f], 0.6), height=0.7)
        a2.barh(y, g.permutation_importance_mean, xerr=g.permutation_importance_sd, color=COLORS[f], height=0.7,
                error_kw=dict(ecolor=TEXT2, lw=0.7, capsize=1.5))
        a2.axvline(0, color=TEXT2, lw=0.7)
        a1.set_yticks(y, g.feature, fontsize=6.6)
        a2.set_yticks(y, [""] * len(y))
        a1.set_title(f"{FAMILY_NAMES[f]}\nbuilt-in (impurity, training data)", fontsize=8.5, color=TEXT, loc="left")
        a2.set_title("\npermutation on validation (Δ Macro-F1)", fontsize=8.5, color=TEXT, loc="left")
        for a in (a1, a2):
            a.xaxis.grid(True, color=GRID)
            a.tick_params(axis="x", labelsize=7)
            a.set_ylim(-0.7, len(g) - 0.3)
            _style(a)
    _save(fig, base, captions, "Feature importance of the four selected tree-based models at the original 30-feature level. "
          "For each model: built-in impurity importance (left; computed from the training data during fit, summed over the "
          "one-hot columns of each feature, sums to 1) and permutation importance on the validation partition (right; mean "
          "drop in Macro-F1 over 30 repeats ± SD, seed 42). Features ordered by permutation importance within each model. "
          "Not used for tuning.")


def importance_ranks(rank: pd.DataFrame, agree: pd.DataFrame, base, captions):
    fams = [f for f in FAMILIES if f in set(rank.family)]
    fig, axes = plt.subplots(1, len(fams), figsize=(3.6 * len(fams), 3.9), sharex=True, sharey=True)
    a = agree.set_index("family")
    for ax, f in zip(axes, fams):
        g = rank[rank.family == f]
        ax.plot([1, 30], [1, 30], ls=":", color=TRAIN_GREY, lw=1)
        ax.scatter(g.builtin_rank, g.permutation_rank, s=16, color=COLORS[f], edgecolor="white", lw=0.4, zorder=3,
                   marker=MARKERS[f])
        top = g.reindex(g.rank_difference_builtin_minus_permutation.abs().sort_values(ascending=False).index).head(3)
        # numbered markers next to the points + key in the top-left corner (empty region: built-in rank > 21,
        # permutation rank < 6), so labels never overlap each other or the data
        key = []
        for i, r in enumerate(top.sort_values("permutation_rank").itertuples(), start=1):
            ax.annotate(str(i), (r.builtin_rank, r.permutation_rank), xytext=(4, 3), textcoords="offset points",
                        fontsize=7, color=TEXT, fontweight="bold")
            key.append(f"{i} = {r.feature}")
        ax.text(0.03, 0.97, "\n".join(key), transform=ax.transAxes, fontsize=6.6, color=TEXT, ha="left", va="top")
        ax.set_xticks([1, 5, 10, 15, 20, 25, 30])
        ax.set_yticks([1, 5, 10, 15, 20, 25, 30])
        ax.set_title(f"{FAMILY_NAMES[f]}\nSpearman ρ = {a.loc[f, 'spearman_rho_builtin_vs_permutation']:.3f}", fontsize=8.8,
                     color=TEXT, loc="left")
        ax.set_xlabel("built-in rank (1 = largest)", fontsize=8, color=TEXT2)
        ax.grid(True, color=GRID)
        _style(ax)
    axes[0].set_ylabel("permutation rank on validation", fontsize=8, color=TEXT2)
    axes[0].invert_xaxis()
    axes[0].invert_yaxis()
    fig.tight_layout()
    _save(fig, base, captions, "Rank of each of the 30 original features under built-in impurity importance (x) vs "
          "validation permutation importance in Macro-F1 (y); dotted line = equal rank, ranks with ties share the minimum "
          "rank. The three features with the largest absolute rank difference are numbered (key in the top-left corner). Spearman ρ between the two "
          "importance values in each title (importance_rank_agreement.csv).")
