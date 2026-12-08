"""Phase 3 figures (300 dpi). Regenerate with: python -m src.run_phase3"""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from src.experiments.q1d_leakage import INVALID_LABEL, K_SELECTED_FEATURES  # noqa: E402
from src.protocol.figures import GRID, TEXT, TEXT2, _arrow, _box, _footer, _style, _tint  # noqa: E402

# Categorical slots 1-2 of the validated palette; marker shape is the secondary encoding.
COND = {
    "valid": dict(color="#257de0", marker="o", label="VALID: selection fitted inside each CV fit set"),
    "invalid": dict(color="#f47230", marker="s", label=f"{INVALID_LABEL}:\nselection fitted on all 7,731 training rows before CV"),
}


def plot_leakage_comparison(results: pd.DataFrame, ranks: pd.DataFrame, path, footer: str) -> None:
    fig = plt.figure(figsize=(11.5, 8.6), dpi=300)
    gs = fig.add_gridspec(2, 2, height_ratios=[1, 1.15], hspace=0.42, wspace=0.18)
    folds = sorted(results["fold"].unique())
    xpos = np.arange(len(folds) + 1)  # folds + mean
    for j, (metric, title) in enumerate((("accuracy", "Accuracy"), ("macro_f1", "Macro-F1"))):
        ax = fig.add_subplot(gs[0, j])
        for off, cond in ((-0.13, "valid"), (0.13, "invalid")):
            r = results[results.condition == cond].set_index("fold").loc[folds, metric].to_numpy()
            vals = np.append(r, r.mean())
            sd = r.std(ddof=1)
            c = COND[cond]
            ax.plot(xpos[:-1] + off, vals[:-1], linestyle="none", marker=c["marker"], markersize=8,
                    color=c["color"], markeredgecolor="white", markeredgewidth=1.2, zorder=3,
                    label=c["label"] if j == 0 else None)
            ax.errorbar(xpos[-1] + off, vals[-1], yerr=sd, fmt=c["marker"], markersize=8, color=c["color"],
                        markeredgecolor="white", markeredgewidth=1.2, capsize=3, elinewidth=1.4, zorder=3)
        diff = (results[results.condition == "invalid"].set_index("fold")[metric]
                - results[results.condition == "valid"].set_index("fold")[metric])
        ax.text(0.02, 0.04, f"invalid − valid per fold: min {diff.min():+.4f}, max {diff.max():+.4f}",
                transform=ax.transAxes, fontsize=7.8, color=TEXT,
                bbox=dict(facecolor="white", edgecolor="#bdbdbd", boxstyle="round,pad=0.3"))
        ax.axvline(len(folds) - 0.5, color=GRID, linewidth=1)
        ax.set_xticks(xpos, [f"fold {k}" for k in folds] + ["mean ± SD"], fontsize=8)
        lo = results[metric].min() - 0.02
        ax.set_ylim(lo, min(1.0, results[metric].max() + 0.012))
        ax.set_ylabel(title + " on held-out CV fold", fontsize=8.5, color=TEXT)
        ax.set_title(f"({'ab'[j]}) {title}, frozen 5-fold CV inside Train", fontsize=10, color=TEXT, loc="left")
        ax.yaxis.grid(True, color=GRID, zorder=0)
        _style(ax)
    fig.legend(loc="upper center", ncol=2, frameon=False, fontsize=8.3, bbox_to_anchor=(0.5, 0.995))

    # (c) chi2 rank of the top one-hot columns in every fit set
    ax = fig.add_subplot(gs[1, :])
    sets = [f"fold_{k}_fit_rows" for k in folds] + ["global_all_training_rows"]
    set_lbl = [f"fold {k} fit set\n(valid)" for k in folds] + ["all training rows\n(INVALID fit)"]
    piv = ranks.pivot(index="onehot_column", columns="fit_set", values="rank")[sets]
    sel = ranks.pivot(index="onehot_column", columns="fit_set", values="selected")[sets]
    top = piv["global_all_training_rows"].sort_values().index[:K_SELECTED_FEATURES + 4]
    piv, sel = piv.loc[top], sel.loc[top]
    sel_face, no_face = _tint("#257de0", 0.30), "#f2f2f2"
    for i, col in enumerate(top):
        for jj, s in enumerate(sets):
            face = sel_face if sel.loc[col, s] else no_face
            if s == "global_all_training_rows":
                face = _tint("#f47230", 0.35) if sel.loc[col, s] else no_face
            ax.add_patch(plt.Rectangle((jj - 0.48, i - 0.46), 0.96, 0.92, facecolor=face, edgecolor="white", linewidth=2))
            ax.text(jj, i, str(int(piv.loc[col, s])), ha="center", va="center", fontsize=8, color=TEXT)
    ax.plot([-0.5, len(sets) - 0.5], [K_SELECTED_FEATURES - 0.5] * 2, color=TEXT, linewidth=1.2, linestyle="--")
    ax.text(len(sets) - 0.4, K_SELECTED_FEATURES - 0.5, f"k = {K_SELECTED_FEATURES} cut-off", va="center",
            fontsize=8, color=TEXT)
    ax.set_xlim(-0.6, len(sets) + 0.6)
    ax.set_ylim(len(top) - 0.5, -0.5)
    ax.set_xticks(range(len(sets)), set_lbl, fontsize=8)
    ax.set_yticks(range(len(top)), list(top), fontsize=8)
    ax.tick_params(length=0, colors=TEXT2)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_title("(c) chi² rank of each one-hot column per fit set (shaded = among the k selected); "
                 "rows ordered by the INVALID global ranking", fontsize=10, color=TEXT, loc="left")
    _footer(fig, footer)
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def plot_pipeline_diagram(facts: dict, path) -> None:
    fig, ax = plt.subplots(figsize=(11, 7.6), dpi=300)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    ax.text(0.01, 0.975, "Phase 3: leakage-safe preprocessing and the Q1(d) controlled comparison",
            fontsize=12, color=TEXT)
    blue, orange, grey = "#257de0", "#f47230", "#9e9e9e"
    # source
    _box(ax, 0.25, 0.86, 0.50, 0.065,
         f"Training partition only: {facts['n_train']:,} rows, frozen cv_fold 0-4\n"
         "Validation & Test partitions: NOT accessed in Q1(d)", size=8.4, weight="bold")
    # valid lane
    ax.text(0.03, 0.803, "VALID (production pipeline)", fontsize=9.5, color=blue, weight="bold")
    _box(ax, 0.03, 0.62, 0.42, 0.16,
         "for each fold k = 0..4:\n"
         f"  fit rows (~{facts['n_fit']:,})  ->  fit  OneHotEncoder\n"
         f"                       ->  fit  SelectKBest(chi2, k={facts['k']})\n"
         "                       ->  fit  LogisticRegression\n"
         f"  held-out rows (~{facts['n_held']:,}) -> transform + predict only",
         edge=blue, face=_tint(blue, 0.10), size=8.0, ha="left")
    # invalid lane
    ax.text(0.55, 0.803, INVALID_LABEL, fontsize=9.5, color=orange, weight="bold")
    _box(ax, 0.55, 0.62, 0.42, 0.16,
         f"ONCE, before CV, on all {facts['n_train']:,} training rows:\n"
         f"  fit SelectKBest(chi2, k={facts['k']})  <- sees held-out labels\n"
         "for each fold k = 0..4:\n"
         "  fit LogisticRegression on fit rows (pre-selected columns)\n"
         "  predict held-out rows",
         edge=orange, face=_tint(orange, 0.12), size=8.0, ha="left")
    _arrow(ax, 0.25, 0.892, 0.12, 0.825)
    _arrow(ax, 0.75, 0.892, 0.88, 0.825)
    # identical elements
    _box(ax, 0.10, 0.47, 0.80, 0.09,
         "Identical in both conditions: rows, frozen folds, one-hot schema (verified per fold), k, "
         "LogisticRegression parameters,\n"
         f"metrics (pos_label = -1 Phishing), seed {facts['seed']}. Only difference: which rows' labels "
         "the feature selector is fitted on.", size=8.0)
    _arrow(ax, 0.24, 0.62, 0.40, 0.565)
    _arrow(ax, 0.76, 0.62, 0.60, 0.565)
    # preprocessing architecture
    ax.text(0.03, 0.39, "Reusable preprocessing (src/preprocessing/pipelines.py) — fitted inside a Pipeline only",
            fontsize=9.5, color=TEXT, weight="bold")
    _box(ax, 0.03, 0.20, 0.46, 0.16,
         "build_preprocessor('onehot')   [main]\n"
         "ColumnTransformer(remainder='drop'): 30 categorical columns\n"
         "  SimpleImputer(most_frequent, NaN only; 0 stays a category)\n"
         "  OneHotEncoder(handle_unknown='ignore') -> 68 cols (sparse)\n"
         "  numeric branch: median imputer + StandardScaler (inactive)",
         edge=grey, size=7.6, ha="left")
    _box(ax, 0.51, 0.20, 0.46, 0.16,
         "build_preprocessor('ordinal')   [CategoricalNB]\n"
         "  SimpleImputer(most_frequent, NaN only)\n"
         "  OrdinalEncoder: codes -> 0..k-1, unknown -> 3\n"
         "  CategoricalNB(min_categories=4)\n"
         "Target, row/group IDs, partition, cv_fold never reach the model",
         edge=grey, size=7.8, ha="left")
    _box(ax, 0.03, 0.05, 0.94, 0.09,
         "Model families:  LogReg, MultinomialNB, BernoulliNB -> one-hot (sparse)   |   KNN, DT, RF, AdaBoost, GB, (MLP) -> one-hot (dense)\n"
         "CategoricalNB -> ordinal.   No scaling of the 30 categorical codes (one-hot columns are 0/1).\n"
         "GridSearchCV(cv=cv_splits()) refits the whole Pipeline on each CV fit set.",
         size=7.6)
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


# --------------------------------------------------------------------------- #
# Second Q1(d) demonstration: direct target leakage (added after the first result; D-015)
# --------------------------------------------------------------------------- #
def plot_target_leakage(results: pd.DataFrame, path, footer: str) -> None:
    from src.experiments.q1d_target_leakage import INVALID_LABEL as TL_INVALID, LEAKED_COLUMN

    cond_style = {
        "valid": dict(color="#257de0", marker="o", label="VALID BASELINE: 30 features (68 one-hot columns)"),
        "invalid": dict(color="#f47230", marker="s",
                        label=f"{TL_INVALID}:\n68 columns + {LEAKED_COLUMN} built from held-out labels"),
    }
    fig = plt.figure(figsize=(11.5, 8.4), dpi=300)
    gs = fig.add_gridspec(2, 2, height_ratios=[1, 0.9], hspace=0.5, wspace=0.22)
    folds = sorted(results["fold"].unique())
    xpos = np.arange(len(folds) + 1)
    for j, (metric, title) in enumerate((("accuracy", "Accuracy"), ("macro_f1", "Macro-F1"))):
        ax = fig.add_subplot(gs[0, j])
        for off, cond in ((-0.13, "valid"), (0.13, "invalid")):
            r = results[results.condition == cond].set_index("fold").loc[folds, metric].to_numpy()
            c = cond_style[cond]
            ax.plot(xpos[:-1] + off, r, linestyle="none", marker=c["marker"], markersize=8, color=c["color"],
                    markeredgecolor="white", markeredgewidth=1.2, zorder=3, label=c["label"] if j == 0 else None)
            ax.errorbar(xpos[-1] + off, r.mean(), yerr=r.std(ddof=1), fmt=c["marker"], markersize=8,
                        color=c["color"], markeredgecolor="white", markeredgewidth=1.2, capsize=3, zorder=3)
            ax.annotate(f"{r.mean():.4f}", (xpos[-1] + off, r.mean()), textcoords="offset points",
                        xytext=(0, 9) if cond == "invalid" else (-9, 0), ha="center" if cond == "invalid" else "right",
                        va="bottom" if cond == "invalid" else "center", fontsize=7.5, color=TEXT)
        d = (results[results.condition == "invalid"].set_index("fold")[metric]
             - results[results.condition == "valid"].set_index("fold")[metric])
        ax.text(0.02, 0.05, f"invalid − valid: mean {d.mean():+.4f} (per fold {d.min():+.4f} to {d.max():+.4f})",
                transform=ax.transAxes, fontsize=7.6, color=TEXT,
                bbox=dict(facecolor="white", edgecolor="#bdbdbd", boxstyle="round,pad=0.3"))
        ax.axvline(len(folds) - 0.5, color=GRID, linewidth=1)
        ax.set_xticks(xpos, [f"fold {k}" for k in folds] + ["mean ± SD"], fontsize=8)
        ax.set_ylim(max(0.0, results[metric].min() - 0.03), 1.008)
        ax.set_ylabel(f"{title} on held-out CV fold", fontsize=8.5, color=TEXT)
        ax.set_title(f"({'ab'[j]}) {title}, frozen 5-fold CV inside Train", fontsize=10, color=TEXT, loc="left")
        ax.yaxis.grid(True, color=GRID, zorder=0)
        _style(ax)
    fig.legend(loc="upper center", ncol=2, frameon=False, fontsize=8.3, bbox_to_anchor=(0.5, 0.995))

    names = {-1: "Phishing (-1)", 1: "Legitimate (1)"}
    for j, cond in enumerate(("valid", "invalid")):
        ax = fig.add_subplot(gs[1, j])
        g = results[results.condition == cond]
        cm = np.array([[g.tp_phishing.sum(), g.fn_phishing.sum()], [g.fp_phishing.sum(), g.tn_phishing.sum()]])
        base = cond_style[cond]["color"]
        for r in range(2):
            for c in range(2):
                face = _tint(base, 0.35) if r == c else "#f2f2f2"
                ax.add_patch(plt.Rectangle((c - 0.48, r - 0.46), 0.96, 0.92, facecolor=face, edgecolor="white", linewidth=2))
                ax.text(c, r, f"{cm[r, c]:,}", ha="center", va="center", fontsize=11, color=TEXT)
        ax.set_xlim(-0.6, 1.6)
        ax.set_ylim(1.6, -0.6)
        ax.set_xticks([0, 1], [names[-1], names[1]], fontsize=8.5)
        ax.set_yticks([0, 1], [names[-1], names[1]], fontsize=8.5)
        ax.set_xlabel("predicted", fontsize=8.5, color=TEXT2)
        ax.set_ylabel("true", fontsize=8.5, color=TEXT2)
        ax.tick_params(length=0, colors=TEXT2)
        for s in ax.spines.values():
            s.set_visible(False)
        lbl = "VALID BASELINE" if cond == "valid" else TL_INVALID
        ax.set_title(f"({'cd'[j]}) Pooled out-of-fold confusion matrix\n{lbl}", fontsize=9.3, color=TEXT, loc="left")
    _footer(fig, footer)
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
