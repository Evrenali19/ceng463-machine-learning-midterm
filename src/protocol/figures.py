"""Phase 2 figures (300 dpi). Regenerate with: python -m src.protocol.run_phase2"""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.patches import FancyBboxPatch  # noqa: E402

# Reference categorical slots 1-3 (validated all-pairs in Phase 1) + marker shapes as 2nd encoding
PART_COLORS = {"train": "#257de0", "val": "#f47230", "test": "#00b894"}
PART_MARKERS = {"train": "o", "val": "s", "test": "^"}
PART_NAMES = {"train": "Train", "val": "Validation", "test": "Test"}
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"
STRATEGY_LABELS = {
    "A_random": "A  Random",
    "B_stratified": "B  Stratified",
    "C_group_stratified": "C  Group-aware stratified\n(PRIMARY)",
    "D_group_shuffle": "D  Group shuffle\n(reference)",
}


def _style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color("#bdbdbd")
    ax.tick_params(colors=TEXT2, labelsize=8.5)


def _footer(fig, text):
    fig.text(0.01, 0.01, text, fontsize=6.8, color=TEXT2)


def plot_split_comparison(summary: pd.DataFrame, path) -> None:
    strategies = summary["strategy"].tolist()[::-1]
    s = summary.set_index("strategy").loc[strategies]
    y = np.arange(len(strategies))
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.4), dpi=300, sharey=True,
                                   gridspec_kw={"width_ratios": [1.25, 1]})
    h = 0.36
    for off, p, col in ((h / 2, "val", "pct_val_rows_vector_in_train"),
                        (-h / 2, "test", "pct_test_rows_vector_in_train")):
        vals = s[col].to_numpy()
        ax1.barh(y + off, vals, height=h, color=PART_COLORS[p], edgecolor="white", linewidth=1.5,
                 label=f"{PART_NAMES[p]} rows", zorder=3)
        for yi, v in zip(y + off, vals):
            ax1.text(v + 0.8, yi, f"{v:.1f}%", va="center", fontsize=7.5, color=TEXT)
    ax1.set_xlim(0, max(60, s[["pct_val_rows_vector_in_train", "pct_test_rows_vector_in_train"]].max().max() * 1.2))
    ax1.set_xlabel("% of rows whose 30-feature vector also occurs in Train", fontsize=8.5, color=TEXT)
    ax1.set_title("(a) Cross-partition feature-vector overlap", fontsize=10, color=TEXT, loc="left")
    ax1.xaxis.grid(True, color=GRID, zorder=0)
    ax1.legend(frameon=False, fontsize=8, loc="lower right")
    ax1.set_yticks(y, [STRATEGY_LABELS[k] for k in strategies], fontsize=8.5)
    _style(ax1)

    for p in ("train", "val", "test"):
        ax2.scatter(s[f"dev_from_requested_pct_points_{p}"], y, s=46, marker=PART_MARKERS[p],
                    color=PART_COLORS[p], edgecolor="white", linewidth=1, zorder=3, label=PART_NAMES[p])
    lim = max(1.0, float(np.abs(s[[f"dev_from_requested_pct_points_{p}" for p in ("train", "val", "test")]]).max().max()) * 1.3)
    ax2.set_xlim(-lim, lim)
    ax2.axvline(0, color="#9e9e9e", linewidth=1, zorder=1)
    ax2.set_xlabel("Achieved minus requested share (percentage points)", fontsize=8.5, color=TEXT)
    ax2.set_title("(b) Partition size vs requested 70/15/15", fontsize=10, color=TEXT, loc="left")
    ax2.xaxis.grid(True, color=GRID, zorder=0)
    ax2.legend(frameon=False, fontsize=8, loc="upper right")
    _style(ax2)
    fig.suptitle("Split strategy comparison (random_state = 42, n = 11,055)", x=0.01, ha="left",
                 fontsize=11, color=TEXT)
    _footer(fig, "Overlap counts identical feature vectors (exact-row duplicates and label-conflicting vectors). "
            "Values: split_comparison.csv, group_overlap_analysis.csv.")
    fig.tight_layout(rect=(0, 0.03, 1, 0.95))
    fig.savefig(path, dpi=300)
    plt.close(fig)


def plot_class_proportions(cls: pd.DataFrame, overall_pct_neg: float, path) -> None:
    strategies = list(dict.fromkeys(cls["strategy"]))[::-1]
    fig, ax = plt.subplots(figsize=(8.5, 4.2), dpi=300)
    offsets = {"train": 0.2, "val": 0.0, "test": -0.2}
    for p in ("train", "val", "test"):
        sub = cls[cls.partition == p].set_index("strategy").loc[strategies]
        ys = np.arange(len(strategies)) + offsets[p]
        ax.scatter(sub["pct_result_-1"], ys, s=50, marker=PART_MARKERS[p], color=PART_COLORS[p],
                   edgecolor="white", linewidth=1, zorder=3, label=PART_NAMES[p])
        for x, yy in zip(sub["pct_result_-1"], ys):
            ax.text(x + 0.04, yy, f"{x:.2f}", va="center", fontsize=6.8, color=TEXT2)
    ax.axvline(overall_pct_neg, color="#9e9e9e", linewidth=1.2, linestyle="--", zorder=1)
    ax.text(overall_pct_neg, len(strategies) - 0.45, f"full dataset {overall_pct_neg:.2f}%", ha="center",
            fontsize=7.5, color=TEXT2, bbox=dict(facecolor="white", edgecolor="none", pad=1.5))
    ax.set_yticks(np.arange(len(strategies)), [STRATEGY_LABELS[k] for k in strategies], fontsize=8.5)
    ax.set_ylim(-0.6, len(strategies) - 0.2)
    ax.set_xlabel("Share of Result = -1 (Phishing, user-supplied mapping) in partition (%)", fontsize=8.5, color=TEXT)
    ax.xaxis.grid(True, color=GRID, zorder=0)
    ax.legend(frameon=False, fontsize=8, ncol=3, loc="lower left", bbox_to_anchor=(0, 1.0))
    _style(ax)
    ax.set_title("Class proportion per partition and strategy\n", fontsize=11, color=TEXT, loc="left")
    _footer(fig, "Binary target: deviation for Result = 1 is identical in size. Values: split_class_distributions.csv.")
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(path, dpi=300)
    plt.close(fig)


def _box(ax, x, y, w, h, text, edge="#9e9e9e", face="#f7f7f7", size=8.0, weight="normal", pad=0.008,
         ha="center"):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad={pad},rounding_size=0.01",
                                linewidth=1.3, edgecolor=edge, facecolor=face))
    tx = x + w / 2 if ha == "center" else x + 0.015
    ax.text(tx, y + h / 2, text, ha=ha, va="center", fontsize=size, color=TEXT, weight=weight)


def _arrow(ax, x0, y0, x1, y1):
    ax.annotate("", xy=(x1, y1), xytext=(x0, y0),
                arrowprops=dict(arrowstyle="-|>", color="#757575", linewidth=1.1))


def _tint(hex_color: str, alpha: float = 0.12) -> tuple:
    r, g, b = (int(hex_color[i:i + 2], 16) / 255 for i in (1, 3, 5))
    return (1 - alpha + alpha * r, 1 - alpha + alpha * g, 1 - alpha + alpha * b)


def plot_protocol_diagram(facts: dict, path) -> None:
    fig, ax = plt.subplots(figsize=(10, 7.2), dpi=300)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    _box(ax, 0.2, 0.89, 0.6, 0.075,
         f"Processed CSV (unchanged): {facts['n_rows']:,} rows x 30 features + Result\n"
         "all duplicates and conflicting labels kept", size=8.5, weight="bold")
    _arrow(ax, 0.5, 0.89, 0.5, 0.845)
    _box(ax, 0.2, 0.765, 0.6, 0.075,
         f"Feature-vector groups (target NOT used): {facts['n_groups']:,} groups, "
         f"{facts['n_repeated_groups']:,} repeated, {facts['n_conflicting_groups']} conflicting\n"
         "group IDs = metadata only, never model input", size=8.2)
    _arrow(ax, 0.5, 0.765, 0.5, 0.72)
    _box(ax, 0.2, 0.645, 0.6, 0.07,
         "StratifiedGroupKFold(n_splits=20, shuffle=True, random_state=42)\n"
         "folds 0-2 -> Test, 3-5 -> Validation, 6-19 -> Train", size=8.2)
    xs = {"train": 0.03, "val": 0.37, "test": 0.69}
    w = 0.28
    for p in ("train", "val", "test"):
        _arrow(ax, 0.5, 0.645, xs[p] + w / 2, 0.585)
        f = facts["partitions"][p]
        _box(ax, xs[p], 0.495, w, 0.085,
             f"{PART_NAMES[p]}: {f['n']:,} rows ({f['pct']:.2f}%)\n"
             f"{f['n_groups']:,} groups; Result -1/1: {f['n_neg']:,}/{f['n_pos']:,}",
             edge=PART_COLORS[p], face=_tint(PART_COLORS[p]), size=8.0, weight="bold")
    # CV folds under train
    gap = 0.012
    fw = (w - 4 * gap) / 5
    for k in range(5):
        fx = xs["train"] + k * (fw + gap)
        _box(ax, fx, 0.385, fw, 0.06, f"fold {k}\n{facts['cv_sizes'][k]:,}",
             edge=PART_COLORS["train"], face="white", size=6.8, pad=0.002)
    _arrow(ax, xs["train"] + w / 2, 0.495, xs["train"] + w / 2, 0.45)
    ax.text(xs["train"] + w / 2, 0.355, "5-fold StratifiedGroupKFold (seed 42)\nhyperparameter tuning (Q2, Q4),\n"
            "CV-based comparison (Q5)", ha="center", va="top", fontsize=7.4, color=TEXT)
    ax.text(xs["val"] + w / 2, 0.47, "diagnostics, error analysis,\nrobustness checks,\nmodel comparison (Q5)",
            ha="center", va="top", fontsize=7.4, color=TEXT)
    ax.text(xs["test"] + w / 2, 0.47, "final evaluation ONLY\n(once per final model;\n"
            "get_xy('test', allow_test=True))", ha="center", va="top", fontsize=7.4, color=TEXT)
    _box(ax, 0.03, 0.10, 0.94, 0.15,
         "Safeguards\n"
         "- No feature-vector group is shared by Train/Validation/Test or by two CV folds (verified by tests).\n"
         "- Imputation / scaling / encoding / feature selection: inside an sklearn Pipeline, fitted on fit-fold or Train rows only.\n"
         "- Codes -1/0/1 are categorical; no feature selection on the full dataset; group IDs never used as features.\n"
         "- Feature-vector-disjoint is NOT website-disjoint; near-identical vectors (Hamming distance 1) can still cross partitions.",
         size=7.6, ha="left")
    ax.set_title("Phase 2 experimental protocol (frozen split, data/splits/)", fontsize=11.5, color=TEXT,
                 loc="left")
    fig.tight_layout()
    fig.savefig(path, dpi=300)
    plt.close(fig)
