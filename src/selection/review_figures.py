"""Figures of the pre-test selection review (D-047). PNG 300 dpi + vector PDF.

Model colours and markers are the Phase 7A ones (validated palette; names are always printed next to the marks).
The diverging map uses two hues with a neutral light-grey midpoint; the rank map uses one hue (light -> dark).
"""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm  # noqa: E402

from src.protocol.figures import GRID, TEXT, TEXT2, _style  # noqa: E402
from src.selection.data import KEYS, NAMES  # noqa: E402
from src.selection.figures import COLORS, CRIT_LABEL, MARKERS, _save  # noqa: E402
from src.selection.mcda import CRITERIA  # noqa: E402

DIVERGING = LinearSegmentedColormap.from_list("div", ["#c8312f", "#f2f2f2", "#1b64be"])
SEQUENTIAL = LinearSegmentedColormap.from_list("seq", ["#e8f1fc", "#0e3d7e"])
TAG = "approved weights; qualitative scores PENDING approval"


def rank_change(rr: pd.DataFrame, base, captions):
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    r = rr.set_index("key")
    for k in KEYS:
        y0, y1 = r.loc[k, "equal_weight_score"], r.loc[k, "composite_score"]
        ax.plot([0, 1], [y0, y1], color=COLORS[k], lw=2, marker=MARKERS[k], ms=7)
        ax.text(-0.04, y0, f"{NAMES[k]}  {y0:.3f} ({int(r.loc[k, 'equal_weight_rank'])})", ha="right", va="center",
                fontsize=7.8, color=TEXT)
        ax.text(1.04, y1, f"{y1:.3f} ({int(r.loc[k, 'rank'])})  {NAMES[k]}", ha="left", va="center", fontsize=7.8,
                color=TEXT)
    ax.set_xticks([0, 1], ["provisional equal weights\n(1/6 each; Phase 7A run)", "approved weights\n(0.40/0.25/0.15/0.05/0.10/0.05)"])
    ax.set_xlim(-0.75, 1.75)
    ax.set_ylim(0.15, 0.85)
    ax.set_ylabel("composite score (0–1)", fontsize=8.5, color=TEXT2)
    ax.grid(True, axis="y", color=GRID, lw=0.7)
    ax.set_axisbelow(True)
    _style(ax)
    ax.set_title(f"Composite score and rank (in brackets) — {TAG}", loc="left", fontsize=9.5, color=TEXT)
    _save(fig, base, captions, "Composite multi-criteria score of each candidate under the provisional equal weights "
                               "(left) and the student-approved weights (right); same evidence, normalization and "
                               "(pending) qualitative scores. Values: selection_review/revised_model_ranking.csv.")


def score_change_decomposition(cc: pd.DataFrame, rr: pd.DataFrame, base, captions):
    piv = cc.pivot(index="key", columns="criterion", values="delta_contribution").loc[KEYS, CRITERIA]
    vmax = float(np.abs(piv.to_numpy()).max())
    fig, ax = plt.subplots(figsize=(9.2, 3.4))
    ax.imshow(piv.to_numpy(), cmap=DIVERGING, norm=TwoSlopeNorm(0, -vmax, vmax), aspect="auto")
    for i in range(piv.shape[0]):
        for j in range(piv.shape[1]):
            v = piv.iat[i, j]
            ax.text(j, i, f"{v:+.3f}", ha="center", va="center", fontsize=8,
                    color="white" if abs(v) > 0.6 * vmax else TEXT)
    tot = rr.set_index("key").loc[KEYS, "score_change"]
    for i, k in enumerate(KEYS):
        ax.text(piv.shape[1] - 0.35, i, f"total {tot[k]:+.3f}", ha="left", va="center", fontsize=8, color=TEXT)
    dw = cc.drop_duplicates("criterion").set_index("criterion")
    ax.set_xticks(range(len(CRITERIA)), [f"{CRIT_LABEL[c]}\nΔw = {dw.loc[c, 'approved_weight'] - dw.loc[c, 'equal_weight']:+.3f}"
                                          for c in CRITERIA], fontsize=7.5)
    ax.set_yticks(range(len(KEYS)), [NAMES[k] for k in KEYS], fontsize=8)
    ax.tick_params(length=0, colors=TEXT2)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_xlim(-0.5, len(CRITERIA) + 0.6)
    ax.set_title("Change in each weighted contribution, approved − equal weights  (Δw × normalized value)",
                 loc="left", fontsize=9.5, color=TEXT)
    _save(fig, base, captions, "Score change decomposed by criterion: (w_approved − w_equal) × n_(m,c); the normalized "
                               "values n are identical in both runs. Blue = gain, red = loss. Values: "
                               "selection_review/criterion_contributions.csv.")


def scenario_ranks(rows: pd.DataFrame, base, captions):
    """rows: columns scenario, group, rank_<key>."""
    R = rows[[f"rank_{k}" for k in KEYS]].to_numpy()
    fig, ax = plt.subplots(figsize=(7.6, 0.24 * len(rows) + 1.3))
    ax.imshow(R, cmap=SEQUENTIAL.reversed(), vmin=1, vmax=5, aspect="auto")
    for i in range(R.shape[0]):
        for j in range(R.shape[1]):
            ax.text(j, i, str(int(R[i, j])), ha="center", va="center", fontsize=7.5,
                    color="white" if R[i, j] <= 2 else TEXT, fontweight="bold" if R[i, j] == 1 else "normal")
    ax.set_xticks(range(len(KEYS)), [NAMES[k] for k in KEYS], fontsize=8)
    ax.xaxis.tick_top()
    ax.set_yticks(range(len(rows)), rows.label, fontsize=7)
    prev = None
    for i, g in enumerate(rows.group):
        if prev is not None and g != prev:
            ax.axhline(i - 0.5, color="white", lw=3)
        prev = g
    ax.tick_params(length=0, colors=TEXT2)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_title("Rank of each candidate under the approved weights and hypothetical scenarios (1 = highest score)",
                 loc="left", fontsize=9, color=TEXT, pad=24)
    _save(fig, base, captions, "Ranks under the approved baseline weights (first row) and under hypothetical weight, "
                               "normalization and performance-definition scenarios (all weight vectors sum to 1; "
                               "qualitative scores PENDING approval). Values: selection_review/sensitivity_weight_scenarios.csv "
                               "and sensitivity/sensitivity_analysis.csv.")


def rank_first_shares(shares: pd.DataFrame, base, captions):
    """shares: columns label, n, share_<key>."""
    fig, ax = plt.subplots(figsize=(8.8, 0.36 * len(shares) + 1.2))
    y = np.arange(len(shares))[::-1]
    for yi, (_, r) in zip(y, shares.iterrows()):
        left = 0.0
        for k in KEYS:
            v = float(r[f"share_{k}"])
            if v > 0:
                ax.barh(yi, v, left=left, color=COLORS[k], height=0.62, edgecolor="white", lw=1.5)
                if v >= 0.07:
                    ax.text(left + v / 2, yi, f"{100 * v:.0f}%", ha="center", va="center", fontsize=7, color="white")
            left += v
    ax.set_yticks(y, [f"{lab}  (n = {n:,})" for lab, n in zip(shares.label, shares.n)], fontsize=7.3)
    ax.set_xlim(0, 1)
    ax.set_xlabel("share of scenarios in which the candidate has the highest composite score", fontsize=8.5, color=TEXT2)
    h = [plt.Rectangle((0, 0), 1, 1, color=COLORS[k]) for k in KEYS]
    ax.legend(h, [NAMES[k] for k in KEYS], frameon=False, fontsize=7.5, ncols=5, loc="lower left",
              bbox_to_anchor=(0, 1.0), borderaxespad=0.2, handlelength=1.2)
    ax.set_title(f"How often each candidate ranks first — {TAG}", loc="left", fontsize=9.5, color=TEXT, pad=20)
    _style(ax)
    _save(fig, base, captions, "Rank-first shares per sensitivity family (local = around the approved weights; global = "
                               "uniform over all weight vectors; qualitative = rubric-score changes with approved weights). "
                               "Labels below 7 % omitted. Values: selection_review/sensitivity_analysis_summary.csv.")
