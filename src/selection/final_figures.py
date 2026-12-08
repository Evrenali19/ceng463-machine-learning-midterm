"""Phase 7B report figures (PNG 300 dpi + vector PDF) from SAVED outputs only.

Model colours / markers as in Phase 7A (validated palette); names are printed next to every mark. Confusion matrices use
one sequential hue; the selected model is marked in text ("pre-test selected"), never by colour alone.
"""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402
from sklearn.metrics import precision_recall_curve, roc_curve  # noqa: E402

from src.protocol.figures import GRID, TEXT, TEXT2, _style  # noqa: E402
from src.selection.data import KEYS, NAMES  # noqa: E402
from src.selection.figures import COLORS, MARKERS, _save  # noqa: E402

SEQ = LinearSegmentedColormap.from_list("seq", ["#f4f8fd", "#0e3d7e"])
OUTCOME_COLORS = {"TP": "#1b64be", "TN": "#84b9f3", "FN": "#c8312f", "FP": "#f2a33a"}


def _label(k, selected):
    return NAMES[k] + ("  (pre-test selected)" if k == selected else "")


def confusion_matrices(cm: pd.DataFrame, selected: str, base, captions):
    fig, axes = plt.subplots(1, 5, figsize=(13.5, 3.2))
    c = cm.set_index("key")
    for ax, k in zip(axes, KEYS):
        M = np.array([[c.loc[k, "true_phishing_pred_phishing_TP"], c.loc[k, "true_phishing_pred_legitimate_FN"]],
                      [c.loc[k, "true_legitimate_pred_phishing_FP"], c.loc[k, "true_legitimate_pred_legitimate_TN"]]])
        ax.imshow(M, cmap=SEQ, vmin=0, vmax=M.max())
        for i in range(2):
            for j in range(2):
                lab = [["TP", "FN"], ["FP", "TN"]][i][j]
                ax.text(j, i, f"{lab}\n{M[i, j]}", ha="center", va="center", fontsize=9,
                        color="white" if M[i, j] > 0.5 * M.max() else TEXT)
        ax.set_xticks([0, 1], ["Phishing", "Legitimate"], fontsize=7.5)
        ax.set_yticks([0, 1], ["Phishing", "Legitimate"], fontsize=7.5)
        ax.set_xlabel("predicted", fontsize=7.5, color=TEXT2)
        if k == KEYS[0]:
            ax.set_ylabel("true", fontsize=7.5, color=TEXT2)
        ax.set_title(NAMES[k] + ("\n(pre-test selected)" if k == selected else "\n"), fontsize=8.5, color=TEXT,
                     fontweight="bold" if k == selected else "normal")
        for s in ax.spines.values():
            s.set_visible(False)
        ax.tick_params(length=0, colors=TEXT2)
    fig.suptitle("Test confusion matrices (1,664 rows; positive class = Phishing, label −1)", x=0.01, ha="left",
                 fontsize=10.5, color=TEXT)
    fig.tight_layout()
    _save(fig, base, captions, "Confusion matrices of the five frozen candidates on the test partition (one-time "
                               "evaluation). Rows = true class, columns = predicted class. Values: "
                               "evaluation/test_confusion_matrices.csv.")


def roc_pr(pred: pd.DataFrame, metrics: pd.DataFrame, selected: str, base, captions):
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10.4, 4.4))
    m = metrics.set_index("key")
    for k in KEYS:
        g = pred[pred.key == k]
        t = (g.y_true == -1).astype(int)
        fpr, tpr, _ = roc_curve(t, g.p_phishing)
        pr, rc, _ = precision_recall_curve(t, g.p_phishing)
        lw = 2.2 if k == selected else 1.3
        a1.plot(fpr, tpr, color=COLORS[k], lw=lw, label=f"{_label(k, selected)}  AUC {m.loc[k, 'test_roc_auc']:.4f}")
        a2.plot(rc, pr, color=COLORS[k], lw=lw, drawstyle="steps-post",
                label=f"{_label(k, selected)}  AP {m.loc[k, 'test_average_precision']:.4f}")
    a1.plot([0, 1], [0, 1], color=TEXT2, lw=0.8, ls=":")
    a1.set_xlabel("false positive rate (legitimate flagged as phishing)", fontsize=8.5, color=TEXT2)
    a1.set_ylabel("true positive rate (phishing recall)", fontsize=8.5, color=TEXT2)
    a2.set_xlabel("phishing recall", fontsize=8.5, color=TEXT2)
    a2.set_ylabel("phishing precision", fontsize=8.5, color=TEXT2)
    a1.set_title("ROC (test)", loc="left", fontsize=10, color=TEXT)
    a2.set_title("Precision–recall (test)", loc="left", fontsize=10, color=TEXT)
    for ax, loc in ((a1, "lower right"), (a2, "lower left")):
        ax.grid(True, color=GRID, lw=0.6)
        ax.legend(frameon=False, fontsize=7, loc=loc)
        _style(ax)
    ins = a1.inset_axes([0.42, 0.42, 0.3, 0.3])
    for k in KEYS:
        g = pred[pred.key == k]
        fpr, tpr, _ = roc_curve((g.y_true == -1).astype(int), g.p_phishing)
        ins.plot(fpr, tpr, color=COLORS[k], lw=1.6 if k == selected else 1.0)
    ins.set_xlim(0, 0.1)
    ins.set_ylim(0.85, 1.0)
    ins.tick_params(labelsize=6, colors=TEXT2)
    ins.set_title("zoom: FPR 0–0.1", fontsize=6.5, color=TEXT2)
    fig.tight_layout()
    _save(fig, base, captions, "ROC and precision–recall curves on P(Phishing) for the five frozen candidates (test "
                               "partition). AP = average precision (step-wise). Values: evaluation/test_predictions.csv.")


def cv_val_test(uni: pd.DataFrame, selected: str, base, captions):
    fig, axes = plt.subplots(1, 2, figsize=(10.2, 3.8), sharey=True)
    u = uni.set_index("key").loc[KEYS[::-1]]
    y = np.arange(len(u))
    for ax, m, title in ((axes[0], "accuracy", "Accuracy"), (axes[1], "macro_f1", "Macro-F1")):
        for i, k in enumerate(u.index):
            cvm, cvs = u.loc[k, f"cv_{m}_mean"], u.loc[k, f"cv_{m}_sd"]
            ax.errorbar(cvm, y[i] + 0.22, xerr=cvs, fmt="o", color=TEXT2, ms=4, capsize=2.5, lw=1)
            ax.plot(u.loc[k, f"val_{m}"], y[i], marker="s", ls="none", mfc="white", mec=COLORS[k], mew=1.5, ms=6)
            ax.plot(u.loc[k, f"test_{m}"], y[i] - 0.22, marker=MARKERS[k], ls="none", color=COLORS[k], ms=7)
            ax.text(0.972, y[i], f"CV {cvm:.4f}  val {u.loc[k, f'val_{m}']:.4f}  test {u.loc[k, f'test_{m}']:.4f}",
                    fontsize=6.4, color=TEXT2, va="center")
        ax.set_xlim(0.905, 1.03)
        ax.set_xticks([0.91, 0.92, 0.93, 0.94, 0.95, 0.96, 0.97])
        ax.set_title(title, loc="left", fontsize=10, color=TEXT)
        ax.set_xlabel(f"{title} (fraction)", fontsize=8.5, color=TEXT2)
        ax.grid(True, axis="x", color=GRID, lw=0.6)
        _style(ax)
    axes[0].set_yticks(y, [_label(k, selected).replace("  ", "\n") for k in u.index], fontsize=8)
    h = [plt.Line2D([], [], marker="o", color=TEXT2, ls="-", lw=1, ms=4, label="5-fold CV mean ± SD (training)"),
         plt.Line2D([], [], marker="s", mfc="white", mec=TEXT2, ls="none", label="validation (1,660 rows)"),
         plt.Line2D([], [], marker="D", color=TEXT2, ls="none", label="test (1,664 rows, one-time)")]
    fig.legend(handles=h, frameon=False, fontsize=8, ncols=3, loc="lower center", bbox_to_anchor=(0.5, -0.04))
    fig.suptitle("Cross-validation, validation and test performance of the five frozen candidates", x=0.01, ha="left",
                 fontsize=10.5, color=TEXT)
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    _save(fig, base, captions, "CV (mean ± SD over 5 folds of the training partition), validation and one-time test "
                               "accuracy / Macro-F1 per candidate. Values: analysis/unified_cv_val_test_comparison.csv.")


def rf_errors(df: pd.DataFrame, dist: pd.DataFrame, name: str, base, captions):
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10.4, 3.9))
    bins = np.linspace(0, 1, 21)
    o = df.outcome
    bottom = np.zeros(len(bins) - 1)
    for lab in ("TN", "FP", "FN", "TP"):
        h, _ = np.histogram(df.p_phishing[o == lab], bins)
        a1.bar(bins[:-1], h, width=0.05, align="edge", bottom=bottom, color=OUTCOME_COLORS[lab],
               edgecolor="white", lw=0.8, label=f"{lab} ({int((o == lab).sum())})")
        bottom += h
    a1.axvline(0.5, color=TEXT2, ls=":", lw=0.9)
    a1.set_yscale("symlog", linthresh=10)
    a1.set_xlabel("predicted P(Phishing)", fontsize=8.5, color=TEXT2)
    a1.set_ylabel("number of test rows (symlog scale)", fontsize=8.5, color=TEXT2)
    a1.set_title(f"{name}: test rows by predicted probability and outcome", loc="left", fontsize=9.5, color=TEXT)
    a1.legend(frameon=False, fontsize=7.5, loc="upper center", ncols=4)
    for part, mk, col in (("validation", "s", "#8c8c8c"), ("test", "D", "#6a4ce2")):
        g = dist[dist.partition == part]
        x = np.arange(len(g))
        a2.plot(x, g.error_rate, marker=mk, color=col, lw=1.6, label=part)
        for xi, (r, n) in enumerate(zip(g.error_rate, g.n_rows)):
            a2.text(xi, r + 0.004, f"n={n}", fontsize=6.5, color=TEXT2, ha="center")
    a2.set_ylim(0, float(dist.error_rate.max()) * 1.25)
    a2.set_xticks(np.arange(len(g)), g.min_hamming_to_train)
    a2.set_xlabel("minimum Hamming distance to any training row (number of differing feature codes)", fontsize=8,
                  color=TEXT2)
    a2.set_ylabel("error rate", fontsize=8.5, color=TEXT2)
    a2.set_title(f"{name}: error rate by distance to the training rows", loc="left", fontsize=9.5, color=TEXT)
    a2.legend(frameon=False, fontsize=8)
    for ax in (a1, a2):
        ax.grid(True, axis="y", color=GRID, lw=0.6)
        ax.set_axisbelow(True)
        _style(ax)
    fig.tight_layout()
    _save(fig, base, captions, f"{name} (pre-test selected) error analysis. Left: test rows by predicted P(Phishing) "
                               "and outcome (TP/FN/FP/TN; dotted line = 0.5). Right: error rate by minimum Hamming "
                               "distance to the training rows, validation and test. Values: analysis/rf_errors_by_*.csv.")


def rf_feature_rates(fv: pd.DataFrame, name: str, base, captions, top: int = 10):
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10.8, 4.2))
    for ax, rate, sup, n, col, title in (
            (a1, "FN_rate", "FN_rate_reliable_support", "n_true_phishing", "#c8312f", "missed phishing (FN rate)"),
            (a2, "FP_rate", "FP_rate_reliable_support", "n_true_legitimate", "#f2a33a", "legitimate flagged (FP rate)")):
        g = fv[fv[sup]].sort_values(rate, ascending=False).head(top)[::-1]
        y = np.arange(len(g))
        ax.barh(y, g[rate], color=col, height=0.6)
        for yi, (r, cnt, nn, sh) in enumerate(zip(g[rate], g[rate.split("_")[0]], g[n], g.train_phishing_share_for_code)):
            ax.text(r + 0.003, yi, f"{cnt}/{nn}  (train phishing share {sh:.2f})", va="center", fontsize=6.6, color=TEXT)
        ax.set_yticks(y, [f"{f} = {c}" for f, c in zip(g.feature, g.code)], fontsize=7.2)
        ax.set_xlim(0, max(0.35, float(g[rate].max()) * 1.9))
        ax.set_xlabel(f"{rate.replace('_', ' ')} among test rows with this code", fontsize=8, color=TEXT2)
        ax.set_title(f"{name}: highest {title}\n(codes with ≥ 20 rows of the true class)", loc="left", fontsize=9,
                     color=TEXT)
        ax.grid(True, axis="x", color=GRID, lw=0.6)
        ax.set_axisbelow(True)
        _style(ax)
    fig.tight_layout()
    _save(fig, base, captions, f"{name}: feature codes with the highest test FN rate (left) and FP rate (right), "
                               "restricted to codes with at least 20 test rows of the true class; counts errors/rows and "
                               "the phishing share of the code in the training partition. Observational, not causal. "
                               "Values: analysis/rf_feature_value_error_rates.csv.")
