"""Phase 7B post-hoc analysis (D-048 plan, fixed before test access).

Pure computations on SAVED outputs: the one-time test predictions / rows (``final_test_phase7b/evaluation``), the saved
validation predictions and Phase 7A tables, and the TRAIN / VALIDATION rows. No model is loaded and nothing is predicted.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.data.feature_metadata import FEATURE_NAMES
from src.evaluation.metrics import class_metrics, full_metrics
from src.selection import bootstrap as BS
from src.selection.data import KEYS, NAMES

N_BOOT = 10_000
SEED = 42
PROB_BINS = np.round(np.linspace(0, 1, 11), 1)
MIN_SUPPORT = 20


# --------------------------------------------------------------------------- recomputation / comparison
def recompute_metrics(pred: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for k in KEYS:
        g = pred[pred.key == k]
        rows.append({"key": k, **full_metrics(g.y_true, g.y_pred, g.p_phishing)})
    return pd.DataFrame(rows)


def unified_table(cv: pd.DataFrame, val: pd.DataFrame, test: pd.DataFrame, ranking: list[dict], selected: str) -> pd.DataFrame:
    c, v, t = cv.set_index("key"), val.set_index("key"), test.set_index("key")
    sel = {r["key"]: r for r in ranking}
    out = []
    for k in KEYS:
        out.append({"key": k, "model": NAMES[k], "pretest_selected": k == selected,
                    "selection_rank_pretest": sel[k]["rank"], "selection_score_pretest": sel[k]["score"],
                    "cv_accuracy_mean": c.loc[k, "cv_accuracy_mean"], "cv_accuracy_sd": c.loc[k, "cv_accuracy_sd"],
                    "cv_macro_f1_mean": c.loc[k, "cv_macro_f1_mean"], "cv_macro_f1_sd": c.loc[k, "cv_macro_f1_sd"],
                    "val_accuracy": v.loc[k, "val_accuracy"], "val_macro_f1": v.loc[k, "val_macro_f1"],
                    "test_accuracy": t.loc[k, "test_accuracy"], "test_macro_f1": t.loc[k, "test_macro_f1"],
                    "test_minus_val_accuracy": t.loc[k, "test_accuracy"] - v.loc[k, "val_accuracy"],
                    "test_minus_val_macro_f1": t.loc[k, "test_macro_f1"] - v.loc[k, "val_macro_f1"],
                    "test_minus_cv_macro_f1": t.loc[k, "test_macro_f1"] - c.loc[k, "cv_macro_f1_mean"],
                    "val_roc_auc": v.loc[k, "val_roc_auc"], "test_roc_auc": t.loc[k, "test_roc_auc"],
                    "val_average_precision": v.loc[k, "val_average_precision"],
                    "test_average_precision": t.loc[k, "test_average_precision"]})
    df = pd.DataFrame(out)
    # descriptive only; NOT used for selection (selection was frozen before test access)
    df["test_rank_by_macro_f1_descriptive"] = df.test_macro_f1.rank(ascending=False, method="min").astype(int)
    return df


def per_class_table(val_cls: pd.DataFrame, test_cls: pd.DataFrame) -> pd.DataFrame:
    cols = ["key", "class", "class_name", "precision", "recall", "f1", "support"]
    a = val_cls[cols].assign(partition="validation")
    b = test_cls[cols].assign(partition="test")
    df = pd.concat([a, b], ignore_index=True)
    df.insert(1, "model", df.key.map(NAMES))
    return df


def bootstrap_ci(pred: pd.DataFrame, n_boot: int = N_BOOT, seed: int = SEED) -> pd.DataFrame:
    """Descriptive group-bootstrap 95 % percentile intervals per model (unit = test feature-vector group). The same
    resamples (same seed) are used for every model."""
    rows = []
    for k in KEYS:
        g = pred[pred.key == k]
        codes = pd.factorize(g.group_id)[0]
        y, p = g.y_true.to_numpy(), g.y_pred.to_numpy()
        mf, ac = [], []
        for _, w in BS.group_weights(codes, np.random.default_rng(seed), n_boot):
            m, a = BS.weighted_metrics(w.astype(float), y, p)
            mf.append(m)
            ac.append(a)
        mf, ac = np.concatenate(mf), np.concatenate(ac)
        rows.append({"key": k, "model": NAMES[k], "n_rows": len(g), "n_groups": int(codes.max()) + 1,
                     "n_resamples": n_boot, "seed": seed,
                     "test_macro_f1": full_metrics(y, p)["macro_f1"],
                     "macro_f1_ci_2.5": np.percentile(mf, 2.5), "macro_f1_ci_97.5": np.percentile(mf, 97.5),
                     "test_accuracy": full_metrics(y, p)["accuracy"],
                     "accuracy_ci_2.5": np.percentile(ac, 2.5), "accuracy_ci_97.5": np.percentile(ac, 97.5)})
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- error analysis (one model)
def outcome(y_true, y_pred) -> np.ndarray:
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    return np.select([(y_true == -1) & (y_pred == -1), (y_true == -1) & (y_pred == 1),
                      (y_true == 1) & (y_pred == -1)], ["TP", "FN", "FP"], "TN")


def error_summary(df: pd.DataFrame, partition: str) -> dict:
    o = outcome(df.y_true, df.y_pred)
    cm = {k: int((o == k).sum()) for k in ("TP", "FN", "FP", "TN")}
    cls = {r["class"]: r for r in class_metrics(df.y_true, df.y_pred)}
    return {"partition": partition, "n_rows": len(df), **cm,
            "phishing_detected": cm["TP"], "phishing_missed_FN": cm["FN"], "legitimate_flagged_FP": cm["FP"],
            "phishing_precision": cls[-1]["precision"], "phishing_recall": cls[-1]["recall"],
            "legitimate_precision": cls[1]["precision"], "legitimate_recall": cls[1]["recall"],
            "error_rate": float((o == "FN").sum() + (o == "FP").sum()) / len(df)}


def errors_by_group_structure(df: pd.DataFrame, partition: str) -> pd.DataFrame:
    """df needs y_true, y_pred, group_id; group sizes counted within the partition (groups never cross partitions)."""
    d = df.copy()
    d["err"] = d.y_true != d.y_pred
    size = d.groupby("group_id").y_true.transform("size")
    conflict = d.groupby("group_id").y_true.transform("nunique") > 1
    d["structure"] = np.where(conflict, "conflicting-label group", np.where(size > 1, "duplicate group, consistent labels",
                                                                             "singleton"))
    rows = []
    for s, g in d.groupby("structure", sort=False):
        rec = {"partition": partition, "structure": s, "n_rows": len(g), "n_groups": g.group_id.nunique(),
               "n_errors": int(g.err.sum()), "error_rate": float(g.err.mean()),
               "FN": int(((g.y_true == -1) & (g.y_pred == 1)).sum()), "FP": int(((g.y_true == 1) & (g.y_pred == -1)).sum())}
        if s == "conflicting-label group":
            rec["min_unavoidable_errors_any_deterministic_classifier"] = int(
                g.groupby("group_id").y_true.apply(lambda v: min((v == -1).sum(), (v == 1).sum())).sum())
        rows.append(rec)
    return pd.DataFrame(rows)


def errors_by_probability(df: pd.DataFrame, partition: str) -> pd.DataFrame:
    """Bins [0, 0.1), [0.1, 0.2), ..., [0.9, 1.0] (the last bin is closed so that P = 1.0 is included)."""
    idx = np.minimum((df.p_phishing.to_numpy() * 10).astype(int), 9)
    labels = [f"[{i / 10:.1f}, {(i + 1) / 10:.1f}{']' if i == 9 else ')'}" for i in range(10)]
    b = pd.Series(np.array(labels)[idx], index=df.index)
    rows = []
    for lab, g in df.groupby(b, sort=True):
        rows.append({"partition": partition, "p_phishing_bin": lab, "n_rows": len(g), "n_true_phishing": int((g.y_true == -1).sum()),
                     "FN": int(((g.y_true == -1) & (g.y_pred == 1)).sum()), "FP": int(((g.y_true == 1) & (g.y_pred == -1)).sum()),
                     "error_rate": float((g.y_true != g.y_pred).mean())})
    return pd.DataFrame(rows)


def nearest_train(X: pd.DataFrame, Xtr: pd.DataFrame, ytr: pd.Series, chunk: int = 200) -> pd.DataFrame:
    """Minimum Hamming distance (number of differing feature codes) to the training rows, the number of training rows
    at that distance and their phishing share."""
    A, B, yb = X[FEATURE_NAMES].to_numpy(), Xtr[FEATURE_NAMES].to_numpy(), (ytr.to_numpy() == -1)
    dmin, nn, share = [], [], []
    for s in range(0, len(A), chunk):
        D = (A[s:s + chunk, None, :] != B[None, :, :]).sum(2)
        m = D.min(1)
        at = D == m[:, None]
        dmin.append(m)
        nn.append(at.sum(1))
        share.append((at & yb[None, :]).sum(1) / at.sum(1))
    return pd.DataFrame({"min_hamming_to_train": np.concatenate(dmin), "n_train_rows_at_min": np.concatenate(nn),
                         "nearest_train_phishing_share": np.concatenate(share)}, index=X.index)


def errors_by_distance(df: pd.DataFrame, partition: str) -> pd.DataFrame:
    d = df.copy()
    d["dist"] = np.where(d.min_hamming_to_train >= 4, "4+", d.min_hamming_to_train.astype(str))
    rows = []
    for lab, g in d.groupby("dist", sort=True):
        rows.append({"partition": partition, "min_hamming_to_train": lab, "n_rows": len(g),
                     "n_errors": int((g.y_true != g.y_pred).sum()), "error_rate": float((g.y_true != g.y_pred).mean()),
                     "FN": int(((g.y_true == -1) & (g.y_pred == 1)).sum()), "FP": int(((g.y_true == 1) & (g.y_pred == -1)).sum())})
    return pd.DataFrame(rows)


def nearest_label_agreement(df: pd.DataFrame, partition: str) -> pd.DataFrame:
    """For each outcome: share of rows whose nearest training rows mostly carry the PREDICTED label."""
    d = df.copy()
    d["outcome"] = outcome(d.y_true, d.y_pred)
    maj = np.select([d.nearest_train_phishing_share > 0.5, d.nearest_train_phishing_share < 0.5], [-1, 1], 0)
    d["nearest_majority"] = maj
    rows = []
    for o in ("TP", "FN", "FP", "TN"):
        g = d[d.outcome == o]
        rows.append({"partition": partition, "outcome": o, "n_rows": len(g),
                     "share_nearest_train_majority_equals_prediction": float((g.nearest_majority == g.y_pred).mean()) if len(g) else np.nan,
                     "share_nearest_train_majority_equals_true_label": float((g.nearest_majority == g.y_true).mean()) if len(g) else np.nan,
                     "share_nearest_train_tie": float((g.nearest_majority == 0).mean()) if len(g) else np.nan,
                     "mean_min_hamming_to_train": float(g.min_hamming_to_train.mean()) if len(g) else np.nan})
    return pd.DataFrame(rows)


def feature_value_error_rates(rows: pd.DataFrame, pred: pd.Series, Xtr: pd.DataFrame, ytr: pd.Series) -> pd.DataFrame:
    """Per feature code: FN rate among true-phishing rows and FP rate among true-legitimate rows (test), next to the
    phishing share of that code in the training partition."""
    y, p = rows.Result.to_numpy(), pred.to_numpy()
    out = []
    for f in FEATURE_NAMES:
        for v in sorted(rows[f].unique()):
            m = rows[f].to_numpy() == v
            ph, lg = m & (y == -1), m & (y == 1)
            tr = Xtr[f].to_numpy() == v
            out.append({"feature": f, "code": int(v), "n_rows": int(m.sum()),
                        "n_true_phishing": int(ph.sum()), "FN": int((ph & (p == 1)).sum()),
                        "FN_rate": float((ph & (p == 1)).sum() / ph.sum()) if ph.sum() else np.nan,
                        "n_true_legitimate": int(lg.sum()), "FP": int((lg & (p == -1)).sum()),
                        "FP_rate": float((lg & (p == -1)).sum() / lg.sum()) if lg.sum() else np.nan,
                        "train_rows_with_code": int(tr.sum()),
                        "train_phishing_share_for_code": float((ytr.to_numpy()[tr] == -1).mean()) if tr.sum() else np.nan})
    df = pd.DataFrame(out)
    df["FN_rate_reliable_support"] = df.n_true_phishing >= MIN_SUPPORT
    df["FP_rate_reliable_support"] = df.n_true_legitimate >= MIN_SUPPORT
    return df


def error_overlap(pred: pd.DataFrame, selected: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    W = pred.pivot(index="row_id", columns="key", values="correct").astype(bool)
    wrong = ~W
    sel = wrong[selected]
    others = [k for k in KEYS if k != selected]
    n_other = wrong.loc[sel, others].sum(1)
    by_n = pd.DataFrame({"n_other_models_also_wrong": range(len(others) + 1),
                         "n_selected_model_errors": [int((n_other == i).sum()) for i in range(len(others) + 1)]})
    pair = pd.DataFrame([{"other_model": NAMES[k], "other_model_errors": int(wrong[k].sum()),
                          "shared_errors_with_selected": int((sel & wrong[k]).sum()),
                          "selected_errors_not_made_by_other": int((sel & ~wrong[k]).sum()),
                          "other_errors_not_made_by_selected": int((~sel & wrong[k]).sum())} for k in others])
    pair.loc[len(pair)] = {"other_model": "all five wrong", "other_model_errors": int(wrong.all(1).sum()),
                           "shared_errors_with_selected": int(wrong.all(1).sum()),
                           "selected_errors_not_made_by_other": np.nan, "other_errors_not_made_by_selected": np.nan}
    return by_n, pair


def feature_shift(parts: dict) -> pd.DataFrame:
    """Total variation distance of each feature's code distribution between partitions (descriptive)."""
    rows = []
    for f in FEATURE_NAMES:
        dist = {p: X[f].value_counts(normalize=True) for p, X in parts.items()}
        rec = {"feature": f}
        for a, b in (("train", "validation"), ("train", "test"), ("validation", "test")):
            idx = dist[a].index.union(dist[b].index)
            rec[f"tvd_{a}_vs_{b}"] = 0.5 * float(np.abs(dist[a].reindex(idx, fill_value=0) - dist[b].reindex(idx, fill_value=0)).sum())
        rows.append(rec)
    return pd.DataFrame(rows).sort_values("tvd_validation_vs_test", ascending=False).reset_index(drop=True)
