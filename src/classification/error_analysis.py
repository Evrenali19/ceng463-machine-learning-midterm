"""Q2(e): factual error tables for validation predictions of the best non-tree classifier (D-019).

No causes are inferred. Code meanings (-1/0/1 -> DOCX outcome) are UNDOCUMENTED (Phase 1) and are
reported as such; only the DOCX feature description and the DOCX rule outcomes are attached.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.data.feature_metadata import FEATURES
from src.data.paths import AUDIT_DIR
from src.evaluation.metrics import CLASS_NAMES, POSITIVE_LABEL
from src.preprocessing.schema import CATEGORICAL_FEATURES

N_PER_ERROR_TYPE = 5
CODE_MEANING_STATUS = ("UNDOCUMENTED: the DOCX lists the rule outcomes but does not state which code "
                       "(-1/0/1) stands for which outcome (Phase 1 finding)")


def _error_type(y_true, y_pred):
    return np.where((y_true == POSITIVE_LABEL) & (y_pred != POSITIVE_LABEL), "missed phishing (FN)",
                    np.where((y_true != POSITIVE_LABEL) & (y_pred == POSITIVE_LABEL), "false phishing alarm (FP)", "correct"))


def nearest_training_vectors(X_val: pd.DataFrame, X_train: pd.DataFrame, y_train: pd.Series) -> pd.DataFrame:
    """Min Hamming distance (over the 30 original codes) to any training row, and the labels of the
    training rows at that distance. Descriptive only."""
    A, B, yt = X_val.to_numpy(), X_train.to_numpy(), y_train.to_numpy()
    rows = []
    for i in range(0, len(A), 200):
        d = (A[i:i + 200, None, :] != B[None, :, :]).sum(axis=2)
        dmin = d.min(axis=1)
        for j, row in enumerate(d):
            at = row == dmin[j]
            rows.append({"min_hamming_to_train": int(dmin[j]), "n_train_rows_at_min": int(at.sum()),
                         "n_train_phishing_at_min": int((yt[at] == POSITIVE_LABEL).sum())})
    out = pd.DataFrame(rows, index=X_val.index)
    out["share_train_phishing_at_min"] = out.n_train_phishing_at_min / out.n_train_rows_at_min
    return out


def build_error_tables(pred: pd.DataFrame, X_val, X_train, y_train, manifest: pd.DataFrame, model_name: str):
    meta = manifest.set_index("row_id")[["group_id", "group_size", "group_is_conflicting"]]
    df = pred.set_index("row_id").join(meta).join(X_val)
    df["error_type"] = _error_type(df.y_true.to_numpy(), df.y_pred.to_numpy())
    df["is_error"] = df.error_type != "correct"
    df["p_true_class"] = np.where(df.y_true == POSITIVE_LABEL, df.p_phishing, 1 - df.p_phishing)
    df["p_predicted_class"] = np.where(df.y_pred == POSITIVE_LABEL, df.p_phishing, 1 - df.p_phishing)
    df = df.join(nearest_training_vectors(X_val, X_train, y_train))
    df["true_name"] = df.y_true.map(CLASS_NAMES)
    df["predicted_name"] = df.y_pred.map(CLASS_NAMES)
    df.insert(0, "model", model_name)

    errors = df[df.is_error].copy()
    # one row per feature-vector group (lowest row_id), then most confident per error type
    dedup = errors.reset_index().sort_values("row_id").drop_duplicates("group_id").set_index("row_id")
    errors["first_row_of_group_among_errors"] = errors.index.isin(dedup.index)
    picks = []
    for et in ("missed phishing (FN)", "false phishing alarm (FP)"):
        sub = dedup[dedup.error_type == et].sort_values(["p_predicted_class", "row_id"], ascending=[False, True])
        picks.append(sub.head(N_PER_ERROR_TYPE))
    review = pd.concat(picks)
    if len(review) < 2 * N_PER_ERROR_TYPE:  # fill from remaining distinct groups
        rest = dedup.drop(review.index).sort_values(["p_predicted_class", "row_id"], ascending=[False, True])
        review = pd.concat([review, rest.head(2 * N_PER_ERROR_TYPE - len(review))])
    review = review.copy()
    review.insert(1, "review_rank", range(1, len(review) + 1))
    errors["selected_for_review"] = errors.index.isin(review.index)

    cols = ["model", "group_id", "group_size", "group_is_conflicting", "y_true", "true_name", "y_pred", "predicted_name",
            "error_type", "p_phishing", "p_true_class", "p_predicted_class", "min_hamming_to_train",
            "n_train_rows_at_min", "share_train_phishing_at_min"]
    all_errors = errors[cols + ["first_row_of_group_among_errors", "selected_for_review"] + CATEGORICAL_FEATURES]
    review_tab = review[["review_rank"] + cols + CATEGORICAL_FEATURES]

    # long format with documentation context for the review examples
    docs = pd.read_csv(AUDIT_DIR / "documentation_consistency.csv").set_index("column")
    meaning = {f["arff_name"]: f["meaning"] for f in FEATURES}
    tr_share = {f: (X_train[f].value_counts(normalize=True)) for f in CATEGORICAL_FEATURES}
    tr_phish = {f: X_train.assign(ph=(y_train == POSITIVE_LABEL).astype(int)).groupby(f).ph.mean() for f in CATEGORICAL_FEATURES}
    long_rows = []
    for rid, r in review.iterrows():
        for f in CATEGORICAL_FEATURES:
            v = int(r[f])
            long_rows.append({"row_id": rid, "review_rank": int(r.review_rank), "error_type": r.error_type,
                              "feature": f, "code": v, "feature_description_docx": meaning[f],
                              "docx_rule_outcomes": docs.loc[f, "docx_rule_outcomes"],
                              "code_meaning": CODE_MEANING_STATUS,
                              "train_share_of_code": float(tr_share[f].get(v, 0.0)),
                              "train_phishing_rate_at_code": float(tr_phish[f].get(v, np.nan))})
    long = pd.DataFrame(long_rows)
    return df, all_errors, review_tab, long


def error_characteristics(df: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Data-driven summaries (no interpretation)."""
    out = {}
    rows = []
    for f in CATEGORICAL_FEATURES:
        for v, g in df.groupby(f):
            e = g[g.is_error]
            rows.append({"feature": f, "code": int(v), "n_val_rows": len(g), "n_errors": len(e),
                         "error_rate_within_code": len(e) / len(g),
                         "share_among_errors": len(e) / max(1, df.is_error.sum()),
                         "share_among_correct": (~g.is_error).sum() / max(1, (~df.is_error).sum()),
                         "n_missed_phishing": int((e.error_type == "missed phishing (FN)").sum()),
                         "n_false_alarm": int((e.error_type == "false phishing alarm (FP)").sum())})
    fc = pd.DataFrame(rows)
    fc["share_difference_errors_minus_correct"] = fc.share_among_errors - fc.share_among_correct
    out["feature_code_profile"] = fc.sort_values("share_difference_errors_minus_correct", ascending=False, key=abs)

    by_class = df.groupby("true_name").agg(n_rows=("is_error", "size"), n_errors=("is_error", "sum")).reset_index()
    by_class["error_rate"] = by_class.n_errors / by_class.n_rows
    out["errors_by_class"] = by_class

    grp = df.groupby("group_is_conflicting").agg(n_rows=("is_error", "size"), n_errors=("is_error", "sum"),
                                                 n_groups=("group_id", "nunique")).reset_index()
    grp["error_rate"] = grp.n_errors / grp.n_rows
    out["errors_by_conflicting_group"] = grp

    bins = [0.5, 0.6, 0.7, 0.8, 0.9, 1.0000001]
    df = df.assign(conf_bin=pd.cut(df.p_predicted_class, bins=bins, right=False,
                                   labels=["[0.5,0.6)", "[0.6,0.7)", "[0.7,0.8)", "[0.8,0.9)", "[0.9,1.0]"]))
    cb = df.groupby(["conf_bin", "is_error"], observed=False).size().unstack(fill_value=0).reset_index()
    cb.columns = ["confidence_of_predicted_class", "n_correct", "n_errors"]
    cb["error_rate"] = cb.n_errors / (cb.n_correct + cb.n_errors).replace(0, np.nan)
    out["confidence_distribution"] = cb

    hd = df.groupby(["min_hamming_to_train", "is_error"]).size().unstack(fill_value=0).reset_index()
    hd.columns = ["min_hamming_to_train"] + [("n_errors" if c else "n_correct") for c in hd.columns[1:]]
    for c in ("n_correct", "n_errors"):
        if c not in hd:
            hd[c] = 0
    hd["error_rate"] = hd.n_errors / (hd.n_correct + hd.n_errors)
    out["errors_by_min_hamming_to_train"] = hd[["min_hamming_to_train", "n_correct", "n_errors", "error_rate"]]

    s = df.groupby("is_error")[["p_predicted_class", "min_hamming_to_train", "share_train_phishing_at_min"]].describe()
    s.columns = [f"{a}_{b}" for a, b in s.columns]
    out["errors_vs_correct_summary"] = s.reset_index().rename(columns={"is_error": "is_error"})
    return out
