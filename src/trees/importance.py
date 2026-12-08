"""Q4(e): built-in vs permutation feature importance and evidence for misleading patterns (D-026).

* Built-in (``feature_importances_``): impurity-based, computed from the TRAINING data during fit. Reported per
  transformed one-hot column (68) and summed per original feature (30).
* Permutation: ``sklearn.inspection.permutation_importance`` on the full fitted pipeline with the VALIDATION
  DataFrame. Each of the 30 original raw columns is permuted (its whole one-hot block moves together), so no
  impossible one-hot vector is created. Importance = baseline score - permuted score.
* Nothing computed here is used to tune or select any model.
"""

from __future__ import annotations

import itertools

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from scipy.stats.contingency import association
from sklearn.inspection import permutation_importance
from sklearn.metrics import accuracy_score, f1_score, make_scorer

from src.evaluation.metrics import LABELS
from src.protocol.config import RANDOM_STATE
from src.trees.interpret import onehot_columns

N_REPEATS = 30
N_PAIRS = 5
SCORERS = {"macro_f1": make_scorer(f1_score, average="macro", labels=LABELS), "accuracy": "accuracy"}
PROCEDURE = {
    "function": "sklearn.inspection.permutation_importance",
    "estimator": "full fitted Pipeline (one-hot preprocessor + classifier), refitted on the training partition",
    "data": "validation partition (1,660 rows), original 30 feature columns",
    "permuted_unit": "one original feature column at a time (its one-hot block is permuted jointly)",
    "scoring": {"macro_f1": "f1_score(average='macro', labels=[-1, 1])", "accuracy": "accuracy_score"},
    "importance": "baseline score - score after permutation (positive = score drops)",
    "n_repeats": N_REPEATS, "random_state": RANDOM_STATE, "n_jobs": 1,
    "used_for_tuning": False,
}


def builtin_importance(fitted: dict, families: list[str], names: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(per transformed column, per original feature)."""
    col_rows, feat_rows = [], []
    for fam in families:
        pipe = fitted[fam]
        imp = pipe.named_steps["clf"].feature_importances_
        cols = onehot_columns(pipe)
        df = pd.DataFrame({"family": fam, "model": names[fam], "level": "transformed one-hot column",
                           "feature": [c[0] for c in cols], "code": [c[1] for c in cols],
                           "column": [c[2] for c in cols], "importance": imp})
        df["rank_within_model"] = df.importance.rank(ascending=False, method="min").astype(int)
        col_rows.append(df)
        agg = df.groupby("feature", sort=False).agg(importance=("importance", "sum"), n_onehot_columns=("column", "size"),
                                                    max_single_column_share=("importance", "max")).reset_index()
        agg["max_single_column_share"] = np.where(agg.importance > 0, agg.max_single_column_share / agg.importance, np.nan)
        agg.insert(0, "level", "original feature (sum of its one-hot columns)")
        agg.insert(0, "model", names[fam])
        agg.insert(0, "family", fam)
        agg["rank_within_model"] = agg.importance.rank(ascending=False, method="min").astype(int)
        feat_rows.append(agg)
    return pd.concat(col_rows, ignore_index=True), pd.concat(feat_rows, ignore_index=True)


def permutation(fitted: dict, families: list[str], names: dict, X_val: pd.DataFrame, y_val: pd.Series):
    """(summary per model x feature x metric, raw repeats long table)."""
    summ, raw = [], []
    for fam in families:
        res = permutation_importance(fitted[fam], X_val, y_val.to_numpy(), scoring=SCORERS, n_repeats=N_REPEATS,
                                     random_state=RANDOM_STATE, n_jobs=1)
        pipe = fitted[fam]
        for metric, r in res.items():
            base = (f1_score(y_val, pipe.predict(X_val), average="macro", labels=LABELS) if metric == "macro_f1"
                    else accuracy_score(y_val, pipe.predict(X_val)))
            df = pd.DataFrame({"family": fam, "model": names[fam], "metric": metric, "feature": list(X_val.columns),
                               "baseline_score": base, "importance_mean": r.importances_mean,
                               "importance_sd": r.importances_std,
                               "n_repeats_with_drop_gt_0": (r.importances > 0).sum(axis=1)})
            df["within_2sd_of_zero"] = df.importance_mean <= 2 * df.importance_sd
            df["rank_within_model"] = df.importance_mean.rank(ascending=False, method="min").astype(int)
            summ.append(df)
            for i, f in enumerate(X_val.columns):
                raw.append(pd.DataFrame({"family": fam, "metric": metric, "feature": f,
                                         "repeat": np.arange(N_REPEATS), "importance": r.importances[i]}))
    return pd.concat(summ, ignore_index=True), pd.concat(raw, ignore_index=True)


def cramers_v_train(X_train: pd.DataFrame) -> pd.DataFrame:
    """Unrounded bias-uncorrected Cramér's V for every feature pair (training partition only)."""
    rows = []
    for a, b in itertools.combinations(X_train.columns, 2):
        ct = pd.crosstab(X_train[a], X_train[b]).to_numpy()
        rows.append({"feature_a": a, "feature_b": b,
                     "cramers_v_train": float(association(ct, method="cramer", correction=False))})
    return pd.DataFrame(rows).sort_values(["cramers_v_train", "feature_a", "feature_b"],
                                          ascending=[False, True, True]).reset_index(drop=True)


def _drop(pipe, X, y, cols, perms, scorer_fn):
    base = scorer_fn(y, pipe.predict(X))
    out = []
    for perm in perms:
        Xp = X.copy()
        for c in cols:
            Xp[c] = X[c].to_numpy()[perm]  # the same row permutation for every column of the group
        out.append(base - scorer_fn(y, pipe.predict(Xp)))
    return base, np.array(out)


def grouped_permutation(fitted: dict, families: list[str], names: dict, X_val, y_val, pairs: pd.DataFrame):
    """Individual vs joint permutation drops for associated feature pairs; identical permutation indices are
    used for the individual and the joint case (own routine, D-026)."""
    rng = np.random.RandomState(RANDOM_STATE)
    perms = [rng.permutation(len(X_val)) for _ in range(N_REPEATS)]
    yv = y_val.to_numpy()
    fns = {"macro_f1": lambda a, b: f1_score(a, b, average="macro", labels=LABELS), "accuracy": accuracy_score}
    rows = []
    for fam in families:
        for _, pr in pairs.iterrows():
            a, b = pr.feature_a, pr.feature_b
            for metric, fn in fns.items():
                base, da = _drop(fitted[fam], X_val, yv, [a], perms, fn)
                _, db = _drop(fitted[fam], X_val, yv, [b], perms, fn)
                _, dj = _drop(fitted[fam], X_val, yv, [a, b], perms, fn)
                rows.append({"family": fam, "model": names[fam], "metric": metric, "feature_a": a, "feature_b": b,
                             "cramers_v_train": pr.cramers_v_train, "baseline_score": base,
                             "drop_a_mean": da.mean(), "drop_b_mean": db.mean(), "drop_joint_mean": dj.mean(),
                             "drop_joint_sd": dj.std(), "sum_individual_drops": da.mean() + db.mean(),
                             "joint_minus_sum_individual": dj.mean() - (da.mean() + db.mean())})
    return pd.DataFrame(rows)


def rank_comparison(builtin_feat: pd.DataFrame, perm: pd.DataFrame, cv: pd.DataFrame, metric: str = "macro_f1"):
    """Per model x feature: built-in rank vs permutation rank, levels, strongest associated partner."""
    partner = {}
    for _, r in cv.iterrows():
        for f, g in ((r.feature_a, r.feature_b), (r.feature_b, r.feature_a)):
            if f not in partner or r.cramers_v_train > partner[f][1]:
                partner[f] = (g, r.cramers_v_train)
    p = perm[perm.metric == metric][["family", "feature", "importance_mean", "importance_sd", "within_2sd_of_zero",
                                     "rank_within_model"]].rename(columns={"importance_mean": "permutation_importance_mean",
                                                                           "importance_sd": "permutation_importance_sd",
                                                                           "rank_within_model": "permutation_rank"})
    b = builtin_feat[["family", "model", "feature", "importance", "n_onehot_columns", "max_single_column_share",
                      "rank_within_model"]].rename(columns={"importance": "builtin_importance",
                                                            "rank_within_model": "builtin_rank"})
    m = b.merge(p, on=["family", "feature"], how="inner")
    m["rank_difference_builtin_minus_permutation"] = m.builtin_rank - m.permutation_rank
    m["most_associated_feature_train"] = m.feature.map(lambda f: partner[f][0])
    m["max_cramers_v_train"] = m.feature.map(lambda f: partner[f][1])
    m.insert(3, "permutation_metric", metric)
    corr = []
    for fam, g in m.groupby("family", sort=False):
        rho = spearmanr(g.builtin_importance, g.permutation_importance_mean)
        top_b = set(g.nsmallest(10, "builtin_rank").feature)
        top_p = set(g.nsmallest(10, "permutation_rank").feature)
        corr.append({"family": fam, "model": g.model.iloc[0], "permutation_metric": metric,
                     "spearman_rho_builtin_vs_permutation": float(rho.statistic), "spearman_p_value": float(rho.pvalue),
                     "n_features": len(g), "top10_overlap": len(top_b & top_p),
                     "n_features_builtin_zero": int((g.builtin_importance == 0).sum()),
                     "n_features_permutation_within_2sd_of_zero": int(g.within_2sd_of_zero.sum())})
    return m.sort_values(["family", "builtin_rank"]).reset_index(drop=True), pd.DataFrame(corr)
