"""Dense complexity curves and RF diversity quantities, computed inside each CV fold (D-023, D-025).

All functions receive a pipeline already fitted on the fit rows of one fold, plus the fit rows and the
held-out rows of that fold (training partition only). Nothing here is used for model selection.
"""

from __future__ import annotations

import numpy as np

from src.evaluation.metrics import LABELS, POSITIVE_LABEL


def _macro_f1_acc(y_true: np.ndarray, pred: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Vectorised Macro-F1 / accuracy for many prediction vectors. pred: (m, n) labels; y_true: (n,)."""
    f1s = []
    for c in LABELS:
        t = (y_true == c)[None, :]
        p = pred == c
        tp = (p & t).sum(axis=1)
        fp = (p & ~t).sum(axis=1)
        fn = (~p & t).sum(axis=1)
        denom = 2 * tp + fp + fn
        f1s.append(np.where(denom > 0, 2 * tp / np.where(denom > 0, denom, 1), 0.0))
    return (f1s[0] + f1s[1]) / 2, (pred == y_true[None, :]).mean(axis=1)


def boosting_staged_curve(pipe, X_fit, y_fit, X_held, y_held) -> list[dict]:
    """Macro-F1 / accuracy after every boosting stage (``staged_predict``), on fit and held-out rows."""
    prep, clf = pipe.named_steps["prep"], pipe.named_steps["clf"]
    rows = []
    for split, X, y in (("train_fold", X_fit, y_fit), ("heldout", X_held, y_held)):
        stages = np.vstack(list(clf.staged_predict(prep.transform(X))))
        f1, acc = _macro_f1_acc(np.asarray(y), stages)
        rows += [{"split": split, "n_estimators": i + 1, "macro_f1": float(f1[i]), "accuracy": float(acc[i])}
                 for i in range(len(stages))]
    return rows


def _tree_probas(rf, Xt) -> np.ndarray:
    """(n_trees, n_rows, n_classes) probabilities of each tree, columns in ``rf.classes_`` order."""
    return np.stack([t.predict_proba(Xt) for t in rf.estimators_])


def forest_subforest_curve(pipe, X_fit, y_fit, X_held, y_held) -> list[dict]:
    """Macro-F1 / accuracy of the sub-forest of the first n trees, n = 1..n_estimators.

    Mirrors RandomForestClassifier.predict: probabilities summed tree by tree in estimator order, divided
    by n, prediction = classes_[argmax]."""
    prep, rf = pipe.named_steps["prep"], pipe.named_steps["clf"]
    rows = []
    for split, X, y in (("train_fold", X_fit, y_fit), ("heldout", X_held, y_held)):
        P = _tree_probas(rf, prep.transform(X))
        csum = np.cumsum(P, axis=0)
        n = np.arange(1, len(P) + 1)[:, None, None]
        pred = rf.classes_[np.argmax(csum / n, axis=2)]
        f1, acc = _macro_f1_acc(np.asarray(y), pred)
        rows += [{"split": split, "n_estimators": i + 1, "macro_f1": float(f1[i]), "accuracy": float(acc[i])}
                 for i in range(len(P))]
    return rows


def _mean_offdiag(M: np.ndarray) -> tuple[float, int]:
    iu = np.triu_indices(M.shape[0], k=1)
    v = M[iu]
    ok = ~np.isnan(v)
    return (float(v[ok].mean()) if ok.any() else float("nan")), int((~ok).sum())


def forest_diversity(pipe, X_held, y_held) -> dict:
    """D-025 quantities on the held-out rows of one fold for a fitted forest."""
    prep, rf = pipe.named_steps["prep"], pipe.named_steps["clf"]
    y = np.asarray(y_held)
    P = _tree_probas(rf, prep.transform(X_held))
    pos = list(rf.classes_).index(POSITIVE_LABEL)
    p_pos = P[:, :, pos]
    hard = rf.classes_[np.argmax(P, axis=2)]  # = DecisionTreeClassifier.predict of each tree
    with np.errstate(invalid="ignore", divide="ignore"):
        corr_p = np.corrcoef(p_pos)
        err = (hard != y[None, :]).astype(float)
        corr_e = np.corrcoef(err)
    h = (hard == POSITIVE_LABEL).astype(float)
    disagree = (h @ (1 - h).T + (1 - h) @ h.T) / h.shape[1]
    f1, acc = _macro_f1_acc(y, hard)
    forest_pred = rf.classes_[np.argmax(P.sum(axis=0) / len(P), axis=1)]
    ff1, facc = _macro_f1_acc(y, forest_pred[None, :])
    mean_corr_p, nan_p = _mean_offdiag(corr_p)
    mean_corr_e, nan_e = _mean_offdiag(corr_e)
    return {"n_trees": len(P), "n_heldout_rows": len(y),
            "mean_pairwise_corr_p_phishing": mean_corr_p, "n_pairs_undefined_corr_p": nan_p,
            "mean_pairwise_disagreement": _mean_offdiag(disagree)[0],
            "mean_pairwise_corr_errors": mean_corr_e, "n_pairs_undefined_corr_errors": nan_e,
            "mean_single_tree_macro_f1": float(f1.mean()), "sd_single_tree_macro_f1": float(f1.std(ddof=1)),
            "mean_single_tree_accuracy": float(acc.mean()),
            "forest_macro_f1": float(ff1[0]), "forest_accuracy": float(facc[0]),
            "mean_tree_depth": float(np.mean([t.get_depth() for t in rf.estimators_])),
            "mean_tree_leaves": float(np.mean([t.get_n_leaves() for t in rf.estimators_]))}
