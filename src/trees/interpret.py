"""Q4(b): small interpretable tree and raw decision paths (D-024).

One-hot splits are translated back to the original features: a split on column ``F_c`` with threshold 0.5
means "F != c" (left, <= 0.5) or "F == c" (right, > 0.5). Code meanings are UNDOCUMENTED (Phase 1); codes are
reported as codes.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.tree import export_text

from src.evaluation.metrics import CLASS_NAMES, POSITIVE_LABEL
from src.trees.models import REPRESENTATION

SMALL_TREE_DEPTH = 3


def small_tree_config(criterion: str) -> dict:
    params = {"criterion": criterion, "max_depth": SMALL_TREE_DEPTH}
    return {"family": "decision_tree_small", "grid_order": 0, "estimator": "DecisionTreeClassifier",
            "representation": REPRESENTATION, "params": params,
            "config_id": f"decision_tree_small|DecisionTreeClassifier|{REPRESENTATION}|criterion={criterion},max_depth=3"}


def onehot_columns(pipe) -> list[tuple[str, int, str]]:
    """(original feature, code, transformed column name) for every encoded column, in output order."""
    ct = pipe.named_steps["prep"]
    enc = ct.named_transformers_["cat"].named_steps["onehot"]
    feats = ct.transformers_[0][2]
    names = list(ct.get_feature_names_out())
    cols = [(f, int(c)) for f, cats in zip(feats, enc.categories_) for c in cats]
    if len(cols) != len(names):
        raise RuntimeError("one-hot column mapping does not match the transformed width")
    return [(f, c, n) for (f, c), n in zip(cols, names)]


def _levels(pipe) -> dict[str, list[int]]:
    out: dict[str, list[int]] = {}
    for f, c, _ in onehot_columns(pipe):
        out.setdefault(f, []).append(c)
    return out


def leaf_paths(pipe, X_train: pd.DataFrame, y_train: pd.Series, model_label: str) -> pd.DataFrame:
    """One row per leaf: conditions (one-hot + original-feature form), allowed codes per feature, training
    class counts (recounted from the training rows that reach the leaf), leaf P(Phishing), predicted class."""
    clf = pipe.named_steps["clf"]
    tree = clf.tree_
    cols = onehot_columns(pipe)
    levels = _levels(pipe)
    leaf_of = clf.apply(pipe.named_steps["prep"].transform(X_train))
    yv = y_train.to_numpy()
    pos = list(clf.classes_).index(POSITIVE_LABEL)
    rows = []
    stack = [(0, [])]  # (node, [(column index, goes_right)])
    while stack:
        node, path = stack.pop()
        left, right = tree.children_left[node], tree.children_right[node]
        if left != -1:
            if not np.isclose(tree.threshold[node], 0.5):
                raise RuntimeError(f"unexpected threshold {tree.threshold[node]} on a 0/1 column")
            j = int(tree.feature[node])
            stack.append((right, path + [(j, True)]))
            stack.append((left, path + [(j, False)]))
            continue
        mask = leaf_of == node
        allowed: dict[str, set] = {}
        for j, eq in path:
            f, c, _ = cols[j]
            cur = allowed.get(f, set(levels[f]))
            allowed[f] = (cur & {c}) if eq else (cur - {c})
        frac = tree.value[node][0] / tree.value[node][0].sum()
        pred = int(clf.classes_[int(np.argmax(frac))])
        rows.append({
            "model": model_label, "leaf_node_id": int(node), "depth": len(path),
            "conditions_onehot": " AND ".join(f"{cols[j][2]} {'>' if eq else '<='} 0.5" for j, eq in path),
            "conditions_original_features": " AND ".join(f"{cols[j][0]} {'==' if eq else '!='} {cols[j][1]}"
                                                         for j, eq in path),
            "allowed_codes_per_feature": "; ".join(f"{f} in {{{', '.join(map(str, sorted(v)))}}}"
                                                   for f, v in allowed.items()),
            "n_train_rows": int(mask.sum()), "n_train_phishing": int((yv[mask] == POSITIVE_LABEL).sum()),
            "n_train_legitimate": int((yv[mask] != POSITIVE_LABEL).sum()), "leaf_p_phishing": float(frac[pos]),
            "predicted_class": pred, "predicted_name": CLASS_NAMES[pred],
        })
    return pd.DataFrame(rows)


def tree_nodes(pipe) -> pd.DataFrame:
    """Every node of a (small) tree: split in original-feature terms, samples, class fractions."""
    clf = pipe.named_steps["clf"]
    t = clf.tree_
    cols = onehot_columns(pipe)
    pos = list(clf.classes_).index(POSITIVE_LABEL)
    rows = []
    for n in range(t.node_count):
        leaf = t.children_left[n] == -1
        frac = t.value[n][0] / t.value[n][0].sum()
        rows.append({"node_id": n, "is_leaf": bool(leaf), "left_child": int(t.children_left[n]),
                     "right_child": int(t.children_right[n]),
                     "split_column": "" if leaf else cols[t.feature[n]][2],
                     "split_feature": "" if leaf else cols[t.feature[n]][0],
                     "split_code": np.nan if leaf else cols[t.feature[n]][1],
                     "left_means": "" if leaf else f"{cols[t.feature[n]][0]} != {cols[t.feature[n]][1]}",
                     "right_means": "" if leaf else f"{cols[t.feature[n]][0]} == {cols[t.feature[n]][1]}",
                     "n_train_rows": int(t.n_node_samples[n]), "impurity": float(t.impurity[n]),
                     "p_phishing": float(frac[pos]), "majority_class": int(clf.classes_[int(np.argmax(frac))])})
    return pd.DataFrame(rows)


def tree_text(pipe) -> str:
    names = [n for _, _, n in onehot_columns(pipe)]
    return export_text(pipe.named_steps["clf"], feature_names=names, show_weights=True)


__all__ = ["SMALL_TREE_DEPTH", "leaf_paths", "onehot_columns", "small_tree_config", "tree_nodes",
           "tree_text"]
