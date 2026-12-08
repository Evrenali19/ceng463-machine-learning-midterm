"""Phase 7A pre-test selection review (D-047): approved weights, qualitative-score review, revised ranking,
comparison with the equal-weight run, and additional sensitivity scenarios around the approved weights.

Pure computations on SAVED Phase 7A files (no data rows are read). The multi-criteria formula, normalization,
performance sub-weights, robustness score (RS_macro_f1), timing evidence and tie-break rule are the ones of D-041 /
D-043, applied through ``src.selection.mcda``; nothing here re-defines them.
"""

from __future__ import annotations

import copy
import itertools

import numpy as np
import pandas as pd
from scipy.optimize import linprog

from src.selection import mcda as M

APPROVED_WEIGHTS = {"performance": 0.40, "robustness": 0.25, "interpretability": 0.15, "training_cost": 0.05,
                    "inference_cost": 0.10, "implementation_complexity": 0.05}
COST_GROUP = ["training_cost", "inference_cost"]
EMPHASIS_STEPS = (0.10, 0.20)
TRANSFER_STEPS = (0.05, 0.10)
LOCAL_DIRICHLET_KAPPAS = (100, 25)  # alpha = kappa * approved weights (mean = approved weights)
N_LOCAL_DIRICHLET = 20_000
SEED_LOCAL_DIRICHLET = 42
SCORE_SCALE = {1: "level 1", 2: "level 2", 3: "level 3", 4: "level 4", 5: "level 5"}

# --------------------------------------------------------------------------- qualitative review (assistant proposal)
# measured facts (from the saved artifacts / tables) are kept apart from the judgment (rubric level chosen) and from
# the stated uncertainties. "boundary_alternative" = the neighbouring rubric level a different reader could defend,
# with the reason; it is used only in the sensitivity analysis and never replaces the reviewed score.
QUALITATIVE_REVIEW = {
    ("interpretability", "logistic_regression"): dict(
        score=4,
        facts="68 non-zero coefficients (one per one-hot category of the 30 features) + intercept; L2, C = 0.1, "
              "class_weight = balanced. Each prediction's log-odds = intercept + the 30 coefficients of the active "
              "categories.",
        judgment="Level 4: the complete decision function is inspectable and every prediction decomposes exactly "
                 "into additive per-feature contributions, but 68 weights are not 'few non-zero weights' (level 5).",
        uncertainty="One-hot coding without a dropped reference column plus L2 shrinkage: coefficients compare "
                    "categories within the fitted model, not odds ratios against a baseline category.",
        boundary_alternative=None, boundary_reason="Level 5 needs few non-zero weights; 68 of 68 are non-zero."),
    ("interpretability", "knn"): dict(
        score=3,
        facts="No global parameters; the artifact stores the 7,731 x 68 one-hot training matrix. A prediction is the "
              "distance-weighted vote of the 21 nearest training rows (Manhattan distance on one-hot columns = 2 x "
              "number of differing features).",
        judgment="Level 3: no compact global model, but each prediction is explained by listing the neighbours and "
                 "their weights (the level-3 descriptor).",
        uncertainty="Equal-distance ties are frequent; for at least one validation row the neighbour set and the "
                    "prediction depend on the OpenMP thread count (D-046), so the neighbour explanation is not always "
                    "unique. Neighbours do not give per-feature contributions.",
        boundary_alternative=2,
        boundary_reason="If non-unique neighbour sets are taken to violate 'explained exactly', level 2 would apply."),
    ("interpretability", "decision_tree"): dict(
        score=4,
        facts="One tree: depth 9, 24 leaves, 23 split nodes using 16 of the 30 features. A prediction is one root-to-leaf "
              "path of at most 9 threshold tests.",
        judgment="Level 4: a single tree with tens of leaves; every prediction can be traced exactly.",
        uncertainty="The level-5 guideline is approximate ('at most ~15 leaves'); 24 leaves is above it. Contributions "
                    "along a path are not additive per feature.",
        boundary_alternative=5,
        boundary_reason="A reader who counts 24 leaves as 'a handful of rules' could assign level 5."),
    ("interpretability", "random_forest"): dict(
        score=2,
        facts="100 trees, maximum depth 15, 43,393 leaves in total; a prediction is the mean of 100 tree probabilities.",
        judgment="Level 2: ensemble; global behaviour only through post-hoc summaries (e.g. the Phase 5 importances).",
        uncertainty="Individual tree paths are technically inspectable, but 100 deep trees per prediction are not "
                    "readable in practice; the rubric does not separate RF from GB.",
        boundary_alternative=None, boundary_reason="Level 3 is defined by an exact stored per-prediction explanation "
                                                   "of manageable size; level 1 would deny any local inspectability."),
    ("interpretability", "gradient_boosting"): dict(
        score=2,
        facts="400 sequential trees of depth <= 3 (3,198 leaves in total), learning rate 0.1; the log-odds is the sum of "
              "400 tree outputs.",
        judgment="Level 2: ensemble; global behaviour only through post-hoc summaries.",
        uncertainty="Shallow trees make the additive structure more decomposable than RF (each tree involves at most "
                    "3 features), but a prediction still aggregates 400 components; the rubric does not grade this.",
        boundary_alternative=None, boundary_reason="Same as Random Forest: neither level 3 nor level 1 descriptor fits."),
    ("implementation_complexity", "logistic_regression"): dict(
        score=5,
        facts="Single scikit-learn estimator in the shared preprocessing pipeline; artifact 7.0 kB; inference = one "
              "sparse dot product; no training data at inference; median fit 0.018 s, median predict 0.0028 s.",
        judgment="Level 5 descriptor matches on every element.",
        uncertainty="None identified beyond the shared pipeline (imputer + one-hot encoder) that all candidates use.",
        boundary_alternative=None, boundary_reason="Already the simplest level."),
    ("implementation_complexity", "knn"): dict(
        score=4,
        facts="Single estimator; artifact 4.27 MB because it contains all 7,731 training rows; brute-force distance "
              "search at inference (median predict 0.20 s for 1,660 rows, the slowest candidate); inference cost grows "
              "with the training-set size.",
        judgment="Level 4 descriptor ('prediction needs the full training matrix or a costly search').",
        uncertainty="Operational extras not named in the descriptor: the deployed artifact contains the training data, "
                    "and reproducing predictions on distance ties requires a fixed threading environment (D-046).",
        boundary_alternative=3,
        boundary_reason="If the stored training data and the thread-dependent ties are counted as extra operational "
                        "components, level 3 could be argued; level 3 is, however, worded for tree ensembles."),
    ("implementation_complexity", "decision_tree"): dict(
        score=5,
        facts="Single estimator in the shared pipeline; artifact 10.7 kB; inference = one tree traversal (<= 9 tests); "
              "median fit 0.023 s, median predict 0.0029 s.",
        judgment="Level 5 descriptor matches on every element.",
        uncertainty="None identified.",
        boundary_alternative=None, boundary_reason="Already the simplest level."),
    ("implementation_complexity", "random_forest"): dict(
        score=3,
        facts="Ensemble of 100 trees in the shared pipeline; artifact 6.99 MB (largest); median fit 0.19 s, median "
              "predict 0.013 s; n_jobs = 1 as saved.",
        judgment="Level 3 descriptor ('ensemble of many standard trees; large artifact') matches on every element.",
        uncertainty="None beyond the descriptor.",
        boundary_alternative=None, boundary_reason="Level 2 requires components outside the standard pipeline."),
    ("implementation_complexity", "gradient_boosting"): dict(
        score=3,
        facts="Ensemble of 400 sequential trees in the shared pipeline; artifact 0.54 MB; median fit 2.54 s (slowest, "
              "relevant for retraining), median predict 0.0094 s.",
        judgment="Level 3: an ensemble of many standard trees (the structural element of the descriptor).",
        uncertainty="INCONSISTENCY IN THE RUBRIC WORDING: the level-3 descriptor also says 'large artifact', but GB's "
                    "artifact (0.54 MB) is smaller than k-NN's (4.27 MB, level 4). The level was assigned by the "
                    "structural element (ensemble vs single estimator); the rubric does not state which element "
                    "takes precedence.",
        boundary_alternative=4,
        boundary_reason="If artifact size took precedence over the 'single estimator' element, level 4 could be "
                        "argued (strictly, level 4 requires a single estimator)."),
}

RUBRIC_ISSUES = [
    "Implementation complexity, level 3 vs 4: the level-3 descriptor combines 'ensemble' and 'large artifact'. "
    "Gradient Boosting is an ensemble with a 0.54 MB artifact, smaller than k-NN's 4.27 MB (level 4). The score "
    "was kept at 3 by the structural element; the student should state which element takes precedence.",
    "Interpretability, level 4 vs 5: the level-5 example says 'at most ~15 leaves'. The Decision Tree has 24 leaves, "
    "so it was kept at 4; the threshold is approximate.",
    "Interpretability, level 3: the descriptor assumes the per-prediction explanation is exact. For k-NN, equal-distance "
    "ties can make the neighbour set depend on the threading environment (D-046).",
]


def reviewed_scores() -> dict:
    out = {q: {} for q in M.QUALITATIVE}
    for (q, k), r in QUALITATIVE_REVIEW.items():
        out[q][k] = r["score"]
    return out


def qualitative_review_table(cfg: dict, keys: list[str], names: dict, rubric: dict) -> pd.DataFrame:
    rows = []
    for q in M.QUALITATIVE:
        for k in keys:
            r = QUALITATIVE_REVIEW[(q, k)]
            prov = cfg["qualitative_scores"][q][k]["score"]
            rows.append({"criterion": q, "key": k, "model": names[k], "provisional_score_phase7a": prov,
                         "reviewed_score": r["score"], "changed_by_review": r["score"] != prov,
                         "normalized_value": (r["score"] - 1) / 4,
                         "rubric_level_descriptor": rubric[q]["levels"][r["score"]],
                         "measured_facts": r["facts"], "judgment": r["judgment"],
                         "assumptions_uncertainty": r["uncertainty"],
                         "boundary_alternative_score": r["boundary_alternative"],
                         "boundary_alternative_reason": r["boundary_reason"],
                         "status": "PENDING STUDENT APPROVAL"})
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- configs
def with_weights(cfg: dict, w: dict) -> dict:
    c = copy.deepcopy(cfg)
    for k, v in w.items():
        c["criteria"][k]["weight"] = v
    return c


def weights_vec(w: dict) -> np.ndarray:
    return np.array([w[c] for c in M.CRITERIA], dtype=float)


# --------------------------------------------------------------------------- ranking + comparison
def criterion_contributions(st_new: pd.DataFrame, st_old: pd.DataFrame, w_new: dict, w_old: dict,
                            names: dict) -> pd.DataFrame:
    a, b = st_new.set_index("key"), st_old.set_index("key")
    rows = []
    for k in a.index:
        for c in M.CRITERIA:
            rows.append({"key": k, "model": names[k], "criterion": c, "normalized_value": a.loc[k, c],
                         "normalized_value_equal_weight_run": b.loc[k, c],
                         "approved_weight": w_new[c], "equal_weight": w_old[c],
                         "contribution_approved": a.loc[k, f"contribution_{c}"],
                         "contribution_equal_weight": b.loc[k, f"contribution_{c}"],
                         "delta_contribution": a.loc[k, f"contribution_{c}"] - b.loc[k, f"contribution_{c}"]})
    return pd.DataFrame(rows)


def revised_ranking(st_new: pd.DataFrame, st_old: pd.DataFrame, names: dict) -> pd.DataFrame:
    a, b = st_new.set_index("key"), st_old.set_index("key")
    out = pd.DataFrame({"key": a.index, "model": [names[k] for k in a.index]})
    for c in M.CRITERIA:
        out[f"n_{c}"] = a[c].to_numpy()
    for c in M.CRITERIA:
        out[f"contribution_{c}"] = a[f"contribution_{c}"].to_numpy()
    out["composite_score"] = a["score"].to_numpy()
    out["rank"] = a["rank"].to_numpy()
    out["equal_weight_score"] = b.loc[a.index, "score"].to_numpy()
    out["equal_weight_rank"] = b.loc[a.index, "rank"].to_numpy()
    out["score_change"] = out.composite_score - out.equal_weight_score
    out["rank_change"] = out.equal_weight_rank - out["rank"]  # positive = moved up
    return out.sort_values("rank").reset_index(drop=True)


def pairwise_margins(st: pd.DataFrame, w: dict, names: dict) -> pd.DataFrame:
    """Score difference of the top candidate over every other candidate, decomposed by criterion."""
    s = st.set_index("key")
    top = s["rank"].idxmin()
    rows = []
    for k in s.index:
        if k == top:
            continue
        rec = {"leader": names[top], "other": names[k], "score_difference": s.loc[top, "score"] - s.loc[k, "score"]}
        for c in M.CRITERIA:
            rec[f"diff_{c}"] = w[c] * (s.loc[top, c] - s.loc[k, c])
        rows.append(rec)
    return pd.DataFrame(rows)


def worked_example(ev: pd.DataFrame, cfg: dict, key: str) -> tuple[list[str], float]:
    """Line-by-line arithmetic for one candidate, recomputed from the raw evidence (independent of score_table)."""
    e = ev.set_index("key")
    crit = cfg["criteria"]
    L, total = [], 0.0
    sub = crit["performance"]["sub_weights"]
    perf = 0.0
    L.append(f"Candidate: {key}")
    L.append("Performance (min-max over the 5 candidates, higher is better; sub-weights "
             + ", ".join(f"{m} {v:g}" for m, v in sub.items()) + "):")
    for m, v in sub.items():
        x, lo, hi = e.loc[key, m], e[m].min(), e[m].max()
        n = (x - lo) / (hi - lo)
        perf += v * n
        if v:
            L.append(f"  n_{m} = ({x:.6f} - {lo:.6f}) / ({hi:.6f} - {lo:.6f}) = {n:.6f};  x {v:g} = {v * n:.6f}")
    L.append(f"  n_performance = {perf:.6f}")
    rm = crit["robustness"]["metric"]
    x, lo, hi = e.loc[key, rm], e[rm].min(), e[rm].max()
    rob = (x - lo) / (hi - lo)
    L.append(f"Robustness ({rm}, higher = smaller drop): n = ({x:.6f} - ({lo:.6f})) / ({hi:.6f} - ({lo:.6f})) = {rob:.6f}")
    vals = {"performance": perf, "robustness": rob}
    for c in COST_GROUP:
        m = crit[c]["metric"]
        lx, llo, lhi = np.log10(e.loc[key, m]), np.log10(e[m].min()), np.log10(e[m].max())
        n = (lhi - lx) / (lhi - llo)
        vals[c] = n
        L.append(f"{c} ({m} = {e.loc[key, m]:.6f} s; log10 then min-max, lower is better): n = ({lhi:.6f} - ({lx:.6f})) / "
                 f"({lhi:.6f} - ({llo:.6f})) = {n:.6f}")
    for q in M.QUALITATIVE:
        s = cfg["qualitative_scores"][q][key]["score"]
        vals[q] = (s - 1) / 4
        L.append(f"{q}: rubric score {s} -> n = ({s} - 1) / 4 = {vals[q]:.6f}")
    L.append("Weighted sum:")
    for c in M.CRITERIA:
        w = crit[c]["weight"]
        total += w * vals[c]
        L.append(f"  {w:.2f} x {vals[c]:.6f} = {w * vals[c]:.6f}   ({c})")
    L.append(f"  composite score = {total:.6f}")
    return L, total


# --------------------------------------------------------------------------- weight scenarios (all sum to 1)
def _set_group(base: dict, group: list[str], total: float) -> dict:
    """Set the summed weight of ``group`` to ``total`` (inner ratio kept); rescale the others proportionally."""
    g0 = sum(base[c] for c in group)
    r0 = 1 - g0
    w = {}
    for c in M.CRITERIA:
        w[c] = base[c] * total / g0 if c in group else base[c] * (1 - total) / r0
    return w


def weight_scenarios(base: dict) -> list[dict]:
    sc = [{"family": "approved baseline", "scenario": "approved weights", "weights": dict(base)}]
    groups = [("performance", ["performance"], (-0.20, -0.10, 0.10, 0.20)),
              ("robustness", ["robustness"], (-0.10, 0.10, 0.20)),
              ("interpretability", ["interpretability"], (0.10, 0.20)),
              ("computational cost (training + inference)", COST_GROUP, (0.10, 0.20))]
    for lab, grp, deltas in groups:
        g0 = sum(base[c] for c in grp)
        for d in deltas:
            sc.append({"family": "emphasis", "scenario": f"{lab} {g0:.2f} -> {g0 + d:.2f}",
                       "weights": _set_group(base, grp, g0 + d), "group": lab, "delta": d})
    for step in TRANSFER_STEPS:
        for a, b in itertools.permutations(M.CRITERIA, 2):
            if base[a] + 1e-12 >= step:
                w = dict(base)
                w[a] = round(w[a] - step, 10)
                w[b] = round(w[b] + step, 10)
                sc.append({"family": f"transfer {step:.2f}", "scenario": f"{step:.2f} from {a} to {b}", "weights": w})
    return sc


def evaluate_weight_scenarios(ev: pd.DataFrame, cfg: dict, base: dict, names: dict) -> pd.DataFrame:
    keys = list(ev.key)
    N = M.normalized_matrix(ev, cfg)[M.CRITERIA].to_numpy()
    base_top = M.rank(pd.Series(N @ weights_vec(base), index=keys), ev)[0]
    rows = []
    for s in weight_scenarios(base):
        w = weights_vec(s["weights"])
        assert abs(w.sum() - 1) < 1e-9 and (w >= -1e-12).all(), s["scenario"]
        sc = N @ w
        order = M.rank(pd.Series(sc, index=keys), ev)
        rows.append({"family": s["family"], "scenario": s["scenario"],
                     **{f"w_{c}": s["weights"][c] for c in M.CRITERIA}, "weights_sum": float(w.sum()),
                     "top_model": order[0], "top_model_name": names[order[0]],
                     "top_changed_vs_approved": order[0] != base_top,
                     "margin_top_over_second": sc[keys.index(order[0])] - sc[keys.index(order[1])],
                     **{f"score_{k}": sc[j] for j, k in enumerate(keys)},
                     **{f"rank_{k}": order.index(k) + 1 for k in keys}})
    return pd.DataFrame(rows)


def local_dirichlet(ev: pd.DataFrame, cfg: dict, base: dict, kappa: float, n: int = N_LOCAL_DIRICHLET,
                    seed: int = SEED_LOCAL_DIRICHLET) -> pd.DataFrame:
    keys = list(ev.key)
    N = M.normalized_matrix(ev, cfg)[M.CRITERIA].to_numpy()
    rng = np.random.default_rng(seed)
    W = rng.dirichlet(kappa * weights_vec(base), size=n)
    top = M.top_index(W @ N.T, M.tiebreak_priority(ev))
    sd = W.std(0, ddof=1)
    return pd.DataFrame({"key": keys, "share_ranked_first": np.bincount(top, minlength=len(keys)) / n,
                         "kappa": kappa, "n_samples": n, "seed": seed,
                         "alpha": ", ".join(f"{kappa * v:g}" for v in weights_vec(base)),
                         "sampled_weight_sd_in_criteria_order": ", ".join(f"{v:.3f}" for v in sd)})


def min_weight_change_to_flip(ev: pd.DataFrame, cfg: dict, base: dict, names: dict) -> pd.DataFrame:
    """Smallest L1 change of the weight vector (sum 1, nonnegative) that makes each other candidate score at least
    as high as the approved-weight leader (linear programme)."""
    keys = list(ev.key)
    N = M.normalized_matrix(ev, cfg)[M.CRITERIA].to_numpy()
    w0 = weights_vec(base)
    s = N @ w0
    lead = int(np.argmax(s))
    C = len(w0)
    rows = []
    for j in range(len(keys)):
        if j == lead:
            continue
        # variables: w (C), u (C) with u >= |w - w0|; minimise sum u
        c = np.r_[np.zeros(C), np.ones(C)]
        A_ub = np.vstack([np.c_[np.eye(C), -np.eye(C)], np.c_[-np.eye(C), -np.eye(C)],
                          np.r_[N[lead] - N[j], np.zeros(C)][None, :]])
        b_ub = np.r_[w0, -w0, 0.0]
        A_eq = np.r_[np.ones(C), np.zeros(C)][None, :]
        res = linprog(c, A_ub=A_ub, b_ub=b_ub, A_eq=A_eq, b_eq=[1.0], bounds=[(0, 1)] * C + [(0, None)] * C,
                      method="highs")
        rec = {"leader_at_approved_weights": names[keys[lead]], "challenger": names[keys[j]],
               "score_gap_at_approved_weights": s[lead] - s[j], "feasible": bool(res.success)}
        if res.success:
            w = res.x[:C]
            rec["min_L1_weight_change"] = float(np.abs(w - w0).sum())
            rec["weight_moved"] = float(np.abs(w - w0).sum() / 2)
            rec.update({f"w_{c}": float(w[i]) for i, c in enumerate(M.CRITERIA)})
        rows.append(rec)
    return pd.DataFrame(rows).sort_values("min_L1_weight_change").reset_index(drop=True)


# --------------------------------------------------------------------------- qualitative sensitivity
def qualitative_sensitivity(ev: pd.DataFrame, cfg: dict, names: dict) -> dict:
    keys = list(ev.key)
    prio = M.tiebreak_priority(ev)
    N = M.normalized_matrix(ev, cfg)[M.CRITERIA].to_numpy()
    w = M.weights(cfg)
    qi = [M.CRITERIA.index(q) for q in M.QUALITATIVE]
    fixed = N.copy()
    fixed[:, qi] = 0
    base_fixed = fixed @ w
    qcols = [(q, k) for q in M.QUALITATIVE for k in keys]
    base_q = np.array([cfg["qualitative_scores"][q][k]["score"] for q, k in qcols], dtype=float)

    def scores_for(Q):
        S = np.repeat(base_fixed[None, :], len(Q), 0)
        for a, q in enumerate(M.QUALITATIVE):
            S += w[M.CRITERIA.index(q)] * (Q[:, a * len(keys):(a + 1) * len(keys)] - 1) / 4
        return S

    base_top = keys[M.top_index(scores_for(base_q[None, :]), prio)[0]]
    rows = []
    # (1) each single score moved by -1 / +1 (within 1..5)
    for i, (q, k) in enumerate(qcols):
        for d in (-1, 1):
            Q = base_q.copy()
            Q[i] = Q[i] + d
            if not 1 <= Q[i] <= 5:
                continue
            S = scores_for(Q[None, :])[0]
            order = M.rank(pd.Series(S, index=keys), ev)
            rows.append({"family": "single score +/-1", "scenario": f"{q} {names[k]} {int(base_q[i])} -> {int(Q[i])}",
                         "n_scores_changed": 1, "top_model": order[0], "top_model_name": names[order[0]],
                         "top_changed_vs_baseline": order[0] != base_top,
                         **{f"score_{kk}": S[j] for j, kk in enumerate(keys)},
                         **{f"rank_{kk}": order.index(kk) + 1 for kk in keys}})
    # (2) rubric boundary alternatives (QUALITATIVE_REVIEW) and all their combinations
    alts = [(q, k, r["boundary_alternative"]) for (q, k), r in QUALITATIVE_REVIEW.items()
            if r["boundary_alternative"] is not None]
    for m in range(1, len(alts) + 1):
        for combo in itertools.combinations(alts, m):
            Q = base_q.copy()
            for q, k, v in combo:
                Q[qcols.index((q, k))] = v
            S = scores_for(Q[None, :])[0]
            order = M.rank(pd.Series(S, index=keys), ev)
            rows.append({"family": "rubric boundary alternatives",
                         "scenario": " + ".join(f"{q} {names[k]} -> {v}" for q, k, v in combo),
                         "n_scores_changed": m, "top_model": order[0], "top_model_name": names[order[0]],
                         "top_changed_vs_baseline": order[0] != base_top,
                         **{f"score_{kk}": S[j] for j, kk in enumerate(keys)},
                         **{f"rank_{kk}": order.index(kk) + 1 for kk in keys}})
    scen = pd.DataFrame(rows)
    # (3) all combinations of -1 / 0 / +1 on the 10 scores (clipped to 1..5), as in D-044
    combos = np.array(list(itertools.product((-1, 0, 1), repeat=len(qcols))), dtype=float)
    Q = np.clip(base_q + combos, 1, 5)
    top = M.top_index(scores_for(Q), prio)
    n_changed = (Q != base_q).sum(1)
    flips = np.array([keys[t] != base_top for t in top])
    summary = pd.DataFrame({"key": keys, "share_ranked_first_all_pm1": np.bincount(top, minlength=len(keys)) / len(Q)})
    by_n = pd.DataFrame([{"n_scores_changed": int(n), "n_combinations": int((n_changed == n).sum()),
                          "share_top_differs_from_baseline": float(flips[n_changed == n].mean())}
                         for n in sorted(set(n_changed))])
    min_n = int(n_changed[flips].min()) if flips.any() else None
    min_examples = []
    if min_n is not None:
        for idx in np.where(flips & (n_changed == min_n))[0]:
            ch = [f"{qcols[i][0]} {names[qcols[i][1]]} {int(base_q[i])} -> {int(Q[idx, i])}"
                  for i in range(len(qcols)) if Q[idx, i] != base_q[i]]
            min_examples.append({"changes": "; ".join(ch), "top_model": names[keys[top[idx]]]})
    min_examples = pd.DataFrame(min_examples).drop_duplicates().reset_index(drop=True) if min_examples else pd.DataFrame()
    return {"base_top": base_top, "scenarios": scen, "pm1_summary": summary, "pm1_by_n_changed": by_n,
            "min_changes_to_flip": min_n, "min_change_examples": min_examples,
            "n_combinations": len(Q)}
