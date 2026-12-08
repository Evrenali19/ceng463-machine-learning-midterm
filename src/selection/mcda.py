"""Q5(d): transparent multi-criteria scoring and sensitivity analysis (D-043, D-044).

Score_m = sum_c w_c * n_{m,c}. Weights are read from ``model_selection_config.json``; they must be nonnegative and
sum to 1. Quantitative criteria are normalized over the candidates ("minmax" or "ratio"); qualitative rubric
scores (1-5) are normalized as (s - 1) / 4. Nothing in this module selects a model unless the configuration
carries the student's approval flags.
"""

from __future__ import annotations

import copy
import functools
import itertools

import numpy as np
import pandas as pd

CRITERIA = ["performance", "robustness", "interpretability", "training_cost", "inference_cost",
            "implementation_complexity"]
QUALITATIVE = ["interpretability", "implementation_complexity"]
PERFORMANCE_METRICS = ["cv_macro_f1_mean", "cv_accuracy_mean", "val_macro_f1", "val_accuracy", "val_phishing_recall"]
WEIGHT_TOL = 1e-9
TIE_TOL = 1e-9
OAT_GRID = [round(0.05 * i, 2) for i in range(13)]  # 0.00 .. 0.60
N_DIRICHLET = 20_000
SEED_DIRICHLET = 42

FORMULAS = {
    "score": "Score_m = sum over criteria c of w_c * n_{m,c}; w_c >= 0, sum_c w_c = 1",
    "performance": "n_{m,performance} = sum_k v_k * n_{m,k} over k in performance sub-metrics; v_k >= 0, sum_k v_k = 1",
    "minmax_benefit": "n = (x - min) / (max - min) over the candidates; if max == min: n = 1 for all",
    "minmax_cost": "n = (max - x) / (max - min) over the candidates; if max == min: n = 1 for all",
    "ratio_benefit": "n = x / max (all performance values are > 0)",
    "ratio_robustness": "RS is a Macro-F1 change (usually <= 0), so ratio uses n = (1 + RS) / (1 + max RS)",
    "ratio_cost": "n = min / x",
    "time_transform": "log10 applied to times before minmax when transform = 'log10' (ratio uses raw times)",
    "qualitative": "n = (score - 1) / 4 for rubric scores 1..5 (fixed scale, not data-dependent)",
    "tie_break": "|score difference| < 1e-9 -> higher CV Macro-F1 -> lower median inference time -> candidate order",
}


# --------------------------------------------------------------------------- config validation
def validate_config(cfg: dict, keys: list[str]) -> list[str]:
    """Problems with the configuration (empty list = valid)."""
    p = []
    w = {c: cfg["criteria"][c]["weight"] for c in CRITERIA}
    if any(v is None for v in w.values()):
        return ["a criterion weight is missing (null)"]
    if any(v < 0 for v in w.values()):
        p.append("negative criterion weight")
    if abs(sum(w.values()) - 1) > WEIGHT_TOL:
        p.append(f"criterion weights sum to {sum(w.values())!r}, not 1")
    sw = cfg["criteria"]["performance"]["sub_weights"]
    if any(v < 0 for v in sw.values()) or abs(sum(sw.values()) - 1) > WEIGHT_TOL:
        p.append("performance sub-weights must be nonnegative and sum to 1")
    if set(sw) - set(PERFORMANCE_METRICS):
        p.append(f"unknown performance sub-metric(s): {sorted(set(sw) - set(PERFORMANCE_METRICS))}")
    for q in QUALITATIVE:
        sc = cfg["qualitative_scores"][q]
        for k in keys:
            v = sc.get(k, {}).get("score")
            if v is None or not (1 <= v <= 5) or int(v) != v:
                p.append(f"{q} score for {k} must be an integer 1..5")
    if cfg.get("normalization") not in ("minmax", "ratio"):
        p.append("normalization must be 'minmax' or 'ratio'")
    return p


def is_approved(cfg: dict) -> bool:
    a = cfg.get("approval", {})
    return bool(a.get("criteria_weights_approved") and a.get("qualitative_scores_approved")
                and a.get("normalization_and_rule_approved") and a.get("approved_by"))


APPROVAL_FLAGS = {"criteria_weights_approved": "criterion weights",
                  "qualitative_scores_approved": "qualitative scores",
                  "normalization_and_rule_approved": "normalization / sub-weights / tie-break rule"}


def approval_status(cfg: dict) -> dict:
    """Which parts of the configuration carry the student's approval (long label for tables, short tag for figures)."""
    a = cfg.get("approval", {})
    done = [lab for f, lab in APPROVAL_FLAGS.items() if a.get(f)]
    missing = [lab for f, lab in APPROVAL_FLAGS.items() if not a.get(f)]
    if is_approved(cfg):
        return {"label": "APPROVED", "tag": "approved configuration", "approved_parts": done, "missing": []}
    if not done:
        return {"label": "PROVISIONAL - NOT APPROVED (ranking is not a selection)",
                "tag": "PROVISIONAL configuration, NOT approved", "approved_parts": [], "missing": missing}
    return {"label": f"PARTIALLY APPROVED - approved: {', '.join(done)}; NOT approved: {', '.join(missing)} "
                     "(ranking is not a selection)",
            "tag": "approved weights; qualitative scores PENDING approval" if done == ["criterion weights"]
            else "PARTIALLY approved configuration", "approved_parts": done, "missing": missing}


# --------------------------------------------------------------------------- normalization
def normalize(x: np.ndarray, direction: str, method: str, transform: str = "none", kind: str = "generic") -> np.ndarray:
    x = np.asarray(x, dtype=float)
    if method == "minmax":
        if transform == "log10":
            x = np.log10(x)
        lo, hi = x.min(), x.max()
        if hi - lo <= 0:
            return np.ones_like(x)
        return (x - lo) / (hi - lo) if direction == "higher" else (hi - x) / (hi - lo)
    if method == "ratio":
        if kind == "robustness":
            return (1 + x) / (1 + x.max())
        if direction == "higher":
            return x / x.max()
        return x.min() / x
    raise ValueError(method)


def normalized_matrix(evidence: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """Rows = candidates (evidence order), columns = 6 criteria (+ performance sub-metrics with prefix)."""
    method = cfg["normalization"]
    crit = cfg["criteria"]
    out = pd.DataFrame(index=evidence.key)
    sub = crit["performance"]["sub_weights"]
    perf = np.zeros(len(evidence))
    for k, v in sub.items():
        n = normalize(evidence[k].to_numpy(), "higher", method)
        out[f"n_{k}"] = n
        perf += v * n
    out["performance"] = perf
    out["robustness"] = normalize(evidence[crit["robustness"]["metric"]].to_numpy(), "higher", method, kind="robustness")
    for c in ("training_cost", "inference_cost"):
        out[c] = normalize(evidence[crit[c]["metric"]].to_numpy(), "lower", method, crit[c].get("transform", "none"))
    for q in QUALITATIVE:
        out[q] = [(cfg["qualitative_scores"][q][k]["score"] - 1) / 4 for k in evidence.key]
    return out


def weights(cfg: dict) -> np.ndarray:
    return np.array([cfg["criteria"][c]["weight"] for c in CRITERIA], dtype=float)


# --------------------------------------------------------------------------- ranking
def _cmp_factory(score: dict, cv_f1: dict, infer: dict, order: list[str]):
    def cmp(a, b):
        if abs(score[a] - score[b]) >= TIE_TOL:
            return -1 if score[a] > score[b] else 1
        if cv_f1[a] != cv_f1[b]:
            return -1 if cv_f1[a] > cv_f1[b] else 1
        if infer[a] != infer[b]:
            return -1 if infer[a] < infer[b] else 1
        return -1 if order.index(a) < order.index(b) else 1
    return cmp


def rank(scores: pd.Series, evidence: pd.DataFrame) -> list[str]:
    e = evidence.set_index("key")
    order = list(evidence.key)
    cmp = _cmp_factory(scores.to_dict(), e.cv_macro_f1_mean.to_dict(), e.predict_time_s_median.to_dict(), order)
    return sorted(order, key=functools.cmp_to_key(cmp))


def score_table(evidence: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    N = normalized_matrix(evidence, cfg)
    w = weights(cfg)
    contrib = N[CRITERIA].to_numpy() * w
    out = N.copy()
    for i, c in enumerate(CRITERIA):
        out[f"contribution_{c}"] = contrib[:, i]
    out["score"] = contrib.sum(1)
    order = rank(out["score"], evidence)
    out["rank"] = [order.index(k) + 1 for k in out.index]
    out["n_tied_with_next_within_1e-9"] = [int(sum(abs(out.score[k] - out.score[j]) < TIE_TOL for j in out.index) - 1)
                                           for k in out.index]
    return out.reset_index()


def tiebreak_priority(evidence: pd.DataFrame) -> np.ndarray:
    """Larger = preferred under the tie-break rule (used in vectorised scenarios)."""
    order = rank(pd.Series(0.0, index=evidence.key), evidence)  # all tied -> pure tie-break order
    return np.array([len(order) - order.index(k) for k in evidence.key], dtype=float)


def top_index(S: np.ndarray, prio: np.ndarray) -> np.ndarray:
    mx = S.max(1, keepdims=True)
    return np.argmax(np.where(S >= mx - TIE_TOL, prio, -np.inf), axis=1)


# --------------------------------------------------------------------------- sensitivity
def _rescale(base: np.ndarray, i: int, wi: float) -> np.ndarray | None:
    rest = base.sum() - base[i]
    if rest <= 0:
        return None
    w = base * (1 - wi) / rest
    w[i] = wi
    return w


def sensitivity(evidence: pd.DataFrame, cfg: dict) -> dict:
    keys = list(evidence.key)
    prio = tiebreak_priority(evidence)
    N = normalized_matrix(evidence, cfg)[CRITERIA].to_numpy()
    base_w = weights(cfg)
    base_top = keys[top_index((N @ base_w)[None, :], prio)[0]]
    scen = []

    def add(family, label, w, Nm=None, extra=None):
        Nm = N if Nm is None else Nm
        s = Nm @ w
        order = rank(pd.Series(s, index=keys), evidence)
        rec = {"scenario_family": family, "scenario": label, **{f"w_{c}": w[i] for i, c in enumerate(CRITERIA)},
               "top_model": order[0], "top_changed_vs_base": order[0] != base_top,
               **{f"score_{k}": s[j] for j, k in enumerate(keys)}, **{f"rank_{k}": order.index(k) + 1 for k in keys}}
        rec.update(extra or {})
        scen.append(rec)

    add("base", "configured weights", base_w)
    # (1) one-at-a-time
    for i, c in enumerate(CRITERIA):
        for wi in OAT_GRID:
            w = _rescale(base_w, i, wi)
            if w is not None:
                add("one_at_a_time", f"{c}={wi:.2f}", w, extra={"varied_criterion": c, "varied_weight": wi})
    # (3) leave one criterion out
    for i, c in enumerate(CRITERIA):
        w = _rescale(base_w, i, 0.0)
        if w is not None:
            add("leave_one_out", f"without {c}", w, extra={"varied_criterion": c, "varied_weight": 0.0})
    # (4) normalization alternatives
    for label, mod in (("ratio normalization", {"normalization": "ratio"}),
                       ("minmax without log10 time transform", {"time_transform": "none"})):
        c2 = copy.deepcopy(cfg)
        if "normalization" in mod:
            c2["normalization"] = mod["normalization"]
        if "time_transform" in mod:
            for cc in ("training_cost", "inference_cost"):
                c2["criteria"][cc]["transform"] = "none"
        add("normalization", label, base_w, normalized_matrix(evidence, c2)[CRITERIA].to_numpy())
    # (6) performance sub-weights
    for label, sub in (("performance = CV metrics only", {"cv_macro_f1_mean": 0.5, "cv_accuracy_mean": 0.5}),
                       ("performance = validation metrics only", {"val_macro_f1": 0.5, "val_accuracy": 0.5}),
                       ("performance = Macro-F1 only (CV + validation)", {"cv_macro_f1_mean": 0.5, "val_macro_f1": 0.5}),
                       ("performance incl. phishing recall (5 equal sub-weights)",
                        {k: 0.2 for k in PERFORMANCE_METRICS})):
        c2 = copy.deepcopy(cfg)
        c2["criteria"]["performance"]["sub_weights"] = sub
        add("performance_definition", label, base_w, normalized_matrix(evidence, c2)[CRITERIA].to_numpy())
    scen = pd.DataFrame(scen)

    # (2) Dirichlet random weights
    rng = np.random.default_rng(SEED_DIRICHLET)
    W = rng.dirichlet(np.ones(len(CRITERIA)), size=N_DIRICHLET)
    S = W @ N.T
    top = top_index(S, prio)
    dir_freq = pd.Series(np.bincount(top, minlength=len(keys)) / N_DIRICHLET, index=keys)
    ranks = (-S).argsort(1).argsort(1) + 1
    dir_summary = pd.DataFrame({"key": keys, "share_ranked_first": dir_freq.values,
                                "mean_rank": ranks.mean(0), "median_rank": np.median(ranks, 0)})
    cond = []
    for j, k in enumerate(keys):
        sel = top == j
        cond.append({"key": k, "n_samples_ranked_first": int(sel.sum()),
                     **{f"mean_w_{c}_when_first": (float(W[sel, i].mean()) if sel.any() else np.nan)
                        for i, c in enumerate(CRITERIA)}})
    dir_cond = pd.DataFrame(cond)

    # (5) qualitative scores +/- 1
    qcols = [(q, k) for q in QUALITATIVE for k in keys]
    base_q = np.array([cfg["qualitative_scores"][q][k]["score"] for q, k in qcols], dtype=float)
    combos = np.array(list(itertools.product((-1, 0, 1), repeat=len(qcols))), dtype=float)
    Q = np.clip(base_q + combos, 1, 5)
    Nq = (Q - 1) / 4  # (n_combos, 10)
    fixed = N.copy()
    qi = [CRITERIA.index(q) for q in QUALITATIVE]
    fixed[:, qi] = 0
    S2 = (fixed @ base_w)[None, :].repeat(len(Q), 0)
    for a, q in enumerate(QUALITATIVE):
        S2 += base_w[CRITERIA.index(q)] * Nq[:, a * len(keys):(a + 1) * len(keys)]
    top2 = top_index(S2, prio)
    qual_summary = pd.DataFrame({"key": keys, "share_ranked_first": np.bincount(top2, minlength=len(keys)) / len(Q)})

    # influence (one-at-a-time)
    oat = scen[scen.scenario_family == "one_at_a_time"]
    infl = []
    bi = dict(zip(CRITERIA, base_w))
    for c in CRITERIA:
        g = oat[oat.varied_criterion == c].sort_values("varied_weight")
        above = g[(g.varied_weight > bi[c]) & g.top_changed_vs_base]
        below = g[(g.varied_weight < bi[c]) & g.top_changed_vs_base]
        infl.append({"criterion": c, "base_weight": bi[c], "n_grid_points": len(g),
                     "share_grid_points_top_differs": float(g.top_changed_vs_base.mean()) if len(g) else np.nan,
                     "first_weight_above_base_with_different_top": above.varied_weight.min() if len(above) else np.nan,
                     "first_weight_below_base_with_different_top": below.varied_weight.max() if len(below) else np.nan,
                     "top_models_over_grid": " ".join(dict.fromkeys(g.top_model))})
    return {"base_top": base_top, "scenarios": scen, "dirichlet_summary": dir_summary,
            "dirichlet_conditional_weights": dir_cond, "dirichlet_weights_sample_head": pd.DataFrame(W[:50], columns=CRITERIA),
            "qualitative_pm1_summary": qual_summary, "n_qualitative_combinations": len(Q),
            "influence": pd.DataFrame(infl)}
