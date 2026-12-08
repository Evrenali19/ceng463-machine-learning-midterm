"""Phase 7A pre-test selection review (D-047) — NO test access, no refit, no new candidate.

    python -m src.run_phase7a --stage selection   # first: re-score with the configuration (approved weights)
    python -m src.run_phase7a_review              # then: this review (writes only selection_review/)

Reads only saved Phase 7A files (evidence, configuration, scores, sensitivity outputs, frozen manifest, the archive
of the equal-weight run) and writes ``results/07_robustness_model_selection/selection_review/``: approved weights,
qualitative-score review, revised ranking and contributions, worked calculations, comparison with the equal-weight
ranking, additional sensitivity scenarios, a reviewable pre-test manifest (NOT the frozen manifest read by Phase 7B),
figures and provenance. Every output except the provenance file, the review manifest (stores the frozen manifest's
timestamped hash) and the figures is byte-deterministic.
"""

from __future__ import annotations

import json
import sys

import numpy as np
import pandas as pd

from src.data.load_arff import sha256_file
from src.data.paths import PROJECT_ROOT, relpath
from src.run_phase4 import _md
from src.selection import mcda as M
from src.selection import review as R
from src.selection import review_figures as RF
from src.selection import robustness as ROB
from src.selection.config_template import RUBRIC
from src.selection.data import KEYS, NAMES, OUT, forbid_test_access, protected_hashes

REV = OUT / "selection_review"
FIG = REV / "figures"
ARCH = REV / "archive_equal_weight_provisional_run"
CONFIG = OUT / "model_selection" / "model_selection_config.json"
EVIDENCE = OUT / "model_selection" / "model_selection_evidence.csv"
SCORES = OUT / "model_selection" / "model_selection_scores.csv"
FROZEN = OUT / "pretest_freeze" / "pretest_freeze_manifest.json"
PROMPT = "docs/prompts/phase7a_pretest_selection_review_prompt.md"
EVIDENCE_DIRS = ("cv_comparison", "validation_comparison", "robustness", "bootstrap")


def _json(path, obj):
    path.write_text(json.dumps(obj, indent=2, default=str) + "\n", encoding="utf-8")


def _csv(df, name):
    df.to_csv(REV / name, index=False, float_format="%.12g")


def _r(x, d=6):
    return float(round(float(x), d))


# --------------------------------------------------------------------------- checks
def integrity_checks(cfg, arch_cfg, ev, arch_ev, frozen, st_new, st_cur, st_old, arch_scores) -> tuple[list, dict]:
    p, info = [], {}
    w = {c: cfg["criteria"][c]["weight"] for c in M.CRITERIA}
    if w != R.APPROVED_WEIGHTS:
        p.append(f"configuration weights {w} differ from the approved weights")
    if abs(sum(w.values()) - 1) > M.WEIGHT_TOL:
        p.append("approved weights do not sum to 1")
    info["approved_weights_sum"] = sum(w.values())
    a = cfg["approval"]
    if not a["criteria_weights_approved"] or a["qualitative_scores_approved"] or a["normalization_and_rule_approved"]:
        p.append(f"unexpected approval flags: {a}")
    if M.validate_config(cfg, KEYS):
        p.append(f"configuration problems: {M.validate_config(cfg, KEYS)}")
    pend = all(cfg["qualitative_scores"][q][k]["status"].startswith("PENDING STUDENT APPROVAL")
               for q in M.QUALITATIVE for k in KEYS)
    if not pend:
        p.append("a qualitative score is not marked PENDING STUDENT APPROVAL")
    info["qualitative_scores_marked_pending"] = pend
    rv = R.reviewed_scores()
    for q in M.QUALITATIVE:
        for k in KEYS:
            if cfg["qualitative_scores"][q][k]["score"] != rv[q][k]:
                p.append(f"reviewed score differs from configuration: {q} {k}")
            if arch_cfg["qualitative_scores"][q][k]["score"] != rv[q][k]:
                info.setdefault("scores_changed_by_review", []).append(f"{q} {k}")
    info.setdefault("scores_changed_by_review", [])
    if list(ev.key) != KEYS or [c["key"] for c in frozen["candidates"]] != KEYS:
        p.append("candidate list changed")
    fc = json.loads((OUT / "configurations" / "finalized_candidates.json").read_text())
    for c, f in zip(frozen["candidates"], fc["candidates"]):
        if not (c["artifact_sha256"] == f["artifact_sha256"] == sha256_file(PROJECT_ROOT / c["artifact"])):
            p.append(f"model artifact hash mismatch: {c['key']}")
        if c["selected_params"] != f["selected_params"]:
            p.append(f"hyperparameters differ: {c['key']}")
    info["candidate_list_unchanged"] = not any("candidate" in x for x in p)
    num = [c for c in ev.columns if c in arch_ev.columns and pd.api.types.is_numeric_dtype(ev[c])]
    info["evidence_numeric_max_abs_diff_vs_equal_weight_run"] = float(np.nanmax(np.abs(ev[num].to_numpy(float) - arch_ev[num].to_numpy(float))))
    if info["evidence_numeric_max_abs_diff_vs_equal_weight_run"] != 0:
        p.append("numerical evidence changed between the equal-weight run and now")
    d_old = float(np.max(np.abs(st_old.set_index("key").loc[KEYS, "score"].to_numpy()
                                - arch_scores.set_index("key").loc[KEYS, "score"].to_numpy())))
    d_new = float(np.max(np.abs(st_new.set_index("key").loc[KEYS, "score"].to_numpy()
                                - st_cur.set_index("key").loc[KEYS, "score"].to_numpy())))
    info["equal_weight_scores_recomputed_vs_archived_max_abs_diff"] = d_old
    info["approved_scores_recomputed_vs_stage_selection_max_abs_diff"] = d_new
    if d_old > 1e-12 or d_new > 1e-12:
        p.append("recomputed scores do not match the saved score tables")
    # Phase 7A evidence files unchanged since the equal-weight run (deterministic hashes + manifest hashes)
    old_det = json.loads((ARCH / "provenance" / "phase7a_provenance.json").read_text())["deterministic_outputs"]
    old_man = json.loads((ARCH / "pretest_freeze" / "pretest_freeze_manifest.json").read_text())["file_hashes"]
    checked, changed = 0, []
    for rel, h in {**old_det, **old_man}.items():
        parts = rel.split("/")
        if any(d in parts for d in EVIDENCE_DIRS) or parts[-1] in ("finalized_candidates.json", "phase7a_protocol.json"):
            checked += 1
            if sha256_file(PROJECT_ROOT / rel) != h:
                changed.append(rel)
    info["phase7a_evidence_files_checked"] = checked
    info["phase7a_evidence_files_changed"] = changed
    if changed:
        p.append(f"Phase 7A evidence files changed: {changed}")
    return p, info


def gate_check() -> dict:
    from src import run_phase7b
    try:
        run_phase7b.check_gates(True)
    except run_phase7b.GateError as e:
        return {"phase7b_refuses": True, "message": str(e), "data_read": False}
    return {"phase7b_refuses": False, "message": "gates passed (unexpected in the review)", "data_read": False}


# --------------------------------------------------------------------------- sensitivity summary
def sensitivity_summary(ws, ld, framework, qs, base_top) -> tuple[pd.DataFrame, pd.DataFrame]:
    rows = []

    def add(fam, desc, kind, n, shares, src):
        rows.append({"family": fam, "kind": kind, "description": desc, "n_scenarios": int(n),
                     **{f"share_{k}": float(shares.get(k, 0.0)) for k in KEYS},
                     "share_top_equals_approved_baseline_top": float(shares.get(base_top, 0.0)), "source": src})

    def shares_of(series):
        return series.value_counts(normalize=True).to_dict()
    S_REV, S_FW = "selection_review/sensitivity_weight_scenarios.csv", "sensitivity/sensitivity_analysis.csv"
    add("approved baseline", "approved weights (no change)", "1 approved baseline", 1,
        shares_of(ws[ws.family == "approved baseline"].top_model), S_REV)
    add("emphasis (review)", "one criterion / group weight +-0.10 or +-0.20, others rescaled proportionally",
        "3 hypothetical weights", (ws.family == "emphasis").sum(), shares_of(ws[ws.family == "emphasis"].top_model), S_REV)
    for st in R.TRANSFER_STEPS:
        f = f"transfer {st:.2f}"
        add(f"small change: {f} (review)", f"{st:.2f} moved from one criterion to another (all feasible ordered pairs)",
            "3 hypothetical weights", (ws.family == f).sum(), shares_of(ws[ws.family == f].top_model), S_REV)
    for kappa, g in ld.groupby("kappa", sort=False):
        add(f"local Dirichlet kappa={kappa} (review)", f"alpha = {kappa} x approved weights (mean = approved weights)",
            "3 hypothetical weights", int(g.n_samples.iloc[0]), dict(zip(g.key, g.share_ranked_first)),
            "selection_review/local_dirichlet_summary.csv")
    sc, dsum = framework["scenarios"], framework["dirichlet"]
    for fam, desc in (("one_at_a_time", "framework (D-044): one weight 0-0.60, others rescaled proportionally"),
                      ("leave_one_out", "framework (D-044): one criterion weight set to 0"),
                      ("normalization", "framework (D-044): ratio normalization; min-max without log10 times"),
                      ("performance_definition", "framework (D-044): CV only / validation only / Macro-F1 only / incl. phishing recall")):
        g = sc[sc.scenario_family == fam]
        add(f"{fam} (framework)", desc, "3 hypothetical weights / definitions", len(g), shares_of(g.top_model), S_FW)
    add("global Dirichlet uniform (framework)", "framework (D-044): 20,000 weight vectors uniform on the simplex "
        "(not centred on the approved weights)", "3 hypothetical weights", M.N_DIRICHLET,
        dict(zip(dsum.key, dsum.share_ranked_first)), "sensitivity/sensitivity_dirichlet_summary.csv")
    q = qs["scenarios"]
    for fam in ("single score +/-1", "rubric boundary alternatives"):
        g = q[q.family == fam]
        add(f"qualitative: {fam}", "approved weights; qualitative scores changed", "2 provisional qualitative ratings",
            len(g), shares_of(g.top_model), "selection_review/qualitative_score_sensitivity.csv")
    add("qualitative: all -1/0/+1 combinations", "approved weights; all 3^10 combinations of the 10 scores (clipped "
        "to 1-5)", "2 provisional qualitative ratings", qs["n_combinations"],
        dict(zip(qs["pm1_summary"].key, qs["pm1_summary"].share_ranked_first_all_pm1)),
        "selection_review/qualitative_pm1_summary.csv")
    summary = pd.DataFrame(rows)
    label = {"approved baseline": "approved baseline weights", "emphasis (review)": "emphasis scenarios (±0.10/±0.20)",
             "small change: transfer 0.05 (review)": "move 0.05 between two criteria",
             "small change: transfer 0.10 (review)": "move 0.10 between two criteria",
             "local Dirichlet kappa=100 (review)": "local random weights, κ = 100",
             "local Dirichlet kappa=25 (review)": "local random weights, κ = 25 (wider)",
             "one_at_a_time (framework)": "one weight 0–0.60 (framework grid)",
             "global Dirichlet uniform (framework)": "global random weights (uniform)",
             "qualitative: single score +/-1": "qualitative: one score ±1",
             "qualitative: rubric boundary alternatives": "qualitative: rubric boundary alternatives",
             "qualitative: all -1/0/+1 combinations": "qualitative: all ±1 combinations"}
    fig = summary[summary.family.isin(label)].copy()
    fig["label"] = fig.family.map(label)
    fig = fig.rename(columns={"n_scenarios": "n"})
    return summary, fig


# --------------------------------------------------------------------------- reports
def write_justifications(qr: pd.DataFrame, sizes: pd.DataFrame, comp: pd.DataFrame):
    L = ["# Qualitative scoring review — interpretability and implementation complexity", "",
         "Selection review (D-047), generated by `python -m src.run_phase7a_review`. **Status of every score below: PENDING "
         "STUDENT APPROVAL.** The scores, judgments and uncertainties are the assistant's proposal, written at the "
         "student's request. They are not a decision.", "",
         "## 1. Scale (unchanged rubric, D-043)", "",
         "One integer scale from 1 to 5 for both criteria, normalized as n = (s − 1)/4 (fixed, not data-dependent). Higher is "
         "better in both: interpretability 5 = easiest to inspect; implementation complexity 5 = **simplest**.", ""]
    for q, r in RUBRIC.items():
        L += [f"**{q.replace('_', ' ')}** ({r['direction']}):", "", "| level | descriptor |", "|---|---|"]
        L += [f"| {lv} | {t} |" for lv, t in sorted(r["levels"].items(), reverse=True)] + [""]
    L += ["## 2. Measurements (numbers only, from saved artifacts and the Phase 7A timing table)", ""]
    m = sizes.merge(comp[["key", "fit_time_s_median", "predict_time_s_median"]], on="key")
    m = m[["model", "artifact_bytes", "n_trees", "total_leaves", "max_tree_depth", "n_coefficients",
           "stored_training_matrix", "fit_time_s_median", "predict_time_s_median"]]
    L += [_md(m, fmt="{:.6g}"), "",
          "Further facts read from the artifacts: Decision Tree 23 split nodes using 16 of the 30 features; Logistic "
          "Regression 68 of 68 coefficients non-zero; k-NN 21 neighbours, Manhattan distance, distance weights; Gradient "
          "Boosting learning rate 0.1. k-NN thread-dependent ties: D-046.", "",
          "## 3. Reviewed scores (assistant proposal — PENDING STUDENT APPROVAL)", "",
          "| criterion | model | Phase 7A provisional | reviewed | changed |", "|---|---|---|---|---|"]
    L += [f"| {r.criterion} | {r.model} | {r.provisional_score_phase7a} | {r.reviewed_score} | "
          f"{'yes' if r.changed_by_review else 'no'} |" for r in qr.itertuples()]
    L += ["", "No score was changed. The same rubric level as in Phase 7A was found for every model. The three rubric "
          "wording issues below are reported as inconsistencies. Their alternative levels are evaluated in the "
          "sensitivity analysis (`qualitative_score_sensitivity.csv`); they are not applied to the scores.", "",
          "## 4. Per model", ""]
    for k in KEYS:
        L += [f"### {NAMES[k]}", ""]
        for r in qr[qr.key == k].itertuples():
            alt = ("none" if pd.isna(r.boundary_alternative_score) else f"{int(r.boundary_alternative_score)}")
            L += [f"**{r.criterion.replace('_', ' ')}: {r.reviewed_score}** (PENDING STUDENT APPROVAL)", "",
                  f"- Measured facts: {r.measured_facts}",
                  f"- Judgment (rubric level): {r.judgment}",
                  f"- Assumptions / uncertainty: {r.assumptions_uncertainty}",
                  f"- Neighbouring level a different reader could defend: {alt}. {r.boundary_alternative_reason}", ""]
    L += ["## 5. Inconsistencies found in the rubric wording (not changed; for the student to resolve)", ""]
    L += [f"{i}. {t}" for i, t in enumerate(R.RUBRIC_ISSUES, 1)]
    L += ["", "## 6. What remains subjective", "",
          "- The mapping of each model to a rubric level is a judgment. The measurements in section 2 do not determine it.",
          "- The rubric levels themselves (D-043) were proposed by the assistant in Phase 7A and are not approved.",
          "- Both qualitative criteria are scored on the same 1–5 scale and normalized identically. A one-level change "
          "moves a candidate's normalized value by 0.25. With the approved weights, that changes the composite score by "
          "0.0375 (interpretability) or 0.0125 (implementation complexity)."]
    (REV / "qualitative_scoring_justifications.md").write_text("\n".join(L) + "\n", encoding="utf-8")


def write_review(ctx):
    rr, cc, pm, pm_old, ws, ld, mf, qs, summ, fw, ex = (ctx[k] for k in (
        "rr", "cc", "pm", "pm_old", "ws", "ld", "mf", "qs", "summ", "fw", "examples"))
    top, second = rr.key.iloc[0], rr.key.iloc[1]
    ev = ctx["ev"].set_index("key")
    L = ["# Phase 7A — pre-test selection review", "",
         "Generated by `python -m src.run_phase7a_review` (D-047). Calculations and factual descriptions only. **The final "
         "model is NOT approved**: qualitative scores and the normalization/rule flag are pending. The test partition "
         "was not accessed.", "",
         "## 1. Approval status", "",
         "| item | value | status |", "|---|---|---|",
         "| criterion weights | performance 0.40, robustness 0.25, interpretability 0.15, training cost 0.05, inference cost "
         "0.10, implementation complexity 0.05 (sum 1.00) | **APPROVED** by the student (2026-12-05) |",
         "| performance sub-weights | CV Macro-F1 0.25, CV accuracy 0.25, validation Macro-F1 0.25, validation accuracy "
         "0.25; phishing recall 0 (supplementary, shown below) | documented (D-043), kept as instructed; approval flag not set |",
         "| normalization | min-max over the 5 candidates; log10 before min-max for times; qualitative (s − 1)/4 | "
         "documented (D-043), kept; approval flag not set |",
         "| robustness score | RS_macro_f1 = mean Macro-F1 change at 5/10/20 % missing cells (D-041) | documented, kept; "
         "approval flag not set |",
         "| tie-break | \\|Δscore\\| < 1e-9 → higher CV Macro-F1 → lower median inference time → candidate order | documented, "
         "kept; approval flag not set |",
         "| qualitative scores | see section 2 | **PENDING STUDENT APPROVAL** |",
         "| final model | — | **NOT SELECTED** (`pretest_selected_model` = null) |", "",
         "## 2. Qualitative scores (reviewed; PENDING STUDENT APPROVAL)", "",
         "| model | interpretability | implementation complexity |", "|---|---|---|"]
    qr = ctx["qr"]
    for k in KEYS:
        g = qr[qr.key == k].set_index("criterion")
        L.append(f"| {NAMES[k]} | {g.loc['interpretability', 'reviewed_score']} | "
                 f"{g.loc['implementation_complexity', 'reviewed_score']} |")
    L += ["", "No score changed in the review. Justifications, measured facts and the three rubric-wording issues are in "
          "`qualitative_scoring_justifications.md`.", "",
          "## 3. Revised ranking (approved weights, pending qualitative scores)", "",
          "Normalized values n (0–1):", "",
          _md(rr[["model"] + [f"n_{c}" for c in M.CRITERIA]].rename(columns=lambda c: c.removeprefix("n_")), fmt="{:.4f}"), "",
          "Weighted contributions w × n, composite score and rank:", "",
          _md(rr[["model"] + [f"contribution_{c}" for c in M.CRITERIA] + ["composite_score", "rank"]]
              .rename(columns=lambda c: c.removeprefix("contribution_")), fmt="{:.4f}"), "",
          f"**Highest-ranked candidate under the approved weights and the PENDING qualitative scores: {NAMES[top]} "
          f"({rr.composite_score.iloc[0]:.4f}).** Second: {NAMES[second]} ({rr.composite_score.iloc[1]:.4f}); gap "
          f"{rr.composite_score.iloc[0] - rr.composite_score.iloc[1]:.4f}. This is not a student-approved selection.", "",
          "Supplementary safety-relevant metric (validation phishing recall, sub-weight 0, not part of the score):", "",
          _md(pd.DataFrame({"model": [NAMES[k] for k in KEYS], "val_phishing_recall": ev.loc[KEYS, "val_phishing_recall"].to_numpy(),
                            "val_phishing_precision": ev.loc[KEYS, "val_phishing_precision"].to_numpy()}), fmt="{:.4f}"), "",
          "## 4. Worked calculation (independent recomputation from the raw evidence)", "",
          "Full arithmetic for the top two candidates is in `worked_example_calculations.md`. The first candidate:", "",
          "```", *ex[top], "```", "",
          "## 5. Comparison with the equal-weight ranking (Phase 7A provisional run, archived)", "",
          _md(rr[["model", "equal_weight_score", "equal_weight_rank", "composite_score", "rank", "score_change", "rank_change"]],
              fmt="{:.4f}"), "",
          "The evidence, normalization and qualitative scores are identical in both runs. Only the weights changed, so for every "
          "candidate m:", "",
          "    score_approved(m) − score_equal(m) = Σ_c (w_approved,c − 1/6) · n_(m,c)", "",
          "with Δw = performance +0.2333, robustness +0.0833, interpretability −0.0167, training cost −0.1167, inference cost "
          "−0.0667, implementation complexity −0.1167. Decomposition (Δ contribution per criterion):", ""]
    piv = cc.pivot(index="model", columns="criterion", values="delta_contribution")[M.CRITERIA].loc[[NAMES[k] for k in KEYS]]
    piv["total"] = piv.sum(axis=1)
    L += [_md(piv.reset_index(), fmt="{:+.4f}"), "",
          "Score differences between the leader and each other candidate, by criterion (w × Δn), approved weights:", "",
          _md(pm, fmt="{:+.4f}"), "", "Same differences under the equal weights (leader of the equal-weight run first):", "",
          _md(pm_old, fmt="{:+.4f}"), "",
          "## 6. Sensitivity analysis", "",
          "Three kinds of input are kept separate: (1) the approved baseline criterion weights; (2) the provisional (pending) "
          "qualitative ratings; (3) hypothetical scenarios. Scenarios never replace the approved weights. Every weight vector "
          "sums to 1 (checked).", "",
          "### 6.1 Rank-first shares per family", "",
          _md(summ[["family", "kind", "n_scenarios"] + [f"share_{k}" for k in KEYS]]
              .rename(columns={f"share_{k}": NAMES[k] for k in KEYS}), fmt="{:.4f}"), "",
          "### 6.2 Emphasis scenarios (one criterion or the cost group changed, others rescaled proportionally)", "",
          _md(ws[ws.family.isin(["approved baseline", "emphasis"])][["scenario", "top_model_name", "margin_top_over_second"]
              + [f"rank_{k}" for k in KEYS]].rename(columns={f"rank_{k}": NAMES[k] for k in KEYS}), fmt="{:.4f}"), "",
          "### 6.3 One-at-a-time grid from the D-044 framework (approved weights as base)", "",
          _md(fw["influence"], fmt="{:.4g}"), "",
          "### 6.4 Smallest weight change that lets another candidate reach the leader's score", "",
          "Linear programme: minimise Σ|w − w_approved| subject to Σw = 1, w ≥ 0, score(challenger) ≥ score(leader).", "",
          _md(mf, fmt="{:.4f}"), "",
          "### 6.5 Qualitative ratings (approved weights fixed)", "",
          f"- All {qs['n_combinations']:,} combinations of −1/0/+1 on the 10 scores: share ranked first = "
          + ", ".join(f"{NAMES[k]} {v:.4f}" for k, v in zip(qs['pm1_summary'].key, qs['pm1_summary'].share_ranked_first_all_pm1)) + ".",
          f"- Minimum number of one-level score changes that changes the top candidate: {qs['min_changes_to_flip']}. "
          "Distinct minimal combinations:", "", _md(qs["min_change_examples"]) if len(qs["min_change_examples"]) else "none", "",
          "- Share of combinations whose top candidate differs from the baseline, by number of changed scores:", "",
          _md(qs["pm1_by_n_changed"], fmt="{:.4f}"), "",
          "- Single-score ±1 changes and rubric boundary alternatives: `qualitative_score_sensitivity.csv`; top candidate in "
          "each: " + ", ".join(f"{fam}: " + ", ".join(f"{NAMES[k]} {n}" for k, n in g.top_model.value_counts().items())
                                for fam, g in qs["scenarios"].groupby("family")) + ".", "",
          "## 7. For the student's review (facts only)", "",
          f"- Proposed highest-ranked candidate (MCDA output, not approved): **{NAMES[top]}**.",
          f"- Most relevant alternative by score: **{NAMES[second]}** (rank 2; gap {rr.composite_score.iloc[0] - rr.composite_score.iloc[1]:.4f}; "
          f"smallest weight change to tie: L1 = {mf.min_L1_weight_change.iloc[0]:.4f}, challenger {mf.challenger.iloc[0]}).",
          "- The paired bootstrap in Q5(c) compares Gradient Boosting with Logistic Regression only; no interval exists for "
          f"{NAMES[top]} vs {NAMES[second]} (not computed in this review).",
          "- Other scenarios with a different top candidate are listed in 6.1–6.5 (e.g. ratio normalization, performance "
          "weight 0.20, interpretability weight 0.35).", "",
          "## 8. Remaining approvals before the one-time test evaluation", ""]
    L += [f"{i}. {t}" for i, t in enumerate(ctx["remaining"], 1)]
    L += ["", "## 9. Reproduction", "", "```", "python -m src.run_phase7a --stage selection", "python -m src.run_phase7a_review",
          "python -m pytest", "```", "", "Integrity checks of this run: `review_provenance.json`."]
    (REV / "final_pretest_selection_review.md").write_text("\n".join(L) + "\n", encoding="utf-8")


REMAINING = [
    "Approve (or change, then approve) the 10 qualitative scores, including how the 3 rubric-wording issues are resolved "
    "(`qualitative_scoring_justifications.md` §5) → `approval.qualitative_scores_approved = true`.",
    "Approve the kept rules: min-max normalization with log10 times, equal performance sub-weights (phishing recall 0, "
    "supplementary), RS_macro_f1 as the robustness input, and the tie-break → `approval.normalization_and_rule_approved = true`.",
    "Fill `approval.approved_by` and `approval.approved_date` in `model_selection/model_selection_config.json`.",
    "Re-run `python -m src.run_phase7a --stage selection`. With all flags set, the frozen manifest records the top-ranked "
    "candidate as `pretest_selected_model`. Check that this is the model you select, before any test access.",
    "Confirm the Phase 7A protocol records (open questions 22–26: D-039 – D-047), as far as not covered above.",
    "Authorize Phase 7B explicitly (one-time run: `python -m src.run_phase7b --confirm-one-time-test-evaluation`).",
]


def write_manifest(ctx, frozen, cfg):
    rr, summ, mf, qs = ctx["rr"], ctx["summ"], ctx["mf"], ctx["qs"]
    top, second = rr.key.iloc[0], rr.key.iloc[1]
    ev = ctx["ev"].set_index("key")
    man = {
        "manifest_type": "REVIEW DRAFT (pre-test selection review, D-047) - NOT the frozen manifest read by Phase 7B",
        "status": "NOT APPROVED FOR PHASE 7B - qualitative scores and normalization/rule approval pending; no model selected",
        "test_partition_accessed": False,
        "frozen_manifest": {"path": relpath(FROZEN), "sha256": sha256_file(FROZEN),
                            "sha256_file_matches": sha256_file(FROZEN) == (FROZEN.parent / "manifest_sha256.txt").read_text().strip(),
                            "status": frozen["status"], "approval_status": frozen.get("approval_status"),
                            "pretest_selected_model": frozen["pretest_selected_model"]},
        "candidates": [{k: c[k] for k in ("key", "name", "question", "config_id", "estimator", "artifact")} for c in frozen["candidates"]],
        "frozen_hyperparameters": {c["key"]: c["selected_params"] for c in frozen["candidates"]},
        "model_artifact_sha256": {c["key"]: c["artifact_sha256"] for c in frozen["candidates"]},
        "data_and_split_hashes": frozen["data_and_split_hashes"],
        "approved_fields": {
            "criterion_weights": {"values": R.APPROVED_WEIGHTS, "sum": sum(R.APPROVED_WEIGHTS.values()),
                                  "status": "APPROVED", **{k: cfg["criteria_weights_approval"][k] for k in
                                                           ("approved_by", "approved_date", "source", "decision_record")}}},
        "unapproved_fields": {
            "qualitative_scores": {"values": R.reviewed_scores(), "status": "PENDING STUDENT APPROVAL",
                                   "review": relpath(REV / "qualitative_scoring_justifications.md"),
                                   "rubric_wording_issues": R.RUBRIC_ISSUES},
            "performance_sub_weights": {"values": cfg["criteria"]["performance"]["sub_weights"],
                                        "status": "documented (D-043), kept as instructed; approval flag not set"},
            "normalization": {"method": cfg["normalization"],
                              "time_transform": {c: cfg["criteria"][c]["transform"] for c in R.COST_GROUP},
                              "status": "documented (D-043), kept; approval flag not set"},
            "robustness_score": {"metric": cfg["criteria"]["robustness"]["metric"], "protocol": ROB.PROTOCOL,
                                 "status": "documented (D-041), kept; approval flag not set"},
            "tie_breaking_rule": {"rule": cfg["tie_break"], "status": "documented (D-043), kept; approval flag not set"}},
        "supplementary_metric_not_weighted": {"val_phishing_recall": {k: _r(ev.loc[k, "val_phishing_recall"]) for k in KEYS},
                                              "sub_weight": cfg["criteria"]["performance"]["sub_weights"]["val_phishing_recall"]},
        "normalization_formulas": M.FORMULAS,
        "composite_score_table": [{"key": r.key, "model": r.model, "rank": int(r.rank), "composite_score": _r(r.composite_score),
                                   **{f"n_{c}": _r(getattr(r, f"n_{c}")) for c in M.CRITERIA},
                                   **{f"contribution_{c}": _r(getattr(r, f"contribution_{c}")) for c in M.CRITERIA}}
                                  for r in rr.itertuples()],
        "sensitivity_results": {
            "rank_first_shares": [{"family": r.family, "kind": r.kind, "n": int(r.n_scenarios),
                                   **{k: _r(getattr(r, f"share_{k}"), 4) for k in KEYS}} for r in summ.itertuples()],
            "min_weight_change_to_tie": [{"challenger": r.challenger, "min_L1": _r(r.min_L1_weight_change, 4)}
                                         for r in mf.itertuples()],
            "qualitative_min_one_level_changes_to_change_top": qs["min_changes_to_flip"]},
        "proposed_highest_ranked_candidate": {
            "key": top, "name": NAMES[top], "composite_score": _r(rr.composite_score.iloc[0]),
            "status": "PROPOSED - highest composite score under the approved weights and PENDING qualitative scores; "
                      "NOT student-approved"},
        "most_relevant_alternative": {"key": second, "name": NAMES[second], "composite_score": _r(rr.composite_score.iloc[1]),
                                      "basis": "rank 2 under the approved weights; smallest weight change to tie the leader"},
        "pretest_selected_model": None,
        "tie_breaking_rule": cfg["tie_break"],
        "remaining_approval_requirements": REMAINING,
        "phase7b_gate_check": ctx["gate"],
        "how_to_finalize": "Set the remaining approval flags and approved_by/approved_date in model_selection_config.json, "
                           "then run `python -m src.run_phase7a --stage selection`; the frozen manifest "
                           "(pretest_freeze/pretest_freeze_manifest.json) is then rewritten with pretest_selected_model.",
    }
    _json(REV / "updated_pretest_manifest.json", man)


# --------------------------------------------------------------------------- main
def run() -> dict:
    REV.mkdir(parents=True, exist_ok=True)
    FIG.mkdir(exist_ok=True)
    if not ARCH.exists():
        raise SystemExit(f"{ARCH} missing: the equal-weight run must be archived before the review")
    cfg = json.loads(CONFIG.read_text())
    arch_cfg = json.loads((ARCH / "model_selection" / "model_selection_config.json").read_text())
    ev = pd.read_csv(EVIDENCE)
    arch_ev = pd.read_csv(ARCH / "model_selection" / "model_selection_evidence.csv")
    st_cur = pd.read_csv(SCORES)
    arch_scores = pd.read_csv(ARCH / "model_selection" / "model_selection_scores.csv")
    frozen = json.loads(FROZEN.read_text())
    sizes = pd.read_csv(OUT / "model_selection" / "model_size_proxies.csv")
    comp = pd.read_csv(OUT / "validation_comparison" / "integrated_model_comparison.csv")
    w_old = {c: arch_cfg["criteria"][c]["weight"] for c in M.CRITERIA}

    am = json.loads((ARCH / "ARCHIVE_MANIFEST.json").read_text())["files_sha256"]
    arch_bad = [rel for rel, h in am.items() if sha256_file(ARCH / rel) != h]

    st_new = M.score_table(ev, cfg)
    st_old = M.score_table(ev, R.with_weights(cfg, w_old))
    problems, info = integrity_checks(cfg, arch_cfg, ev, arch_ev, frozen, st_new, st_cur, st_old, arch_scores)

    info["archive_files_checked"], info["archive_files_changed"] = len(am), arch_bad
    if arch_bad:
        problems.append(f"archived equal-weight files changed: {arch_bad}")
    ctx = {"ev": ev}
    qr = R.qualitative_review_table(arch_cfg, KEYS, NAMES, RUBRIC)
    ctx["qr"] = qr
    rr = R.revised_ranking(st_new, st_old, NAMES)
    cc = R.criterion_contributions(st_new, st_old, R.APPROVED_WEIGHTS, w_old, NAMES)
    ctx.update(rr=rr, cc=cc, pm=R.pairwise_margins(st_new, R.APPROVED_WEIGHTS, NAMES),
               pm_old=R.pairwise_margins(st_old, w_old, NAMES))
    ex = {}
    for k in rr.key.iloc[:2]:
        lines, total = R.worked_example(ev, cfg, k)
        ex[k] = lines
        if abs(total - st_new.set_index("key").loc[k, "score"]) > 1e-12:
            problems.append(f"worked example for {k} does not reproduce the score table")
    ctx["examples"] = ex
    ws = R.evaluate_weight_scenarios(ev, cfg, R.APPROVED_WEIGHTS, NAMES)
    ld = pd.concat([R.local_dirichlet(ev, cfg, R.APPROVED_WEIGHTS, kp) for kp in R.LOCAL_DIRICHLET_KAPPAS], ignore_index=True)
    mf = R.min_weight_change_to_flip(ev, cfg, R.APPROVED_WEIGHTS, NAMES)
    qs = R.qualitative_sensitivity(ev, cfg, NAMES)
    fw = {"scenarios": pd.read_csv(OUT / "sensitivity" / "sensitivity_analysis.csv"),
          "dirichlet": pd.read_csv(OUT / "sensitivity" / "sensitivity_dirichlet_summary.csv"),
          "influence": pd.read_csv(OUT / "sensitivity" / "sensitivity_influence.csv")}
    base_fw = fw["scenarios"][fw["scenarios"].scenario_family == "base"].iloc[0]
    if abs(sum(base_fw[f"w_{c}"] for c in M.CRITERIA) - 1) > 1e-9 or any(
            abs(base_fw[f"w_{c}"] - R.APPROVED_WEIGHTS[c]) > 1e-12 for c in M.CRITERIA):
        problems.append("framework sensitivity files were not produced with the approved weights (run --stage selection)")
    wsum = fw["scenarios"][[f"w_{c}" for c in M.CRITERIA]].sum(axis=1)
    if (abs(wsum - 1) > 1e-9).any() or (abs(ws.weights_sum - 1) > 1e-9).any():
        problems.append("a sensitivity weight vector does not sum to 1")
    base_top = rr.key.iloc[0]
    if base_fw.top_model != base_top or qs["base_top"] != base_top:
        problems.append("top candidate differs between the score table and the sensitivity baseline")
    summ, figrows = sensitivity_summary(ws, ld, fw, qs, base_top)
    ctx.update(ws=ws, ld=ld, mf=mf, qs=qs, fw=fw, summ=summ, remaining=REMAINING, gate=gate_check())
    if not ctx["gate"]["phase7b_refuses"]:
        problems.append("Phase 7B gate did not refuse")

    # ---- outputs
    _json(REV / "approved_weights.json", {
        "weights": R.APPROVED_WEIGHTS, "sum": sum(R.APPROVED_WEIGHTS.values()), "status": "APPROVED by the student",
        **{k: cfg["criteria_weights_approval"][k] for k in ("approved_by", "approved_date", "source", "decision_record")},
        "performance_sub_weights": cfg["criteria"]["performance"]["sub_weights"],
        "performance_sub_weights_status": "documented (D-043), kept as instructed; approval flag not set",
        "supplementary_metric": "val_phishing_recall shown, sub-weight 0 (unchanged)",
        "previous_provisional_weights": w_old,
        "not_approved": ["qualitative scores (PENDING STUDENT APPROVAL)", "normalization / sub-weights / tie-break flag",
                         "final model"]})
    _csv(qr, "qualitative_score_review.csv")
    _csv(rr, "revised_model_ranking.csv")
    _csv(cc, "criterion_contributions.csv")
    _csv(pd.concat([ctx["pm"].assign(weights="approved"), ctx["pm_old"].assign(weights="equal (provisional)")]),
         "pairwise_score_differences.csv")
    _csv(ws, "sensitivity_weight_scenarios.csv")
    _csv(ld, "local_dirichlet_summary.csv")
    _csv(mf, "min_weight_change_to_flip.csv")
    _csv(summ, "sensitivity_analysis_summary.csv")
    _csv(qs["scenarios"], "qualitative_score_sensitivity.csv")
    _csv(qs["pm1_summary"], "qualitative_pm1_summary.csv")
    _csv(qs["pm1_by_n_changed"], "qualitative_pm1_by_number_changed.csv")
    _csv(qs["min_change_examples"], "qualitative_min_changes_to_flip.csv")
    (REV / "worked_example_calculations.md").write_text(
        "# Worked calculations (approved weights; qualitative scores PENDING STUDENT APPROVAL)\n\nRecomputed from "
        "`model_selection/model_selection_evidence.csv` without `mcda.score_table`; each total equals the score table "
        "(|difference| <= 1e-12, checked).\n\n" + "\n\n".join("```\n" + "\n".join(v) + "\n```" for v in ex.values()) + "\n",
        encoding="utf-8")
    write_justifications(qr, sizes, comp)
    write_review(ctx)
    write_manifest(ctx, frozen, cfg)

    captions = []
    RF.rank_change(rr, FIG / "fig_review_rank_change", captions)
    RF.score_change_decomposition(cc, rr, FIG / "fig_review_score_change_decomposition", captions)
    sc = fw["scenarios"]
    rows = [ws[ws.family == "approved baseline"].assign(group="0", label="APPROVED WEIGHTS (baseline)")]
    rows.append(ws[ws.family == "emphasis"].assign(group="1", label=lambda d: d.scenario))
    for i, fam in enumerate(("leave_one_out", "normalization", "performance_definition"), 2):
        rows.append(sc[sc.scenario_family == fam].assign(group=str(i), label=lambda d: d.scenario))
    RF.scenario_ranks(pd.concat(rows, ignore_index=True), FIG / "fig_review_scenario_ranks", captions)
    RF.rank_first_shares(figrows.reset_index(drop=True), FIG / "fig_review_rank_first_shares", captions)
    _json(FIG / "figure_captions.json", captions)
    return {"problems": problems, "info": info, "top": base_top, "second": rr.key.iloc[1]}


def main(argv=None) -> int:
    if M.is_approved(json.loads(CONFIG.read_text())):
        print("REFUSED: the configuration is fully approved (D-048). The selection review is a pre-approval snapshot; its "
              "outputs are preserved unchanged and are not regenerated.", file=sys.stderr)
        return 2
    before = protected_hashes()
    with forbid_test_access():
        res = run()
    after = protected_hashes()
    changed = sorted(k for k in before if after.get(k) != before[k])
    if changed:
        res["problems"].append(f"protected Phase 1-6 / data files changed: {changed}")
    outputs = sorted(p for p in REV.rglob("*") if p.is_file() and p.suffix not in (".png", ".pdf")
                     and p.name not in ("review_provenance.json", "updated_pretest_manifest.json")
                     and ARCH not in p.parents)
    _json(REV / "review_provenance.json", {
        "generator": "python -m src.run_phase7a_review", "prompt": PROMPT, "decision_record": "D-047",
        "test_partition_accessed": False,
        "guard": "shared all-row loaders patched to raise during the run; no data rows are read at all",
        "inputs_sha256": {relpath(p): sha256_file(p) for p in (CONFIG, EVIDENCE, SCORES, FROZEN,
                                                               ARCH / "ARCHIVE_MANIFEST.json")},
        "checks": res["info"], "protected_files_changed": changed,
        "deterministic_outputs": {relpath(p): sha256_file(p) for p in outputs},
        "note": "figures (.png/.pdf) excluded from the hashes; updated_pretest_manifest.json is run-dependent (it "
                "stores the SHA-256 of the frozen manifest, which carries a generation timestamp) and is excluded; the "
                "archive folder is checked against ARCHIVE_MANIFEST.json",
        "problems": res["problems"]})
    if res["problems"]:
        print("REVIEW CHECKS FAILED:\n  " + "\n  ".join(res["problems"]), file=sys.stderr)
        return 1
    print(f"selection review done | highest-ranked (provisional qualitative scores, NOT approved): {NAMES[res['top']]} | "
          f"second: {NAMES[res['second']]} | test accessed: False")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
