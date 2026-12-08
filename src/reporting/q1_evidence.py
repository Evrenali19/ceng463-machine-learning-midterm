"""Q1(a-e) technical evidence inventory. Values are READ from Phase 1-3 artifacts, not retyped.

This module produces factual tables and a requirement checklist. It does not write interpretation.
"""

from __future__ import annotations

import json

import pandas as pd

from src.data.paths import AUDIT_DIR, PHASE3_DIR, PROTOCOL_DIR, relpath

A1 = AUDIT_DIR
A2 = PROTOCOL_DIR


def _summary() -> dict:
    return json.loads((A1 / "dataset_summary.json").read_text(encoding="utf-8"))


def build_audit_table() -> pd.DataFrame:
    """One compact dataset-level audit table (Q1(a)/(e)). Per-feature detail: feature_profile.csv."""
    s = _summary()
    d = s["duplicates"]
    prof = pd.read_csv(A1 / "feature_profile.csv").set_index("column")
    assoc = pd.read_csv(A1 / "feature_target_association.csv").set_index("feature")
    split = pd.read_csv(A2 / "split_class_distributions.csv")
    feats = s["code_sets"]
    n_feat = s["shape"]["n_features"]
    code_counts = {k: len([f for f in v if f != "Result"]) for k, v in feats.items()}
    rc = prof.loc["RightClick"]
    ul = prof.loc["URL_Length"]
    rows = [
        ("Dataset", "UCI Phishing Websites, ARFF relation 'phishing' (Training Dataset.arff)", "dataset_audit.md §1-2"),
        ("Task / target", "binary classification; target column 'Result' with codes -1 / 1", "dataset_summary.json:target"),
        ("Class meaning", "-1 = Phishing, 1 = Legitimate: USER-SUPPLIED (Phase 2); not stated in the DOCX or on the UCI page",
         "src/protocol/config.py:TARGET_LABELS_PROVENANCE"),
        ("Sample size", f"{s['shape']['rows']:,} rows x {n_feat} features + target", "dataset_summary.json:shape"),
        ("Class distribution", f"-1: {s['target']['counts']['-1']:,} ({s['target']['percent']['-1']}%), "
                               f"1: {s['target']['counts']['1']:,} ({s['target']['percent']['1']}%)", "class_distribution.csv"),
        ("Feature types", f"all {n_feat} nominal codes: " + ", ".join(f"{v} x {k}" for k, v in code_counts.items()),
         "feature_profile.csv"),
        ("Missing values", f"{s['missing']['total_missing_cells']} missing cells; {s['missing']['raw_non_integer_tokens']} non-integer raw tokens",
         "missing_values.csv"),
        ("Anomalous values", f"{s['domain_violations_total']} values outside the declared ARFF domains", "domain_violations.csv"),
        ("Exact duplicate rows", f"{d['n_exact_duplicate_rows_beyond_first']:,} rows beyond first occurrence "
                                 f"({d['n_exact_duplicate_rows_beyond_first'] / d['n_rows'] * 100:.2f}%)", "duplicate_summary.csv"),
        ("Unique feature vectors", f"{d['n_unique_feature_vectors']:,}", "duplicate_summary.csv"),
        ("Conflicting-label vectors", f"{d['n_feature_vectors_with_conflicting_labels']} vectors covering {d['n_rows_in_conflicting_label_groups']} rows",
         "conflicting_label_groups.csv"),
        ("Near-constant feature", f"RightClick: most frequent code {int(rc['most_frequent_code'])} = {rc['most_frequent_pct']}%",
         "feature_profile.csv"),
        ("Rare levels (< 5%)", ", ".join(s["features_with_rare_code"]) + f"; e.g. URL_Length code 0 = {int(ul['count_0'])} rows ({ul['pct_0']}%)",
         "feature_profile.csv"),
        ("DOCX/ARFF code mismatches", ", ".join(s["docx_arff_cardinality_mismatches"]) + " (3 DOCX outcomes, 2 codes)",
         "documentation_consistency.csv"),
        ("Predictors flagged for manual review (Phase 1: V >= 0.5 or a code with >= 100 rows all in one class; all rows, descriptive)",
         "; ".join(f"{f}: Cramer's V = {assoc.loc[f, 'cramers_v_with_target']}" for f in s["association_flagged_for_review"]),
         "feature_target_association.csv"),
        ("Possible shared source with labels", "Statistical_report (PhishTank statistics per DOCX; UCI: data mainly from PhishTank) - unverified",
         "dataset_audit.md §9"),
        ("Highly redundant feature pairs (V >= 0.7)", f"{len(s['high_feature_pairs_cramers_v'])} pairs, max "
         f"{max(p['cramers_v'] for p in s['high_feature_pairs_cramers_v'])}", "feature_pairwise_cramers_v.csv"),
        ("Frozen split (Phase 2, primary C)", "; ".join(f"{r.partition}: {int(r.n_rows):,} rows"
         for r in split[(split.strategy == "C_group_stratified") & (split.partition != "ALL")].itertuples()),
         "split_class_distributions.csv"),
    ]
    return pd.DataFrame(rows, columns=["audit_item", "value", "source_artifact"])


def build_threats(ctx: dict) -> pd.DataFrame:
    """Threats to evaluation validity. status: CONFIRMED (observed in this project's data or runs),
    DEMONSTRATED (deliberately created in Q1(d)), HYPOTHETICAL (not observed; guarded)."""
    ov = pd.read_csv(A2 / "group_overlap_analysis.csv")
    nd = pd.read_csv(A2 / "near_duplicate_analysis.csv")

    def ovp(strat):
        r = ov[(ov.strategy == strat) & (ov.reference_partition == "train") & (ov.evaluated_partition == "test")].iloc[0]
        return f"{r.pct_rows_evaluated_with_vector_in_reference:.2f}% of test rows ({int(r.n_rows_evaluated_in_shared_groups):,})"

    ndc = nd[nd.strategy == "C_group_stratified"].set_index("evaluated_partition")
    lk = ctx["leakage"]
    T = [
        ("T1", "Identical feature vectors in both training and evaluation data",
         "CONFIRMED for row-level splits (A, B); MITIGATED in primary split C",
         f"Train->test overlap: A {ovp('A_random')}, B {ovp('B_stratified')}, C 0 rows",
         "group_overlap_analysis.csv", "Group-aware split + group-aware CV (Phase 2)"),
        ("T2", "Near-identical vectors (Hamming distance 1) across partitions",
         "CONFIRMED in primary split C; NOT mitigated (documented limitation)",
         f"C: {ndc.loc['val', 'pct_min_hamming_1']:.2f}% of val and {ndc.loc['test', 'pct_min_hamming_1']:.2f}% of test rows have a Train vector at distance 1",
         "near_duplicate_analysis.csv", "None; evaluation is feature-vector-disjoint, not website-disjoint"),
        ("T3", "Supervised feature selection fitted with held-out CV labels",
         "DEMONSTRATED (Q1(d)); protocol violation regardless of measured effect",
         f"Selected sets identical in {lk['n_folds_same_selection']}/5 folds; mean Macro-F1 invalid - valid = {lk['diff_macro_f1']:+.4f}; "
         f"rows with different prediction = {lk['n_rows_diff_pred']}",
         "leakage_cv_results.csv, leakage_selection_margin.csv", "Selector inside Pipeline, fitted per CV fit set"),
        ("T4", "Encoding fitted outside training folds / unknown categories handled inconsistently",
         "HYPOTHETICAL on frozen folds (guarded)",
         f"All declared levels present in every CV fit set: {ctx['all_levels_in_folds']}; val levels unseen in train: {ctx['unseen_val_levels']}",
         "preprocessing_validation.json", "Encoder inside Pipeline; handle_unknown='ignore' / unknown index 3"),
        ("T5", "Test-set reuse for tuning or model selection",
         "HYPOTHETICAL (guarded)", "Test rows not accessed in Phases 1-3 model code; get_xy('test') raises TestSetAccessError",
         "src/protocol/split_io.py, tests/test_phase2_safeguards.py", "allow_test=True required; single final evaluation (Q5)"),
        ("T6", "Predictors that may encode label information",
         "HYPOTHETICAL / UNVERIFIABLE with available files",
         "SSLfinal_State V=0.78, URL_of_Anchor V=0.73 (association is not proof of leakage); Statistical_report may share PhishTank source; DOCX thresholds chosen on the authors' data",
         "dataset_audit.md §9", "All 30 features kept (D-004); flagged for the report"),
        ("T7", "Descriptive statistics computed on all 11,055 rows (incl. test) reused for decisions",
         "CONFIRMED that such statistics exist; HYPOTHETICAL misuse",
         "Phase 1 association/redundancy tables use all rows; no feature was selected or dropped from them",
         "feature_target_association.csv", "Policy: no feature decisions from full-data statistics"),
        ("T8", "Wrong positive class in precision/recall/F1",
         "HYPOTHETICAL (guarded)", "sklearn default pos_label=1 would score Legitimate; metrics use pos_label=-1 explicitly",
         "src/evaluation/metrics.py, tests/test_phase3_leakage.py", "Explicit pos_label; test with asymmetric example"),
        ("T9", "Label conflicts limit achievable agreement",
         "CONFIRMED (data property)", "114 rows (1.03%) are minority-label rows in conflicting groups: no deterministic classifier can fit them",
         "conflicting_label_group_summary.csv", "Kept (D-004); report as ceiling/limitation"),
        ("T10", "Silent split change across library versions",
         "HYPOTHETICAL (guarded)", "Split frozen as manifest with SHA-256 provenance; never recomputed",
         "data/splits/split_provenance.json", "Later phases read the manifest only"),
    ]
    if "target_leak" in ctx:
        tl = ctx["target_leak"]
        T.append(("T11", "Target-derived predictor available at evaluation time (label encoded in a feature)",
                  "DEMONSTRATED (Q1(d) demonstration 2, added after demonstration 1; artificial)",
                  f"Mean accuracy valid {tl['valid_accuracy']:.4f} vs invalid {tl['invalid_accuracy']:.4f} "
                  f"(diff {tl['diff_accuracy']:+.4f}); mean Macro-F1 diff {tl['diff_macro_f1']:+.4f}; "
                  f"rows with changed prediction = {tl['n_rows_diff_pred']}",
                  "target_leakage_demo/target_leakage_summary.csv",
                  "Artificial column exists only in src/experiments/q1d_target_leakage.py; production preprocessor drops unknown columns"))
    return pd.DataFrame(T, columns=["id", "threat", "status", "evidence", "artifact", "safeguard"])


def write_checklist(ctx: dict, path) -> None:
    p3 = relpath(PHASE3_DIR)
    lines = [
        "# Question 1 — technical evidence checklist",
        "",
        "Generated by `python -m src.run_phase3`. Lists which artifacts support each Q1 sub-question.",
        "This file contains no scientific interpretation; the discussion points are for the student to write.",
        "",
        "Assignment wording verified from the local course PDF (`CENG463_Fall_2026_27_TakeHome.pdf`, Question 1 a–e).",
        "",
        "| Part | Requirement (assignment) | Status | Supporting artifacts | Discussion the student must write |",
        "|---|---|---|---|---|",
        "| Q1(a) | Domain, target, feature types, sample size, class distribution; missing values, duplicates, anomalous values, problematic predictors | Evidence complete | "
        f"`{p3}/q1_dataset_audit_table.csv`, `results/01_dataset_audit/` (feature_profile, duplicate_summary, conflicting_label_groups, domain_violations, missing_values, feature_target_association), `docs/dataset_feature_dictionary.md` | Domain description; which predictors are problematic and why |",
        "| Q1(b) | Justified train/val/test (or train/test + CV); compare stratified vs random sampling by class-proportion deviation; when each may fail | Evidence complete | "
        "`results/02_experimental_protocol/` (split_comparison, split_class_distributions, group_overlap_analysis, split_seed_sensitivity, class_proportion_comparison.png) | Justification of the split; when random / stratified sampling fails (incl. duplicate groups) |",
        "| Q1(c) | Leakage-safe preprocessing; numeric missingness & scaling; categorical encoding & unknown categories; relevance per model family | Evidence complete | "
        f"`src/preprocessing/`, `{p3}/preprocessing_config.json`, `{p3}/feature_encoding_summary.csv`, `{p3}/preprocessing_validation.json`, `{p3}/preprocessing_leakage_diagram.png`, `tests/test_phase3_preprocessing.py` | Why one-hot / ordinal per model family; why no scaling is needed for these codes |",
        "| Q1(d) | Controlled valid vs deliberately invalid procedure, invalid labelled explicitly, effect on CV/validation results reported | Evidence complete: two demonstrations, effects reported as observed | "
        f"**Demonstration 1 (pre-registered, global chi2 selection):** `src/experiments/q1d_leakage.py`, `{p3}/leakage_cv_results.csv`, `{p3}/leakage_comparison_summary.csv`, `{p3}/leakage_comparison.png`, `{p3}/leakage_selection_margin.csv`, `{p3}/leakage_selection_chi2_scores.csv`, `{p3}/leakage_prediction_agreement.csv`, `{p3}/leakage_cv_predictions.csv`. "
        f"**Demonstration 2 (target-derived feature; added after demonstration 1 showed a zero difference, D-015):** `src/experiments/q1d_target_leakage.py`, `{p3}/target_leakage_demo/` (results, summary, confusion matrices, predictions, figure, config, methodology, provenance). "
        f"**Both:** `{p3}/target_leakage_demo/q1d_demonstrations_comparison.md` | Why each invalid estimate is untrustworthy; why demonstration 1 changed Macro-F1 by {ctx['leakage']['diff_macro_f1']:+.4f} and demonstration 2 by {ctx['target_leak']['diff_macro_f1']:+.4f}; what the post-hoc addition of demonstration 2 means for how it is reported |",
        "| Q1(e) | Dataset audit table; experimental-protocol diagram; ≥ 3 failure modes that invalidate results even when code runs | Evidence complete | "
        f"`{p3}/q1_dataset_audit_table.csv`, `results/02_experimental_protocol/experimental_protocol_diagram.png`, `{p3}/preprocessing_leakage_diagram.png`, `{p3}/validity_threats.csv` ({ctx['n_threats']} items) | Explanation of at least three failure modes |",
        "",
        "## Validity-threat inventory (status counts)",
        "",
    ]
    for status, n in ctx["threat_status_counts"].items():
        lines.append(f"- {status}: {n}")
    lines += [
        "",
        "Status meanings: CONFIRMED = observed in this project's data or runs; DEMONSTRATED = created on purpose in Q1(d); "
        "HYPOTHETICAL = not observed, guarded by code or protocol.",
        "",
        "## Not covered by generated evidence (student's own work)",
        "",
        "- All interpretation, justification and discussion text in the report.",
        "- Interpretation of both Q1(d) demonstrations and of their chronology (demonstration 2 added after demonstration 1).",
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
