"""Phase 2: build feature-vector groups, compare split strategies, freeze the primary split.

    python -m src.protocol.run_phase2

Outputs
  data/splits/                       frozen manifest, strategy assignments, config, provenance
  results/02_experimental_protocol/  descriptive tables, figures, experimental_protocol.md

Nothing here trains a model, fits a preprocessing step, or computes predictive metrics.
"""

from __future__ import annotations

import json
import platform
import sys
from datetime import datetime, timezone
from importlib import metadata

import numpy as np
import pandas as pd

from src.data.feature_metadata import FEATURE_NAMES
from src.data.load_arff import load_processed_csv, sha256_file
from src.data.paths import (
    PRIMARY_SPLIT_MANIFEST,
    PROCESSED_CSV,
    PROTOCOL_DIR,
    PROVENANCE_JSON,
    SPLIT_CONFIG_JSON,
    SPLIT_PROVENANCE_JSON,
    SPLITS_DIR,
    STRATEGY_ASSIGNMENTS_CSV,
    TARGET_COLUMN,
    relpath,
)
from src.protocol import config as C
from src.protocol.figures import plot_class_proportions, plot_protocol_diagram, plot_split_comparison
from src.protocol.groups import compute_groups, group_table
from src.protocol.splitting import (
    class_distribution,
    cv_fold_assignment,
    overlap_analysis,
    partition_duplicate_stats,
    run_strategy,
    summarize_strategy,
)


# --------------------------------------------------------------------------- #
def build_primary_manifest(df: pd.DataFrame) -> pd.DataFrame:
    """Deterministic primary split + CV folds. Pure function of the CSV and config."""
    y = df[TARGET_COLUMN].to_numpy()
    g = compute_groups(df)
    part = run_strategy(C.PRIMARY_STRATEGY, y, g["group_index"].to_numpy(), C.RANDOM_STATE)
    m = g.copy()
    m["partition"] = part
    train = m["partition"] == "train"
    fold = cv_fold_assignment(y[train.to_numpy()], m.loc[train, "group_index"].to_numpy(), C.RANDOM_STATE)
    m["cv_fold"] = pd.array([pd.NA] * len(m), dtype="Int64")
    m.loc[train, "cv_fold"] = fold
    return m


def build_strategy_assignments(df: pd.DataFrame, seed: int = C.RANDOM_STATE) -> pd.DataFrame:
    y = df[TARGET_COLUMN].to_numpy()
    g = compute_groups(df)
    out = pd.DataFrame({"row_id": g["row_id"], "group_index": g["group_index"]})
    for name in C.STRATEGIES:
        out[name] = run_strategy(name, y, g["group_index"].to_numpy(), seed)
    return out


def group_statistics(df: pd.DataFrame, groups: pd.DataFrame, gtab: pd.DataFrame):
    n = len(df)
    conf = gtab[gtab.is_conflicting]
    exact_dup = int(df.duplicated().sum())
    fv_dup = int(df[FEATURE_NAMES].duplicated().sum())
    metrics = [
        ("n_rows", n, "", "All original rows (all kept)."),
        ("n_feature_vector_groups", len(gtab), "", "Distinct 30-feature vectors (target ignored)."),
        ("n_singleton_groups", int((gtab.n_rows == 1).sum()), "", "Groups with exactly one row."),
        ("n_repeated_groups", int(gtab.is_repeated.sum()), "", "Groups with two or more rows."),
        ("n_rows_in_repeated_groups", int(gtab.loc[gtab.is_repeated, "n_rows"].sum()),
         round(100 * gtab.loc[gtab.is_repeated, "n_rows"].sum() / n, 4), "Rows affected by feature-vector duplication."),
        ("max_group_size", int(gtab.n_rows.max()), "", "Largest group."),
        ("mean_group_size", round(float(gtab.n_rows.mean()), 4), "", "Rows per group."),
        ("median_group_size", float(gtab.n_rows.median()), "", "Rows per group."),
        ("n_exact_duplicate_rows_beyond_first", exact_dup, round(100 * exact_dup / n, 4),
         "Rows identical to an earlier row in all 31 columns (features AND target)."),
        ("n_feature_vector_duplicate_rows_beyond_first", fv_dup, round(100 * fv_dup / n, 4),
         "Rows whose 30-feature vector equals an earlier row's (any target)."),
        ("difference_fv_minus_exact", fv_dup - exact_dup, "",
         "Rows repeating a feature vector but with the other label as its first occurrence."),
        ("n_conflicting_groups", len(conf), round(100 * len(conf) / len(gtab), 4),
         "Groups containing both Result = -1 and Result = 1 (pct = of groups)."),
        ("n_rows_in_conflicting_groups", int(conf.n_rows.sum()), round(100 * conf.n_rows.sum() / n, 4),
         "Rows affected by label conflicts."),
        ("n_result_-1_rows_in_conflicting_groups", int(conf.n_result_minus1.sum()), "", "Class composition."),
        ("n_result_1_rows_in_conflicting_groups", int(conf.n_result_1.sum()), "", "Class composition."),
        ("n_conflicting_groups_majority_-1", int((conf.n_result_minus1 > conf.n_result_1).sum()), "", ""),
        ("n_conflicting_groups_majority_1", int((conf.n_result_1 > conf.n_result_minus1).sum()), "", ""),
        ("n_conflicting_groups_tied", int((conf.n_result_1 == conf.n_result_minus1).sum()), "", ""),
        ("n_minority_label_rows_in_conflicting_groups", int(conf.n_minority_label_rows.sum()),
         round(100 * conf.n_minority_label_rows.sum() / n, 4),
         "Lower bound on rows that ANY deterministic function of the 30 features labels differently from Result."),
    ]
    # dtype=object keeps ints as ints (no float coercion) in CSV and Markdown
    summary = pd.DataFrame(metrics, columns=["metric", "value", "pct", "description"], dtype=object)
    sizes = gtab.groupby("n_rows").agg(n_groups=("group_index", "size"),
                                       n_conflicting_groups=("is_conflicting", "sum")).reset_index()
    sizes = sizes.rename(columns={"n_rows": "group_size"})
    sizes["n_rows"] = sizes["group_size"] * sizes["n_groups"]
    sizes["pct_rows"] = (100 * sizes["n_rows"] / n).round(4)
    sizes["cumulative_pct_rows"] = (100 * sizes["n_rows"].cumsum() / n).round(4)
    return summary, sizes


def near_duplicate_analysis(df: pd.DataFrame, assign: pd.DataFrame) -> pd.DataFrame:
    """Min Hamming distance from each val/test row's vector to any Train vector (descriptive)."""
    Xv = df[FEATURE_NAMES].to_numpy(dtype=np.int8)
    rows = []
    for strat in C.STRATEGIES:
        part = assign[strat].to_numpy()
        train_u = np.unique(Xv[part == "train"], axis=0)
        for p in ("val", "test"):
            Xp = Xv[part == p]
            uniq, inv = np.unique(Xp, axis=0, return_inverse=True)
            dmin = np.empty(len(uniq), dtype=int)
            for s in range(0, len(uniq), 256):
                chunk = uniq[s:s + 256]
                dmin[s:s + 256] = (chunk[:, None, :] != train_u[None, :, :]).sum(axis=2).min(axis=1)
            d = dmin[inv.ravel()]
            rec = {"strategy": strat, "evaluated_partition": p, "n_rows": len(d)}
            for k, lab in ((0, "0"), (1, "1"), (2, "2"), (3, "3")):
                rec[f"n_min_hamming_{lab}"] = int((d == k).sum())
            rec["n_min_hamming_ge4"] = int((d >= 4).sum())
            for lab in ("0", "1", "2", "3", "ge4"):
                rec[f"pct_min_hamming_{lab}"] = round(100 * rec[f"n_min_hamming_{lab}"] / len(d), 4)
            rows.append(rec)
    return pd.DataFrame(rows)


def seed_sensitivity(df: pd.DataFrame) -> pd.DataFrame:
    y = df[TARGET_COLUMN].to_numpy()
    g = compute_groups(df)["group_index"].to_numpy()
    rows = []
    for seed in C.SENSITIVITY_SEEDS:
        for strat in C.STRATEGIES:
            part = run_strategy(strat, y, g, seed)
            cls = class_distribution(y, part, strat)
            ov = overlap_analysis(part, g, y, strat)
            s = summarize_strategy(strat, part, g, y, cls, ov)
            rows.append({"seed": seed, **{k: s[k] for k in (
                "strategy", "pct_train", "pct_val", "pct_test", "max_abs_class_dev_pct_points",
                "pct_test_rows_vector_in_train", "n_groups_spanning_partitions")}})
    return pd.DataFrame(rows)


def cv_summary(df: pd.DataFrame, manifest: pd.DataFrame) -> pd.DataFrame:
    train = manifest["partition"] == "train"
    y = df.loc[train.to_numpy(), TARGET_COLUMN].to_numpy()
    fold = manifest.loc[train, "cv_fold"].to_numpy(dtype=int)
    g = manifest.loc[train, "group_index"].to_numpy()
    conf = manifest.loc[train, "group_is_conflicting"].to_numpy()
    p_train = (y == 1).mean()
    rows = []
    for k in range(C.CV_N_SPLITS):
        held, fit = fold == k, fold != k
        shared = set(g[held]) & set(g[fit])
        rows.append({
            "fold": k,
            "n_heldout_rows": int(held.sum()), "n_fit_rows": int(fit.sum()),
            "pct_of_train_partition": round(100 * held.mean(), 4),
            "n_heldout_groups": int(len(set(g[held]))),
            "n_heldout_result_-1": int((y[held] == -1).sum()), "n_heldout_result_1": int((y[held] == 1).sum()),
            "pct_heldout_result_1": round(100 * (y[held] == 1).mean(), 4),
            "pct_fit_result_1": round(100 * (y[fit] == 1).mean(), 4),
            "abs_dev_pct_points_heldout_vs_train_partition": round(100 * abs((y[held] == 1).mean() - p_train), 4),
            "n_conflicting_groups_heldout": int(len(set(g[held & conf]))),
            "n_groups_shared_fit_heldout": len(shared),
        })
    return pd.DataFrame(rows)


def conflicting_group_table(gtab: pd.DataFrame, manifest: pd.DataFrame) -> pd.DataFrame:
    conf = gtab[gtab.is_conflicting].copy()
    per_group = manifest.groupby("group_index").agg(
        partition=("partition", lambda s: "|".join(sorted(set(s)))),
        cv_fold=("cv_fold", lambda s: "|".join(sorted({str(v) for v in s.dropna()})) or ""),
    )
    conf = conf.join(per_group, on="group_index")
    conf["pct_result_-1"] = (100 * conf.n_result_minus1 / conf.n_rows).round(2)
    conf["majority_label"] = np.where(conf.n_result_minus1 > conf.n_result_1, "-1",
                                      np.where(conf.n_result_1 > conf.n_result_minus1, "1", "tie"))
    cols = ["group_id", "group_index", "first_row_id", "n_rows", "n_result_minus1", "n_result_1",
            "pct_result_-1", "majority_label", "n_minority_label_rows", "partition", "cv_fold"]
    return conf[cols].rename(columns={"n_result_minus1": "n_result_-1"}).sort_values(
        ["n_rows", "first_row_id"], ascending=[False, True])


# --------------------------------------------------------------------------- #
def _md_table(df: pd.DataFrame) -> str:
    cols = list(df.columns)
    out = ["| " + " | ".join(map(str, cols)) + " |", "|" + "---|" * len(cols)]
    for row in df.astype(object).itertuples(index=False):
        out.append("| " + " | ".join("" if (not isinstance(v, str) and pd.isna(v)) else str(v)
                                     for v in row) + " |")
    return "\n".join(out)


def write_protocol_md(ctx: dict, path) -> None:
    gs, sizes, comp, cls, ov, pdup, cvs, nd, sens, conf_tab, man = (
        ctx[k] for k in ("group_summary", "group_sizes", "comparison", "class_dist", "overlap",
                         "partition_dup", "cv", "near_dup", "sensitivity", "conflict_table", "manifest"))
    g = dict(zip(gs.metric, gs.value))
    L: list[str] = []
    add = L.append
    add("# Phase 2 — Experimental protocol, duplicate-aware splitting and validation design")
    add("")
    add(f"Auto-generated by `python -m src.protocol.run_phase2` on {ctx['generated_utc']}. **Do not edit by hand.** "
        "All numbers are computed from `data/processed/phishing_websites.csv`. No model was trained, no "
        "preprocessing was fitted and no predictive metric was computed.")
    add("")
    add("## 1. Fixed decisions (student) and target semantics")
    add("")
    add("- All 11,055 rows are kept. Duplicates are not deleted, conflicting labels are not resolved, "
        "no feature is dropped, and feature and target values are unchanged.")
    add("- Groups = identical 30-feature vectors (the target is not used). All rows of a group stay in one "
        "partition and one CV fold, even when their labels disagree.")
    add("- This is **feature-vector-disjoint** evaluation. It is **not** website-identity-disjoint: identical "
        "vectors need not be the same website, and different vectors may come from the same website.")
    add(f"- Target mapping used from Phase 2 on: `Result = -1` -> **{C.TARGET_LABELS[-1]}**, "
        f"`Result = 1` -> **{C.TARGET_LABELS[1]}**.")
    add(f"  - Provenance: {C.TARGET_LABELS_PROVENANCE}")
    add("")
    add("## 2. Feature-vector groups")
    add("")
    add(_md_table(gs))
    add("")
    add("Group-size distribution (`duplicate_group_summary.csv` has the metrics above; the size table is "
        "`group_size_distribution.csv`):")
    add("")
    add(_md_table(sizes))
    add("")
    add(f"- Exact-row duplicates (features **and** target identical): {g['n_exact_duplicate_rows_beyond_first']:,} rows "
        f"beyond the first occurrence. Feature-vector duplicates (any target): "
        f"{g['n_feature_vector_duplicate_rows_beyond_first']:,}. The difference "
        f"({g['difference_fv_minus_exact']}) equals the number of conflicting groups. Each conflicting group "
        "contains exactly two distinct rows (one per label), possibly repeated.")
    add("- These records are not assumed to be errors. The data contain no website identifier, so the cause "
        "of duplication cannot be determined.")
    add("- Per-group detail of the conflicting groups, incl. assigned partition and CV fold: "
        "`conflicting_label_group_summary.csv`.")
    add("")
    add("## 3. Split strategies compared (random_state = 42, requested 70/15/15)")
    add("")
    for k, v in C.STRATEGIES.items():
        add(f"- **{k}**: {v}")
    add("")
    add("Strategy A vs B answers the Question 1 comparison of random vs stratified sampling. Strategy D is a "
        "reference that shows group-aware splitting *without* stratification. It is not used further.")
    add("")
    add(_md_table(comp))
    add("")
    add("### 3.1 Class distributions (`split_class_distributions.csv`)")
    add("")
    add(_md_table(cls[["strategy", "partition", "n_rows", "pct_of_dataset", "n_result_-1", "n_result_1",
                       "pct_result_-1", "pct_result_1", "abs_dev_pct_points_result_1"]]))
    add("")
    add("Deviation = |partition share - full-dataset share| in percentage points. It is the same for both "
        "classes (binary target).")
    add("")
    add("### 3.2 Cross-partition overlap (`group_overlap_analysis.csv`)")
    add("")
    add(_md_table(ov))
    add("")
    add("- `exact_row_match`: the same feature vector **with the same label** is present in the reference partition.")
    add("- `label_conflict_only`: the feature vector is present in the reference partition **only with the other label**.")
    add("- Row `ANY/ANY`: groups present in more than one partition, and all rows of those groups.")
    add("")
    add("### 3.3 Within-partition duplicates and conflicts (`partition_duplicate_statistics.csv`)")
    add("")
    add(_md_table(pdup))
    add("")
    add("### 3.4 Near-duplicate exposure (`near_duplicate_analysis.csv`)")
    add("")
    add("Minimum Hamming distance (number of differing features out of 30) between each validation/test "
        "row's vector and the nearest Train vector. Distance 0 = identical vector in Train.")
    add("")
    add(_md_table(nd))
    add("")
    add("- Group-aware splitting removes distance-0 overlap only. Rows whose vector differs from a Train vector "
        "in a single feature remain. Zero group overlap therefore does not mean the evaluation partitions are "
        "'unseen' in a broader sense.")
    add("")
    add("### 3.5 Seed sensitivity (`split_seed_sensitivity.csv`, seeds 0-49)")
    add("")
    agg = sens.groupby("strategy").agg(
        max_class_dev_median=("max_abs_class_dev_pct_points", "median"),
        max_class_dev_max=("max_abs_class_dev_pct_points", "max"),
        pct_test_min=("pct_test", "min"), pct_test_max=("pct_test", "max"),
        pct_test_rows_vector_in_train_min=("pct_test_rows_vector_in_train", "min"),
        pct_test_rows_vector_in_train_max=("pct_test_rows_vector_in_train", "max"),
    ).round(4).reset_index()
    add(_md_table(agg))
    add("")
    s42 = sens[(sens.seed == C.RANDOM_STATE) & (sens.strategy == C.PRIMARY_STRATEGY)]["max_abs_class_dev_pct_points"].iloc[0]
    rank = (sens[sens.strategy == C.PRIMARY_STRATEGY]["max_abs_class_dev_pct_points"] < s42).mean()
    add(f"- The seed was fixed to {C.RANDOM_STATE} before these results were seen and was **not** tuned. For the "
        f"primary strategy, seed {C.RANDOM_STATE} has max class deviation {s42} pp. {100 * rank:.0f}% of the "
        "50 seeds give a smaller value.")
    add("")
    add("## 4. Primary split (frozen)")
    add("")
    prim = cls[cls.strategy == C.PRIMARY_STRATEGY]
    pd_prim = pdup[pdup.strategy == C.PRIMARY_STRATEGY]
    t = prim.merge(pd_prim[["partition", "n_groups", "n_repeated_groups_within", "n_conflicting_groups_within",
                            "n_rows_in_conflicting_groups_within"]], on="partition")
    add(_md_table(t[["partition", "n_rows", "pct_of_dataset", "n_result_-1", "n_result_1", "pct_result_-1",
                     "abs_dev_pct_points_result_1", "n_groups", "n_repeated_groups_within",
                     "n_conflicting_groups_within", "n_rows_in_conflicting_groups_within"]]))
    add("")
    c = comp.set_index("strategy").loc[C.PRIMARY_STRATEGY]
    add(f"- Achieved vs requested: train {c['pct_train']}% ({c['dev_from_requested_pct_points_train']:+} pp), "
        f"val {c['pct_val']}% ({c['dev_from_requested_pct_points_val']:+} pp), test {c['pct_test']}% "
        f"({c['dev_from_requested_pct_points_test']:+} pp). The ratios are approximate because whole groups are "
        "assigned. Stratification is approximate (StratifiedGroupKFold is a greedy heuristic).")
    add(f"- Shared groups between partitions: {int(c['n_groups_spanning_partitions'])}. Rows lost: "
        f"{ctx['n_rows'] - len(man)}. Every row_id 0-{ctx['n_rows'] - 1} appears exactly once.")
    add(f"- Frozen files: `{relpath(PRIMARY_SPLIT_MANIFEST)}` (row_id, group_id, group_index, group_size, "
        f"group_is_conflicting, partition, cv_fold), `{relpath(SPLIT_CONFIG_JSON)}`, `{relpath(SPLIT_PROVENANCE_JSON)}`.")
    add("")
    add("## 5. Cross-validation inside Train (`cv_fold_summary.csv`)")
    add("")
    add(f"`{C.CV_METHOD}`. Fold assignments are frozen in the manifest column `cv_fold`. Validation and "
        "test rows have an empty `cv_fold`.")
    add("")
    add(_md_table(cvs))
    add("")
    add("- Every training row is in exactly one held-out fold. Fit and held-out rows never share a group "
        "(last column). Conflicting groups stay inside one fold.")
    add("")
    add("## 6. Protocol for Questions 1, 2, 4, 5")
    add("")
    add("| Use | Data | Access |")
    add("|---|---|---|")
    add("| Q1 random vs stratified sampling comparison | strategy A vs B assignments (`data/splits/strategy_comparison_assignments.csv`) | descriptive. Any model-based Q1 comparison is a later-phase decision |")
    add("| Hyperparameter tuning (Q2, Q4) | Train, 5 frozen group-aware folds | `get_xy('train')`, `cv_splits()` |")
    add("| Diagnostics, error analysis, robustness, model comparison (Q5) | Validation | `get_xy('val')` |")
    add("| Final evaluation (once per final model) | Test | `get_xy('test', allow_test=True)` |")
    add("")
    add("Every model in every question uses the same frozen partitions and folds, so results are comparable "
        "across questions.")
    add("")
    add("## 7. Safeguards for future preprocessing")
    add("")
    add("1. Every data-dependent step (imputation, scaling, encoding, feature selection) goes inside an sklearn "
        "`Pipeline` and is fitted only on fit-fold rows during CV, or on Train for the final refit.")
    add("2. CV uses the precomputed `cv_splits()` index pairs. Transformations are therefore refitted inside "
        "every training fold by `GridSearchCV` / `cross_validate`.")
    add("3. Validation and test rows never enter `fit`. Test data require `allow_test=True` "
        "(`TestSetAccessError` otherwise).")
    add("4. `get_xy` returns exactly the 30 original features (`assert_clean_feature_matrix`). Group IDs, "
        "partitions and folds are never model inputs.")
    add("5. Codes -1/0/1 are categorical codes (Phase 1). Any numeric/ordinal treatment must be justified "
        "per model and recorded in `docs/experimental_decisions.md`.")
    add("6. No feature selection or target-association analysis on the full dataset is used for modelling "
        "decisions. The Phase 1 association tables are descriptive only.")
    add("7. Test-set results must not feed back into any design decision.")
    add("")
    add("## 8. Notes for later phases")
    add("")
    add("- **Optional future classifier:** a small scikit-learn `MLPClassifier` may be added later as an extra "
        "experimental model. It would not replace any required algorithm. Not implemented or trained in Phase 2.")
    add(f"- **Irreducible disagreement:** any deterministic classifier (including an MLP) gives the same "
        f"prediction to rows with identical feature vectors. In the {g['n_conflicting_groups']} conflicting "
        f"groups, at least {g['n_minority_label_rows_in_conflicting_groups']} rows "
        "(the minority-label rows) must therefore disagree with their target, whatever the model.")
    add("- The frozen manifest is the source of truth. sklearn's StratifiedGroupKFold internals could change "
        f"between versions (frozen with scikit-learn {ctx['sklearn_version']}).")
    add("")
    add("## 9. Regeneration")
    add("")
    add("```bash\npython -m src.protocol.run_phase2   # all Phase 2 tables, figures, manifests\npython -m pytest\n```")
    add("")
    add("Figures: `split_comparison.png`, `class_proportion_comparison.png`, `experimental_protocol_diagram.png`.")
    add("")
    path.write_text("\n".join(L), encoding="utf-8")


# --------------------------------------------------------------------------- #
def main() -> int:
    SPLITS_DIR.mkdir(parents=True, exist_ok=True)
    PROTOCOL_DIR.mkdir(parents=True, exist_ok=True)
    csv_hash_before = sha256_file(PROCESSED_CSV)
    phase1_prov = json.loads(PROVENANCE_JSON.read_text(encoding="utf-8"))
    if csv_hash_before != phase1_prov["processed_files"]["phishing_websites.csv"]["sha256"]:
        print("ERROR: processed CSV differs from Phase 1 provenance")
        return 1

    df = load_processed_csv()
    y = df[TARGET_COLUMN].to_numpy()
    groups = compute_groups(df)
    gtab = group_table(df, groups)
    gidx = groups["group_index"].to_numpy()

    # --- strategies (seed 42)
    assign = build_strategy_assignments(df)
    cls_all, ov_all, pdup_all, comp_rows = [], [], [], []
    for strat in C.STRATEGIES:
        part = assign[strat].to_numpy()
        cls = class_distribution(y, part, strat)
        ov = overlap_analysis(part, gidx, y, strat)
        cls_all.append(cls)
        ov_all.append(ov)
        pdup_all.append(partition_duplicate_stats(part, gidx, y, strat))
        comp_rows.append(summarize_strategy(strat, part, gidx, y, cls, ov))
    cls_df, ov_df, pdup_df = (pd.concat(x, ignore_index=True) for x in (cls_all, ov_all, pdup_all))
    comp_df = pd.DataFrame(comp_rows)
    comp_df.insert(1, "role", comp_df["strategy"].map(
        lambda s: "primary" if s == C.PRIMARY_STRATEGY else ("reference" if s == "D_group_shuffle" else "comparison (Q1)")))

    # --- primary manifest + CV
    manifest = build_primary_manifest(df)
    assert (manifest["partition"].to_numpy() == assign[C.PRIMARY_STRATEGY].to_numpy()).all()
    cvs = cv_summary(df, manifest)

    group_summary, group_sizes = group_statistics(df, groups, gtab)
    conflict_tab = conflicting_group_table(gtab, manifest)
    near_dup = near_duplicate_analysis(df, assign)
    print("  running seed sensitivity (50 seeds x 4 strategies) ...")
    sens = seed_sensitivity(df)

    # --- frozen data/splits outputs
    manifest.to_csv(PRIMARY_SPLIT_MANIFEST, index=False, lineterminator="\n")
    assign.to_csv(STRATEGY_ASSIGNMENTS_CSV, index=False, lineterminator="\n")
    cfg = {
        "description": "Phase 2 frozen experimental protocol for the UCI Phishing Websites dataset",
        "random_state": C.RANDOM_STATE,
        "requested_ratios": C.RATIOS,
        "group_definition": "identical 30-feature vector (target excluded); group_id = 'fv_' + sha256(comma-joined codes)[:12]",
        "strategies": C.STRATEGIES,
        "primary_strategy": C.PRIMARY_STRATEGY,
        "primary_allocation": {"n_allocation_folds": C.N_ALLOCATION_FOLDS, "test_folds": list(C.TEST_FOLDS),
                               "val_folds": list(C.VAL_FOLDS),
                               "train_folds": [k for k in range(C.N_ALLOCATION_FOLDS)
                                               if k not in C.TEST_FOLDS + C.VAL_FOLDS]},
        "cross_validation": {"method": C.CV_METHOD, "n_splits": C.CV_N_SPLITS, "scope": "training partition only",
                             "stored_in": f"{relpath(PRIMARY_SPLIT_MANIFEST)} column cv_fold"},
        "two_stage_val_fraction_of_remaining": round(C.RATIOS["val"] / (C.RATIOS["train"] + C.RATIOS["val"]), 6),
        "target_labels": {str(k): v for k, v in C.TARGET_LABELS.items()},
        "target_labels_provenance": C.TARGET_LABELS_PROVENANCE,
        "partition_use": {"train": "fitting + 5-fold group-aware CV for tuning",
                          "val": "diagnostics, error analysis, robustness, model comparison",
                          "test": "final evaluation only (allow_test=True)"},
        "sensitivity_seeds": [min(C.SENSITIVITY_SEEDS), max(C.SENSITIVITY_SEEDS)],
    }
    SPLIT_CONFIG_JSON.write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")

    sizes = manifest["partition"].value_counts().to_dict()
    prov = {
        "generated_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "generator": "python -m src.protocol.run_phase2",
        "source_csv": {"path": relpath(PROCESSED_CSV), "sha256": csv_hash_before, "rows": len(df)},
        "outputs": {relpath(p): sha256_file(p) for p in (PRIMARY_SPLIT_MANIFEST, STRATEGY_ASSIGNMENTS_CSV,
                                                          SPLIT_CONFIG_JSON)},
        "partition_sizes": {k: int(v) for k, v in sizes.items()},
        "environment": {"python": platform.python_version(),
                        "packages": {p: metadata.version(p) for p in ("numpy", "pandas", "scikit-learn")}},
    }
    SPLIT_PROVENANCE_JSON.write_text(json.dumps(prov, indent=2) + "\n", encoding="utf-8")

    # --- results tables
    out = PROTOCOL_DIR
    comp_df.to_csv(out / "split_comparison.csv", index=False)
    cls_df.to_csv(out / "split_class_distributions.csv", index=False)
    ov_df.to_csv(out / "group_overlap_analysis.csv", index=False)
    pdup_df.to_csv(out / "partition_duplicate_statistics.csv", index=False)
    group_summary.to_csv(out / "duplicate_group_summary.csv", index=False)
    group_sizes.to_csv(out / "group_size_distribution.csv", index=False)
    conflict_tab.to_csv(out / "conflicting_label_group_summary.csv", index=False)
    cvs.to_csv(out / "cv_fold_summary.csv", index=False)
    near_dup.to_csv(out / "near_duplicate_analysis.csv", index=False)
    sens.to_csv(out / "split_seed_sensitivity.csv", index=False)

    # --- figures
    plot_split_comparison(comp_df, out / "split_comparison.png")
    plot_class_proportions(cls_df[cls_df.partition != "ALL"], 100 * (y == -1).mean(),
                           out / "class_proportion_comparison.png")
    prim = cls_df[cls_df.strategy == C.PRIMARY_STRATEGY].set_index("partition")
    pgrp = pdup_df[pdup_df.strategy == C.PRIMARY_STRATEGY].set_index("partition")
    facts = {
        "n_rows": len(df), "n_groups": len(gtab), "n_repeated_groups": int(gtab.is_repeated.sum()),
        "n_conflicting_groups": int(gtab.is_conflicting.sum()),
        "partitions": {p: {"n": int(prim.loc[p, "n_rows"]), "pct": float(prim.loc[p, "pct_of_dataset"]),
                           "n_groups": int(pgrp.loc[p, "n_groups"]), "n_neg": int(prim.loc[p, "n_result_-1"]),
                           "n_pos": int(prim.loc[p, "n_result_1"])} for p in C.PARTITIONS},
        "cv_sizes": cvs["n_heldout_rows"].tolist(),
    }
    plot_protocol_diagram(facts, out / "experimental_protocol_diagram.png")

    ctx = {"generated_utc": prov["generated_utc"], "group_summary": group_summary, "group_sizes": group_sizes,
           "comparison": comp_df, "class_dist": cls_df, "overlap": ov_df, "partition_dup": pdup_df, "cv": cvs,
           "near_dup": near_dup, "sensitivity": sens, "conflict_table": conflict_tab, "manifest": manifest,
           "n_rows": len(df), "sklearn_version": metadata.version("scikit-learn")}
    write_protocol_md(ctx, out / "experimental_protocol.md")

    if sha256_file(PROCESSED_CSV) != csv_hash_before:
        print("ERROR: processed CSV changed during Phase 2")
        return 1
    print(f"Wrote {relpath(SPLITS_DIR)}/ and {relpath(PROTOCOL_DIR)}/")
    print(comp_df[["strategy", "pct_train", "pct_val", "pct_test", "max_abs_class_dev_pct_points",
                   "n_groups_spanning_partitions", "pct_test_rows_vector_in_train"]].to_string(index=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
