"""Phase 3 entry point: leakage-safe preprocessing, Q1(d) leakage demonstration, Q1 evidence inventory.

    python -m src.run_phase3

Steps: (1) verify raw/processed/split provenance, (2) build + verify preprocessing components,
(3) run the Q1(d) experiment on the training partition and its frozen folds, (3b) run the second Q1(d)
demonstration (direct target leakage; added after the first result, D-015), (4) write results and
figures, (5) write the Q1 evidence inventory, (6) validate the outputs.

It lives at ``src/`` (like ``run_phase1``) because it imports both production code
(``src.preprocessing``) and the deliberately invalid experiment (``src.experiments``), which must
stay separate. Phase 1/2 outputs and the frozen split are read only.
"""

from __future__ import annotations

import json
import platform
import sys
from datetime import datetime, timezone
from importlib.metadata import version

import numpy as np
import pandas as pd

from src.data.load_arff import sha256_file
from src.data.paths import (
    AUDIT_DIR, PHASE3_DIR, TARGET_LEAKAGE_DIR, PRIMARY_SPLIT_MANIFEST, PROCESSED_CSV, PROTOCOL_DIR, PROVENANCE_JSON, RAW_SHA256,
    SPLIT_CONFIG_JSON, SPLIT_PROVENANCE_JSON, STRATEGY_ASSIGNMENTS_CSV, relpath,
)
from src.data.paths import RAW_ARFF, RAW_DOCX, RAW_OLD_ARFF
from src.evaluation.metrics import LABELS, METRIC_NAMES
from src.experiments import q1d_leakage as Q
from src.experiments import q1d_target_leakage as TL
from src.experiments.phase3_figures import plot_leakage_comparison, plot_pipeline_diagram, plot_target_leakage
from src.preprocessing.pipelines import (
    CATEGORICAL_NB_MIN_CATEGORIES, MODEL_FAMILY_PREPROCESSING, ORDINAL_UNKNOWN_INDEX, build_preprocessor,
)
from src.preprocessing.schema import CATEGORICAL_FEATURES, CATEGORY_LEVELS, N_ONEHOT_COLUMNS, NUMERIC_FEATURES
from src.preprocessing.validation import run_checks
from src.protocol.config import POSITIVE_LABEL, RANDOM_STATE, TARGET_LABELS, TARGET_LABELS_PROVENANCE
from src.protocol.split_io import cv_splits, get_xy
from src.reporting.q1_evidence import build_audit_table, build_threats, write_checklist

OUT = PHASE3_DIR
PACKAGES = ["numpy", "pandas", "scipy", "scikit-learn", "matplotlib", "pytest", "python-docx"]
# Every output of this phase. Phase 1/2 files are only read.
OUTPUT_FILES = [
    "preprocessing_config.json", "feature_encoding_summary.csv", "preprocessing_validation.json",
    "leakage_cv_results.csv", "leakage_comparison_summary.csv", "leakage_comparison.png",
    "leakage_cv_predictions.csv", "leakage_selection_chi2_scores.csv", "leakage_selection_margin.csv",
    "leakage_prediction_agreement.csv", "preprocessing_leakage_diagram.png", "q1_dataset_audit_table.csv",
    "validity_threats.csv", "q1_requirements_checklist.md", "phase3_technical_summary.md",
]
PROVENANCE_FILE = "phase3_provenance.json"
TL_OUT = TARGET_LEAKAGE_DIR
TL_FILES = [
    "target_leakage_config.json", "target_leakage_cv_results.csv", "target_leakage_summary.csv",
    "target_leakage_confusion_matrices.csv", "target_leakage_cv_predictions.csv",
    "target_leakage_comparison.png", "target_leakage_methodology.md", "q1d_demonstrations_comparison.csv",
    "q1d_demonstrations_comparison.md",
]
TL_PROVENANCE_FILE = "target_leakage_provenance.json"


# --------------------------------------------------------------------------- #
def protected_hashes() -> dict[str, str]:
    """Hashes of every input this phase must not modify (raw, processed, frozen split, Phase 1/2 results)."""
    files = [RAW_ARFF, RAW_DOCX, RAW_OLD_ARFF, PROCESSED_CSV, PROVENANCE_JSON, PRIMARY_SPLIT_MANIFEST,
             STRATEGY_ASSIGNMENTS_CSV, SPLIT_CONFIG_JSON, SPLIT_PROVENANCE_JSON]
    files += sorted(AUDIT_DIR.iterdir()) + sorted(PROTOCOL_DIR.iterdir())
    return {relpath(p): sha256_file(p) for p in files if p.is_file()}


def verify_provenance() -> dict:
    raw = {"Training Dataset.arff": RAW_ARFF, "Phishing Websites Features.docx": RAW_DOCX, ".old.arff": RAW_OLD_ARFF}
    for name, p in raw.items():
        if sha256_file(p) != RAW_SHA256[name]:
            raise RuntimeError(f"raw file changed: {name}")
    p1 = json.loads(PROVENANCE_JSON.read_text(encoding="utf-8"))
    csv_hash = sha256_file(PROCESSED_CSV)
    if csv_hash != p1["processed_files"]["phishing_websites.csv"]["sha256"]:
        raise RuntimeError("processed CSV differs from Phase 1 provenance")
    sp = json.loads(SPLIT_PROVENANCE_JSON.read_text(encoding="utf-8"))
    if sp["source_csv"]["sha256"] != csv_hash:
        raise RuntimeError("split was frozen from a different CSV")
    for rel, h in sp["outputs"].items():
        if sha256_file(PROCESSED_CSV.parents[2] / rel) != h:
            raise RuntimeError(f"frozen split file changed: {rel}")
    return {"raw_files_unchanged": True, "processed_csv_sha256": csv_hash, "frozen_split_files_unchanged": True,
            "split_outputs": sp["outputs"]}


# --------------------------------------------------------------------------- #
def preprocessing_config(prov: dict) -> dict:
    return {
        "generated_by": "python -m src.run_phase3",
        "random_state": RANDOM_STATE,
        "target": {"column": "Result", "labels": {str(k): v for k, v in TARGET_LABELS.items()},
                   "labels_provenance": TARGET_LABELS_PROVENANCE, "positive_label_for_metrics": POSITIVE_LABEL},
        "predictors": {"categorical": CATEGORICAL_FEATURES, "numeric": NUMERIC_FEATURES,
                       "never_predictors": ["Result", "row_id", "group_id", "group_index", "group_size",
                                            "group_is_conflicting", "partition", "cv_fold"],
                       "column_selection": "by name in ColumnTransformer; remainder='drop'"},
        "category_levels_source": "ARFF @attribute declarations (dataset schema, not estimated from rows)",
        "category_levels": {f: v for f, v in CATEGORY_LEVELS.items()},
        "representations": {
            "onehot": {"steps": ["SimpleImputer(missing_values=np.nan, strategy='most_frequent')",
                                 "OneHotEncoder(categories='auto', handle_unknown='ignore', sparse_output=True|False, dtype=float64)"],
                       "n_output_columns": N_ONEHOT_COLUMNS, "unknown_category": "all-zero indicator block for that feature",
                       "drop": None, "sparse_threshold": "1.0 if sparse else 0.0 (prevents silent densification)"},
            "ordinal": {"steps": ["SimpleImputer(missing_values=np.nan, strategy='most_frequent')",
                                  f"OrdinalEncoder(handle_unknown='use_encoded_value', unknown_value={ORDINAL_UNKNOWN_INDEX}, dtype=int64)"],
                        "n_output_columns": len(CATEGORICAL_FEATURES), "mapping": "codes sorted ascending -> 0..k-1",
                        "categorical_nb_min_categories": CATEGORICAL_NB_MIN_CATEGORIES},
            "numeric_branch": {"steps": ["SimpleImputer(strategy='median')", "StandardScaler()"],
                               "active": bool(NUMERIC_FEATURES),
                               "reason_inactive": "no verified continuous predictor in the dataset"},
        },
        "zero_handling": "0 is a valid category (never a missing-value marker); imputers only treat NaN as missing",
        "missing_values_in_data": 0,
        "imputation_note": "imputers are present for robustness only; the data contain no missing values, so they are identity maps here",
        "scaling_note": ("No scaling for the 30 categorical features: their codes are nominal labels, not "
                         "measurements; after one-hot every column is already 0/1; tree models are scale-invariant."),
        "fit_boundary": "every learned step is inside an sklearn Pipeline; fitted on CV fit sets or the training partition only",
        "model_family_preprocessing": MODEL_FAMILY_PREPROCESSING,
        "q1d_experiment": {"partition": Q.PARTITION_USED, "cv": "frozen manifest column cv_fold (5 folds)",
                           "encoding": Q.ENCODING, "selector": f"SelectKBest(chi2, k={Q.K_SELECTED_FEATURES})",
                           "estimator": "LogisticRegression", "estimator_params": Q.LOGREG_PARAMS,
                           "settings_fixed_before_first_run": True, "decision_log": "docs/experimental_decisions.md D-011"},
        "input_provenance": prov,
    }


def feature_encoding_summary() -> pd.DataFrame:
    from src.data.feature_metadata import FEATURES
    X, _ = get_xy("train")
    folds = cv_splits()
    meta = {f["arff_name"]: f for f in FEATURES}
    rows = []
    for f in CATEGORICAL_FEATURES:
        levels = CATEGORY_LEVELS[f]
        counts = X[f].value_counts()
        min_fit = min(int((X.iloc[fit][f] == v).sum()) for fit, _ in folds for v in levels)
        rows.append({
            "feature": f, "docx_order": meta[f]["docx_order"], "declared_codes": "{" + ", ".join(map(str, levels)) + "}",
            "n_levels": len(levels), "zero_is_valid_category": 0 in levels,
            "treated_as": "categorical (nominal)",
            "onehot_columns": "|".join(f"{f}_{v}" for v in levels),
            "ordinal_mapping": "; ".join(f"{v}->{i}" for i, v in enumerate(levels)) + f"; unknown->{ORDINAL_UNKNOWN_INDEX}",
            **{f"train_count_code_{v}": int(counts.get(v, 0)) for v in (-1, 0, 1)},
            "min_level_count_in_any_cv_fit_set": min_fit,
            "scaling_applied": False, "imputation": "most_frequent (NaN only; no NaN present)",
        })
    df = pd.DataFrame(rows)
    for v in (-1, 0, 1):
        col = f"train_count_code_{v}"
        df[col] = [c if str(v) in d.strip("{}").replace(" ", "").split(",") else pd.NA
                   for c, d in zip(df[col], df["declared_codes"])]
        df[col] = df[col].astype("Int64")
    return df


def leakage_summary(results: pd.DataFrame) -> pd.DataFrame:
    rows = []
    v = results[results.condition == "valid"].set_index("fold")
    i = results[results.condition == "invalid"].set_index("fold")
    for m in METRIC_NAMES:
        d = i[m] - v[m]
        rows.append({"metric": m, "valid_mean": v[m].mean(), "valid_sd": v[m].std(ddof=1),
                     "invalid_mean": i[m].mean(), "invalid_sd": i[m].std(ddof=1),
                     "diff_invalid_minus_valid_mean": d.mean(), "diff_min_over_folds": d.min(),
                     "diff_max_over_folds": d.max(), "n_folds": len(d),
                     "pos_label": POSITIVE_LABEL if m.startswith("phishing") else (1 if m.startswith("legitimate") else "n/a (macro or accuracy)")})
    return pd.DataFrame(rows)


def target_leakage_config(prov: dict) -> dict:
    return {
        "experiment": "Q1(d) demonstration 2: direct target-derived feature leakage",
        "chronology": TL.CHRONOLOGY, "added_after_first_demonstration": TL.ADDED_AFTER_FIRST_DEMONSTRATION,
        "decision_log": "docs/experimental_decisions.md D-015 (settings fixed before the first run)",
        "data": {"partition": "train", "n_rows": 7731, "cv": "frozen manifest column cv_fold (5 folds)",
                 "validation_partition": "not accessed", "test_partition": "not accessed"},
        "conditions": {
            "valid": {"label": TL.VALID_LABEL,
                      "inputs": "30 original features -> production build_preprocessor(onehot) fitted on fit rows (68 columns)",
                      "label_use": "fit-row labels for fitting the estimator; held-out labels for scoring only"},
            "invalid": {"label": TL.INVALID_LABEL,
                        "inputs": f"same 68 columns + 1 appended column '{TL.LEAKED_COLUMN}' = {TL.LEAKED_COLUMN_DEFINITION}",
                        "forbidden_label_use": "held-out labels are used to build the held-out predictor column",
                        "deployable": False},
        },
        "encoding": TL.ENCODING, "feature_selection": TL.FEATURE_SELECTION,
        "feature_selection_note": "none in either condition, so the appended column is the only difference",
        "estimator": "LogisticRegression", "estimator_params": TL.LOGREG_PARAMS,
        "estimator_same_as_first_demonstration": TL.LOGREG_PARAMS == Q.LOGREG_PARAMS,
        "positive_label_for_metrics": POSITIVE_LABEL, "random_state": RANDOM_STATE,
        "confusion_matrix_convention": "rows = true label, columns = predicted label; order [-1, 1]; -1 = Phishing (positive)",
        "sd": "sample standard deviation over 5 folds (ddof = 1)",
        "input_provenance": {"processed_csv_sha256": prov["processed_csv_sha256"], "split_outputs": prov["split_outputs"]},
    }


def demonstrations_table(sum1: pd.DataFrame, agree1: pd.DataFrame, sum2: pd.DataFrame, diag2: dict) -> pd.DataFrame:
    a, b = sum1.set_index("metric"), sum2.set_index("metric")
    rows = []
    for name, s, leaked, added, ndiff in (
        ("1. Global supervised feature selection", a,
         "labels of held-out CV rows used to fit SelectKBest(chi2, k=10) on all 7,731 training rows",
         "no (pre-registered, D-011)", int(agree1.n_rows_different_prediction.sum())),
        ("2. Artificial target-derived feature", b,
         f"held-out labels encoded directly as predictor '{TL.LEAKED_COLUMN}'",
         "yes: added after demonstration 1 showed a zero difference (D-015)", diag2["n_rows_prediction_changed"]),
    ):
        rows.append({"demonstration": name, "invalid_condition_label": Q.INVALID_LABEL if name.startswith("1") else TL.INVALID_LABEL,
                     "what_leaked": leaked, "added_after_first_result": added,
                     "valid_accuracy_mean": s.loc["accuracy", "valid_mean"], "invalid_accuracy_mean": s.loc["accuracy", "invalid_mean"],
                     "diff_accuracy": s.loc["accuracy", "diff_invalid_minus_valid_mean"],
                     "valid_macro_f1_mean": s.loc["macro_f1", "valid_mean"], "invalid_macro_f1_mean": s.loc["macro_f1", "invalid_mean"],
                     "diff_macro_f1": s.loc["macro_f1", "diff_invalid_minus_valid_mean"],
                     "n_heldout_rows_prediction_changed": ndiff, "n_heldout_rows": 7731})
    return pd.DataFrame(rows)


def write_tl_methodology(ctx: dict, path) -> None:
    r, s, d = ctx["tl_results"], ctx["tl_summary"], ctx["tl_diag"]
    pf = r.pivot(index="fold", columns="condition", values=["accuracy", "macro_f1"])
    pf.columns = [f"{m}_{c}" for m, c in pf.columns]
    pf = pf.reset_index()[["fold", "accuracy_valid", "accuracy_invalid", "macro_f1_valid", "macro_f1_invalid"]]
    inv = r[r.condition == "invalid"]
    lines = [
        "# Q1(d) demonstration 2 — direct target leakage (methodology and results, factual)",
        "",
        f"> **Chronology:** {TL.CHRONOLOGY} Decision log: D-015 (settings fixed before this experiment's first run).",
        "",
        f"> **{TL.INVALID_LABEL}** — artificial educational construction, not a deployable classifier.",
        "",
        "## Design",
        "",
        "- Data: training partition only (7,731 rows), frozen 5 CV folds (manifest column `cv_fold`). "
        "Validation and test partitions are not accessed.",
        f"- {TL.VALID_LABEL}: per fold, production `build_preprocessor('onehot')` fitted on the fit rows (68 columns) "
        f"-> LogisticRegression({', '.join(f'{k}={v}' for k, v in TL.LOGREG_PARAMS.items())}). "
        "Labels: fit rows for fitting, held-out rows for scoring only.",
        f"- {TL.INVALID_LABEL}: identical preprocessor object, rows, folds and estimator, plus one appended column "
        f"`{TL.LEAKED_COLUMN} = {TL.LEAKED_COLUMN_DEFINITION}` built from the true labels of the fit rows **and of the "
        "held-out rows** (forbidden use of held-out labels). 69 input columns.",
        "- No feature selection in either condition, so the appended column is the only difference. The estimator "
        "parameters are those of demonstration 1.",
        "- The artificial column is created only inside `src/experiments/q1d_target_leakage.py`. It is not written "
        "to the dataset CSV and cannot pass the production preprocessor (`remainder='drop'`).",
        "",
        "## Per-fold results",
        "",
        _md(pf),
        "",
        "## Mean ± SD over 5 folds (ddof = 1)",
        "",
        _md(s[["metric", "valid_mean", "valid_sd", "invalid_mean", "invalid_sd", "diff_invalid_minus_valid_mean",
               "diff_min_over_folds", "diff_max_over_folds"]]),
        "",
        "## Prediction-level checks",
        "",
        f"- Leaked column equals the phishing indicator of the true label on every held-out row: {d['leaked_column_equals_label_indicator']}.",
        f"- Held-out rows whose prediction changed between conditions: {d['n_rows_prediction_changed']} of {d['n_heldout_predictions_per_condition']:,}.",
        f"- Held-out rows where the invalid prediction equals the leaked column: {d['invalid_pred_equals_leaked_column_rows']:,} of {d['n_heldout_predictions_per_condition']:,}.",
        f"- Coefficient of `{TL.LEAKED_COLUMN}` per fold: " + ", ".join(f"{v:.3f}" for v in inv.leaked_column_coefficient)
        + f"; rank by |coefficient| among 69 columns: " + ", ".join(str(int(v)) for v in inv.leaked_column_abs_coef_rank) + ".",
        "",
        "## Pooled out-of-fold confusion matrices (rows = true, columns = predicted; order -1, 1)",
        "",
        _md(ctx["tl_cm"][ctx["tl_cm"].fold == "pooled"].drop(columns="fold")),
        "",
        "## Files",
        "",
        "- `target_leakage_cv_results.csv`, `target_leakage_summary.csv`, `target_leakage_confusion_matrices.csv`, "
        "`target_leakage_cv_predictions.csv`, `target_leakage_comparison.png`, `target_leakage_config.json`, "
        "`target_leakage_provenance.json`, `q1d_demonstrations_comparison.csv/.md`.",
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _md(df: pd.DataFrame, floatfmt="{:.4f}") -> str:
    cols = list(df.columns)
    out = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for r in df.astype(object).itertuples(index=False):
        out.append("| " + " | ".join("" if pd.isna(x) else (floatfmt.format(x) if isinstance(x, float) else str(x)) for x in r) + " |")
    return "\n".join(out)


def write_technical_summary(ctx: dict, path) -> None:
    res, summ, margin, agree = ctx["results"], ctx["summary"], ctx["margin"], ctx["agreement"]
    per_fold = res.pivot(index="fold", columns="condition", values=["accuracy", "macro_f1"])
    per_fold.columns = [f"{m}_{c}" for m, c in per_fold.columns]
    per_fold = per_fold.reset_index()[["fold", "accuracy_valid", "accuracy_invalid", "macro_f1_valid", "macro_f1_invalid"]]
    lines = [
        "# Phase 3 — technical summary (factual)",
        "",
        f"Generated {ctx['generated_utc']} by `python -m src.run_phase3`. No interpretation; numbers are copied from this run.",
        "",
        "## 1. Inputs",
        "",
        f"- Processed CSV SHA-256 `{ctx['prov']['processed_csv_sha256']}` (matches Phase 1 provenance).",
        "- Frozen split files unchanged (hashes match `data/splits/split_provenance.json`). Not re-split.",
        f"- Data used: training partition ({ctx['n_train']:,} rows) and its frozen 5 CV folds. Validation partition: "
        "feature values only, in the unseen-level check. Test partition: not accessed.",
        "",
        "## 2. Preprocessing components (`src/preprocessing/`)",
        "",
        f"- `build_preprocessor('onehot')`: 30 categorical columns -> NaN-only mode imputer -> OneHotEncoder(handle_unknown='ignore') -> {N_ONEHOT_COLUMNS} columns, sparse CSR by default.",
        f"- `build_preprocessor('ordinal')`: codes -> 0..k-1, unknown -> {ORDINAL_UNKNOWN_INDEX} (CategoricalNB, `min_categories={CATEGORICAL_NB_MIN_CATEGORIES}`).",
        "- Numeric branch (median imputer + StandardScaler) exists but is inactive: no numeric predictors.",
        "- `ColumnTransformer(remainder='drop')`: target and metadata columns are dropped even if present.",
        f"- Verification checks: {sum(c['passed'] for c in ctx['validation']['checks'].values())}/{len(ctx['validation']['checks'])} passed "
        "(`preprocessing_validation.json`).",
        "",
        "## 3. Q1(d) controlled leakage comparison",
        "",
        f"- Estimator (fixed, not tuned): LogisticRegression({', '.join(f'{k}={v}' for k, v in Q.LOGREG_PARAMS.items())}).",
        f"- Selector: SelectKBest(chi2, k={Q.K_SELECTED_FEATURES}) on {N_ONEHOT_COLUMNS} one-hot columns. k fixed before the first run (D-011).",
        "- VALID: encoder, selector and model fitted on each fold's fit rows only.",
        f"- {Q.INVALID_LABEL}: selector fitted once on all training rows (includes every held-out fold's labels) before CV.",
        f"- Encoding identical between conditions in every fold: {all(ctx['diag']['encoding_identical_across_conditions_per_fold'])}. "
        f"Identical held-out rows: {ctx['diag']['identical_heldout_rows_across_conditions']}.",
        "",
        "### Per-fold results",
        "",
        _md(per_fold),
        "",
        "### Mean ± SD over 5 folds (SD with ddof = 1)",
        "",
        _md(summ[["metric", "valid_mean", "valid_sd", "invalid_mean", "invalid_sd", "diff_invalid_minus_valid_mean",
                  "diff_min_over_folds", "diff_max_over_folds"]]),
        "",
        "### Selection diagnostics (descriptive; added after the first run, conditions unchanged)",
        "",
        f"- Folds whose fold-internal selected set equals the global (leaky) set: {ctx['n_same']}/5.",
        f"- Held-out rows with a different prediction between conditions: {int(agree['n_rows_different_prediction'].sum())} "
        f"of {int(agree['n_heldout_rows'].sum()):,}; max |Δ p(phishing)| = {agree['max_abs_diff_p_phishing'].max():.3g}.",
        "- chi² score at rank k and k+1 per fit set:",
        "",
        _md(margin, floatfmt="{:.3f}"),
        "",
        "## 3b. Q1(d) demonstration 2 — direct target leakage (added after demonstration 1, D-015)",
        "",
        f"- {TL.CHRONOLOGY}",
        f"- {TL.INVALID_LABEL}: one appended column `{TL.LEAKED_COLUMN} = {TL.LEAKED_COLUMN_DEFINITION}` built from fit AND held-out labels.",
        "- Details: `target_leakage_demo/target_leakage_methodology.md`. Both demonstrations: `target_leakage_demo/q1d_demonstrations_comparison.md`.",
        "",
        _md(ctx["tl_summary"][["metric", "valid_mean", "valid_sd", "invalid_mean", "invalid_sd", "diff_invalid_minus_valid_mean"]]),
        "",
        f"- Held-out rows with changed prediction: {ctx['tl_diag']['n_rows_prediction_changed']} of 7,731.",
        "",
        "## 4. Q1 evidence",
        "",
        "- `q1_requirements_checklist.md`: artifacts per Q1 sub-question.",
        f"- `q1_dataset_audit_table.csv`: compact dataset audit table ({ctx['n_audit_rows']} items, values read from Phase 1/2 artifacts).",
        f"- `validity_threats.csv`: {ctx['n_threats']} threats with status CONFIRMED / DEMONSTRATED / HYPOTHETICAL.",
        "- Protocol diagrams: `results/02_experimental_protocol/experimental_protocol_diagram.png` (split/CV, unchanged) and "
        "`preprocessing_leakage_diagram.png` (this phase).",
        "",
        "## 5. Environment",
        "",
        f"- Python {platform.python_version()} on {platform.platform()}",
        "- " + ", ".join(f"{k} {v}" for k, v in ctx["versions"].items()),
        f"- Runtime of this script: {ctx['runtime_s']:.1f} s",
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


# --------------------------------------------------------------------------- #
def validate_outputs(ctx: dict) -> list[str]:
    problems = []
    for f in OUTPUT_FILES:
        if not (OUT / f).is_file() or (OUT / f).stat().st_size == 0:
            problems.append(f"missing/empty: {f}")
    res = pd.read_csv(OUT / "leakage_cv_results.csv")
    if sorted(res.condition.unique()) != ["invalid", "valid"] or len(res) != 10:
        problems.append("leakage_cv_results.csv: expected 5 folds x 2 conditions")
    if (res.n_shared_groups_fit_heldout != 0).any():
        problems.append("group overlap between CV fit and held-out rows")
    preds = pd.read_csv(OUT / "leakage_cv_predictions.csv")
    if len(preds) != 2 * ctx["n_train"] or preds.groupby("condition").row_id.nunique().ne(ctx["n_train"]).any():
        problems.append("predictions do not cover each training row once per condition")
    from src.protocol.split_io import load_split_manifest
    man = load_split_manifest()
    train_ids = set(man.loc[man.partition == "train", "row_id"])
    if not set(preds.row_id) <= train_ids:
        problems.append("predictions contain non-training rows")
    if not json.loads((OUT / "preprocessing_validation.json").read_text())["all_passed"]:
        problems.append("preprocessing validation failed")
    if protected_hashes() != ctx["protected_before"]:
        problems.append("a Phase 1/2 or raw/split file changed during the run")
    return problems


def main() -> int:
    t0 = datetime.now(timezone.utc)
    OUT.mkdir(parents=True, exist_ok=True)
    print("[1/6] verifying provenance")
    prov = verify_provenance()
    protected_before = protected_hashes()

    print("[2/6] building + verifying preprocessing components")
    validation = run_checks()
    (OUT / "preprocessing_validation.json").write_text(json.dumps(validation, indent=2, default=str) + "\n", encoding="utf-8")
    (OUT / "preprocessing_config.json").write_text(json.dumps(preprocessing_config(prov), indent=2, default=str) + "\n", encoding="utf-8")
    feature_encoding_summary().to_csv(OUT / "feature_encoding_summary.csv", index=False)
    if not validation["all_passed"]:
        print("preprocessing validation FAILED", file=sys.stderr)
        return 1

    print("[3/6] Q1(d): valid vs DELIBERATELY INVALID (training partition, frozen folds)")
    results, preds, diag = Q.run_experiment()
    X, y, folds, _ = Q.load_training_cv()
    scores = Q.selection_score_table(X, y, folds)
    margin = Q.selection_margin_summary(scores)
    agreement = Q.prediction_agreement(preds)
    summary = leakage_summary(results)
    n_same = int((results[results.condition == "valid"].jaccard_with_global_selection == 1.0).sum())

    print("[3b/6] Q1(d) demonstration 2: VALID BASELINE vs DELIBERATELY INVALID — TARGET LEAKAGE (added after the first result)")
    tl_results, tl_preds, tl_diag = TL.run_target_leakage_experiment()
    tl_summary = leakage_summary(tl_results)
    tl_cm = TL.pooled_confusion(tl_results)

    print("[4/6] writing results + figures")
    results.to_csv(OUT / "leakage_cv_results.csv", index=False)
    summary.to_csv(OUT / "leakage_comparison_summary.csv", index=False)
    preds.sort_values(["condition", "cv_fold", "row_id"], ascending=[False, True, True]).to_csv(
        OUT / "leakage_cv_predictions.csv", index=False)
    scores.to_csv(OUT / "leakage_selection_chi2_scores.csv", index=False)
    margin.to_csv(OUT / "leakage_selection_margin.csv", index=False)
    agreement.to_csv(OUT / "leakage_prediction_agreement.csv", index=False)
    plot_leakage_comparison(results, scores, OUT / "leakage_comparison.png",
                            footer=f"Training partition only ({len(X):,} rows), frozen StratifiedGroupKFold folds (seed {RANDOM_STATE}). "
                                   f"One-hot -> SelectKBest(chi2, k={Q.K_SELECTED_FEATURES}) -> LogisticRegression(C=1.0, L2). "
                                   f"Macro-F1 over labels {LABELS}. Validation/test partitions not used.")
    fit_sizes = [len(f) for f, _ in folds]
    held_sizes = [len(h) for _, h in folds]
    plot_pipeline_diagram({"n_train": len(X), "n_fit": int(np.mean(fit_sizes)), "n_held": int(np.mean(held_sizes)),
                           "k": Q.K_SELECTED_FEATURES, "seed": RANDOM_STATE}, OUT / "preprocessing_leakage_diagram.png")

    TL_OUT.mkdir(parents=True, exist_ok=True)
    tl_results.to_csv(TL_OUT / "target_leakage_cv_results.csv", index=False)
    tl_summary.to_csv(TL_OUT / "target_leakage_summary.csv", index=False)
    tl_cm.to_csv(TL_OUT / "target_leakage_confusion_matrices.csv", index=False)
    tl_preds.to_csv(TL_OUT / "target_leakage_cv_predictions.csv", index=False)
    (TL_OUT / "target_leakage_config.json").write_text(json.dumps(target_leakage_config(prov), indent=2, default=str) + "\n", encoding="utf-8")
    demo = demonstrations_table(summary, agreement, tl_summary, tl_diag)
    demo.to_csv(TL_OUT / "q1d_demonstrations_comparison.csv", index=False)
    (TL_OUT / "q1d_demonstrations_comparison.md").write_text(
        "# Q1(d) — both controlled leakage demonstrations (training partition, frozen 5-fold CV)\n\n"
        "Every invalid condition is deliberately invalid and used only for demonstration. "
        "Demonstration 2 was added after demonstration 1 showed a zero difference.\n\n"
        + _md(demo.drop(columns=["n_heldout_rows"])) + "\n", encoding="utf-8")
    plot_target_leakage(tl_results, TL_OUT / "target_leakage_comparison.png",
                        footer=f"Training partition only ({len(X):,} rows), frozen folds (seed {RANDOM_STATE}). One-hot (68) -> "
                               "LogisticRegression(C=1.0, L2); invalid adds 1 column built from true labels. "
                               "Added after demonstration 1 (D-015). Validation/test not used.")
    write_tl_methodology({"tl_results": tl_results, "tl_summary": tl_summary, "tl_diag": tl_diag, "tl_cm": tl_cm},
                         TL_OUT / "target_leakage_methodology.md")

    print("[5/6] Q1 evidence inventory")
    fv = summary.set_index("metric")
    lk = {"n_folds_same_selection": n_same, "diff_macro_f1": float(fv.loc["macro_f1", "diff_invalid_minus_valid_mean"]),
          "n_rows_diff_pred": int(agreement.n_rows_different_prediction.sum())}
    chk = validation["checks"]
    tls = tl_summary.set_index("metric")
    tlk = {"diff_accuracy": float(tls.loc["accuracy", "diff_invalid_minus_valid_mean"]),
           "diff_macro_f1": float(tls.loc["macro_f1", "diff_invalid_minus_valid_mean"]),
           "valid_accuracy": float(tls.loc["accuracy", "valid_mean"]),
           "invalid_accuracy": float(tls.loc["accuracy", "invalid_mean"]),
           "n_rows_diff_pred": tl_diag["n_rows_prediction_changed"]}
    threats = build_threats({"leakage": lk, "target_leak": tlk,
                             "all_levels_in_folds": chk["auto_and_schema_categories_equivalent_on_frozen_folds"]["passed"],
                             "unseen_val_levels": chk["validation_levels_seen_in_training"]["unseen_levels"] or "none"})
    threats.to_csv(OUT / "validity_threats.csv", index=False)
    audit = build_audit_table()
    audit.to_csv(OUT / "q1_dataset_audit_table.csv", index=False)
    status_counts = threats.status.str.split(" ").str[0].str.rstrip(";").value_counts().to_dict()
    write_checklist({"leakage": lk, "target_leak": tlk, "n_threats": len(threats), "threat_status_counts": status_counts},
                    OUT / "q1_requirements_checklist.md")
    versions = {p: version(p) for p in PACKAGES}
    ctx = {"tl_summary": tl_summary, "tl_diag": tl_diag, "results": results, "summary": summary, "margin": margin, "agreement": agreement, "diag": diag,
           "validation": validation, "prov": prov, "n_train": len(X), "n_same": n_same, "versions": versions,
           "n_threats": len(threats), "n_audit_rows": len(audit), "protected_before": protected_before,
           "generated_utc": t0.isoformat(timespec="seconds"),
           "runtime_s": (datetime.now(timezone.utc) - t0).total_seconds()}
    write_technical_summary(ctx, OUT / "phase3_technical_summary.md")

    print("[6/6] validating outputs")
    problems = validate_outputs(ctx)
    for f in TL_FILES:
        if not (TL_OUT / f).is_file() or (TL_OUT / f).stat().st_size == 0:
            problems.append(f"missing/empty: target_leakage_demo/{f}")
    tlr = pd.read_csv(TL_OUT / "target_leakage_cv_results.csv")
    if len(tlr) != 10 or (tlr.n_shared_groups_fit_heldout != 0).any():
        problems.append("target_leakage_cv_results.csv: expected 10 rows and no group overlap")
    if not tl_diag["leaked_column_equals_label_indicator"]:
        problems.append("leaked column does not equal the label indicator")
    (TL_OUT / TL_PROVENANCE_FILE).write_text(json.dumps({
        "generated_utc": ctx["generated_utc"], "generator": "python -m src.run_phase3 (step 3b)",
        "chronology": TL.CHRONOLOGY, "python": platform.python_version(), "packages": versions,
        "random_state": RANDOM_STATE, "inputs_read_only": protected_before,
        "outputs": {f"{relpath(TL_OUT)}/{f}": sha256_file(TL_OUT / f) for f in TL_FILES if not f.endswith(".png")},
        "note": "PNG excluded from output hashes",
    }, indent=2) + "\n", encoding="utf-8")
    (OUT / PROVENANCE_FILE).write_text(json.dumps({
        "generated_utc": ctx["generated_utc"], "generator": "python -m src.run_phase3",
        "python": platform.python_version(), "platform": platform.platform(), "packages": versions,
        "random_state": RANDOM_STATE, "inputs_read_only": protected_before,
        "outputs": {f"{relpath(OUT)}/{f}": sha256_file(OUT / f) for f in OUTPUT_FILES
                    if not f.endswith(".png") and f != "phase3_technical_summary.md"},
        "note": "PNG files and phase3_technical_summary.md (timestamp/runtime) are excluded from output hashes",
    }, indent=2) + "\n", encoding="utf-8")
    if problems:
        print("OUTPUT VALIDATION FAILED:\n  " + "\n  ".join(problems), file=sys.stderr)
        return 1
    print(f"done: {len(OUTPUT_FILES) + 1} files in {relpath(OUT)}, {len(TL_FILES) + 1} in {relpath(TL_OUT)}")
    m = summary.set_index("metric")
    for k in ("accuracy", "macro_f1"):
        print(f"  {k}: valid {m.loc[k, 'valid_mean']:.4f} ± {m.loc[k, 'valid_sd']:.4f} | invalid "
              f"{m.loc[k, 'invalid_mean']:.4f} ± {m.loc[k, 'invalid_sd']:.4f} | diff {m.loc[k, 'diff_invalid_minus_valid_mean']:+.4f}")
    print("  demonstration 2 (target leakage, added after demonstration 1):")
    for k in ("accuracy", "macro_f1"):
        print(f"  {k}: valid {tls.loc[k, 'valid_mean']:.4f} ± {tls.loc[k, 'valid_sd']:.4f} | invalid "
              f"{tls.loc[k, 'invalid_mean']:.4f} ± {tls.loc[k, 'invalid_sd']:.4f} | diff {tls.loc[k, 'diff_invalid_minus_valid_mean']:+.4f}")
    print(f"  held-out rows with changed prediction: {tl_diag['n_rows_prediction_changed']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
