"""Phase 1 dataset audit: factual inspection artefacts for results/01_dataset_audit/.

Everything written here is computed from the actual files. The audit is purely
descriptive: it does not split, transform, select or model anything.

Note on target-association statistics: they are computed on the FULL dataset
for description only. They must not be used to select features or make other
modelling decisions (that would leak test information into model design).

Usage (from the project root):
    python -m src.data.audit
"""

from __future__ import annotations

import json
import re
import sys
from datetime import datetime, timezone

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.stats.contingency import association  # noqa: E402
from sklearn.metrics import mutual_info_score  # noqa: E402

from src.data.docx_extract import extract, feature_sections  # noqa: E402
from src.data.feature_metadata import FEATURES, TARGET_NOTES  # noqa: E402
from src.data.load_arff import (  # noqa: E402
    load_arff,
    load_processed_csv,
    parse_arff_header,
    read_arff_raw_text,
    sha256_file,
)
from src.data.paths import (  # noqa: E402
    AUDIT_DIR,
    PROCESSED_CSV,
    RAW_ARFF,
    RAW_DIR,
    RAW_DOCX,
    RAW_OLD_ARFF,
    RAW_SHA256,
    TARGET_COLUMN,
    relpath,
)

# Audit heuristics (documented thresholds, not statistical tests)
NEAR_CONSTANT_SHARE = 0.95  # most frequent code covers >= 95% of rows
RARE_LEVEL_SHARE = 0.05  # a code covering < 5% of rows
HIGH_ASSOCIATION_V = 0.50  # Cramér's V with target >= 0.5 -> review
PURE_CODE_MIN_ROWS = 100  # a code with >= 100 rows that is 100% one class -> review
HIGH_PAIR_V = 0.70  # feature-feature Cramér's V >= 0.7 -> redundancy review
POLARITY_TOL = 0.01

# Colours: reference categorical slots 1-3 (validated all-pairs, light mode).
CODE_COLORS = {-1: "#257de0", 0: "#f47230", 1: "#00b894"}
TEXT_PRIMARY, TEXT_SECONDARY, GRID = "#191919", "#666666", "#e6e6e6"

_OUTCOME_RE = re.compile(r"(Legitimate|Suspicious|Phish(?:ing)?)", re.IGNORECASE)


def _pct(x: float) -> float:
    return round(100.0 * float(x), 2)


def _codes_str(values) -> str:
    return "{" + ", ".join(str(v) for v in values) + "}"


# --------------------------------------------------------------------------- #
# Computations
# --------------------------------------------------------------------------- #
def docx_outcomes_by_feature() -> dict[str, dict]:
    sections = feature_sections(extract(RAW_DOCX))
    out = {}
    for meta in FEATURES:
        sec = sections[meta["docx_order"] - 1]
        labels = []
        for row in sec.rule_rows:
            m = _OUTCOME_RE.findall(row)
            lab = m[-1].capitalize() if m else "?"
            labels.append("Phishing" if lab.lower().startswith("phish") else lab)
        out[meta["arff_name"]] = {
            "category": sec.category,
            "heading": sec.heading,
            "rule_rows": sec.rule_rows,
            "outcomes": labels,
        }
    return out


def feature_profile(df: pd.DataFrame, domains: dict, docx: dict) -> pd.DataFrame:
    n = len(df)
    rows = []
    for pos, col in enumerate(df.columns, start=1):
        s = df[col]
        vc = s.value_counts(dropna=True).sort_index()
        mode_val, mode_cnt = vc.idxmax(), vc.max()
        min_val, min_cnt = vc.idxmin(), vc.min()
        declared = [int(v) for v in domains[col]]
        is_target = col == TARGET_COLUMN
        d = docx.get(col, {})
        n_out = len(d.get("outcomes", [])) if not is_target else None
        rows.append({
            "position": pos,
            "column": col,
            "role": "target" if is_target else "feature",
            "docx_category": d.get("category", "(not in DOCX)"),
            "docx_heading": d.get("heading", "(not in DOCX)"),
            "arff_type": "nominal",
            "pandas_dtype": str(s.dtype),
            "arff_declared_codes": _codes_str(sorted(declared)),
            "observed_codes": _codes_str(vc.index.tolist()),
            "n_unique": int(s.nunique(dropna=True)),
            "min": int(s.min()),
            "max": int(s.max()),
            "n_missing": int(s.isna().sum()),
            "count_-1": int(vc.get(-1, 0)),
            "count_0": int(vc.get(0, 0)),
            "count_1": int(vc.get(1, 0)),
            "pct_-1": _pct(vc.get(-1, 0) / n),
            "pct_0": _pct(vc.get(0, 0) / n),
            "pct_1": _pct(vc.get(1, 0) / n),
            "most_frequent_code": int(mode_val),
            "most_frequent_pct": _pct(mode_cnt / n),
            "least_frequent_code": int(min_val),
            "least_frequent_pct": _pct(min_cnt / n),
            "near_constant_flag": bool(mode_cnt / n >= NEAR_CONSTANT_SHARE),
            "rare_level_flag": bool(min_cnt / n < RARE_LEVEL_SHARE),
            "n_docx_rule_outcomes": n_out if n_out is not None else pd.NA,
            "docx_rule_outcomes": " / ".join(d.get("outcomes", [])) if not is_target else "(not documented)",
            "n_codes_equals_n_docx_outcomes": (len(declared) == n_out) if not is_target else None,
        })
    return pd.DataFrame(rows)


def domain_violation_checks(df: pd.DataFrame, raw_tokens: pd.DataFrame, domains: dict) -> pd.DataFrame:
    rows = []
    for col in df.columns:
        declared = {int(v) for v in domains[col]}
        checks = [
            ("value_outside_arff_declared_domain", _codes_str(sorted(declared)),
             ~df[col].isin(declared)),
            ("value_outside_{-1,0,1}", "{-1, 0, 1}", ~df[col].isin({-1, 0, 1})),
            ("missing_or_unparseable_raw_token ('?', empty, non-integer)", "integer literal",
             ~raw_tokens[col].astype(str).str.fullmatch(r"[+-]?\d+")),
        ]
        for name, allowed, mask in checks:
            bad = df.loc[mask, col] if name != checks[2][0] else raw_tokens.loc[mask, col]
            rows.append({
                "column": col,
                "check": name,
                "allowed": allowed,
                "n_violating_rows": int(mask.sum()),
                "violating_values": _codes_str(sorted(pd.unique(bad).tolist())) if mask.any() else "",
                "status": "VIOLATION" if mask.any() else "OK (no violations)",
            })
    return pd.DataFrame(rows)


def duplicate_analysis(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    n = len(df)
    X = df.drop(columns=[TARGET_COLUMN])
    feat_cols = list(X.columns)

    exact_dup = df.duplicated(keep="first")
    exact_any = df.duplicated(keep=False)
    xdup = X.duplicated(keep="first")
    xany = X.duplicated(keep=False)

    grp = df.groupby(feat_cols, sort=False)[TARGET_COLUMN]
    stats = grp.agg(n_rows="size", n_labels="nunique").reset_index()
    conflict = stats[stats["n_labels"] > 1]
    rows_in_conflict = int(conflict["n_rows"].sum())

    full_groups = df.groupby(list(df.columns), sort=False).size()
    dup_group_sizes = full_groups[full_groups > 1]

    # conflicting groups detail
    first_idx = X.reset_index().groupby(feat_cols, sort=False)["index"].min()
    detail = []
    for _, r in conflict.iterrows():
        key = tuple(r[c] for c in feat_cols)
        mask = (X == pd.Series(key, index=feat_cols)).all(axis=1)
        labels = df.loc[mask, TARGET_COLUMN]
        rec = {c: int(v) for c, v in zip(feat_cols, key)}
        rec.update({
            "n_rows": int(mask.sum()),
            "n_result_-1": int((labels == -1).sum()),
            "n_result_1": int((labels == 1).sum()),
            "first_row_index_0based": int(first_idx.loc[key]),
            "row_indices_0based": " ".join(map(str, df.index[mask].tolist())),
        })
        detail.append(rec)
    conflict_df = pd.DataFrame(detail)
    if not conflict_df.empty:
        lead = ["n_rows", "n_result_-1", "n_result_1", "first_row_index_0based"]
        conflict_df = conflict_df[lead + feat_cols + ["row_indices_0based"]].sort_values(
            ["n_rows", "first_row_index_0based"], ascending=[False, True])

    # identical / negated feature columns
    ident, negated = [], []
    for i, a in enumerate(feat_cols):
        for b in feat_cols[i + 1:]:
            if X[a].equals(X[b]):
                ident.append(f"{a}=={b}")
            elif X[a].equals(-X[b]):
                negated.append(f"{a}==-{b}")

    metrics = [
        ("n_rows", n, "Total rows in the dataset."),
        ("n_unique_rows_features_plus_target", int((~exact_dup).sum()), "Distinct rows considering all 31 columns."),
        ("n_exact_duplicate_rows_beyond_first", int(exact_dup.sum()), "Rows identical (all 31 columns) to an earlier row."),
        ("n_rows_involved_in_exact_duplication", int(exact_any.sum()), "Rows that have at least one identical twin (incl. first occurrence)."),
        ("n_exact_duplicate_groups", int(len(dup_group_sizes)), "Distinct row patterns occurring more than once."),
        ("max_exact_duplicate_group_size", int(dup_group_sizes.max()) if len(dup_group_sizes) else 0, "Largest number of identical copies of one row."),
        ("n_unique_feature_vectors", int((~xdup).sum()), "Distinct combinations of the 30 features (target ignored)."),
        ("n_feature_vector_duplicates_beyond_first", int(xdup.sum()), "Rows whose 30-feature vector equals an earlier row's."),
        ("n_rows_with_repeated_feature_vector", int(xany.sum()), "Rows whose feature vector occurs more than once."),
        ("n_feature_vectors_with_conflicting_labels", int(len(conflict)), "Feature vectors that occur with BOTH Result codes."),
        ("n_rows_in_conflicting_label_groups", rows_in_conflict, "Rows belonging to those conflicting feature vectors."),
        ("n_identical_feature_column_pairs", len(ident), "; ".join(ident) or "none"),
        ("n_negated_feature_column_pairs", len(negated), "; ".join(negated) or "none"),
    ]
    summary_df = pd.DataFrame(
        [{"metric": m, "value": v, "pct_of_rows": _pct(v / n) if m.startswith("n_") and "pairs" not in m and "groups" not in m and m != "n_rows" else "",
          "description": d} for m, v, d in metrics]
    )
    size_hist = dup_group_sizes.value_counts().sort_index()
    info = {m: v for m, v, _ in metrics}
    info["exact_duplicate_group_size_histogram"] = {int(k): int(v) for k, v in size_hist.items()}
    return summary_df, conflict_df, info


def target_association(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    y = df[TARGET_COLUMN]
    n = len(df)
    assoc_rows, ct_rows = [], []
    for col in df.columns.drop(TARGET_COLUMN):
        ct = pd.crosstab(df[col], y)
        v = float(association(ct.to_numpy(), method="cramer", correction=False))
        mi_bits = float(mutual_info_score(df[col], y)) / np.log(2)
        p1 = (ct[1] / ct.sum(axis=1)) if 1 in ct.columns else ct.iloc[:, 0] * 0
        majority_correct = int(ct.max(axis=1).sum())
        pure = [f"{code} (n={int(ct.loc[code].sum())}, 100% Result={int(ct.loc[code].idxmax())})"
                for code in ct.index if (ct.loc[code] > 0).sum() == 1]
        pure_large = [code for code in ct.index
                      if (ct.loc[code] > 0).sum() == 1 and ct.loc[code].sum() >= PURE_CODE_MIN_ROWS]
        diff = float(p1.loc[ct.index.max()] - p1.loc[ct.index.min()])
        polarity = ("higher code -> higher P(Result=1)" if diff > POLARITY_TOL else
                    "higher code -> lower P(Result=1)" if diff < -POLARITY_TOL else
                    f"no difference (|diff| <= {POLARITY_TOL})")
        reasons = []
        if v >= HIGH_ASSOCIATION_V:
            reasons.append(f"Cramer's V >= {HIGH_ASSOCIATION_V}")
        if pure_large:
            reasons.append(f"code(s) {pure_large} with >= {PURE_CODE_MIN_ROWS} rows map to a single class")
        assoc_rows.append({
            "feature": col,
            "cramers_v_with_target": round(v, 4),
            "mutual_information_bits": round(mi_bits, 4),
            "single_feature_majority_rule_accuracy_pct": _pct(majority_correct / n),
            "p_result_1_at_min_code": round(float(p1.loc[ct.index.min()]), 4),
            "p_result_1_at_max_code": round(float(p1.loc[ct.index.max()]), 4),
            "p_diff_max_minus_min_code": round(diff, 4),
            "polarity": polarity,
            "pure_codes": "; ".join(pure),
            "flag_for_manual_review": bool(reasons),
            "flag_reasons": "; ".join(reasons),
        })
        for code in ct.index:
            n_code = int(ct.loc[code].sum())
            ct_rows.append({
                "feature": col, "code": int(code), "n_rows": n_code,
                "pct_of_all_rows": _pct(n_code / n),
                "n_result_-1": int(ct.loc[code].get(-1, 0)),
                "n_result_1": int(ct.loc[code].get(1, 0)),
                "pct_result_1_within_code": _pct(ct.loc[code].get(1, 0) / n_code),
            })
    assoc = pd.DataFrame(assoc_rows).sort_values("cramers_v_with_target", ascending=False)
    return assoc, pd.DataFrame(ct_rows)


def pairwise_cramers_v(X: pd.DataFrame) -> pd.DataFrame:
    cols = list(X.columns)
    mat = pd.DataFrame(np.eye(len(cols)), index=cols, columns=cols)
    for i, a in enumerate(cols):
        for b in cols[i + 1:]:
            ct = pd.crosstab(X[a], X[b]).to_numpy()
            v = float(association(ct, method="cramer", correction=False))
            mat.loc[a, b] = mat.loc[b, a] = round(v, 4)
    return mat


def row_order_check(df: pd.DataFrame, n_bins: int = 10) -> tuple[pd.DataFrame, dict]:
    y = df[TARGET_COLUMN].to_numpy()
    bins = np.array_split(np.arange(len(y)), n_bins)
    rows = [{"row_block": i + 1, "first_row_0based": int(b[0]), "last_row_0based": int(b[-1]),
             "n_rows": len(b), "pct_result_1": _pct((y[b] == 1).mean())} for i, b in enumerate(bins)]
    runs = np.diff(np.flatnonzero(np.diff(np.r_[-99, y, -99]) != 0))
    info = {"longest_run_same_label": int(runs.max()), "n_label_runs": int(len(runs)),
            "expected_runs_if_random_order": round(1 + 2 * (y == 1).sum() * (y == -1).sum() / len(y), 1)}
    return pd.DataFrame(rows), info


def old_arff_inventory(main_domains: dict) -> dict:
    """Header-level facts about the hidden .old.arff shipped in the UCI zip (not used)."""
    if not RAW_OLD_ARFF.exists():
        return {"present": False}
    hdr = parse_arff_header(RAW_OLD_ARFF)
    raw = read_arff_raw_text(RAW_OLD_ARFF)
    diffs = {a: {"old": hdr.domains[a], "training": main_domains.get(a)}
             for a in hdr.attributes if sorted(hdr.domains[a] or []) != sorted(main_domains.get(a) or [])}
    return {
        "present": True,
        "path": relpath(RAW_OLD_ARFF),
        "sha256": sha256_file(RAW_OLD_ARFF),
        "relation": hdr.relation,
        "n_rows": int(len(raw)),
        "n_attributes": len(hdr.attributes),
        "same_attribute_names_and_order": hdr.attributes == list(main_domains.keys()),
        "target_value_counts": {k: int(v) for k, v in raw[TARGET_COLUMN].value_counts().items()},
        "n_exact_duplicate_rows_beyond_first": int(raw.duplicated().sum()),
        "attributes_with_different_declared_domain": diffs,
    }


# --------------------------------------------------------------------------- #
# Plots
# --------------------------------------------------------------------------- #
def _style_axes(ax):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color("#bdbdbd")
    ax.tick_params(colors=TEXT_SECONDARY, labelsize=9)


def plot_class_distribution(class_df: pd.DataFrame, path) -> None:
    fig, ax = plt.subplots(figsize=(6.0, 4.0), dpi=300)
    codes = class_df[TARGET_COLUMN].tolist()
    counts = class_df["count"].tolist()
    pcts = class_df["percent"].tolist()
    colors = [CODE_COLORS[c] for c in codes]
    xs = np.arange(len(codes))
    bars = ax.bar(xs, counts, width=0.55, color=colors, edgecolor="white", linewidth=2, zorder=3)
    for b, c, p in zip(bars, counts, pcts):
        ax.text(b.get_x() + b.get_width() / 2, b.get_height() + max(counts) * 0.015,
                f"{c:,}  ({p:.2f}%)", ha="center", va="bottom", fontsize=10, color=TEXT_PRIMARY)
    ax.set_xticks(xs, [f"Result = {c}" for c in codes])
    ax.set_ylabel("Number of rows", color=TEXT_PRIMARY, fontsize=10)
    ax.set_ylim(0, max(counts) * 1.15)
    ax.yaxis.grid(True, color=GRID, linewidth=0.8, zorder=0)
    ax.set_axisbelow(True)
    _style_axes(ax)
    ax.set_title(f"Class distribution of target 'Result' (n = {sum(counts):,})",
                 fontsize=11, color=TEXT_PRIMARY, loc="left")
    fig.text(0.01, 0.01, "Source: UCI Phishing Websites, Training Dataset.arff. "
             "Class-code meanings are not stated in the DOCX or on the UCI page.",
             fontsize=7, color=TEXT_SECONDARY)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(path, dpi=300)
    plt.close(fig)


def plot_feature_value_distributions(profile: pd.DataFrame, path) -> None:
    feats = profile[profile["role"] == "feature"].iloc[::-1]
    fig, ax = plt.subplots(figsize=(8.5, 10.0), dpi=300)
    y = np.arange(len(feats))
    left = np.zeros(len(feats))
    for code in (-1, 0, 1):
        share = feats[f"pct_{code}"].to_numpy()
        ax.barh(y, share, left=left, height=0.7, color=CODE_COLORS[code],
                edgecolor="white", linewidth=1.5, label=f"code {code}", zorder=3)
        for yi, (l, s) in enumerate(zip(left, share)):
            if s >= 7:
                ax.text(l + s / 2, yi, f"{s:.0f}", ha="center", va="center", fontsize=6.5,
                        color="white" if code == -1 else TEXT_PRIMARY)
        left += share
    ax.set_yticks(y, feats["column"].tolist(), fontsize=8)
    ax.set_ylim(-0.6, len(feats) - 0.4)
    ax.set_xlim(0, 100)
    ax.set_xlabel("Share of rows (%)", color=TEXT_PRIMARY, fontsize=9)
    ax.xaxis.grid(True, color=GRID, linewidth=0.8, zorder=0)
    _style_axes(ax)
    ax.legend(ncol=3, loc="lower left", bbox_to_anchor=(0, 1.0), frameon=False, fontsize=8.5)
    ax.set_title("Observed code shares per feature (n = 11,055 rows)\n", fontsize=11,
                 color=TEXT_PRIMARY, loc="left")
    fig.text(0.01, 0.005, "Labels show % (omitted below 7%). Exact counts: feature_profile.csv. "
             "Codes are category codes, not measurements.", fontsize=7, color=TEXT_SECONDARY)
    fig.tight_layout(rect=(0, 0.015, 1, 1))
    fig.savefig(path, dpi=300)
    plt.close(fig)


# --------------------------------------------------------------------------- #
# Markdown report
# --------------------------------------------------------------------------- #
def _md_table(df: pd.DataFrame) -> str:
    cols = list(df.columns)
    out = ["| " + " | ".join(map(str, cols)) + " |", "|" + "---|" * len(cols)]
    for row in df.astype(object).itertuples(index=False):  # object dtype keeps ints as ints
        out.append("| " + " | ".join(str(v).replace("|", "\\|") for v in row) + " |")
    return "\n".join(out)


def write_markdown(s: dict, profile, class_df, dup_df, viol_df, assoc, pair_top, order_df, path) -> None:
    n = s["shape"]["rows"]
    feats = profile[profile["role"] == "feature"]
    mismatch = feats[feats["n_codes_equals_n_docx_outcomes"] == False]  # noqa: E712
    near_const = feats[feats["near_constant_flag"]]
    rare = feats[feats["rare_level_flag"]]
    flagged = assoc[assoc["flag_for_manual_review"]]
    neg = assoc[assoc["polarity"].str.contains("lower")]
    zero = assoc[assoc["polarity"].str.startswith("no difference")]
    n_viol = int(viol_df["n_violating_rows"].sum())
    d = s["duplicates"]
    old = s["old_arff_inventory"]

    L = []
    add = L.append
    add("# Phase 1 — Dataset audit: UCI Phishing Websites")
    add("")
    add(f"Auto-generated by `python -m src.data.audit` on {s['generated_utc']}. **Do not edit by hand.** "
        "All numbers are computed from the data files. This report is factual inspection output, "
        "not a scientific interpretation.")
    add("")
    add("## 1. Inputs and provenance")
    add("")
    add("| File | SHA-256 | Unchanged since Phase 1 start |")
    add("|---|---|---|")
    for name, info in s["raw_files"].items():
        add(f"| `{info['path']}` | `{info['sha256']}` | {info['unchanged']} |")
    add(f"| `{relpath(PROCESSED_CSV)}` | `{s['processed_csv_sha256']}` | (generated) |")
    add("")
    add(f"The processed CSV was re-checked against the scipy ARFF loader: identical = **{s['csv_equals_arff_loader']}**.")
    add("")
    add("## 2. Shape and schema")
    add("")
    add(f"- ARFF relation: `{s['arff_relation']}`")
    add(f"- Rows: **{n:,}**; columns: **{s['shape']['columns']}** (30 features + target `{TARGET_COLUMN}`)")
    add("- All 31 attributes are declared **nominal** in the ARFF; all labels are integer literals. "
        "They are stored as `int64` category codes. They are not continuous measurements.")
    add(f"- Code sets: {s['code_set_counts']}")
    add("")
    add("## 3. Target variable")
    add("")
    add(_md_table(class_df))
    add("")
    for note in TARGET_NOTES:
        add(f"- {note}")
    add(f"- Majority-class share: {class_df['percent'].max():.2f}% (baseline reference only).")
    add("")
    add("![Class distribution](class_distribution.png)")
    add("")
    add("## 4. Missing values")
    add("")
    add(f"- NaN cells in the loaded data: **{s['missing']['total_missing_cells']}**.")
    add(f"- Raw ARFF tokens that are `?`, empty or not integer literals: **{s['missing']['raw_non_integer_tokens']}**.")
    add("- No code is documented in the DOCX as meaning 'missing'. Code `0` is documented only as "
        "the middle ('Suspicious') outcome of some 3-outcome rules. It is not treated as missing.")
    add("- Details: `missing_values.csv`.")
    add("")
    add("## 5. Domain checks")
    add("")
    add(f"- Values outside the ARFF-declared domains, outside {{-1,0,1}}, or unparseable: **{n_viol}** "
        f"(all {len(viol_df)} column x check combinations OK). See `domain_violations.csv`.")
    add(f"- **DOCX vs ARFF cardinality mismatches** (number of rule outcomes != number of codes): "
        f"{len(mismatch)} feature(s):")
    for _, r in mismatch.iterrows():
        add(f"  - `{r['column']}`: DOCX rule outcomes = {r['n_docx_rule_outcomes']} "
            f"({r['docx_rule_outcomes']}); ARFF codes = {r['arff_declared_codes']}")
    add("- `Redirect` is the only attribute coded {0, 1}. All other binary attributes use {-1, 1}.")
    add("- The DOCX never states which numeric code corresponds to which outcome label "
        "(Legitimate / Suspicious / Phishing). See `docs/dataset_feature_dictionary.md`.")
    add("")
    add("## 6. Per-feature profile")
    add("")
    add("Full table: `feature_profile.csv`. Value shares: `feature_value_distributions.png`.")
    add("")
    add(_md_table(feats[["column", "observed_codes", "count_-1", "count_0", "count_1",
                         "most_frequent_pct", "least_frequent_pct"]]))
    add("")
    add(f"- Near-constant (most frequent code >= {NEAR_CONSTANT_SHARE:.0%} of rows): "
        + (", ".join(f"`{c}` ({p}%)" for c, p in zip(near_const['column'], near_const['most_frequent_pct'])) or "none"))
    add(f"- Features with a rare code (< {RARE_LEVEL_SHARE:.0%} of rows): "
        + ", ".join(f"`{c}` (code {k}: {p}%)" for c, k, p in
                    zip(rare['column'], rare['least_frequent_code'], rare['least_frequent_pct'])))
    add("- Constant features (1 unique value): "
        + (", ".join(feats.loc[feats['n_unique'] == 1, 'column']) or "none"))
    add("")
    add("![Feature value distributions](feature_value_distributions.png)")
    add("")
    add("## 7. Duplicates and label conflicts")
    add("")
    add(_md_table(dup_df))
    add("")
    add(f"- Exact-duplicate group sizes (copies -> number of groups): {d['exact_duplicate_group_size_histogram']}")
    add("- The data contains no URL or website identifier. So it cannot be checked whether identical "
        "rows are the same website collected twice or different websites with identical encoded features.")
    add("- Conflicting-label feature vectors: `conflicting_label_groups.csv`.")
    add("")
    add("## 8. Feature-target association (descriptive, full dataset)")
    add("")
    add("> These statistics use the full dataset. They are for description only. **They must not be "
        "used for feature selection or other modelling decisions** before a proper train/test split.")
    add("")
    add(_md_table(assoc[["feature", "cramers_v_with_target", "mutual_information_bits",
                         "single_feature_majority_rule_accuracy_pct", "p_result_1_at_min_code",
                         "p_result_1_at_max_code", "polarity", "pure_codes"]]))
    add("")
    add(f"- Polarity is not uniform across features. {len(neg)} feature(s) have **higher code -> lower "
        "P(Result=1)**: " + ", ".join(f"`{c}`" for c in neg["feature"]) + ".")
    add(f"- {len(zero)} feature(s) show no marginal difference between their lowest and highest code: "
        + (", ".join(f"`{c}`" for c in zero["feature"]) or "none") + ".")
    add("- Logical consequence (not an interpretation): suppose one code->label mapping applied to all "
        "features, and each feature's DOCX 'Phishing' outcome were positively associated with the same "
        "Result class. Then all features would show the same polarity. They do not. At least one of these "
        "assumptions therefore fails for some features. This needs manual review before any code is "
        "given a semantic label.")
    add("- Per-code class counts: `feature_target_crosstab.csv`.")
    add("")
    add("## 9. Items for manual investigation (potential leakage / suspicious predictors)")
    add("")
    add("None of these is confirmed leakage. Each item lists the evidence and what is still unknown.")
    add("")
    items = []
    items.append(f"**Duplicated rows across future splits.** {d['n_exact_duplicate_rows_beyond_first']:,} rows "
        f"({d['n_exact_duplicate_rows_beyond_first'] / n:.1%}) exactly repeat an earlier row. With a "
        "random row-level split, identical rows can land in both training and test sets. Test scores "
        "would then partly measure memorisation. The split strategy (deduplicate / group-aware) is an "
        "open Phase 2 decision.")
    items.append(f"**Conflicting labels.** {d['n_feature_vectors_with_conflicting_labels']} feature vectors "
        f"({d['n_rows_in_conflicting_label_groups']} rows) occur with both Result codes. No classifier "
        "using only these 30 features can be correct on all of these rows.")
    for _, r in flagged.iterrows():
        items.append(f"**`{r['feature']}`**: {r['flag_reasons']} (Cramer's V = {r['cramers_v_with_target']}, "
            f"single-feature majority-rule accuracy = {r['single_feature_majority_rule_accuracy_pct']}%). "
            "Strong association alone is not leakage. Check how the feature was produced.")
    items.append("**`Statistical_report`**: built from PhishTank 'Top 10' statistics (DOCX). The UCI page states "
        "that the data were collected mainly from the PhishTank archive. The feature may share a source with "
        "the labels. Not verifiable from the available files.")
    items.append("**Thresholds derived from 'our dataset'.** The DOCX says several rule thresholds were chosen by "
        "reviewing the authors' dataset (e.g. URL length 54/75, domain age 6 months, redirect counts, "
        "Alexa rank 100,000). The discretisation was therefore already fitted before we receive the "
        "data, possibly with label knowledge. We cannot undo this. It should be noted as a limitation.")
    items.append("**Time-dependent external lookups** (`web_traffic`/Alexa, `Page_Rank`, `Google_Index`, "
        "`DNSRecord`, `age_of_domain`, `Domain_registeration_length`, `Abnormal_URL`/WHOIS): measured at "
        "collection time. They cannot be recomputed from the DOCX today.")
    for k, item in enumerate(items, start=1):
        add(f"{k}. {item}")
    add("")
    add("## 10. Row order")
    add("")
    add(_md_table(order_df))
    add("")
    ro = s["row_order"]
    add(f"- Label runs: {ro['n_label_runs']} (expected under random order: about {ro['expected_runs_if_random_order']}); "
        f"longest run of identical labels: {ro['longest_run_same_label']}.")
    add("- Relevant for any un-shuffled split or un-shuffled K-fold in later phases.")
    add("")
    add("## 11. Feature-feature redundancy")
    add("")
    add(f"Pairs with Cramer's V >= {HIGH_PAIR_V} (full matrix: `feature_pairwise_cramers_v.csv`):")
    add("")
    add(_md_table(pair_top) if len(pair_top) else "_No pair reaches the threshold._")
    add("")
    add("## 12. Other file in the UCI folder: `.old.arff`")
    add("")
    if old.get("present"):
        add(f"- Hidden file shipped in the official UCI zip (listed on the UCI page as '.old.arff'). It is **not used**.")
        add(f"- Relation `{old['relation']}`; {old['n_rows']:,} rows; {old['n_attributes']} attributes; "
            f"same names and order as the training file: {old['same_attribute_names_and_order']}.")
        add(f"- Target counts: {old['target_value_counts']}; exact duplicate rows: {old['n_exact_duplicate_rows_beyond_first']}.")
        add(f"- {len(old['attributes_with_different_declared_domain'])} attributes have a different declared "
            "code set from `Training Dataset.arff`. Many binary attributes there are coded {0, 1} instead of {-1, 1}. "
            "No documentation explains the relation between the two files. Details: `dataset_summary.json`.")
    add("")
    add("## 13. Generated files")
    add("")
    for f in s["artifacts"]:
        add(f"- `{f}`")
    add("")
    path.write_text("\n".join(L), encoding="utf-8")


# --------------------------------------------------------------------------- #
def main() -> int:
    AUDIT_DIR.mkdir(parents=True, exist_ok=True)
    header = parse_arff_header(RAW_ARFF)
    domains = header.domains
    df = load_processed_csv(PROCESSED_CSV)
    arff_df = load_arff(RAW_ARFF)
    raw_tokens = read_arff_raw_text(RAW_ARFF)
    docx = docx_outcomes_by_feature()

    profile = feature_profile(df, domains, docx)
    profile["n_docx_rule_outcomes"] = profile["n_docx_rule_outcomes"].astype("Int64")
    profile.to_csv(AUDIT_DIR / "feature_profile.csv", index=False)

    vc = df[TARGET_COLUMN].value_counts().sort_index()
    class_df = pd.DataFrame({TARGET_COLUMN: vc.index.astype(int), "count": vc.values,
                             "percent": [round(100 * v / len(df), 2) for v in vc.values],
                             "documented_meaning": "not stated in DOCX or on UCI page"})
    class_df.to_csv(AUDIT_DIR / "class_distribution.csv", index=False)

    raw_bad = ~raw_tokens.apply(lambda s: s.astype(str).str.fullmatch(r"[+-]?\d+"))
    miss_df = pd.DataFrame({
        "column": df.columns,
        "n_missing_nan": df.isna().sum().values,
        "pct_missing_nan": [_pct(v / len(df)) for v in df.isna().sum().values],
        "n_raw_question_mark_tokens": (raw_tokens == "?").sum().values,
        "n_raw_empty_tokens": (raw_tokens == "").sum().values,
        "n_raw_non_integer_tokens": raw_bad.sum().values,
        "docx_defines_a_missing_code": False,
    })
    miss_df.to_csv(AUDIT_DIR / "missing_values.csv", index=False)

    dup_df, conflict_df, dup_info = duplicate_analysis(df)
    dup_df.to_csv(AUDIT_DIR / "duplicate_summary.csv", index=False)
    conflict_df.to_csv(AUDIT_DIR / "conflicting_label_groups.csv", index=False)

    viol_df = domain_violation_checks(df, raw_tokens, domains)
    viol_df.to_csv(AUDIT_DIR / "domain_violations.csv", index=False)

    doc_cons = profile[profile["role"] == "feature"][
        ["column", "docx_heading", "n_docx_rule_outcomes", "docx_rule_outcomes",
         "arff_declared_codes", "observed_codes", "n_codes_equals_n_docx_outcomes"]]
    doc_cons.to_csv(AUDIT_DIR / "documentation_consistency.csv", index=False)

    assoc, ct = target_association(df)
    assoc.to_csv(AUDIT_DIR / "feature_target_association.csv", index=False)
    ct.to_csv(AUDIT_DIR / "feature_target_crosstab.csv", index=False)

    X = df.drop(columns=[TARGET_COLUMN])
    pair = pairwise_cramers_v(X)
    pair.to_csv(AUDIT_DIR / "feature_pairwise_cramers_v.csv")
    iu = np.triu_indices(len(pair), k=1)
    pair_long = pd.DataFrame({"feature_a": pair.index[iu[0]], "feature_b": pair.columns[iu[1]],
                              "cramers_v": pair.to_numpy()[iu]})
    pair_top = pair_long[pair_long["cramers_v"] >= HIGH_PAIR_V].sort_values("cramers_v", ascending=False)

    order_df, order_info = row_order_check(df)
    order_df.to_csv(AUDIT_DIR / "row_order_class_balance.csv", index=False)

    plot_class_distribution(class_df, AUDIT_DIR / "class_distribution.png")
    plot_feature_value_distributions(profile, AUDIT_DIR / "feature_value_distributions.png")

    code_sets = profile.groupby("arff_declared_codes")["column"].apply(list).to_dict()
    raw_files = {}
    for name, expected in RAW_SHA256.items():
        h = sha256_file(RAW_DIR / name)
        raw_files[name] = {"path": relpath(RAW_DIR / name), "sha256": h, "unchanged": h == expected}

    artifacts = sorted(relpath(p) for p in AUDIT_DIR.iterdir() if p.is_file())
    artifacts = sorted(set(artifacts) | {relpath(AUDIT_DIR / "dataset_audit.md"),
                                         relpath(AUDIT_DIR / "dataset_summary.json")})
    summary = {
        "generated_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "generator": "python -m src.data.audit",
        "raw_files": raw_files,
        "processed_csv": relpath(PROCESSED_CSV),
        "processed_csv_sha256": sha256_file(PROCESSED_CSV),
        "csv_equals_arff_loader": bool(df.equals(arff_df)),
        "arff_relation": header.relation,
        "shape": {"rows": int(len(df)), "columns": int(df.shape[1]), "n_features": int(df.shape[1] - 1)},
        "feature_names": list(X.columns),
        "target": {"column": TARGET_COLUMN,
                   "classes": [int(c) for c in vc.index],
                   "counts": {str(int(k)): int(v) for k, v in vc.items()},
                   "percent": {str(int(k)): round(100 * v / len(df), 2) for k, v in vc.items()},
                   "documented_meaning": None,
                   "notes": TARGET_NOTES},
        "code_set_counts": {k: len(v) for k, v in code_sets.items()},
        "code_sets": code_sets,
        "missing": {"total_missing_cells": int(df.isna().sum().sum()),
                    "raw_non_integer_tokens": int(raw_bad.sum().sum())},
        "domain_violations_total": int(viol_df["n_violating_rows"].sum()),
        "docx_arff_cardinality_mismatches": doc_cons.loc[
            doc_cons["n_codes_equals_n_docx_outcomes"] == False, "column"].tolist(),  # noqa: E712
        "near_constant_features": profile.loc[profile["near_constant_flag"], "column"].tolist(),
        "features_with_rare_code": profile.loc[(profile["role"] == "feature") & profile["rare_level_flag"], "column"].tolist(),
        "constant_features": profile.loc[profile["n_unique"] == 1, "column"].tolist(),
        "duplicates": dup_info,
        "association_flagged_for_review": assoc.loc[assoc["flag_for_manual_review"], "feature"].tolist(),
        "features_with_inverse_polarity": assoc.loc[assoc["polarity"].str.contains("lower"), "feature"].tolist(),
        "features_with_no_marginal_difference": assoc.loc[assoc["polarity"].str.startswith("no difference"), "feature"].tolist(),
        "high_feature_pairs_cramers_v": pair_top.to_dict(orient="records"),
        "row_order": order_info,
        "old_arff_inventory": old_arff_inventory(domains),
        "thresholds": {"near_constant_share": NEAR_CONSTANT_SHARE, "rare_level_share": RARE_LEVEL_SHARE,
                       "high_association_cramers_v": HIGH_ASSOCIATION_V,
                       "pure_code_min_rows": PURE_CODE_MIN_ROWS, "high_pair_cramers_v": HIGH_PAIR_V},
        "artifacts": artifacts,
    }
    (AUDIT_DIR / "dataset_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    write_markdown(summary, profile, class_df, dup_df, viol_df, assoc, pair_top, order_df,
                   AUDIT_DIR / "dataset_audit.md")

    print(f"Audit written to {relpath(AUDIT_DIR)}/ ({len(artifacts)} files)")
    print(f"  rows={len(df)}, features={X.shape[1]}, classes={ {int(k): int(v) for k, v in vc.items()} }")
    print(f"  exact duplicate rows={dup_info['n_exact_duplicate_rows_beyond_first']}, "
          f"conflicting feature vectors={dup_info['n_feature_vectors_with_conflicting_labels']}")
    print(f"  domain violations={summary['domain_violations_total']}, missing cells={summary['missing']['total_missing_cells']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
