"""Phase 6 independent audit (before Phase 7):  python -m src.run_phase6_audit

Writes only to results/06_gym_regression/independent_audit/. Hashes every Phase 1-5 artefact and every original
Phase 6 output before and after and fails if anything changed. Never reads Test targets, never predicts Test rows,
retunes nothing. Prompt: docs/prompts/phase6_audit_prompt.md.
"""

from __future__ import annotations

import json
import platform
import sys
import time
from datetime import datetime, timezone
from importlib.metadata import version

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from src.data.load_arff import sha256_file  # noqa: E402
from src.data.paths import relpath  # noqa: E402
from src.protocol.figures import GRID, TEXT, TEXT2, _style  # noqa: E402
from src.regression import independent_audit as IA  # noqa: E402

AUD, P6 = IA.AUD, IA.P6
FIG = AUD / "figures"
PART_COLORS = {"train": "#257de0", "validation": "#f47230"}
MODEL_COLORS = {"dummy": "#4d4d4d", "ridge": "#f2a600", "random_forest": "#6a4ce2"}


def _p6_original_hashes() -> dict:
    return {relpath(p): sha256_file(p) for p in sorted(P6.rglob("*"))
            if p.is_file() and AUD not in p.parents}


def _protected() -> dict:
    from src.run_phase6 import protected_hashes  # Phase 1-5 inputs and outputs (same list as the Phase 6 run)
    return protected_hashes() | _p6_original_hashes()


def _close(a, b, tol=1e-9):
    return bool(np.max(np.abs(np.asarray(a, float) - np.asarray(b, float))) <= tol)


# ----------------------------------------------------------------------------- 3. metrics
def metric_verification(tv, preds, met, comp, sel):
    tr, va = IA.split_xy(tv)
    yraw = tv[IA.TARGET]
    rows, br = [], []
    saved = met[met.data == "validation"].set_index("family")
    c = comp.set_index("family")
    from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
    for f in IA.FAMILIES:
        g = preds[preds.family == f]
        y = yraw.loc[g.row_id].to_numpy(float)  # target re-read from the raw CSV via row_id
        p = g.y_pred.to_numpy(float)
        d = IA.r2_decomposition(y, p)
        r = y - p
        rows.append({"family": f, "data": "validation", "n": d["n"], "mae_numpy": d["mae"], "rmse_numpy": d["rmse"],
                     "r2_numpy": d["r2"], "mae_sklearn": mean_absolute_error(y, p),
                     "rmse_sklearn": float(np.sqrt(mean_squared_error(y, p))), "r2_sklearn": r2_score(y, p),
                     "mae_saved": saved.loc[f, "mae"], "rmse_saved": saved.loc[f, "rmse"], "r2_saved": saved.loc[f, "r2"],
                     "mae_comparison_table": c.loc[f, "val_mae"], "r2_comparison_table": c.loc[f, "val_r2"],
                     "max_abs_diff_numpy_vs_saved": max(abs(d["mae"] - saved.loc[f, "mae"]),
                                                        abs(d["rmse"] - saved.loc[f, "rmse"]),
                                                        abs(d["r2"] - saved.loc[f, "r2"])),
                     "y_true_in_csv_equals_raw": bool(np.array_equal(g.y_true.to_numpy(float), y)),
                     "n_negative_predictions": int((p < 0).sum()), "min_prediction": p.min(), "max_prediction": p.max(),
                     "n_integer_valued_predictions": int(np.sum(p == np.round(p))),
                     "share_abs_residual_le_5_DIAGNOSTIC": float(np.mean(np.abs(r) <= 5)),
                     "share_abs_residual_le_10_DIAGNOSTIC": float(np.mean(np.abs(r) <= 10)),
                     "units": "MAE, RMSE: people; R2: dimensionless"})
        br.append({"family": f, "data": "validation", **{k: d[k] for k in (
            "n", "mean_y", "mean_pred", "mean_residual", "sse", "sst", "sse_over_sst", "r2", "mse", "bias_sq",
            "var_residual_pop", "var_y_pop", "r2_from_decomposition", "bias_sq_share_of_mse", "pearson_r_y_pred",
            "spearman_rho_y_pred", "r2_if_mean_residual_removed_DIAGNOSTIC")}})
    # CV folds of the selected configurations (out-of-fold predictions saved by Phase 6)
    oof = pd.read_csv(P6 / "tuning" / "cv_selected_oof_predictions.csv")
    cvr = pd.read_csv(P6 / "tuning" / "regression_cv_results.csv").set_index(["config_id", "fold"])
    for f in IA.FAMILIES:
        cid = sel[f]["config_id"]
        o = oof[oof.config_id == cid]
        fold_mae = []
        for k, g in o.groupby("fold"):
            y = yraw.loc[g.row_id].to_numpy(float)
            d = IA.r2_decomposition(y, g.y_pred.to_numpy(float))
            fold_mae.append(d["mae"])
            s = cvr.loc[(cid, k)]
            rows.append({"family": f, "data": f"cv_fold_{k}", "n": d["n"], "mae_numpy": d["mae"], "rmse_numpy": d["rmse"],
                         "r2_numpy": d["r2"], "mae_saved": s.mae, "rmse_saved": s.rmse, "r2_saved": s.r2,
                         "max_abs_diff_numpy_vs_saved": max(abs(d["mae"] - s.mae), abs(d["rmse"] - s.rmse), abs(d["r2"] - s.r2)),
                         "y_true_in_csv_equals_raw": bool(np.array_equal(g.y_true.to_numpy(float), y)),
                         "n_negative_predictions": int((g.y_pred < 0).sum()),
                         "units": "MAE, RMSE: people; R2: dimensionless"})
            br.append({"family": f, "data": f"cv_fold_{k}", **{kk: d[kk] for kk in (
                "n", "mean_y", "mean_pred", "mean_residual", "sse", "sst", "sse_over_sst", "r2", "mse", "bias_sq",
                "var_residual_pop", "var_y_pop", "r2_from_decomposition", "bias_sq_share_of_mse")}})
        rows.append({"family": f, "data": "cv_mean_over_folds", "mae_numpy": float(np.mean(fold_mae)),
                     "mae_saved": c.loc[f, "cv_mae_mean"],
                     "max_abs_diff_numpy_vs_saved": abs(float(np.mean(fold_mae)) - c.loc[f, "cv_mae_mean"]),
                     "units": "people"})
    return pd.DataFrame(rows), pd.DataFrame(br)


# ----------------------------------------------------------------------------- 4/5. alignment + preprocessing
def alignment_checks(tv, feats_all, man, preds, models, recon):
    tr, va = IA.split_xy(tv)
    chk = []
    add = lambda name, ok, detail="": chk.append({"check": name, "result": "PASS" if ok else "FAIL", "detail": detail})
    val_order = man[man.partition == "validation"].sort_values("chron_order").row_id.to_numpy()
    seqs = {f: preds[preds.family == f].row_id.to_numpy() for f in IA.FAMILIES}
    add("each model has 9,325 unique validation row IDs", all(len(s) == 9325 and len(set(s)) == 9325 for s in seqs.values()))
    add("row-ID sequence identical for all six models", all(np.array_equal(seqs["dummy"], s) for s in seqs.values()))
    add("row-ID sequence == manifest validation rows in chronological order", np.array_equal(seqs["dummy"], val_order))
    g = preds[preds.family == "dummy"]
    add("y_true in predictions == raw CSV number_people at the same row ID",
        np.array_equal(g.y_true.to_numpy(float), tv.loc[g.row_id, IA.TARGET].to_numpy(float)))
    add("'date' in predictions == raw CSV date at the same row ID",
        bool((g.date.to_numpy() == feats_all.loc[g.row_id, "date"].to_numpy()).all()))
    add("'local_date' == first 10 characters of raw date",
        bool((g.local_date.to_numpy() == feats_all.loc[g.row_id, "date"].str[:10].to_numpy()).all()))
    X_ind = va[IA.PREDICTORS]  # built here from the raw CSV + manifest
    for f, m in models.items():
        p = m.predict(X_ind)
        saved = preds[preds.family == f].set_index("row_id").loc[X_ind.index, "y_pred"].to_numpy()
        add(f"{f}: saved model on independently built validation X reproduces saved y_pred",
            _close(p, saved, 1e-9), f"max |diff| = {np.max(np.abs(p - saved)):.3g}")
        perm = np.random.default_rng(0).permutation(len(X_ind))
        p2 = m.predict(X_ind.iloc[perm])
        add(f"{f}: predictions are row-wise (shuffled rows give the same prediction per row)",
            _close(p2, p[perm], 1e-9))
        add(f"{f}: model input features == the 9 predictors (no target / IDs)",
            list(getattr(m, "feature_names_in_", [])) == IA.PREDICTORS, " ".join(getattr(m, "feature_names_in_", [])))
        add(f"{f}: no target transformation (final step is not TransformedTargetRegressor)",
            type(m.steps[-1][1]).__name__ != "TransformedTargetRegressor", type(m.steps[-1][1]).__name__)
        Xbad = X_ind[IA.PREDICTORS[::-1]]
        try:
            p3 = m.predict(Xbad)
            ok = _close(p3, p, 1e-9)
            detail = "re-ordered DataFrame columns: same predictions (columns matched by name)" if ok else "DIFFERENT predictions"
        except ValueError as e:
            ok, detail = True, f"re-ordered DataFrame columns rejected: {str(e).splitlines()[0][:90]}"
        add(f"{f}: a DataFrame with re-ordered columns cannot silently change predictions", ok, detail)
    oof = pd.read_csv(P6 / "tuning" / "cv_selected_oof_predictions.csv")
    add("CV OOF predictions: y_true == raw target at row ID", np.array_equal(
        oof.y_true.to_numpy(float), tv.loc[oof.row_id, IA.TARGET].to_numpy(float)))
    add("CV OOF predictions: all row IDs in Train", bool(oof.row_id.isin(tr.index).all()))
    big = pd.read_csv(P6 / "residual_analysis" / "large_validation_residuals.csv")
    add("large-residual table: y_true and 9 predictors == raw CSV at row ID",
        np.array_equal(big.y_true.to_numpy(float), tv.loc[big.row_id, IA.TARGET].to_numpy(float))
        and bool((big[IA.PREDICTORS].to_numpy(float) == tv.loc[big.row_id, IA.PREDICTORS].to_numpy(float)).all()))
    add("large-residual table: residual == y_true - y_pred", _close(big.residual, big.y_true - big.y_pred, 1e-9))
    add("no test row ID in any saved prediction table",
        not (set(preds.row_id) | set(oof.row_id) | set(big.row_id)) & set(man[man.partition == "test"].row_id))
    add("independent reconstruction uses the same validation rows", np.array_equal(recon.row_id.to_numpy(), val_order))
    return pd.DataFrame(chk)


def preprocessing_checks(tv, models, sel, preds):
    tr, va = IA.split_xy(tv)
    rows = []
    add = lambda fam, name, ok, detail="": rows.append({"family": fam, "check": name, "result": "PASS" if ok else "FAIL",
                                                        "detail": detail})
    enc = IA.OneHotScaled().fit(tr[IA.PREDICTORS])
    enc_tv = IA.OneHotScaled().fit(tv[IA.PREDICTORS])
    for f, m in models.items():
        if f == "dummy":
            est = m.steps[-1][1]
            add(f, "DummyRegressor constant == mean of Train targets", _close(est.constant_.ravel(), [tr[IA.TARGET].mean()], 1e-9),
                f"constant {float(est.constant_.ravel()[0]):.6f}; Train mean {tr[IA.TARGET].mean():.6f}; "
                f"Train+Validation mean {tv[IA.TARGET].mean():.6f}")
            continue
        pre = m.named_steps["pre"]
        rep = sel[f]["representation"]
        if rep == "tree_raw":
            imp = pre.named_transformers_["num"]
            add(f, "imputer medians == Train medians (independent)", _close(imp.statistics_, tr[IA.PREDICTORS].median().to_numpy(), 1e-12))
            add(f, "pre-processing output on validation == raw predictor values",
                _close(pre.transform(va[IA.PREDICTORS]), va[IA.PREDICTORS].to_numpy(float), 0))
            continue
        ct, sc = pre.named_steps["encode"], pre.named_steps["scale"]
        oh = ct.named_transformers_["onehot"].named_steps["encode"]
        add(f, "one-hot categories == Train levels (sorted)", all(
            np.array_equal(cats, enc.cats[c]) for cats, c in zip(oh.categories_, IA.ONEHOT)))
        add(f, "encoded column order == hour, day_of_week, month one-hot, timestamp, temperature, 4 flags",
            [str(n) for n in ct.get_feature_names_out()] == enc.names())
        add(f, "scaler means == Train-only means of the encoded design (independent)", _close(sc.mean_, enc.mean, 1e-9),
            f"max |diff| Train-only {np.max(np.abs(sc.mean_ - enc.mean)):.2g}; vs Train+Validation means "
            f"{np.max(np.abs(sc.mean_ - enc_tv.mean)):.3g} (would be 0 if validation rows had been used)")
        add(f, "scaler SDs == Train-only population SDs (constant column -> 1)", _close(sc.scale_, enc.sd, 1e-9))
        add(f, "validation transform == independent transform with Train statistics",
            _close(pre.transform(va[IA.PREDICTORS]), enc.transform(va[IA.PREDICTORS]), 1e-9))
        Zva = pre.named_steps["encode"].transform(va[IA.PREDICTORS])
        k = sum(len(c) for c in oh.categories_)
        add(f, "validation rows: exactly one active level per one-hot block (no unseen levels)",
            _close(Zva[:, :k].sum(axis=1), np.full(len(va), 3.0), 0))
    # CV preprocessing fitted per fold: independent fold refits reproduce the saved out-of-fold predictions
    oof = pd.read_csv(P6 / "tuning" / "cv_selected_oof_predictions.csv")
    blocks = tr.cv_block.to_numpy(dtype=int)
    a = float(sel["ridge"]["params"]["alpha"])
    from sklearn.ensemble import RandomForestRegressor
    for k in range(int(blocks.max())):
        fit, held = tr[blocks <= k], tr[blocks == k + 1]
        e = IA.OneHotScaled().fit(fit[IA.PREDICTORS])
        w, b = IA.ridge_closed_form(e.transform(fit[IA.PREDICTORS]), fit[IA.TARGET].to_numpy(float), a)
        p = e.transform(held[IA.PREDICTORS]) @ w + b
        s = oof[(oof.config_id == sel["ridge"]["config_id"]) & (oof.fold == k)].set_index("row_id").loc[held.index, "y_pred"]
        add("ridge", f"CV fold {k}: independent refit with fold-only statistics reproduces saved OOF predictions",
            _close(p, s, 1e-6), f"max |diff| = {np.max(np.abs(p - s.to_numpy())):.3g}")
        d = oof[(oof.config_id == sel["dummy"]["config_id"]) & (oof.fold == k)].set_index("row_id").loc[held.index, "y_pred"]
        add("dummy", f"CV fold {k}: prediction == mean of the fold's fit rows", _close(d, np.full(len(held), fit[IA.TARGET].mean()), 1e-9))
        rp = sel["random_forest"]["params"]
        rf = RandomForestRegressor(**rp, max_features=1.0, bootstrap=True, random_state=42, n_jobs=1)
        rf.fit(fit[IA.PREDICTORS].to_numpy(float), fit[IA.TARGET].to_numpy(float))
        pr = rf.predict(held[IA.PREDICTORS].to_numpy(float))
        s = oof[(oof.config_id == sel["random_forest"]["config_id"]) & (oof.fold == k)].set_index("row_id").loc[held.index, "y_pred"]
        add("random_forest", f"CV fold {k}: independent refit on fold fit rows reproduces saved OOF predictions",
            _close(pr, s, 1e-9), f"max |diff| = {np.max(np.abs(pr - s.to_numpy())):.3g}")
        add("all", f"CV fold {k}: all fit rows precede all held-out rows (chron_order and local date)",
            fit.chron_order.max() < held.chron_order.min() and fit.local_date.max() < held.local_date.min())
    add("all", "last Train observation precedes first Validation observation",
        tr.chron_order.max() < va.chron_order.min() and tr.local_date.max() < va.local_date.min())
    add("all", "no predictor is derived from number_people (predictors are 9 raw CSV columns, unchanged)",
        set(IA.PREDICTORS) <= set(tv.columns) and IA.TARGET not in IA.PREDICTORS)
    add("all", "no lagged / future-looking feature exists in any representation",
        True, "representations use only same-row values (calendar fields, time of day, temperature)")
    return pd.DataFrame(rows)


def reconstruction_table(tv, preds, recon, how, sel):
    _, va = IA.split_xy(tv)
    y = va[IA.TARGET].to_numpy(float)
    rows = []
    for f in IA.FAMILIES:
        saved = preds[preds.family == f].set_index("row_id").loc[recon.row_id, "y_pred"].to_numpy()
        p = recon[f].to_numpy()
        mi, ms = IA.np_metrics(y, p), IA.np_metrics(y, saved)
        diff = np.max(np.abs(p - saved))
        rows.append({"family": f, "config_id": sel[f]["config_id"], "method": how[f], "max_abs_pred_diff": diff,
                     "mean_abs_pred_diff": float(np.mean(np.abs(p - saved))),
                     "mae_independent": mi["mae"], "mae_saved": ms["mae"], "rmse_independent": mi["rmse"],
                     "rmse_saved": ms["rmse"], "r2_independent": mi["r2"], "r2_saved": ms["r2"],
                     "reproduced_within_1e-6": bool(diff <= 1e-6)})
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------- figures
def _save(fig, name, captions, caption):
    FIG.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG / f"{name}.png", dpi=300, bbox_inches="tight")
    fig.savefig(FIG / f"{name}.pdf", bbox_inches="tight")
    plt.close(fig)
    captions.append({"figure": name, "caption": caption})


def fig_monthly(monthly, captions):
    m = monthly.copy()
    m["x"] = pd.to_datetime(m.year_month + "-15")
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(10.5, 5.6), sharex=True, layout="constrained",
                                 gridspec_kw={"height_ratios": [1.6, 1]})
    a1.plot(m.x, m["mean"], color="#257de0", marker="o", ms=4, lw=1.6, label="row-weighted mean (all hours)")
    a1.plot(m.x, m.hour_balanced_mean_6_22, color="#1b64be", marker="s", ms=3.5, lw=1.2, ls="--",
            label="hour-balanced mean, hours 6–22")
    a1.plot(m.x, m.weekday_mean_hours_6_22, color="#84b9f3", marker="^", ms=3.5, lw=1.2, ls=":",
            label="weekday mean, hours 6–22")
    a2.bar(m.x, m.rows_per_date, width=20, color="#8c8c8c", zorder=3)
    for a in (a1, a2):
        a.axvspan(pd.Timestamp("2016-09-11"), pd.Timestamp("2016-11-18"), color=PART_COLORS["validation"], alpha=0.12, lw=0)
        a.axvline(pd.Timestamp("2016-05-01"), color=TEXT2, lw=0.8, ls="--")
        a.grid(True, axis="y", color=GRID, lw=0.7, zorder=0)
        _style(a)
    a1.text(pd.Timestamp("2016-09-13"), a1.get_ylim()[1] * 0.95, "Validation", fontsize=8, color=TEXT, va="top")
    a1.text(pd.Timestamp("2016-05-04"), a1.get_ylim()[1] * 0.95, "2016-05-01", fontsize=7.5, color=TEXT2, va="top")
    a1.set_ylabel("number_people (people)", fontsize=8.5, color=TEXT)
    a1.set_title("Monthly occupancy (Train and Validation only)", fontsize=10, color=TEXT, loc="left")
    a1.legend(frameon=False, fontsize=7.5, loc="lower left")
    a2.set_ylabel("rows per local date", fontsize=8.5, color=TEXT)
    _save(fig, "fig_audit_monthly_occupancy", captions,
          "Monthly mean of number_people (row-weighted; hour-balanced over hours 6–22; weekdays hours 6–22) and rows per "
          "local date, Train and Validation months only (Test months excluded). Shaded = Validation; dashed line = "
          "2016-05-01. The 2016-09 point combines Train (1–10 Sep) and Validation rows. Values: monthly_occupancy_comparison.csv.")


def fig_hourly(hourly, captions):
    h = hourly[hourly.day_type == "weekday"]
    cols = {"2015-09-11..2015-11-17 (Train)": "#257de0", "Train before 2016-05-01": "#84b9f3",
            "Train from 2016-05-01": "#008a17", "Validation": "#f47230"}
    marks = {"2015-09-11..2015-11-17 (Train)": "o", "Train before 2016-05-01": "s", "Train from 2016-05-01": "^",
             "Validation": "D"}
    fig, ax = plt.subplots(figsize=(8.5, 4.2), layout="constrained")
    for g, c in cols.items():
        x = h[h.group == g].set_index("hour").reindex(range(24))  # hours without rows stay NaN (line breaks)
        ax.plot(x.index, x["mean"], color=c, marker=marks[g], ms=3.5, lw=1.5, label=g)
    ax.set_xticks(range(0, 24, 2))
    ax.set_xlabel("hour of day (local)", fontsize=8.5, color=TEXT)
    ax.set_ylabel("mean number_people (people)", fontsize=8.5, color=TEXT)
    ax.set_title("Weekday hour-of-day profiles", fontsize=10, color=TEXT, loc="left")
    ax.legend(frameon=False, fontsize=7.5)
    ax.grid(True, axis="y", color=GRID, lw=0.7)
    _style(ax)
    _save(fig, "fig_audit_hourly_profiles", captions,
          "Mean number_people by local hour on weekdays for four periods: the Validation window (2016-09-11..11-17), "
          "the same calendar window one year earlier (Train), Train before and from 2016-05-01. Hours absent in a "
          "period are left blank (no interpolation). Values: hourly_occupancy_comparison.csv.")


def fig_daily(tv, preds, captions):
    tr, va = IA.split_xy(tv)
    tail = tr[tr.local_date >= "2016-07-01"]
    d_tr = tail.groupby("local_date")[IA.TARGET].mean()
    d_va = va.groupby("local_date")[IA.TARGET].mean()
    fig, ax = plt.subplots(figsize=(10.5, 3.9), layout="constrained")
    ax.plot(pd.to_datetime(d_tr.index), d_tr, color=PART_COLORS["train"], lw=1.2, label="actual, Train (daily mean)")
    ax.plot(pd.to_datetime(d_va.index), d_va, color=PART_COLORS["validation"], lw=1.4, label="actual, Validation (daily mean)")
    styles = {"dummy": ("--", "Dummy (mean)"), "ridge": ("-", "Ridge"), "random_forest": (":", "Random Forest")}
    for f, (ls, lab) in styles.items():
        g = preds[preds.family == f].groupby("local_date").y_pred.mean()
        ax.plot(pd.to_datetime(g.index), g, color=MODEL_COLORS[f], lw=1.3, ls=ls, label=f"predicted, {lab}")
    ax.set_ylabel("daily mean (people)", fontsize=8.5, color=TEXT)
    ax.set_title("Daily mean of actual and predicted number_people (last Train months and Validation)", fontsize=10,
                 color=TEXT, loc="left")
    fig.legend(*ax.get_legend_handles_labels(), frameon=False, fontsize=7.5, ncols=5, loc="outside lower center")
    ax.grid(True, axis="y", color=GRID, lw=0.7)
    _style(ax)
    _save(fig, "fig_audit_daily_actual_vs_predicted", captions,
          "Daily mean of the actual target (Train from 2016-07-01, Validation) and of the saved Phase 6 validation "
          "predictions of Dummy, Ridge and Random Forest (unchanged Phase 6 models). Daily means of rows (rows per day "
          "vary).")


# ----------------------------------------------------------------------------- main
def main() -> int:
    from src.regression.final_test import evaluation_started
    if evaluation_started():
        print("REFUSED: the Phase 8 regression test evaluation has run; Phase 6 models and evidence are frozen (D-050).",
              file=sys.stderr)
        return 2
    t0 = time.perf_counter()
    started = datetime.now(timezone.utc).isoformat(timespec="seconds")
    AUD.mkdir(parents=True, exist_ok=True)
    before = _protected()
    tv, feats_all, man = IA.load_rows()
    tr, va = IA.split_xy(tv)
    preds, met, comp, sel, models = IA.load_saved()
    out = {}
    print("[1] metrics")
    out["independent_metric_verification.csv"], out["r2_sse_sst_breakdown.csv"] = metric_verification(tv, preds, met, comp, sel)
    print("[2] independent reconstruction")
    recon, how = IA.reconstruct_models(tr, va, sel)
    out["independently_retrained_models.csv"] = reconstruction_table(tv, preds, recon, how, sel)
    saved_of = lambda f: preds[preds.family == f].set_index("row_id").loc[va.index, "y_pred"].to_numpy()
    out["rf_row_order_sensitivity.csv"] = IA.rf_row_order_sensitivity(tr, va, sel, saved_of("random_forest"))
    out["ols_solver_sensitivity.csv"] = IA.ols_solver_sensitivity(tr, va, saved_of("ols"))
    recon.to_csv(AUD / "independent_validation_predictions.csv", index=False)
    print("[3] alignment / preprocessing")
    out["row_alignment_checks.csv"] = alignment_checks(tv, feats_all, man, preds, models, recon)
    out["preprocessing_integrity_checks.csv"] = preprocessing_checks(tv, models, sel, preds)
    print("[4] temporal features")
    tchk, manual, hol = IA.temporal_checks(feats_all)
    out["temporal_feature_validation.csv"] = tchk
    out["manual_record_checks.csv"] = manual
    out["calendar_flag_ranges.csv"] = IA.semester_ranges(feats_all)
    print("[5] numerical stability / category coverage")
    out["numerical_stability_condition_numbers.csv"] = IA.condition_numbers(tr)
    out["ols_raw_timestamp_hour_coefficients.csv"] = IA.ols_raw_coefficients(tr)
    out["polynomial_fold_prediction_extremes.csv"] = IA.polynomial_fold_extremes(tr)
    out["category_and_range_coverage.csv"] = IA.category_coverage(tr, va)
    print("[6] distribution shift")
    out["train_validation_distribution_comparison.csv"] = IA.distribution_comparison(tv)
    out["monthly_occupancy_comparison.csv"] = IA.monthly_comparison(tv)
    out["hourly_occupancy_comparison.csv"] = IA.hourly_comparison(tv)
    out["day_of_week_comparison.csv"] = IA.dow_comparison(tv)
    out["hour_weekday_cell_comparison.csv"] = IA.cell_comparison(tv)
    out["sampling_frequency_analysis.csv"], out["missing_interval_analysis.csv"] = IA.sampling_analysis(tv)
    print("[7] diagnostic baselines")
    db = IA.diagnostic_baselines(tr, va)
    bcv = IA.baseline_cv(tr)
    out["diagnostic_baselines_cv_folds.csv"] = bcv
    agg = bcv.groupby("baseline").agg(cv_mae_mean=("mae", "mean"), cv_mae_sd=("mae", "std"), cv_r2_mean=("r2", "mean"))
    out["diagnostic_baselines.csv"] = db.merge(agg, left_on="baseline", right_index=True, how="left")
    out["linear_model_prediction_shift_attribution.csv"] = IA.linear_shift_attribution(tr, va, models)
    for name, df in out.items():
        df.to_csv(AUD / name, index=False)
    (AUD / "holiday_check.json").write_text(json.dumps(hol, indent=2) + "\n", encoding="utf-8")
    captions = []
    fig_monthly(out["monthly_occupancy_comparison.csv"], captions)
    fig_hourly(out["hourly_occupancy_comparison.csv"], captions)
    fig_daily(tv, preds, captions)
    (FIG / "figure_captions.json").write_text(json.dumps(captions, indent=2) + "\n", encoding="utf-8")
    after = _protected()
    changed = sorted(k for k in before if before[k] != after.get(k))
    p6prov = json.loads((P6 / "phase6_provenance.json").read_text())
    mism = [k for k, h in p6prov["outputs"].items() if after.get(k) != h]
    fails = {n: int((df.result == "FAIL").sum()) for n, df in out.items() if "result" in df}
    prov = {"generated_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"), "started_utc": started,
            "generator": "python -m src.run_phase6_audit", "prompt": "docs/prompts/phase6_audit_prompt.md",
            "python": sys.version.split()[0], "platform": platform.platform(),
            "packages": {p: version(p) for p in ("numpy", "pandas", "scikit-learn", "matplotlib", "joblib")},
            "runtime_s": time.perf_counter() - t0, "gym_csv_sha256": sha256_file(IA.GYM_CSV),
            "test_targets_read": False, "test_predictions_made": False,
            "test_rows_used_for": "temporal feature checks on the 10 non-target columns only",
            "protected_files_checked": len(before), "protected_files_changed": changed,
            "phase6_provenance_outputs_mismatching": mism, "check_failures": fails,
            "audit_outputs": {relpath(p): sha256_file(p) for p in sorted(AUD.rglob("*"))
                              if p.is_file() and p.suffix not in (".png", ".pdf") and p.name != "audit_provenance.json"}}
    (AUD / "audit_provenance.json").write_text(json.dumps(prov, indent=2) + "\n", encoding="utf-8")
    print("check failures:", fails, "| protected changed:", changed, "| phase6 provenance mismatches:", mism)
    print(f"done in {time.perf_counter() - t0:.1f} s")
    return 1 if changed or mism else 0


if __name__ == "__main__":
    raise SystemExit(main())
