"""Phase 9B — Q3(c) supplementary Train-vs-Validation complexity curves (POST-HOC DESCRIPTIVE DIAGNOSTIC).

Authorized in `docs/prompts/phase9b_final_technical_preparation_prompt.md` (section 3, Step B).

What it does
* Re-uses ONLY the documented Q3(c) complexity configurations of Phase 6 (D-033; `src/regression/complexity.py`):
  DecisionTreeRegressor max_depth 1..25 and None (min_samples_leaf=1, ccp_alpha=0, tree_raw), and OLS on
  PolynomialFeatures degree 1..4 of the 9 raw predictors. No new model family, value or search space.
* Fits every configuration once on the full frozen Train partition and evaluates it on Train (resubstitution) and
  on the frozen Validation partition. Metrics: MAE, RMSE (people), R² (dimensionless).
* Consistency check: refits the archived selected Phase 6 decision tree and compares its Validation metrics with
  `results/06_gym_regression/validation/regression_validation_metrics.csv` (must agree within 1e-9).

What it never does
* It never requests the Test partition: a wrapper around the partition accessor raises for "test" regardless of
  `allow_test`, and every requested partition is recorded in the provenance file.
* It saves no model, changes no file outside `results/09b_final_preparation/supplementary_figures/`, and refuses
  to run if its outputs already exist (no overwrite).
* Its results are NOT used for model selection; the official selections (Random Forest) are unchanged.
  It was created on 2026-12-08, after the final Test evaluations (Phase 7B 2026-12-05, Phase 8 2026-12-06).

Run (once):  PYTHONDONTWRITEBYTECODE=1 python -m src.run_phase9b_q3c_diagnostic
"""

from __future__ import annotations

import hashlib
import json
import platform
import sys
from datetime import datetime, timezone

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import sklearn  # noqa: E402

from src.data.paths import PROJECT_ROOT, RESULTS_DIR  # noqa: E402
from src.regression import complexity as CX  # noqa: E402
from src.regression import data as D  # noqa: E402
from src.regression import figures as F  # noqa: E402
from src.regression.metrics import regression_metrics  # noqa: E402
from src.regression.models import make_pipeline  # noqa: E402

OUT = RESULTS_DIR / "09b_final_preparation" / "supplementary_figures"
DATA_CSV = OUT / "q3c_train_vs_validation_curve_data.csv"
ANCHOR_CSV = OUT / "q3c_consistency_check.csv"
PROV_JSON = OUT / "q3c_supplementary_provenance.json"
CAPTIONS_JSON = OUT / "figure_captions.json"
FIG_DT = OUT / "fig_9b_q3c_dt_depth_train_vs_validation"
FIG_POLY = OUT / "fig_9b_q3c_polynomial_train_vs_validation"
ARCHIVED_VAL = RESULTS_DIR / "06_gym_regression" / "validation" / "regression_validation_metrics.csv"
ARCHIVED_DT_CONFIG = "decision_tree|tree_raw|max_depth=8,min_samples_leaf=10,ccp_alpha=0.0"
LABEL = "POST-HOC DESCRIPTIVE DIAGNOSTIC (Phase 9B)"
NOTE = ("created after the final Test evaluation; Train and Validation partitions only; "
        "not used for model selection")

ACCESSED: list[str] = []


def _guarded_partition_rows(original):
    def wrapper(partition: str, allow_test: bool = False):
        ACCESSED.append(partition)
        if partition == "test":
            raise D.GymTestAccessError("Phase 9B diagnostic: the Test partition must never be read")
        return original(partition, allow_test=False)
    return wrapper


def sha256(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def rel(p) -> str:
    return str(p.relative_to(PROJECT_ROOT))


def fit_eval(pipe, X_tr, y_tr, X_va, y_va) -> tuple[dict, dict, object]:
    pipe.fit(X_tr, y_tr)
    return regression_metrics(y_tr, pipe.predict(X_tr)), regression_metrics(y_va, pipe.predict(X_va)), pipe


def curve(s: pd.DataFrame, experiment: str, base, captions: list) -> None:
    g = s[s.experiment == experiment].copy()
    is_dt = experiment == "decision_tree_max_depth"
    g["x"] = g.complexity_value.map(lambda v: 27 if str(v) == "None" else int(v))
    g = g.sort_values("x")
    col = F.PART_COLORS["validation"]
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.3), layout="constrained")
    for ax, m in zip(axes, ("mae", "rmse", "r2")):
        ax.plot(g.x, g[f"validation_{m}"], color=col, marker="o", ms=3.5, lw=1.6,
                label="Validation partition (9,325 rows)")
        ax.plot(g.x, g[f"train_{m}"], color=F.TRAIN_GREY, marker="s", ms=3, lw=1.3, ls="--",
                label="Train partition, resubstitution (43,555 rows)")
        ax.set_title(F.METRIC_LABEL[m], fontsize=10, color=F.TEXT, loc="left")
        if is_dt:
            ticks = [1, 3, 5, 8, 10, 12, 15, 20, 25, 27]
            ax.set_xticks(ticks, [str(t) if t != 27 else "None" for t in ticks])
            ax.set_xlabel("max_depth (min_samples_leaf = 1, ccp_alpha = 0)", fontsize=8.5, color=F.TEXT)
        else:
            ax.set_xticks(g.x, [f"{int(v)}\n({int(n)} cols)" for v, n in zip(g.x, g.n_model_columns)])
            ax.set_xlabel("polynomial degree (columns after expansion)", fontsize=8.5, color=F.TEXT)
            if m != "r2" and g[f"validation_{m}"].max() > 5 * g[f"train_{m}"].max():
                ax.set_yscale("log")
            if m == "r2" and g["validation_r2"].min() < -10:  # symlog only for extreme negative R²
                ax.set_yscale("symlog", linthresh=1)
        F._grid(ax)
    axes[0].legend(frameon=False, fontsize=7.5)
    what = ("Decision tree regressor (tree_raw), max_depth 1–25 and None" if is_dt else
            "OLS on polynomial features (degree 1–4) of the 9 raw predictors, expanded and scaled inside the pipeline")
    fig.suptitle(f"{LABEL}: {what}\n{NOTE}", fontsize=9.5, color=F.TEXT, x=0.01, ha="left")
    scale = "" if is_dt else " Log y-axis for MAE / RMSE and symlog for R² only where the range requires it."
    F._save(fig, base, captions,
            f"{LABEL}. {what}: each configuration fitted once on the full Train partition (43,555 rows) and evaluated "
            f"on Train (resubstitution) and on the Validation partition (9,325 rows).{scale} Configurations are the "
            "documented Q3(c) values of Phase 6 (D-033). Created on 2026-12-08, after the final Test evaluations; "
            "the Test partition was not read; not used for model selection "
            "(supplementary_figures/q3c_train_vs_validation_curve_data.csv).")


def main() -> int:
    existing = [p for p in (DATA_CSV, ANCHOR_CSV, PROV_JSON, CAPTIONS_JSON) if p.exists()]
    existing += [p for b in (FIG_DT, FIG_POLY) for p in (b.with_suffix(".png"), b.with_suffix(".pdf")) if p.exists()]
    if existing:
        print("REFUSED: Phase 9B diagnostic outputs already exist (no overwrite):", [rel(p) for p in existing])
        return 2
    OUT.mkdir(parents=True, exist_ok=True)
    D._partition_rows = _guarded_partition_rows(D._partition_rows)
    started = datetime.now(timezone.utc).isoformat(timespec="seconds")

    X_tr, y_tr_s = D.get_xy("train")
    X_va, y_va_s = D.get_xy("validation")
    y_tr, y_va = y_tr_s.to_numpy(dtype=float), y_va_s.to_numpy(dtype=float)
    assert len(X_tr) == 43_555 and len(X_va) == 9_325, (len(X_tr), len(X_va))
    test_ids = set(D.load_manifest().query("partition == 'test'").row_id)  # ids only (manifest), no values
    assert not test_ids & set(X_tr.index) and not test_ids & set(X_va.index)

    rows = []
    for experiment, cfgs, make in (("decision_tree_max_depth", CX.dt_depth_configs(), CX.make_dt),
                                   ("ols_polynomial_degree", CX.poly_configs(), CX.make_poly)):
        for cfg in cfgs:
            tr, va, pipe = fit_eval(make(cfg), X_tr, y_tr, X_va, y_va)
            model = pipe.named_steps["model"]
            p = cfg["params"]
            value = p.get("max_depth", p.get("degree"))
            rec = {"experiment": experiment, "config_id": cfg["config_id"],
                   "complexity_parameter": "max_depth" if "max_depth" in p else "degree",
                   "complexity_value": "None" if value is None else value,
                   "n_train_rows": len(y_tr), "n_validation_rows": len(y_va)}
            for part, met in (("train", tr), ("validation", va)):
                for k in ("mae", "rmse", "r2", "mean_residual", "n_negative_predictions"):
                    rec[f"{part}_{k}"] = met[k]
            for k in ("mae", "rmse", "r2"):
                rec[f"gap_{k}"] = va[k] - tr[k]
            if hasattr(model, "get_depth"):
                rec.update(fitted_tree_depth=int(model.get_depth()), fitted_tree_leaves=int(model.get_n_leaves()))
            if hasattr(model, "coef_"):
                rec["n_model_columns"] = int(np.asarray(model.coef_).size)
            rows.append(rec)
    s = pd.DataFrame(rows)
    s.to_csv(DATA_CSV, index=False)

    # consistency check against the archived Phase 6 validation evaluation of the selected decision tree
    arch = pd.read_csv(ARCHIVED_VAL)
    arch = arch[(arch.config_id == ARCHIVED_DT_CONFIG) & (arch.data == "validation")].iloc[0]
    cfg = {"family": "decision_tree", "representation": "tree_raw",
           "params": {"max_depth": 8, "min_samples_leaf": 10, "ccp_alpha": 0.0}}
    _, va, _ = fit_eval(make_pipeline(cfg), X_tr, y_tr, X_va, y_va)
    anchor = pd.DataFrame([{"config_id": ARCHIVED_DT_CONFIG, "metric": m, "archived_phase6_validation": float(arch[m]),
                            "phase9b_refit_validation": va[m], "abs_difference": abs(float(arch[m]) - va[m]),
                            "agrees_within_1e-9": abs(float(arch[m]) - va[m]) <= 1e-9} for m in ("mae", "rmse", "r2")])
    anchor.to_csv(ANCHOR_CSV, index=False)

    captions: list = []
    curve(s, "decision_tree_max_depth", FIG_DT, captions)
    curve(s, "ols_polynomial_degree", FIG_POLY, captions)
    CAPTIONS_JSON.write_text(json.dumps(captions, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    outputs = [DATA_CSV, ANCHOR_CSV, CAPTIONS_JSON] + [b.with_suffix(e) for b in (FIG_DT, FIG_POLY) for e in (".png", ".pdf")]
    prov = {
        "label": LABEL,
        "generator": "python -m src.run_phase9b_q3c_diagnostic",
        "authorization": "docs/prompts/phase9b_final_technical_preparation_prompt.md, section 3 Step B",
        "started_utc": started,
        "finished_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "post_hoc": True,
        "created_after_final_test_evaluations": {"phase7b_classification_test_started_utc": "2026-12-05T20:10:41Z",
                                                 "phase8_regression_test_started_utc": "2026-12-06T07:19:17Z"},
        "used_for_model_selection": False,
        "official_selections_unchanged": {"classification": "Random Forest", "regression": "Random Forest Regressor"},
        "partitions_requested": ACCESSED,
        "test_partition_read": "test" in ACCESSED,
        "n_rows": {"train": len(y_tr), "validation": len(y_va)},
        "inputs": {"gym_csv": {"path": rel(D.GYM_CSV), "sha256": sha256(D.GYM_CSV)},
                   "split_manifest": {"path": rel(D.MANIFEST_CSV), "sha256": sha256(D.MANIFEST_CSV)},
                   "archived_validation_metrics": {"path": rel(ARCHIVED_VAL), "sha256": sha256(ARCHIVED_VAL)}},
        "configurations": {"source": "src/regression/complexity.py (Phase 6, D-033)",
                           "decision_tree_max_depth": [c["config_id"] for c in CX.dt_depth_configs()],
                           "ols_polynomial_degree": [c["config_id"] for c in CX.poly_configs()]},
        "fit_protocol": "each configuration fitted once on the full Train partition; metrics on Train (resubstitution) "
                        "and Validation; random_state 42 (decision tree); no model saved",
        "consistency_check": {"file": rel(ANCHOR_CSV), "all_agree": bool(anchor["agrees_within_1e-9"].all())},
        "environment": {"python": sys.version.split()[0], "platform": platform.platform(),
                        "scikit_learn": sklearn.__version__, "numpy": np.__version__, "pandas": pd.__version__,
                        "matplotlib": matplotlib.__version__},
        "outputs_sha256": {rel(p): sha256(p) for p in outputs},
    }
    PROV_JSON.write_text(json.dumps(prov, indent=2) + "\n", encoding="utf-8")
    print(f"Phase 9B Q3(c) diagnostic: {len(s)} configurations; partitions requested {sorted(set(ACCESSED))}; "
          f"consistency check all agree = {prov['consistency_check']['all_agree']}")
    return 0 if prov["consistency_check"]["all_agree"] and not prov["test_partition_read"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
