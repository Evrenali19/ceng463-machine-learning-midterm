"""Phase 8 — Q3 Gym Crowdedness: frozen regression selection and ONE-TIME test evaluation (D-050).

    python -m src.run_phase8 --freeze-selection                    # writes the final selection manifest (no test data)
    python -m src.run_phase8 --pretest-checks-only                 # 12 (+1) mandatory checks (no test data)
    python -m src.run_phase8 --confirm-one-time-test-evaluation    # the only regression test access; runs once

Official selection rule (D-032 primary metric, applied across the six models as instructed in the Phase 8 prompt):
lowest mean expanding-window CV MAE on the training partition. The six saved Phase 6 pipelines (fitted on all Train
rows; D-032) are evaluated unchanged: no refit, no retuning, no Train+Validation fit, predictions neither rounded nor
clipped. Once ``final_test/EXECUTION_STARTED.json`` exists, every mode refuses (even after a failure: no automatic
restart). Results are made read-only.
"""

from __future__ import annotations

import argparse
import ast
import json
import os
import shutil
import subprocess
import sys
import time
import traceback
from datetime import datetime, timezone

import joblib
import numpy as np
import pandas as pd

from src.data.load_arff import sha256_file
from src.data.paths import PROJECT_ROOT, RESULTS_DIR, relpath
from src.regression import final_test as FT
from src.regression.data import (GYM_CSV, GYM_SHA256, MANIFEST_CSV, OUT, PREDICTORS, SPLIT_CONFIG_JSON, SPLIT_PROVENANCE_JSON,
                                 TARGET, cv_folds, load_manifest)
from src.regression.metrics import residuals
from src.regression.models import FAMILIES, FAMILY_NAMES, make_estimator, make_pipeline
from src.regression.preprocessing import build_preprocessor

CONFIRM_FLAG = "--confirm-one-time-test-evaluation"
P7B_RECORD = RESULTS_DIR / "07_robustness_model_selection" / "final_test_phase7b" / "phase7b_execution_record.json"
P7A_PROV = RESULTS_DIR / "07_robustness_model_selection" / "provenance" / "phase7a_provenance.json"
P6_PROV = OUT / "phase6_provenance.json"
AUDIT_PROV = OUT / "independent_audit" / "audit_provenance.json"
SELECTED_JSON = OUT / "configs" / "selected_regression_hyperparameters.json"
PREPROC_JSON = OUT / "preprocessing" / "preprocessing_config.json"
DECISIONS = PROJECT_ROOT / "docs" / "experimental_decisions.md"
ONE_TIME_ENTRY_POINTS = {"src/run_phase7b.py", "src/run_phase8.py"}  # classification (Phase 7B), regression (Phase 8)


class GateError(RuntimeError):
    pass


def _now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _json(path, obj):
    path.write_text(json.dumps(obj, indent=2, default=str) + "\n", encoding="utf-8")


def _jsonable(v):
    return v if isinstance(v, (int, float, str, bool, type(None))) else repr(v)


def _cfg(family: str, sel: dict) -> dict:
    s = sel[family]
    return {"family": family, "config_id": s["config_id"], "representation": s["representation"], "params": s["params"]}


def _load(family):
    return joblib.load(FT.MODEL_DIR / f"{family}.joblib")


# --------------------------------------------------------------------------- freeze
def ranking_by_cv_mae(comp: pd.DataFrame) -> pd.DataFrame:
    """Lowest mean CV MAE first; ties (< 1e-9) -> lower CV MAE SD -> Phase 6 family order (D-032 style)."""
    r = comp[["family", "model", "config_id", "cv_mae_mean", "cv_mae_sd", "val_mae"]].copy()
    r["family_order"] = [FAMILIES.index(f) for f in r.family]
    r["cv_mae_rounded"] = (r.cv_mae_mean / 1e-9).round()
    r = r.sort_values(["cv_mae_rounded", "cv_mae_sd", "family_order"]).drop(columns=["cv_mae_rounded"])
    r.insert(0, "selection_rank", range(1, len(r) + 1))
    return r.reset_index(drop=True)


def freeze_selection() -> int:
    if FT.evaluation_started():
        print("REFUSED: the Phase 8 test evaluation has already started; the selection is frozen.", file=sys.stderr)
        return 2
    comp = FT.phase6_selection_table()
    sel = FT.read_json(SELECTED_JSON)
    p7a = FT.read_json(P7A_PROV)["inputs_read_only"]
    for f in FAMILIES:
        if comp.set_index("family").loc[f, "config_id"] != sel[f]["config_id"] or \
                abs(comp.set_index("family").loc[f, "cv_mae_mean"] - sel[f]["cv_mae_mean"]) > 1e-12:
            print(f"REFUSED: Phase 6 comparison and selected configuration disagree for {f}", file=sys.stderr)
            return 2
    rank = ranking_by_cv_mae(comp)
    selected = rank.family.iloc[0]
    if selected != FT.EXPECTED_SELECTED:
        print(f"STOP: lowest CV MAE is {selected}, not {FT.EXPECTED_SELECTED}; student review required.", file=sys.stderr)
        return 2
    best_val = comp.loc[comp.val_mae.idxmin(), "family"]
    cands = []
    for f in FAMILIES:
        pipe = _load(f)
        art = FT.MODEL_DIR / f"{f}.joblib"
        est = pipe.named_steps["model"]
        cands.append({
            "family": f, "model": FAMILY_NAMES[f], "config_id": sel[f]["config_id"],
            "representation": sel[f]["representation"], "selected_hyperparameters_D032": sel[f]["params"],
            "estimator_class": type(est).__name__,
            "all_estimator_parameters": {k: _jsonable(v) for k, v in sorted(est.get_params().items())},
            "pipeline_steps": [[n, type(s).__name__] for n, s in pipe.steps],
            "artifact": relpath(art), "artifact_sha256": sha256_file(art),
            "artifact_sha256_recorded_phase7a": p7a.get(relpath(art)),
            "model_record": relpath(FT.MODEL_DIR / f"{f}.json"),
            "model_record_sha256": sha256_file(FT.MODEL_DIR / f"{f}.json"),
            "cv_mae_mean": float(comp.set_index("family").loc[f, "cv_mae_mean"]),
            "cv_mae_sd": float(comp.set_index("family").loc[f, "cv_mae_sd"]),
            "role": "OFFICIAL PRE-TEST SELECTED MODEL" if f == selected else "predefined descriptive comparison (not a "
                                                                              "candidate for post-test reselection)"})
    if any(c["artifact_sha256"] != c["artifact_sha256_recorded_phase7a"] for c in cands):
        print("REFUSED: a model artifact differs from its recorded hash", file=sys.stderr)
        return 2
    man = {
        "manifest_version": 1, "phase": "8 (Q3 final regression test evaluation)", "created_utc": _now(),
        "selection_frozen_utc": _now(),
        "status": "FROZEN - the Phase 8 test evaluation may run once",
        "prompt": "docs/prompts/phase8_gym_final_test_prompt.md", "decision_records": ["D-029", "D-030", "D-031",
                                                                                       "D-032", "D-035", "D-037",
                                                                                       "D-038", "D-050"],
        "selection_rule": ("lowest mean expanding-window CV MAE (people) on the training partition: the primary metric "
                           "fixed in D-032 before any model was fitted. D-032 applies it to select each model's "
                           "configuration; the Phase 8 prompt (student instruction, 2026-12-06) applies the same rule "
                           "across the six models. Ties (< 1e-9) -> lower CV MAE SD -> family order (none occurred). "
                           "RMSE and R2 are secondary, not used. Validation and test results are not used."),
        "selection_ranking": rank.to_dict(orient="records"),
        "best_model_by_train_cv_mae": selected,
        "best_model_by_validation_mae": best_val,
        "official_pretest_selected_model": selected,
        "official_pretest_selected_model_name": FAMILY_NAMES[selected],
        "selection_distinction": (f"Best by Train CV MAE: {FAMILY_NAMES[selected]}. Best by Validation MAE: "
                                  f"{FAMILY_NAMES[best_val]} (not a selection criterion; reported only). Official "
                                  f"pre-test selection: {FAMILY_NAMES[selected]}, unchanged by any test result."),
        "training_protocol": ("the six saved Phase 6 pipelines, each refitted once on all 43,555 Train rows (D-032), are "
                              "evaluated unchanged. No refit, no Train+Validation combination, no retuning, no change of "
                              "features, preprocessing, scaling or hyperparameters. Preprocessing statistics come from "
                              "Train only."),
        "postprocessing": ("none: predictions are used unrounded and unclipped. Clipping at 0 was only a separately "
                           "labelled Validation intervention in Phase 6 (D-035) and is not frozen; negative test "
                           "predictions are counted and reported."),
        "metrics": {"residual": "actual - predicted (people)", "mae": "people", "rmse": "people",
                    "r2": "1 - SSE/SST with SST around the mean of the evaluated test targets (sklearn r2_score)",
                    "mean_error": "mean(actual - predicted); negative = overprediction on average",
                    "median_absolute_error": "people",
                    "pct_within_5_people / pct_within_10_people": ("share of rows with |residual| <= 5 / 10 people; "
                                                                   "supplementary descriptive measures, not accuracy")},
        "expected_test_rows": FT.EXPECTED_SIZES["test"], "expected_partitions": FT.EXPECTED_SIZES,
        "expected_date_ranges": FT.EXPECTED_DATES,
        "candidates": cands,
        "file_hashes": FT.file_hashes([GYM_CSV, MANIFEST_CSV, SPLIT_CONFIG_JSON,
                                       SPLIT_PROVENANCE_JSON, SELECTED_JSON, PREPROC_JSON,
                                       OUT / "regression_model_comparison.csv",
                                       OUT / "validation" / "validation_predictions.csv",
                                       OUT / "validation" / "regression_validation_metrics.csv",
                                       OUT / "tuning" / "cv_selected_oof_predictions.csv",
                                       OUT / "tuning" / "cv_selected_summary.csv"]),
        "gym_csv_sha256_recorded": GYM_SHA256,
    }
    FT.PRETEST.mkdir(parents=True, exist_ok=True)
    _json(FT.MANIFEST, man)
    FT.MANIFEST_SHA.write_text(sha256_file(FT.MANIFEST) + "\n", encoding="utf-8")
    print(f"Frozen: official pre-test regression model = {FAMILY_NAMES[selected]} "
          f"(CV MAE {rank.cv_mae_mean.iloc[0]:.4f}); best by Validation MAE = {FAMILY_NAMES[best_val]} (not used).")
    print(f"Manifest: {relpath(FT.MANIFEST)}  sha256 {sha256_file(FT.MANIFEST)}")
    return 0


# --------------------------------------------------------------------------- pre-test checks
def _static_test_calls() -> list[str]:
    hits = []
    for f in sorted((PROJECT_ROOT / "src").rglob("*.py")):
        if relpath(f) in ONE_TIME_ENTRY_POINTS:
            continue
        for n in ast.walk(ast.parse(f.read_text(encoding="utf-8"))):
            if isinstance(n, ast.Call) and any(k.arg == "allow_test" and not (isinstance(k.value, ast.Constant)
                                                                              and k.value.value is False)
                                               for k in n.keywords):
                hits.append(f"{relpath(f)}:{n.lineno}")
    return hits


def _params_repr(pipe) -> list:
    return sorted((k, repr(v)) for k, v in pipe.get_params(deep=True).items() if not hasattr(v, "fit"))


def pretest_checks(run_tests: bool) -> list[dict]:
    from src.regression.tuning import evaluate_config
    from src.selection.data import protected_hashes

    checks = []

    def add(n, name, ok, detail):
        checks.append({"check": n, "name": name, "passed": bool(ok), "detail": detail})

    man = FT.read_json(FT.MANIFEST) if FT.MANIFEST.exists() else None
    sel = FT.read_json(SELECTED_JSON)
    comp = FT.phase6_selection_table()
    p6 = FT.read_json(P6_PROV)["outputs"]
    # 1 frozen selection
    ok1 = man is not None and FT.MANIFEST_SHA.read_text().strip() == sha256_file(FT.MANIFEST) and \
        man["official_pretest_selected_model"] == FT.EXPECTED_SELECTED == ranking_by_cv_mae(comp).family.iloc[0]
    add(1, "selected regression model frozen (Random Forest)", ok1,
        {"manifest_sha256": sha256_file(FT.MANIFEST) if man else None,
         "selected": man and man["official_pretest_selected_model"],
         "selection_frozen_utc": man and man["selection_frozen_utc"]})
    # 2 rule documented
    dec = DECISIONS.read_text(encoding="utf-8")
    d032 = next((line for line in dec.splitlines() if line.startswith("| D-032 |")), "")
    d050 = next((line for line in dec.splitlines() if line.startswith("| D-050 |")), "")
    ok2 = "Primary metric: mean CV MAE" in d032 and "lowest mean" in d050.lower() and man is not None \
        and "lowest mean expanding-window CV MAE" in man["selection_rule"]
    add(2, "selection rule documented (D-032 primary metric; D-050; manifest)", ok2,
        {"D-032_has_primary_metric": "Primary metric: mean CV MAE" in d032, "D-050_recorded": bool(d050)})
    # 3 configurations unchanged
    det3 = {}
    for f in FAMILIES:
        pipe = _load(f)
        mj = FT.read_json(FT.MODEL_DIR / f"{f}.json")
        est = pipe.named_steps["model"]
        ref = make_estimator(f, sel[f]["params"], n_jobs=getattr(est, "n_jobs", 1) or 1)
        same_est = sorted((k, repr(v)) for k, v in est.get_params().items() if k != "n_jobs") == \
            sorted((k, repr(v)) for k, v in ref.get_params().items() if k != "n_jobs")
        det3[f] = {"config_id": sel[f]["config_id"],
                   "selected_json_eq_model_json": mj["params"] == sel[f]["params"] and mj["config_id"] == sel[f]["config_id"],
                   "comparison_csv_config_id": comp.set_index("family").loc[f, "config_id"] == sel[f]["config_id"],
                   "artifact_estimator_params_eq_D032_config": same_est,
                   "manifest_record_eq": man is not None and next(c for c in man["candidates"] if c["family"] == f)[
                       "all_estimator_parameters"] == {k: _jsonable(v) for k, v in sorted(est.get_params().items())}}
    sel_hash_ok = p6.get(relpath(SELECTED_JSON)) == sha256_file(SELECTED_JSON)
    ok3 = sel_hash_ok and all(all(x for k, x in d.items() if k != "config_id") for d in det3.values())
    add(3, "all six model configurations unchanged", ok3,
        {"selected_json_hash_eq_phase6_provenance": sel_hash_ok, **det3})
    # 4 preprocessing unchanged
    det4 = {}
    for f in FAMILIES:
        pipe = _load(f)
        ref = make_pipeline(_cfg(f, sel), n_jobs=getattr(pipe.named_steps["model"], "n_jobs", 1) or 1)
        det4[f] = {"steps_eq": [(n, type(s).__name__) for n, s in pipe.steps] == [(n, type(s).__name__) for n, s in ref.steps],
                   "params_eq": _params_repr(pipe) == _params_repr(ref)}
    pre_ok = p6.get(relpath(PREPROC_JSON)) == sha256_file(PREPROC_JSON)
    add(4, "preprocessing pipelines unchanged", pre_ok and all(all(v.values()) for v in det4.values()),
        {"preprocessing_config_hash_eq_phase6_provenance": pre_ok, **det4})
    # 5 partitions
    m = load_manifest(verify=True)
    sizes = m.partition.value_counts().to_dict()
    ranges = {p: (g.local_date.min(), g.local_date.max()) for p, g in m.groupby("partition")}
    ok5 = sizes == FT.EXPECTED_SIZES and all(tuple(ranges[p]) == FT.EXPECTED_DATES[p] for p in FT.EXPECTED_DATES) and \
        sorted(m.row_id) == list(range(62184))
    add(5, "Train / Validation / Test match the frozen manifest", ok5,
        {"sizes": sizes, "date_ranges": ranges, "manifest_sha256": sha256_file(MANIFEST_CSV),
         "manifest_hash_verified_against_split_provenance": True})
    # 6 chronological order
    order = {p: (g.chron_order.min(), g.chron_order.max()) for p, g in m.groupby("partition")}
    dates_one_partition = bool((m.groupby("local_date").partition.nunique() == 1).all())
    ok6 = order["train"][1] < order["validation"][0] and order["validation"][1] < order["test"][0] and \
        ranges["train"][1] < ranges["validation"][0] and ranges["validation"][1] < ranges["test"][0] and dates_one_partition
    add(6, "chronological order preserved", ok6, {"chron_order_ranges": order, "each_date_in_one_partition": dates_one_partition})
    # 7 no future information
    d = FT.load_train_val()
    Xtr, ytr, Xv = d["train"]["X"], d["train"]["y"], d["validation"]["X"]
    trm = d["train"]["meta"]
    folds = cv_folds()
    co = trm.chron_order.to_numpy()
    fold_ok = all(co[fit].max() < co[held].min() for fit, held in folds)
    det7 = {"cv_fit_rows_precede_heldout_rows": fold_ok, "predictors": PREDICTORS,
            "target_or_date_in_predictors": TARGET in PREDICTORS or "date" in PREDICTORS}
    for f in FAMILIES:
        pipe = _load(f)
        r = {"n_features_in_": int(getattr(pipe, "n_features_in_", getattr(pipe.named_steps["model"], "n_features_in_", 0)))}
        if f == "dummy":
            r["dummy_constant_eq_train_mean"] = bool(abs(float(pipe.named_steps["model"].constant_.ravel()[0]) - ytr.mean()) < 1e-9)
        else:
            fresh = build_preprocessor(sel[f]["representation"]).fit(Xtr)
            r["preprocessing_equals_fresh_train_fit"] = bool(np.array_equal(
                np.asarray(fresh.transform(Xv), float), np.asarray(pipe.named_steps["pre"].transform(Xv), float)))
        resub = float(np.mean(np.abs(ytr.to_numpy() - pipe.predict(Xtr))))
        r["train_resubstitution_mae_eq_saved"] = bool(abs(resub - comp.set_index("family").loc[f, "train_resub_mae"]) < 1e-9)
        det7[f] = r
    ok7 = fold_ok and not det7["target_or_date_in_predictors"] and all(
        all(v for k, v in det7[f].items() if k != "n_features_in_") for f in FAMILIES)
    add(7, "no future information used in training (Train-only fit; CV folds fit on earlier rows)", ok7, det7)
    # 8 reproduce Phase 6 CV and Validation
    oof = pd.read_csv(OUT / "tuning" / "cv_selected_oof_predictions.csv")
    vp = pd.read_csv(OUT / "validation" / "validation_predictions.csv")
    vm = pd.read_csv(OUT / "validation" / "regression_validation_metrics.csv")
    det8 = {}
    for f in FAMILIES:
        recs, pr = evaluate_config(_cfg(f, sel), Xtr, ytr, folds, n_jobs=-1 if f == "random_forest" else 1)
        so = oof[oof.family == f].sort_values(["fold", "position"])
        pr = pr.sort_values(["fold", "position"])
        cv_diff = float(np.max(np.abs(pr.y_pred.to_numpy() - so.y_pred.to_numpy())))
        cv_mae = float(np.mean([r["mae"] for r in recs]))
        p = _load(f).predict(Xv)
        s = vp[vp.family == f]
        val_diff = float(np.max(np.abs(p - s.y_pred.to_numpy())))
        aligned = bool(np.array_equal(s.row_id.to_numpy(), Xv.index.to_numpy()))
        val_mae = float(np.mean(np.abs(d["validation"]["y"].to_numpy() - p)))
        saved_val_mae = float(vm[(vm.family == f) & (vm.data == "validation")].mae.iloc[0])
        det8[f] = {"cv_oof_max_abs_diff": cv_diff, "cv_mae_recomputed": cv_mae,
                   "cv_mae_saved": float(comp.set_index("family").loc[f, "cv_mae_mean"]),
                   "val_pred_max_abs_diff": val_diff, "val_rows_aligned": aligned, "val_mae_recomputed": val_mae,
                   "val_mae_saved": saved_val_mae}
    ok8 = all(v["cv_oof_max_abs_diff"] < 1e-8 and abs(v["cv_mae_recomputed"] - v["cv_mae_saved"]) < 1e-9 and
              v["val_pred_max_abs_diff"] < 1e-9 and v["val_rows_aligned"] and abs(v["val_mae_recomputed"] - v["val_mae_saved"]) < 1e-9
              for v in det8.values())
    add(8, "Phase 6 CV and Validation results reproduced", ok8, det8)
    # 9 hashes
    p7a = FT.read_json(P7A_PROV)["inputs_read_only"]
    art = {f: sha256_file(FT.MODEL_DIR / f"{f}.joblib") for f in FAMILIES}
    art_ok = {f: art[f] == p7a.get(relpath(FT.MODEL_DIR / f"{f}.joblib")) and man is not None and
              next(c for c in man["candidates"] if c["family"] == f)["artifact_sha256"] == art[f] for f in FAMILIES}
    p6_bad = [r for r, h in p6.items() if not (PROJECT_ROOT / r).exists() or sha256_file(PROJECT_ROOT / r) != h]
    man_files_bad = [r for r, h in (man or {}).get("file_hashes", {}).items() if sha256_file(PROJECT_ROOT / r) != h]
    ok9 = all(art_ok.values()) and not p6_bad and not man_files_bad and \
        sha256_file(PROJECT_ROOT / "data/raw/gym_crowdedness/data.csv") == GYM_SHA256
    add(9, "model artifact and dataset hashes verified", ok9,
        {"artifact_sha256_eq_phase7a_record_and_manifest": art_ok, "gym_csv_sha256_eq_recorded": True,
         "phase6_provenance_outputs_mismatching": p6_bad, "manifest_file_hashes_mismatching": man_files_bad,
         "note": "Phase 6 provenance excluded the joblib files; their hashes were first recorded by Phase 7A "
                 "(2026-12-03) and are reproduced functionally by check 8."})
    # 10 audit findings preserved
    aud = FT.read_json(AUDIT_PROV)
    aud_bad = [r for r, h in aud["audit_outputs"].items() if not (PROJECT_ROOT / r).exists() or sha256_file(PROJECT_ROOT / r) != h]
    fails = aud["check_failures"]  # failure counts per audit check table (0 = no failure)
    n_fail = sum(fails.values()) if isinstance(fails, dict) else len(fails)
    ok10 = not aud_bad and n_fail == 0 and any("audit_findings.md" in r for r in aud["audit_outputs"])
    add(10, "independent audit findings preserved", ok10,
        {"audit_outputs": len(aud["audit_outputs"]), "changed": aud_bad, "audit_check_failure_counts": fails})
    # 11 test never evaluated
    hits = _static_test_calls()
    ok11 = not FT.evaluation_started() and not hits and aud["test_targets_read"] is False and \
        aud["test_predictions_made"] is False
    add(11, "regression test partition never evaluated", ok11,
        {"evaluation_started": FT.evaluation_started(), "allow_test_calls_outside_one_time_entry_points": hits,
         "audit_test_targets_read": aud["test_targets_read"], "audit_test_predictions_made": aud["test_predictions_made"],
         "note": ("The Phase 6A dataset audit (D-029) described ALL rows, including the later test period, before the "
                  "split existed (descriptive tables only; no model, no selection), as in Phase 1. No test "
                  "prediction or test metric exists.")})
    # 12 test suite
    if run_tests:
        res = subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider"], cwd=PROJECT_ROOT,
                             capture_output=True, text=True)
        tail = res.stdout.strip().splitlines()[-1] if res.stdout.strip() else res.stderr[-300:]
        add(12, "full automated test suite passes", res.returncode == 0, {"returncode": res.returncode, "summary": tail})
    else:
        prev = FT.read_json(FT.PRETEST_CHECKS) if FT.PRETEST_CHECKS.exists() else {}
        c12 = next((c for c in prev.get("checks", []) if c["check"] == 12), None)
        add(12, "full automated test suite passes (from the recorded pre-test run)", bool(c12 and c12["passed"]),
            c12["detail"] if c12 else "not run")
    # 13 classification Phase 7B and Phase 1-7A evidence immutable
    rec = FT.read_json(P7B_RECORD)
    bad7b = [r for r, h in rec["output_sha256"].items() if sha256_file(PROJECT_ROOT / r) != h]
    ph = protected_hashes()
    p7a_ok = ph == p7a
    add(13, "classification Phase 7B outputs and Phase 1-7A evidence unchanged",
        not bad7b and p7a_ok and rec["status"] == "COMPLETED",
        {"phase7b_outputs_changed": bad7b, "phase1_6_files_eq_phase7a_record": p7a_ok, "n_files": len(ph)})
    return checks


# --------------------------------------------------------------------------- gates
def check_gates(confirm: bool) -> dict:
    if not confirm:
        raise GateError(f"explicit confirmation flag {CONFIRM_FLAG} missing")
    if FT.evaluation_started():
        raise GateError("the Phase 8 test evaluation has already started or completed: it is one-time only")
    if not FT.MANIFEST.exists():
        raise GateError("final selection manifest missing (run --freeze-selection)")
    man = FT.read_json(FT.MANIFEST)
    sha = sha256_file(FT.MANIFEST)
    if FT.MANIFEST_SHA.read_text().strip() != sha:
        raise GateError("manifest hash mismatch")
    if man["official_pretest_selected_model"] != FT.EXPECTED_SELECTED:
        raise GateError("official selection is not Random Forest")
    if not FT.PRETEST_CHECKS.exists():
        raise GateError("pre-test checks not run (--pretest-checks-only)")
    pc = FT.read_json(FT.PRETEST_CHECKS)
    if pc["manifest_sha256"] != sha or not pc["all_passed"] or len(pc["checks"]) != 13 or \
            pc["generated_utc"] < man["selection_frozen_utc"]:
        raise GateError("pre-test checks missing, failed or not bound to the current manifest")
    again = pretest_checks(run_tests=False)
    failed = [c["name"] for c in again if not c["passed"]]
    if failed:
        raise GateError(f"pre-test checks fail on re-verification: {failed}")
    return man


# --------------------------------------------------------------------------- one-time evaluation
def evaluate(man: dict) -> int:  # pragma: no cover - executed once in Phase 8
    FT.FINAL.mkdir(parents=True, exist_ok=True)
    started = _now()
    fd = os.open(FT.STARTED, os.O_CREAT | os.O_EXCL | os.O_WRONLY)  # exclusive: a second run cannot pass this line
    with os.fdopen(fd, "w") as fh:
        json.dump({"started_utc": started, "manifest_sha256": sha256_file(FT.MANIFEST),
                   "rule": "one-time evaluation; never restarted automatically"}, fh, indent=2)
    stage = "copy manifest"
    t0 = time.perf_counter()
    try:
        shutil.copy2(FT.MANIFEST, FT.FINAL / "final_regression_selection_manifest.json")
        shutil.copy2(FT.PRETEST_CHECKS, FT.FINAL / "phase8_pretest_checks.json")
        stage = "load test partition"
        from src.regression.data import get_meta, get_xy
        X, y = get_xy("test", allow_test=True)  # the only regression test access in the project
        meta = get_meta("test", allow_test=True)
        if len(X) != FT.EXPECTED_SIZES["test"] or not np.array_equal(X.index.to_numpy(), meta.row_id.to_numpy()):
            raise RuntimeError("test rows do not match the frozen manifest")
        if not meta.chron_order.is_monotonic_increasing or (meta.local_date.min(), meta.local_date.max()) != \
                FT.EXPECTED_DATES["test"]:
            raise RuntimeError("test rows not in chronological order / unexpected date range")
        stage = "predict"
        FT.EVAL.mkdir()
        metrics, preds, times = [], [], []
        yv = y.to_numpy(dtype=float)
        for c in man["candidates"]:
            f = c["family"]
            art = PROJECT_ROOT / c["artifact"]
            if sha256_file(art) != c["artifact_sha256"]:
                raise RuntimeError(f"artifact hash mismatch: {f}")
            pipe = joblib.load(art)
            t1 = time.perf_counter()
            p = pipe.predict(X)
            t2 = time.perf_counter()
            p = np.asarray(p, dtype=float)
            metrics.append({"family": f, "model": FAMILY_NAMES[f], "config_id": c["config_id"],
                            "official_pretest_selected": f == man["official_pretest_selected_model"],
                            **FT.final_metrics(yv, p), "predict_time_s": t2 - t1})
            times.append({"family": f, "predict_time_s": t2 - t1, "n_rows": len(X)})
            r = residuals(yv, p)
            preds.append(pd.DataFrame({"family": f, "row_id": meta.row_id.to_numpy(), "date": meta.date.to_numpy(),
                                       "local_date": meta.local_date.to_numpy(), "chron_order": meta.chron_order.to_numpy(),
                                       "y_true": yv, "y_pred": p, "residual": r, "abs_residual": np.abs(r)}))
        stage = "write outputs"
        pd.DataFrame(metrics).to_csv(FT.EVAL / "test_metrics.csv", index=False, float_format="%.12g")
        pd.concat(preds, ignore_index=True).to_csv(FT.EVAL / "test_predictions.csv", index=False, float_format="%.12g")
        pd.DataFrame(times).to_csv(FT.EVAL / "test_inference_times.csv", index=False, float_format="%.6g")
        rows = X.copy()
        rows.insert(0, TARGET, yv)
        rows.insert(0, "chron_order", meta.chron_order.to_numpy())
        rows.insert(0, "local_date", meta.local_date.to_numpy())
        rows.insert(0, "date", meta.date.to_numpy())
        rows.reset_index().to_csv(FT.EVAL / "test_rows.csv", index=False, float_format="%.12g")
        import sklearn
        from threadpoolctl import threadpool_info
        _json(FT.EVAL / "metric_configuration.json", {
            "residual": "actual - predicted", "metrics_module": "src/regression/final_test.py final_metrics "
                                                              "(extends src/regression/metrics.py)",
            "r2": "sklearn r2_score = 1 - SSE/SST (SST around the mean of the test targets)",
            "rounding": "none", "clipping": "none", "target": "number_people unchanged",
            "scikit_learn": sklearn.__version__, "threads": [{k: t.get(k) for k in ("internal_api", "num_threads")}
                                                              for t in threadpool_info()],
            "test_rows": len(X), "test_row_id_min_max": [int(X.index.min()), int(X.index.max())],
            "test_date_range": list(FT.EXPECTED_DATES["test"])})
        stage = "record"
        outputs = sorted(p for p in FT.FINAL.rglob("*") if p.is_file())
        _json(FT.RECORD, {
            "status": "COMPLETED", "started_utc": started, "finished_utc": _now(), "duration_s": time.perf_counter() - t0,
            "generator": f"python -m src.run_phase8 {CONFIRM_FLAG}", "n_test_rows": len(X),
            "models_evaluated_once": [c["family"] for c in man["candidates"]],
            "official_pretest_selected_model": man["official_pretest_selected_model"],
            "selection_frozen_utc": man["selection_frozen_utc"], "manifest_sha256": sha256_file(FT.MANIFEST),
            "rule": "selection fixed before test access; not changed by test results; no refit / retuning",
            "re_execution": "refused permanently (EXECUTION_STARTED.json exists; outputs read-only)",
            "output_sha256": {relpath(p): sha256_file(p) for p in outputs}})
        for p in sorted(FT.FINAL.rglob("*")):
            if p.is_file():
                p.chmod(0o444)
        print(f"Regression test evaluation done ({len(X)} rows); official pre-test model: "
              f"{man['official_pretest_selected_model_name']}")
        return 0
    except Exception:
        _json(FT.FAILED, {"status": "FAILED", "stage": stage, "started_utc": started, "failed_utc": _now(),
                          "traceback": traceback.format_exc(),
                          "rule": "no automatic restart; the audit trail is preserved for the student"})
        print(f"FAILED at stage '{stage}'. Not restarted. See {relpath(FT.FAILED)}", file=sys.stderr)
        return 1


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument(CONFIRM_FLAG, dest="confirm", action="store_true")
    ap.add_argument("--pretest-checks-only", action="store_true")
    ap.add_argument("--freeze-selection", action="store_true")
    args = ap.parse_args(argv)
    if args.freeze_selection:
        return freeze_selection()
    if args.pretest_checks_only:
        if FT.evaluation_started():
            print("REFUSED: the Phase 8 test evaluation has already started; pre-test checks are frozen (one-time).",
                  file=sys.stderr)
            return 2
        if not FT.MANIFEST.exists():
            print("REFUSED: run --freeze-selection first.", file=sys.stderr)
            return 2
        checks = pretest_checks(run_tests=True)
        ok = all(c["passed"] for c in checks) and len(checks) == 13
        _json(FT.PRETEST_CHECKS, {"generated_utc": _now(), "manifest_sha256": sha256_file(FT.MANIFEST),
                                  "test_data_read": False, "all_passed": ok, "checks": checks})
        for c in checks:
            print(f"[{'PASS' if c['passed'] else 'FAIL'}] {c['check']:>2}. {c['name']}")
        return 0 if ok else 2
    try:
        man = check_gates(args.confirm)
    except GateError as e:
        print(f"REFUSED (no test data read): {e}", file=sys.stderr)
        return 2
    return evaluate(man)


if __name__ == "__main__":
    raise SystemExit(main())
