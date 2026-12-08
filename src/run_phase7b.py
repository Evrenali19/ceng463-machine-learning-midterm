"""Phase 7B entry point — ONE-TIME final test evaluation of the five frozen Q5 candidates (D-045, D-048).

    python -m src.run_phase7b --pretest-checks-only               # 12 mandatory checks, NO test data read
    python -m src.run_phase7b --confirm-one-time-test-evaluation  # the one-time evaluation

Before ANY test data is read, every gate must pass; otherwise the script exits with code 2 and reads nothing:
  - the explicit confirmation flag is given;
  - the pre-test freeze manifest exists, its SHA-256 equals ``manifest_sha256.txt`` and its status is FROZEN AND APPROVED;
  - all approval flags are true, ``approved_by`` is filled, no configuration problems are recorded, and the recorded
    pre-test selected model is the top-ranked candidate of the recorded ranking;
  - the hashes of the selection config / evidence files, the five model artifacts and the data / split files equal the
    values in the manifest;
  - ``pretest_freeze/phase7b_pretest_checks.json`` exists for this manifest and all 12 checks passed;
  - checks 1-11 pass again at execution time;
  - no previous Phase 7B output exists (one-time evaluation).
Then the test partition is read once, and each frozen pipeline calls predict and predict_proba exactly once (default
threading, D-046). No refit, no retuning, no threshold change; the selected model is the one recorded in the manifest,
whatever the test ranking. ``EXECUTION_STARTED.json`` is created exclusively before the data are read, so any later
call refuses, even after a partial failure (then ``EXECUTION_FAILED.json`` records what happened; no automatic restart).
On success, every output file is made read-only.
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

from src.data.load_arff import sha256_file
from src.data.paths import PROJECT_ROOT, RESULTS_DIR, relpath

OUT7 = RESULTS_DIR / "07_robustness_model_selection"
MANIFEST = OUT7 / "pretest_freeze" / "pretest_freeze_manifest.json"
MANIFEST_HASH = OUT7 / "pretest_freeze" / "manifest_sha256.txt"
PRETEST_CHECKS = OUT7 / "pretest_freeze" / "phase7b_pretest_checks.json"
FINAL_DIR = OUT7 / "final_test_phase7b"
EVAL_DIR = FINAL_DIR / "evaluation"
STARTED = FINAL_DIR / "EXECUTION_STARTED.json"
FAILED = FINAL_DIR / "EXECUTION_FAILED.json"
RECORD = FINAL_DIR / "phase7b_execution_record.json"
CONFIRM_FLAG = "--confirm-one-time-test-evaluation"
EXPECTED_SELECTED = "random_forest"  # student approval of 2026-12-05 (D-048)
EXPECTED_SIZES = {"train": 7731, "val": 1660, "test": 1664}


class GateError(RuntimeError):
    pass


def _now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _final_dir_used() -> bool:
    return FINAL_DIR.exists() and any(FINAL_DIR.iterdir())


# --------------------------------------------------------------------------- the 12 mandatory pre-test checks
def _static_test_calls() -> list[str]:
    """Calls with allow_test=True anywhere in src/ except this module."""
    hits = []
    for f in sorted((PROJECT_ROOT / "src").rglob("*.py")):
        if f.name == "run_phase7b.py":
            continue
        for node in ast.walk(ast.parse(f.read_text(encoding="utf-8"))):
            if isinstance(node, ast.Call) and any(kw.arg == "allow_test" and isinstance(kw.value, ast.Constant)
                                                  and kw.value.value is True for kw in node.keywords):
                hits.append(f"{relpath(f)}:{node.lineno}")
    return hits


def _find_key(obj, key):
    if isinstance(obj, dict):
        if key in obj:
            return obj[key]
        for v in obj.values():
            r = _find_key(v, key)
            if r is not None:
                return r
    return None


def pretest_checks(run_tests: bool) -> list[dict]:
    """Checks 1-12 of the Phase 7B prompt. Reads manifests, configs, artifacts, the split assignment file and the
    TRAIN / VALIDATION rows (test rows skipped at parse time); never the test rows."""
    import joblib
    import numpy as np
    import pandas as pd

    from src.protocol.config import POSITIVE_LABEL
    from src.protocol.split_io import load_split_manifest
    from src.selection import mcda as M
    from src.selection.data import CANDIDATES, data_hashes, forbid_test_access, load_train_val, protected_hashes

    out = []

    def add(i, name, ok, detail):
        out.append({"check": i, "name": name, "passed": bool(ok), "detail": detail})

    man = json.loads(MANIFEST.read_text())
    cfg = json.loads((OUT7 / "model_selection" / "model_selection_config.json").read_text())
    a = man["approval"]
    add(1, "all required student approvals recorded",
        all(a.get(k) for k in ("criteria_weights_approved", "qualitative_scores_approved", "normalization_and_rule_approved"))
        and bool(a.get("approved_by")) and M.is_approved(cfg) and a == cfg["approval"],
        {k: a.get(k) for k in ("criteria_weights_approved", "qualitative_scores_approved",
                               "normalization_and_rule_approved", "approved_date")})
    top = man["selection_ranking"][0]["key"] if man.get("selection_ranking") else None
    add(2, "final selected model is Random Forest",
        man["pretest_selected_model"] == EXPECTED_SELECTED == top,
        {"pretest_selected_model": man["pretest_selected_model"], "top_of_ranking": top,
         "score": man.get("pretest_selected_model_score")})
    add(3, "final selection manifest frozen",
        sha256_file(MANIFEST) == MANIFEST_HASH.read_text().strip() and man["status"].startswith("FROZEN AND APPROVED"),
        {"manifest_sha256": sha256_file(MANIFEST), "status": man["status"],
         "selection_frozen_utc": man.get("selection_frozen_utc")})
    p4 = json.loads((RESULTS_DIR / "04_classification/configs/selected_hyperparameters.json").read_text())["selected"]
    p5 = json.loads((RESULTS_DIR / "05_trees_and_ensembles/configs/selected_hyperparameters.json").read_text())["selected"]
    fc = json.loads((OUT7 / "configurations/finalized_candidates.json").read_text())["candidates"]
    cfg_ok, art_ok, cls_ok, det = True, True, True, {}
    models = {}
    for c, mc, f in zip(CANDIDATES, man["candidates"], fc):
        src = (p4 if "04_" in str(c.phase_dir) else p5)[c.source_family]
        m = joblib.load(PROJECT_ROOT / mc["artifact"])
        models[c.key] = m
        gp = m.named_steps["clf"].get_params()
        same = (mc["key"] == c.key and mc["config_id"] == src["config_id"] == f["config_id"]
                and mc["selected_params"] == src["params"] == f["selected_params"]
                and all(gp[k] == v for k, v in src["params"].items()))
        cfg_ok &= same
        h = sha256_file(PROJECT_ROOT / mc["artifact"])
        art_ok &= h == mc["artifact_sha256"] == f["artifact_sha256"]
        cls_ok &= list(m.classes_) == [-1, 1]
        det[c.key] = {"config_id": mc["config_id"], "params_match": same, "artifact_sha256": h}
    add(4, "five candidate configurations match the selected configurations (Phases 4/5)", cfg_ok,
        {k: {"config_id": v["config_id"], "params_match": v["params_match"]} for k, v in det.items()})
    add(5, "model artifact hashes match", art_ok, {k: v["artifact_sha256"] for k, v in det.items()})
    sm = load_split_manifest()
    sizes = sm.partition.value_counts().to_dict()
    add(6, "Train / Validation / Test assignments unchanged",
        data_hashes() == man["data_and_split_hashes"] and sizes == EXPECTED_SIZES,
        {"partition_sizes": sizes, "data_and_split_hashes_match": data_hashes() == man["data_and_split_hashes"]})
    hits = _static_test_calls()
    add(7, "test set never evaluated before", not _final_dir_used() and not hits,
        {"final_test_dir_exists_with_content": _final_dir_used(), "allow_test_true_calls_outside_phase7b": hits})
    p7a = json.loads((OUT7 / "provenance/phase7a_provenance.json").read_text())
    rev = json.loads((OUT7 / "selection_review/review_provenance.json").read_text())
    leak = json.loads((RESULTS_DIR / "03_preprocessing_and_leakage/target_leakage_demo/target_leakage_config.json").read_text())
    flags = {"phase7a": p7a["test_partition_accessed"], "selection_review": rev["test_partition_accessed"],
             "phase3_leakage_demo": _find_key(leak, "test_partition")}
    add(8, "no test labels / predictions inspected during model selection",
        flags["phase7a"] is False and flags["selection_review"] is False and not hits,
        {"recorded_test_access": flags, "note": "Phase 1 audited the full dataset descriptively before the split "
                                                "existed (no model, no selection)."})
    add(9, "positive class Result = -1 (Phishing)",
        POSITIVE_LABEL == -1 and man["positive_label"] == -1 and cls_ok,
        {"POSITIVE_LABEL": POSITIVE_LABEL, "manifest_positive_label": man["positive_label"], "classes_ == [-1, 1]": cls_ok})
    with forbid_test_access():
        d = load_train_val()
    Xv = d["val"]["X"]
    vp = pd.read_csv(OUT7 / "validation_comparison/validation_predictions_all_candidates.csv")
    thr = {k: bool(np.array_equal(m.predict(Xv), vp[vp.key == k].set_index("row_id").loc[Xv.index, "y_pred"]))
           for k, m in models.items()}
    add(10, "evaluation uses the original frozen classification rule", all(thr.values()) and "predict()" in man["classification_rule"],
        {"rule": man["classification_rule"], "predict_reproduces_saved_validation_predictions": thr})
    old_det = json.loads((OUT7 / "selection_review/archive_equal_weight_provisional_run/provenance/"
                                 "phase7a_provenance.json").read_text())["deterministic_outputs"]
    ev_changed = [r for r, h in old_det.items()
                  if any(s in r.split("/") for s in ("cv_comparison", "validation_comparison", "robustness", "bootstrap"))
                  and sha256_file(PROJECT_ROOT / r) != h]
    ph = protected_hashes()
    add(11, "previous Phase 1-7A results unchanged",
        ph == p7a["inputs_read_only"] and not ev_changed and rev["problems"] == [],
        {"phase1_6_and_data_files": len(ph), "changed_vs_phase7a_record": sorted(k for k in ph if ph[k] != p7a["inputs_read_only"].get(k)),
         "phase7a_evidence_files_changed": ev_changed})
    if run_tests:
        r = subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider"], cwd=PROJECT_ROOT,
                           capture_output=True, text=True)
        tail = r.stdout.strip().splitlines()[-1] if r.stdout.strip() else ""
        add(12, "existing test suite passes", r.returncode == 0, {"returncode": r.returncode, "summary": tail})
    return out


# --------------------------------------------------------------------------- gates
def check_gates(confirm: bool) -> dict:
    """All pre-conditions; raises GateError before any test data access."""
    if not confirm:
        raise GateError(f"missing {CONFIRM_FLAG}: the one-time test evaluation must be requested explicitly")
    if _final_dir_used():
        raise GateError(f"{relpath(FINAL_DIR)} already contains output: the test evaluation is one-time only "
                        "(never re-run, never overwritten)")
    if not MANIFEST.exists() or not MANIFEST_HASH.exists():
        raise GateError("pre-test freeze manifest (or its hash file) not found; run Phase 7A first")
    if sha256_file(MANIFEST) != MANIFEST_HASH.read_text().strip():
        raise GateError("manifest changed after it was frozen (SHA-256 mismatch)")
    man = json.loads(MANIFEST.read_text(encoding="utf-8"))
    a = man.get("approval", {})
    missing = [k for k in ("criteria_weights_approved", "qualitative_scores_approved", "normalization_and_rule_approved")
               if not a.get(k)]
    if missing or not a.get("approved_by"):
        raise GateError(f"student approval missing: {missing or ['approved_by']}")
    if man.get("configuration_problems"):
        raise GateError(f"configuration problems recorded: {man['configuration_problems']}")
    if not man.get("pretest_selected_model"):
        raise GateError("no pre-test selected model recorded in the manifest")
    if not man.get("selection_ranking") or man["selection_ranking"][0]["key"] != man["pretest_selected_model"]:
        raise GateError("recorded selected model is not the top of the recorded ranking")
    for rel, h in {**man["file_hashes"], **man["data_and_split_hashes"],
                   **{c["artifact"]: c["artifact_sha256"] for c in man["candidates"]}}.items():
        if sha256_file(PROJECT_ROOT / rel) != h:
            raise GateError(f"hash mismatch (frozen file changed): {rel}")
    if not PRETEST_CHECKS.exists():
        raise GateError("pre-test checks not run (python -m src.run_phase7b --pretest-checks-only)")
    pc = json.loads(PRETEST_CHECKS.read_text())
    if pc["manifest_sha256"] != sha256_file(MANIFEST) or not pc["all_passed"] or len(pc["checks"]) != 12:
        raise GateError("pre-test checks missing, failed, or made for another manifest")
    again = [c for c in pretest_checks(run_tests=False) if not c["passed"]]
    if again:
        raise GateError(f"pre-test checks fail at execution time: {[c['name'] for c in again]}")
    return man


# --------------------------------------------------------------------------- the one-time evaluation
def _write_json(path, obj):
    path.write_text(json.dumps(obj, indent=2, default=str) + "\n", encoding="utf-8")


def evaluate(man: dict) -> int:  # pragma: no cover - executed once in Phase 7B
    FINAL_DIR.mkdir(parents=True, exist_ok=True)
    started = _now()
    fd = os.open(STARTED, os.O_CREAT | os.O_EXCL | os.O_WRONLY)  # exclusive: a second run cannot pass this point
    with os.fdopen(fd, "w") as fh:
        json.dump({"started_utc": started, "command": " ".join(sys.argv), "manifest_sha256": sha256_file(MANIFEST),
                   "pretest_selected_model": man["pretest_selected_model"], "pid": os.getpid()}, fh, indent=2)
    shutil.copy2(MANIFEST, FINAL_DIR / "final_approved_selection_manifest.json")
    shutil.copy2(PRETEST_CHECKS, FINAL_DIR / "phase7b_pretest_checks.json")
    t_start = time.perf_counter()
    stage = "loading test partition"
    try:
        import joblib
        import numpy as np
        import pandas as pd
        import sklearn
        from threadpoolctl import threadpool_info

        from src.evaluation.metrics import LABELS, class_metrics, full_metrics, positive_class_proba
        from src.protocol.split_io import get_xy, load_split_manifest

        X, y = get_xy("test", allow_test=True)  # the only test access in the project
        sm = load_split_manifest().set_index("row_id")
        meta = sm.loc[X.index]
        if len(X) != EXPECTED_SIZES["test"] or set(meta.partition) != {"test"}:
            raise RuntimeError(f"unexpected test partition: {len(X)} rows, partitions {set(meta.partition)}")
        EVAL_DIR.mkdir()
        rows, cls, cms, preds, times = [], [], [], [], []
        for c in man["candidates"]:
            stage = f"evaluating {c['key']}"
            path = PROJECT_ROOT / c["artifact"]
            if sha256_file(path) != c["artifact_sha256"]:
                raise RuntimeError(f"artifact hash changed: {c['key']}")
            pipe = joblib.load(path)
            t0 = time.perf_counter()
            yp = pipe.predict(X)
            t1 = time.perf_counter()
            pp = positive_class_proba(pipe, X)
            t2 = time.perf_counter()
            m = full_metrics(y, yp, pp)
            sel = c["key"] == man["pretest_selected_model"]
            rows.append({"key": c["key"], "model": c["name"], "pretest_selected": sel, "n_rows": len(X),
                         **{f"test_{k}": v for k, v in m.items()},
                         "TP": m["true_-1_pred_-1"], "FN": m["true_-1_pred_1"], "FP": m["true_1_pred_-1"],
                         "TN": m["true_1_pred_1"], "predict_time_s": t1 - t0, "predict_proba_time_s": t2 - t1})
            cls += [{"key": c["key"], "model": c["name"], "pretest_selected": sel, **r} for r in class_metrics(y, yp)]
            cms.append({"key": c["key"], "model": c["name"], "labels_order": str(LABELS),
                        "true_phishing_pred_phishing_TP": m["true_-1_pred_-1"], "true_phishing_pred_legitimate_FN": m["true_-1_pred_1"],
                        "true_legitimate_pred_phishing_FP": m["true_1_pred_-1"], "true_legitimate_pred_legitimate_TN": m["true_1_pred_1"]})
            preds.append(pd.DataFrame({"row_id": X.index, "group_id": meta.group_id.to_numpy(), "key": c["key"],
                                       "y_true": y.to_numpy(), "y_pred": yp, "p_phishing": pp,
                                       "correct": (yp == y.to_numpy())}))
            times.append({"key": c["key"], "predict_time_s": t1 - t0, "predict_proba_time_s": t2 - t1,
                          "n_rows": len(X), "conditions": "single measurement during the one-time run; default threading; "
                          "not comparable to the Phase 7A benchmark (1 thread, median of 7)"})
        stage = "writing outputs"
        pd.DataFrame(rows).to_csv(EVAL_DIR / "test_model_metrics.csv", index=False)
        pd.DataFrame(cls).to_csv(EVAL_DIR / "test_class_metrics.csv", index=False)
        pd.DataFrame(cms).to_csv(EVAL_DIR / "test_confusion_matrices.csv", index=False)
        pd.concat(preds, ignore_index=True).to_csv(EVAL_DIR / "test_predictions.csv", index=False)
        pd.DataFrame(times).to_csv(EVAL_DIR / "test_inference_times.csv", index=False)
        tr = pd.concat([pd.DataFrame({"row_id": X.index}), meta[["group_id", "group_index", "group_size",
                        "group_is_conflicting"]].reset_index(drop=True), X.reset_index(drop=True),
                        pd.DataFrame({"Result": y.to_numpy()})], axis=1)
        tr.to_csv(EVAL_DIR / "test_rows.csv", index=False)
        _write_json(EVAL_DIR / "metric_configuration.json", {
            "positive_label": -1, "labels_order": LABELS, "metrics": "src/evaluation/metrics.py full_metrics + class_metrics",
            "macro_f1": "f1_score(average='macro', labels=[-1, 1])", "roc_auc_ap": "on P(Phishing) = predict_proba column of class -1",
            "classification_rule": man["classification_rule"], "scikit_learn": sklearn.__version__,
            "threads": [{k: i.get(k) for k in ("internal_api", "num_threads")} for i in threadpool_info()],
            "test_rows": len(X), "test_row_id_min_max": [int(X.index.min()), int(X.index.max())]})
        outputs = {relpath(p): sha256_file(p) for p in sorted(FINAL_DIR.rglob("*")) if p.is_file() and p != STARTED}
        _write_json(RECORD, {
            "status": "COMPLETED", "started_utc": started, "finished_utc": _now(),
            "duration_s": time.perf_counter() - t_start, "generator": "python -m src.run_phase7b " + CONFIRM_FLAG,
            "n_test_rows": len(X), "candidates_evaluated_once": [c["key"] for c in man["candidates"]],
            "manifest_sha256": sha256_file(MANIFEST), "pretest_selected_model": man["pretest_selected_model"],
            "selection_frozen_utc": man["selection_frozen_utc"],
            "rule": "selected model fixed before test access; not changed by test results; no refit / retuning / threshold change",
            "re_execution": "refused permanently (EXECUTION_STARTED.json exists; outputs read-only)",
            "output_sha256": outputs})
        for p in FINAL_DIR.rglob("*"):
            if p.is_file():
                p.chmod(0o444)
        print(f"test evaluation done ({len(X)} rows); pre-test selected model: {man['pretest_selected_model']}")
        return 0
    except Exception as e:  # no automatic restart; audit record kept
        _write_json(FAILED, {"status": "FAILED", "stage": stage, "error": repr(e), "traceback": traceback.format_exc(),
                             "started_utc": started, "failed_utc": _now(),
                             "rule": "do not restart automatically; report to the student"})
        print(f"PHASE 7B FAILED at stage '{stage}': {e!r} (see {relpath(FAILED)}); NOT restarted", file=sys.stderr)
        return 1


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument(CONFIRM_FLAG, dest="confirm", action="store_true")
    ap.add_argument("--pretest-checks-only", action="store_true")
    args = ap.parse_args(argv)
    if args.pretest_checks_only:
        if _final_dir_used():
            print("REFUSED: Phase 7B has already been executed; pre-test checks are frozen.", file=sys.stderr)
            return 2
        checks = pretest_checks(run_tests=True)
        ok = all(c["passed"] for c in checks) and len(checks) == 12
        _write_json(PRETEST_CHECKS, {"generated_utc": _now(), "manifest_sha256": sha256_file(MANIFEST),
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
