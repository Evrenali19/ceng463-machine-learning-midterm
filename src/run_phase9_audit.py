"""Phase 9 - project readiness audit and safe cleanup (docs/prompts/phase9_project_readiness_audit_prompt.md).

Read-only with respect to every Phase 1-8 artifact. It never loads a data partition through the project loaders, never
fits, refits or predicts, never calls a one-time entry point and never resets a guard. It writes only to
results/09_project_readiness_audit/. With --apply-cleanup it deletes only the disposable caches listed in
cleanup_dry_run.csv (__pycache__, .pytest_cache, .DS_Store) after re-checking each path.

Modes (run with PYTHONDONTWRITEBYTECODE=1 so that the audit itself creates no bytecode caches):
  --pre            pre-cleanup snapshot: inventory, sizes, hash-record check, saved-output integrity, static guards,
                   duplicates, cleanup dry run and review table (refuses once cleanup has been applied)
  --evidence       requirements matrix, report-evidence manifest, figure checks, documentation path checks
  --apply-cleanup  remove the REMOVE rows of cleanup_dry_run.csv (once)
  --post           post-cleanup verification against the pre-cleanup inventory, imports, test suite
"""

from __future__ import annotations

import argparse
import ast
import csv
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import zlib
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "09_project_readiness_audit"
OUT_REL = "results/09_project_readiness_audit"
INVENTORY = OUT / "project_inventory.csv"
DRY = OUT / "cleanup_dry_run.csv"
APPLIED = OUT / "cleanup_applied.csv"
APPLIED_PARTIAL = OUT / "cleanup_applied.partial.csv"
REVIEW = OUT / "cleanup_review_required.csv"
PRE_JSON = OUT / "pre_cleanup_checks.json"
HASH_CHECK = OUT / "hash_record_check.csv"
HEX64 = re.compile(r"^[0-9a-f]{64}$")
F7B = "results/07_robustness_model_selection/final_test_phase7b"
F8 = "results/06_gym_regression/final_test"
ONE_TIME_ENTRY_POINTS = {"src/run_phase7b.py", "src/run_phase8.py"}
# Documents this audit is expected to modify or create (everything else must be byte-identical after cleanup).
EXPECTED_MODIFIED = {"README.md", "docs/llm_usage_log.md"}
EXPECTED_NEW_PREFIXES = (OUT_REL + "/", "src/audit/", "src/run_phase9_audit.py")


def now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def rel(p: Path) -> str:
    return p.relative_to(ROOT).as_posix()


def write_csv(path: Path, rows: list[dict], columns: list[str] | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    columns = columns or (list(rows[0].keys()) if rows else [])
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=columns, lineterminator="\n")
        w.writeheader()
        for r in rows:
            w.writerow({c: r.get(c, "") for c in columns})


def read_csv(path: Path) -> list[dict]:
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def write_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, default=str) + "\n", encoding="utf-8")


# --------------------------------------------------------------------------- walking and categories
def project_files() -> list[Path]:
    """All files except .venv (summarized separately) and this audit's own output directory."""
    out = []
    for dirpath, dirnames, filenames in os.walk(ROOT):
        d = Path(dirpath)
        if d == ROOT:
            dirnames[:] = [x for x in dirnames if x != ".venv"]
        if rel_safe(d).startswith(OUT_REL):
            dirnames[:] = []
            continue
        for fn in filenames:
            out.append(d / fn)
    return sorted(out, key=lambda p: rel(p))


def rel_safe(d: Path) -> str:
    return "" if d == ROOT else rel(d)


def is_disposable(r: str) -> bool:
    parts = r.split("/")
    return "__pycache__" in parts or r.endswith(".pyc") or parts[0] == ".pytest_cache" or parts[-1] == ".DS_Store"


def category(r: str) -> tuple[str, str]:
    parts = r.split("/")
    name = parts[-1]
    if is_disposable(r):
        return "D", "regenerable cache / OS metadata"
    if parts[0] == "phishing+websites" or parts[0] == "data":
        return "A", "original or frozen dataset / split artifact"
    if r.startswith(OUT_REL) or r.startswith("src/audit/") or r == "src/run_phase9_audit.py":
        return "B", "Phase 9 audit (regenerable)"
    if parts[0] == "results":
        return "A", "experiment evidence (Phases 1-8)"
    if r in ("docs/llm_usage_log.md", "docs/experimental_decisions.md") or r.startswith("docs/prompts/") \
            or r.startswith("docs/assignment/"):
        return "A", "LLM disclosure / decision record / official assignment"
    if name == ".gitkeep" and parts[0] in ("experiments", "notebooks"):
        return "C", "empty placeholder directory (README mentions it); human review"
    return "B", "code / configuration / documentation"


def text_corpus() -> dict[str, str]:
    """Reference corpus: code, configs, docs and machine-readable records (not CSV data, not prompts)."""
    groups = {"code": [], "docs": [], "records": []}
    for p in project_files():
        r = rel(p)
        if is_disposable(r):
            continue
        if r.startswith("src/") or r.startswith("tests/") or r in ("pytest.ini", "requirements.txt", ".gitignore"):
            if p.suffix in (".py", ".ini", ".txt", "") or r == ".gitignore":
                groups["code"].append(p.read_text(encoding="utf-8", errors="ignore"))
        elif r == "README.md" or (r.startswith("docs/") and p.suffix == ".md" and not r.startswith("docs/prompts/")):
            groups["docs"].append(p.read_text(encoding="utf-8", errors="ignore"))
        elif r.startswith("results/") and p.suffix in (".md", ".json"):
            groups["records"].append(p.read_text(encoding="utf-8", errors="ignore"))
    return {k: "\n".join(v) for k, v in groups.items()}


# --------------------------------------------------------------------------- hash records
def _looks_path(s: str) -> bool:
    return isinstance(s, str) and ("/" in s or re.search(r"\.(csv|json|joblib|arff|docx|png|pdf|md|py|npz|gz|txt)$", s)) \
        and len(s) < 300 and "\n" not in s


def _norm_path(s: str) -> str:
    s = s.strip()
    if s.startswith(str(ROOT)):
        s = s[len(str(ROOT)):].lstrip("/")
    return s[2:] if s.startswith("./") else s


def collect_hash_records() -> list[dict]:
    """(record file, path, recorded SHA-256) pairs found in every JSON / sha256.txt record in data/ and results/."""
    pairs = []
    sha_keys = ("sha256", "artifact_sha256", "manifest_sha256", "processed_csv_sha256", "csv_sha256")
    path_keys = ("path", "file", "artifact", "relpath", "manifest", "project_path", "source_csv", "processed_csv")

    def add(src, path, h):
        path = _norm_path(path)
        if HEX64.match(str(h)) and _looks_path(path):
            pairs.append({"record_file": src, "path": path, "recorded_sha256": h})

    def walk(obj, src):
        if isinstance(obj, dict):
            for k, v in obj.items():
                if isinstance(v, str) and HEX64.match(v) and _looks_path(k):
                    add(src, k, v)
                elif isinstance(v, dict) and _looks_path(k):
                    for sk in sha_keys:
                        if isinstance(v.get(sk), str):
                            add(src, k, v[sk])
            for pk in path_keys:
                if isinstance(obj.get(pk), str):
                    for sk in sha_keys:
                        if isinstance(obj.get(sk), str):
                            add(src, obj[pk], obj[sk])
            for v in obj.values():
                walk(v, src)
        elif isinstance(obj, list):
            for v in obj:
                walk(v, src)

    for p in project_files():
        r = rel(p)
        if not (r.startswith("results/") or r.startswith("data/")):
            continue
        if p.suffix == ".json":
            try:
                walk(json.loads(p.read_text(encoding="utf-8")), r)
            except (json.JSONDecodeError, UnicodeDecodeError):
                continue
    # de-duplicate identical triples
    seen, out = set(), []
    for x in pairs:
        key = (x["record_file"], x["path"], x["recorded_sha256"])
        if key not in seen:
            seen.add(key)
            out.append(x)
    return out


def check_hash_records(records: list[dict], current: dict[str, str]) -> list[dict]:
    """MATCH / DIFFERENT / PATH_NOT_IN_PROJECT; relative keys are resolved against the record's directory, and a
    DIFFERENT row is marked SUPERSEDED when a later record of the same path matches the current file."""
    rows = []
    for x in records:
        path = x["path"]
        if path not in current:
            cand = (Path(x["record_file"]).parent / path).as_posix()
            cand_up = (Path(x["record_file"]).parent.parent / path).as_posix()
            path = cand if cand in current else (cand_up if cand_up in current else path)
        cur = current.get(path)
        if cur is None:
            status = "PATH_NOT_IN_PROJECT"
        elif cur == x["recorded_sha256"]:
            status = "MATCH"
        else:
            status = "DIFFERENT"
        rows.append({**x, "resolved_path": path, "current_sha256": cur or "", "status": status})
    matched = {r["resolved_path"] for r in rows if r["status"] == "MATCH"}
    for r in rows:
        if r["status"] == "DIFFERENT":
            r["status"] = "SUPERSEDED (another record of this path matches)" if r["resolved_path"] in matched \
                else "DIFFERENT (no record matches the current file)"
        if r["status"] == "PATH_NOT_IN_PROJECT" and any(q["recorded_sha256"] == r["recorded_sha256"] and q["status"] == "MATCH"
                                                       for q in rows if q["record_file"] == r["record_file"]):
            r["status"] = "BARE-NAME KEY (same hash also recorded under the full path: MATCH)"
    return rows


# --------------------------------------------------------------------------- saved-output integrity
def _f1(tp, fp, fn):
    return 0.0 if 2 * tp + fp + fn == 0 else 2 * tp / (2 * tp + fp + fn)


def integrity_checks() -> list[dict]:
    """Post-hoc checks on SAVED outputs only (no loader, no model, no predict)."""
    import numpy as np
    import pandas as pd

    checks = []

    def chk(name, ok, detail=""):
        checks.append({"check": name, "passed": bool(ok), "detail": detail if isinstance(detail, str) else json.dumps(detail, default=str)})

    # raw sources
    prov = json.loads((ROOT / "data/processed/provenance.json").read_text())
    raw_ok = {v["path"]: sha256(ROOT / v["path"]) == v["sha256"] for v in prov["raw_files"].values()}
    chk("UCI raw files (ARFF, DOCX, .old.arff) equal data/processed/provenance.json", all(raw_ok.values()), raw_ok)
    proc_ok = {v["path"]: sha256(ROOT / v["path"]) == v["sha256"] for v in prov["processed_files"].values()} \
        if isinstance(prov.get("processed_files"), dict) else {}
    chk("processed phishing CSV equals provenance", all(proc_ok.values()) and bool(proc_ok), proc_ok)
    gym_const = re.search(r'GYM_SHA256 = "([0-9a-f]{64})"', (ROOT / "src/regression/data.py").read_text()).group(1)
    chk("Gym raw CSV equals GYM_SHA256 in src/regression/data.py", sha256(ROOT / "data/raw/gym_crowdedness/data.csv") == gym_const)

    # frozen partitions (manifests hold ids / partitions only)
    cm = pd.read_csv(ROOT / "data/splits/primary_split_manifest.csv", usecols=["partition"])
    sizes = cm.partition.value_counts().to_dict()
    chk("classification partition sizes 7,731 / 1,660 / 1,664", sizes == {"train": 7731, "val": 1660, "test": 1664}
        or sorted(sizes.values()) == [1660, 1664, 7731], sizes)
    rp = json.loads((ROOT / "results/06_gym_regression/splits/regression_split_provenance.json").read_text())
    chk("regression split manifest equals regression_split_provenance.json",
        sha256(ROOT / "results/06_gym_regression/splits/regression_split_manifest.csv") == rp["manifest_sha256"])
    rm = pd.read_csv(ROOT / "results/06_gym_regression/splits/regression_split_manifest.csv", usecols=["partition"])
    rs = rm.partition.value_counts().to_dict()
    chk("regression partition sizes 43,555 / 9,325 / 9,304", rs == {"train": 43555, "validation": 9325, "test": 9304}, rs)

    # one-time executions
    for label, base, rec_name, man_name in (("Phase 7B", F7B, "phase7b_execution_record.json", "final_approved_selection_manifest.json"),
                                            ("Phase 8", F8, "phase8_execution_record.json", "final_regression_selection_manifest.json")):
        b = ROOT / base
        rec = json.loads((b / rec_name).read_text())
        chk(f"{label}: execution record COMPLETED, no failure record",
            rec["status"] == "COMPLETED" and not [p for p in b.rglob("*") if "FAILED" in p.name.upper()])
        bad = [k for k, h in rec["output_sha256"].items() if sha256(ROOT / k) != h]
        chk(f"{label}: one-time outputs equal execution-record SHA-256 ({len(rec['output_sha256'])} files)", not bad, bad)
        writable = [rel(p) for p in b.rglob("*") if p.is_file() and "analysis" not in p.relative_to(b).parts
                    and os.access(p, os.W_OK)]
        chk(f"{label}: one-time outputs and records are read-only", not writable, writable)
        chk(f"{label}: guard file EXECUTION_STARTED.json present", (b / "EXECUTION_STARTED.json").exists())
        chk(f"{label}: manifest copy SHA-256 equals execution record", sha256(b / man_name) == rec["manifest_sha256"])
        chk(f"{label}: selection frozen before test access",
            rec["selection_frozen_utc"] < rec["started_utc"], {"frozen": rec["selection_frozen_utc"], "started": rec["started_utc"]})
        integ = json.loads((b / "analysis/integrity_verification_report.json").read_text())
        chk(f"{label}: saved integrity report has no failed check", not integ.get("failed") and
            all(c.get("passed") for c in integ.get("checks", [])), f"{len(integ.get('checks', []))} checks")
    pf = ROOT / "results/07_robustness_model_selection/pretest_freeze"
    chk("Phase 7B: pretest_freeze manifest hash file equals manifest",
        (pf / "manifest_sha256.txt").read_text().split()[0] == sha256(pf / "pretest_freeze_manifest.json"))
    p8 = ROOT / F8 / "pretest_freeze"
    chk("Phase 8: pretest_freeze manifest hash file equals manifest",
        (p8 / "manifest_sha256.txt").read_text().split()[0] == sha256(p8 / "final_regression_selection_manifest.json"))

    # artifacts named in the frozen manifests
    for label, mp in (("Phase 7B", ROOT / F7B / "final_approved_selection_manifest.json"),
                      ("Phase 8", ROOT / F8 / "final_regression_selection_manifest.json")):
        man = json.loads(mp.read_text())
        bad = [c["artifact"] for c in man["candidates"] if sha256(ROOT / c["artifact"]) != c["artifact_sha256"]]
        chk(f"{label}: model artifacts equal frozen-manifest SHA-256 ({len(man['candidates'])})", not bad, bad)

    # classification recomputation from saved test predictions
    pred = pd.read_csv(ROOT / F7B / "evaluation/test_predictions.csv")
    met = pd.read_csv(ROOT / F7B / "evaluation/test_model_metrics.csv").set_index("key")
    diffs = {}
    for k, g in pred.groupby("key"):
        y, p = g.y_true.to_numpy(), g.y_pred.to_numpy()
        tp, fn = int(((y == -1) & (p == -1)).sum()), int(((y == -1) & (p == 1)).sum())
        fp, tn = int(((y == 1) & (p == -1)).sum()), int(((y == 1) & (p == 1)).sum())
        acc = (tp + tn) / len(y)
        mf1 = (_f1(tp, fp, fn) + _f1(tn, fn, fp)) / 2
        row = met.loc[k]
        diffs[k] = dict(n=len(y), acc=acc, macro_f1=mf1, cm=(tp, fn, fp, tn),
                        d_acc=abs(acc - row.test_accuracy), d_f1=abs(mf1 - row.test_macro_f1),
                        cm_equal=(tp, fn, fp, tn) == (row.TP, row.FN, row.FP, row.TN))
    chk("Phase 7B: saved metrics recompute from saved predictions (Accuracy, Macro-F1, confusion)",
        all(v["d_acc"] < 1e-12 and v["d_f1"] < 1e-12 and v["cm_equal"] and v["n"] == 1664 for v in diffs.values()),
        {k: {"acc": round(v["acc"], 6), "macro_f1": round(v["macro_f1"], 6), "cm": v["cm"]} for k, v in diffs.items()})
    rf = diffs["random_forest"]
    chk("Phase 7B: RF Accuracy ~0.9621, Macro-F1 ~0.9616, TP/FN/FP/TN = 704/33/30/897",
        round(rf["acc"], 4) == 0.9621 and round(rf["macro_f1"], 4) == 0.9616 and rf["cm"] == (704, 33, 30, 897))
    chk("Phase 7B: GB Macro-F1 ~0.9617", round(diffs["gradient_boosting"]["macro_f1"], 4) == 0.9617)
    chk("Phase 7B: official selection Random Forest in metrics table",
        bool(met.loc["random_forest", "pretest_selected"]) and int(met.pretest_selected.sum()) == 1)

    # regression recomputation from saved test predictions
    rp_ = pd.read_csv(ROOT / F8 / "evaluation/test_predictions.csv")
    rmet = pd.read_csv(ROOT / F8 / "evaluation/test_metrics.csv").set_index("family")
    rr = {}
    for f, g in rp_.groupby("family"):
        y, p = g.y_true.to_numpy(float), g.y_pred.to_numpy(float)
        mae = float(np.mean(np.abs(y - p)))
        rmse = float(np.sqrt(np.mean((y - p) ** 2)))
        r2 = float(1 - np.sum((y - p) ** 2) / np.sum((y - y.mean()) ** 2))
        rr[f] = dict(n=len(y), mae=mae, rmse=rmse, r2=r2,
                     ok=max(abs(mae - rmet.loc[f, "mae"]), abs(rmse - rmet.loc[f, "rmse"]), abs(r2 - rmet.loc[f, "r2"])) < 1e-9)
    chk("Phase 8: saved metrics recompute from saved predictions (MAE, RMSE, R2)",
        all(v["ok"] and v["n"] == 9304 for v in rr.values()),
        {f: {k: round(v[k], 4) for k in ("mae", "rmse", "r2")} for f, v in rr.items()})
    r = rr["random_forest"]
    chk("Phase 8: RF MAE ~12.38, RMSE ~17.79, R2 ~-0.552; Dummy MAE ~18.66",
        round(r["mae"], 2) == 12.38 and round(r["rmse"], 2) == 17.79 and round(r["r2"], 3) == -0.552
        and round(rr["dummy"]["mae"], 2) == 18.66)
    chk("Phase 8: official selection Random Forest in metrics table",
        bool(rmet.loc["random_forest", "official_pretest_selected"]) and int(rmet.official_pretest_selected.sum()) == 1)
    return checks


# --------------------------------------------------------------------------- static guards
def static_guard_checks() -> list[dict]:
    rows = []
    risky = {"main", "evaluate", "get_xy", "get_meta", "predict", "fit", "run", "run_all"}
    for p in sorted((ROOT / "src").rglob("*.py")):
        r = rel(p)
        tree = ast.parse(p.read_text(encoding="utf-8"))
        allow_true = [n.lineno for n in ast.walk(tree) if isinstance(n, ast.Call)
                      and any(k.arg == "allow_test" and isinstance(k.value, ast.Constant) and k.value.value is True
                              for k in n.keywords)]
        top_calls = []
        for node in tree.body:
            if isinstance(node, ast.If) and "__name__" in ast.unparse(node.test):
                continue
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Import, ast.ImportFrom)):
                continue
            for n in ast.walk(node):
                if isinstance(n, ast.Call):
                    name = getattr(n.func, "attr", getattr(n.func, "id", ""))
                    if name in risky:
                        top_calls.append(f"{name}@{n.lineno}")
        rows.append({"module": r, "allow_test_true_calls": ";".join(map(str, allow_true)),
                     "allow_test_allowed_here": r in ONE_TIME_ENTRY_POINTS,
                     "risky_module_level_calls": ";".join(top_calls)})
    return rows


def import_check() -> list[dict]:
    """Imports every src module in a fresh interpreter (no bytecode written); importing must not run anything."""
    mods = sorted({".".join(x for x in p.relative_to(ROOT).with_suffix("").parts if x != "__init__")
                   for p in (ROOT / "src").rglob("*.py")})
    code = ("import importlib,json,sys\nres={}\nfor m in %r:\n    try:\n        importlib.import_module(m); res[m]='ok'\n"
            "    except Exception as e:\n        res[m]=type(e).__name__+': '+str(e)[:200]\nprint(json.dumps(res))") % (mods,)
    env = {**os.environ, "PYTHONDONTWRITEBYTECODE": "1"}
    out = subprocess.run([sys.executable, "-c", code], cwd=ROOT, capture_output=True, text=True, env=env, timeout=600)
    res = json.loads(out.stdout.strip().splitlines()[-1])
    return [{"module": m, "import": v} for m, v in res.items()]


# --------------------------------------------------------------------------- pre-cleanup snapshot
def venv_summary() -> dict:
    n, b = 0, 0
    for dirpath, _, files in os.walk(ROOT / ".venv"):
        for f in files:
            fp = Path(dirpath) / f
            if not fp.is_symlink():
                n += 1
                b += fp.stat().st_size
    return {"files": n, "bytes": b}


def zipped_estimate(paths: list[Path]) -> int:
    total = 0
    for p in paths:
        c = zlib.compressobj(6)
        n = 0
        with open(p, "rb") as f:
            for chunk in iter(lambda: f.read(1 << 20), b""):
                n += len(c.compress(chunk))
        n += len(c.flush())
        total += n + 100 + 2 * len(rel(p))  # local + central directory headers (approximate)
    return total


def run_pre() -> int:
    if APPLIED.exists():
        print("REFUSED: cleanup already applied; the pre-cleanup snapshot must not be overwritten.", file=sys.stderr)
        return 2
    OUT.mkdir(parents=True, exist_ok=True)
    files = project_files()
    corpus = text_corpus()
    current = {rel(p): sha256(p) for p in files}
    records = collect_hash_records()
    recorded_paths = {x["path"] for x in records}
    rows = []
    for p in files:
        r = rel(p)
        st = p.stat()
        cat, why = category(r)
        name = p.name
        parent = rel_safe(p.parent)
        by_code = r in corpus["code"] or (len(name) > 6 and name in corpus["code"])
        by_docs = r in corpus["docs"] or (len(name) > 6 and name in corpus["docs"])
        by_rec = r in corpus["records"] or (len(name) > 6 and name in corpus["records"])
        parent_ref = bool(parent) and parent in corpus["code"]
        protected = cat == "A" or r in recorded_paths
        repro = cat in ("A", "B") and not (r.startswith("docs/prompts/") or r == "docs/llm_usage_log.md"
                                           or r.startswith("docs/assignment/"))
        report = r.startswith("results/") or r.startswith("docs/") or r == "README.md"
        rows.append({"path": r, "file_type": p.suffix.lstrip(".") or name, "size_bytes": st.st_size,
                     "sha256": current[r], "mtime_utc": datetime.fromtimestamp(st.st_mtime, timezone.utc).isoformat(timespec="seconds"),
                     "referenced_by_code": by_code, "referenced_by_docs": by_docs, "referenced_by_records": by_rec,
                     "parent_dir_referenced_by_code": parent_ref, "in_hash_record": r in recorded_paths,
                     "needed_for_reproducibility": repro, "needed_for_reporting": report and cat != "D",
                     "protected_artifact": protected and cat != "D", "retention_category": cat, "category_reason": why})
    vs = venv_summary()
    rows.append({"path": ".venv/", "file_type": "directory-aggregate", "size_bytes": vs["bytes"], "sha256": "",
                 "mtime_utc": "", "referenced_by_code": False, "referenced_by_docs": True, "referenced_by_records": False,
                 "parent_dir_referenced_by_code": False, "in_hash_record": False, "needed_for_reproducibility": False,
                 "needed_for_reporting": False, "protected_artifact": False, "retention_category": "B",
                 "category_reason": f"local virtual environment ({vs['files']} files); KEEP in working copy; exclude "
                                    "from submission ZIP (recreate from requirements.txt)"})
    write_csv(INVENTORY, rows)

    # hash records
    hrows = check_hash_records(records, current)
    for h in hrows:
        cat = category(h["path"])[0] if h["status"] != "PATH_NOT_IN_PROJECT" else ""
        h["path_category"] = cat
        h["living_document"] = h["path"] in ("README.md", "docs/experimental_decisions.md", "docs/llm_usage_log.md") \
            or h["path"].startswith("docs/prompts/")
    write_csv(HASH_CHECK, hrows)

    # sizes
    by_top, by_res, by_cat, by_ext = defaultdict(lambda: [0, 0]), defaultdict(lambda: [0, 0]), defaultdict(lambda: [0, 0]), defaultdict(lambda: [0, 0])
    for x in rows[:-1]:
        top = x["path"].split("/")[0] if "/" in x["path"] else "(root files)"
        for d, k in ((by_top, top), (by_cat, x["retention_category"]), (by_ext, x["file_type"])):
            d[k][0] += 1
            d[k][1] += int(x["size_bytes"])
        if x["path"].startswith("results/"):
            k = "/".join(x["path"].split("/")[:2])
            by_res[k][0] += 1
            by_res[k][1] += int(x["size_bytes"])
    by_top[".venv"] = [vs["files"], vs["bytes"]]

    # duplicates
    dup = defaultdict(list)
    for x in rows[:-1]:
        if x["retention_category"] != "D" and int(x["size_bytes"]) > 0:
            dup[x["sha256"]].append(x["path"])
    dup_groups = [v for v in dup.values() if len(v) > 1]

    # cleanup dry run
    code_mentions = {}
    for k in ("__pycache__", ".pytest_cache", ".DS_Store"):
        hits = [rel(q) for q in sorted(list((ROOT / "src").rglob("*.py")) + list((ROOT / "tests").rglob("*.py")) + [ROOT / "pytest.ini"])
                if not is_disposable(rel(q)) and rel(q) != "src/run_phase9_audit.py" and k in q.read_text(encoding="utf-8")]
        code_mentions[k] = "; ".join(hits) + (" (exclusion filter only, not a dependency)" if hits else "") if hits else "none"
    gitignore = (ROOT / ".gitignore").read_text()
    groups = defaultdict(list)
    for x in rows[:-1]:
        if x["retention_category"] != "D":
            continue
        parts = x["path"].split("/")
        if "__pycache__" in parts:
            key = "/".join(parts[:parts.index("__pycache__") + 1])
        elif parts[0] == ".pytest_cache":
            key = ".pytest_cache"
        else:
            key = x["path"]
        groups[key].append(x)
    dry = []
    for key, xs in sorted(groups.items()):
        kind = "__pycache__" if key.endswith("__pycache__") else (".pytest_cache" if key == ".pytest_cache" else ".DS_Store")
        in_hash = any(x["in_hash_record"] for x in xs)
        dry.append({"path": key, "kind": kind, "file_count": len(xs), "bytes": sum(int(x["size_bytes"]) for x in xs),
                    "referenced_by_code_or_tests": code_mentions[kind],
                    "in_hash_record_or_manifest": in_hash,
                    "ignored_by_gitignore": kind in gitignore,
                    "reason": {"__pycache__": "Python bytecode cache; regenerated automatically on import",
                               ".pytest_cache": "pytest cache (last-failed / node ids); regenerated by pytest",
                               ".DS_Store": "macOS Finder metadata; no project content"}[kind],
                    "recovery": "regenerated automatically (Python / pytest / Finder)",
                    "action": "REMOVE" if not in_hash else "KEEP (in hash record)"})
    write_csv(DRY, dry)

    # review table (nothing here is deleted)
    review = [{"path": ".venv/", "issue": "local environment (396 MB class); not project evidence",
               "recommendation": "KEEP in working copy; EXCLUDE from submission ZIP; recreate with requirements.txt",
               "action_taken": "none"},
              {"path": "experiments/.gitkeep; notebooks/.gitkeep", "issue": "empty placeholder directories described in README",
               "recommendation": "student decides: keep (harmless) or remove the directories and their README lines",
               "action_taken": "none"},
              {"path": "phishing+websites/.old.arff", "issue": "unused hidden file from the UCI zip (D-001)",
               "recommendation": "KEEP (original source, hash-checked by tests/test_raw_integrity.py)", "action_taken": "none"},
              {"path": "docs/assignment/CENG463_Fall_2026_27_TakeHome.pdf",
               "issue": "copy of the instructor's assignment PDF (Phase 9, byte-identical to ~/Downloads)",
               "recommendation": "KEEP locally; student decides whether it belongs in a PUBLIC repository / the ZIP",
               "action_taken": "none"},
              {"path": "results/07_robustness_model_selection/selection_review/archive_equal_weight_provisional_run/",
               "issue": "archived provisional run (byte-identical copy, D-047)",
               "recommendation": "KEEP (historical evidence referenced by README and D-047)", "action_taken": "none"}]
    for g in dup_groups:
        review.append({"path": "; ".join(g), "issue": f"byte-identical files ({len(g)})",
                       "recommendation": "KEEP all: each copy is referenced by its own phase / manifest / test",
                       "action_taken": "none"})
    for x in sorted(rows[:-1], key=lambda x: -int(x["size_bytes"]))[:8]:
        if x["retention_category"] == "A":
            review.append({"path": x["path"], "issue": f"large file ({int(x['size_bytes']) / 1e6:.1f} MB)",
                           "recommendation": "KEEP (evidence; size alone is no reason to delete); counts toward ZIP size",
                           "action_taken": "none"})
    write_csv(REVIEW, review, ["path", "issue", "recommendation", "action_taken"])

    # integrity + static
    integ = integrity_checks()
    static = static_guard_checks()
    write_csv(OUT / "static_guard_scan.csv", static)
    bad_allow = [s["module"] for s in static if s["allow_test_true_calls"] and not s["allow_test_allowed_here"]]
    risky = [s for s in static if s["risky_module_level_calls"]]

    zip_paths = [ROOT / x["path"] for x in rows[:-1] if x["retention_category"] != "D"]
    raw_bytes = sum(p.stat().st_size for p in zip_paths)
    est = zipped_estimate(zip_paths)
    pdf_bytes = (ROOT / "docs/assignment/CENG463_Fall_2026_27_TakeHome.pdf").stat().st_size

    summary = {"generated_utc": now(), "generator": "python -m src.run_phase9_audit --pre",
               "n_files_excluding_venv": len(files), "bytes_excluding_venv": sum(int(x["size_bytes"]) for x in rows[:-1]),
               "venv": vs, "by_top_level": dict(by_top), "by_results_phase": dict(by_res), "by_category": dict(by_cat),
               "by_extension": dict(by_ext), "duplicate_groups": dup_groups,
               "hash_records": {"pairs": len(hrows), **{st: sum(h["status"] == st for h in hrows) for st in sorted({h["status"] for h in hrows})}},
               "integrity_checks": integ, "integrity_failed": [c["check"] for c in integ if not c["passed"]],
               "allow_test_true_outside_entry_points": bad_allow, "risky_module_level_calls": risky,
               "submission_estimate": {"files": len(zip_paths), "raw_bytes": raw_bytes, "zip_deflate6_estimate_bytes": est,
                                       "assignment_pdf_bytes": pdf_bytes},
               "cleanup_dry_run": dry}
    write_json(PRE_JSON, summary)
    write_size_summary(summary)
    print(f"pre-cleanup snapshot: {len(files)} files | integrity failed: {summary['integrity_failed']} | "
          f"hash records {summary['hash_records']} | allow_test outside entry points: {bad_allow}")
    return 0


def mb(b) -> str:
    return f"{int(b) / 1e6:,.2f} MB"


def write_size_summary(s: dict) -> None:
    L = ["# Phase 9 — project size summary (before cleanup)", "",
         f"Generated by `python -m src.run_phase9_audit --pre` at {s['generated_utc']}. Sizes are apparent file sizes "
         "(bytes / 10^6 = MB); `du` block sizes are slightly larger.", "",
         f"- Project files excluding `.venv`: **{s['n_files_excluding_venv']} files, {mb(s['bytes_excluding_venv'])}**",
         f"- `.venv`: {s['venv']['files']} files, {mb(s['venv']['bytes'])} (local environment; not evidence)",
         f"- Total including `.venv`: {mb(s['bytes_excluding_venv'] + s['venv']['bytes'])}", "",
         "## By top-level directory", "", "| directory | files | size |", "|---|---:|---:|"]
    for k, (n, b) in sorted(s["by_top_level"].items(), key=lambda kv: -kv[1][1]):
        L.append(f"| `{k}` | {n} | {mb(b)} |")
    L += ["", "## Results by phase", "", "| directory | files | size |", "|---|---:|---:|"]
    for k, (n, b) in sorted(s["by_results_phase"].items()):
        L.append(f"| `{k}` | {n} | {mb(b)} |")
    L += ["", "## By retention category", "", "| category | meaning | files | size |", "|---|---|---:|---:|"]
    meaning = {"A": "critical, immutable evidence", "B": "code / reproducibility / report", "C": "human review",
               "D": "disposable cache / OS metadata"}
    for k, (n, b) in sorted(s["by_category"].items()):
        L.append(f"| {k} | {meaning[k]} | {n} | {mb(b)} |")
    L += ["", "## By file type", "", "| type | files | size |", "|---|---:|---:|"]
    for k, (n, b) in sorted(s["by_extension"].items(), key=lambda kv: -kv[1][0]):
        L.append(f"| {k} | {n} | {mb(b)} |")
    e = s["submission_estimate"]
    L += ["", "## Future submission size (estimate, nothing copied)", "",
          f"- Files that would be packaged (everything except `.venv` and category D): {e['files']} files, {mb(e['raw_bytes'])} raw.",
          f"- Estimated ZIP size (DEFLATE level 6, computed in memory, plus header estimate): **{mb(e['zip_deflate6_estimate_bytes'])}**.",
          f"- Includes the assignment PDF copy ({mb(e['assignment_pdf_bytes'])}) and the Phase 9 audit outputs created before this "
          "summary; excludes the LaTeX report and compiled PDF (not yet written).", ""]
    (OUT / "project_size_summary.md").write_text("\n".join(L), encoding="utf-8")


# --------------------------------------------------------------------------- evidence / figures / doc paths
def split_paths(s: str) -> list[str]:
    out = []
    for tok in s.split(";"):
        tok = tok.strip()
        if tok and ("/" in tok) and " " not in tok:
            out.append(tok)
    return out


def figure_checks() -> list[dict]:
    from PIL import Image
    rows = []
    for p in sorted((ROOT / "results").rglob("*.png")):
        r = rel(p)
        if r.startswith(OUT_REL):
            continue
        with Image.open(p) as im:
            w, h = im.size
            dpi = im.info.get("dpi", (None, None))[0]
        cap_files = [q for q in (p.parent / "figure_captions.json", p.parent.parent / "figure_captions.json") if q.exists()]
        captioned = any(p.stem in q.read_text(encoding="utf-8") for q in cap_files)
        rows.append({"png": r, "width_px": w, "height_px": h, "dpi": round(dpi) if dpi else "",
                     "pdf_variant": p.with_suffix(".pdf").exists(), "caption_in_figure_captions_json": captioned,
                     "dpi_ge_300": bool(dpi and dpi >= 299.5)})
    return rows


def doc_path_checks() -> list[dict]:
    names = {p.name for p in project_files()} | {p.name for p in (ROOT / "results").rglob("*") if p.is_dir()}
    names |= {p.name for p in OUT.glob("*") if p.is_file()}  # Phase 9 outputs (excluded from project_files)
    rows = []
    docs = [ROOT / "README.md"] + [p for p in (ROOT / "docs").glob("*.md")] + \
           [p for p in (ROOT / "results").rglob("*.md") if not rel(p).startswith(OUT_REL)]
    for d in docs:
        text = d.read_text(encoding="utf-8")
        for tok in sorted(set(re.findall(r"`([^`\n]+)`", text))):
            t = tok.strip()
            if any(c in t for c in "*{}<>|…$=() ") or t.startswith("-") or "..." in t or t.startswith("~"):
                continue
            if not ("/" in t or re.search(r"\.(csv|json|joblib|arff|docx|png|pdf|md|py|npz|gz|txt|ini)$", t)):
                continue
            if t.startswith("http") or t.startswith("python") or t.startswith("src.") and "/" not in t:
                continue
            if t.startswith(".") and "/" not in t or re.match(r"^10\.\d{4,}/", t) or t == "ANY/ANY":
                continue  # bare extension, DOI or wildcard notation, not a path
            t2 = t.rstrip("/").rstrip(",.")
            t2 = re.sub(r"\.(csv|md)/\.(csv|md)$", r".\1", t2)  # "file.csv/.md" notation
            cands = [ROOT / t2, d.parent / t2, d.parent.parent / t2]
            cands += [c.with_name(c.name + ext) for c in list(cands) for ext in (".png", ".pdf")]  # figure stems
            ok = any(c.exists() for c in cands) or ("/" not in t2 and t2 in names)
            if not ok and "/" in t2:  # also accept paths relative to any results phase directory
                ok = any((q / t2).exists() for q in (ROOT / "results").iterdir() if q.is_dir())
            rows.append({"document": rel(d), "path_token": t, "resolves": ok})
    return rows


def run_evidence() -> int:
    from src.audit.phase9_evidence import MANIFEST_COLUMNS, MATRIX_COLUMNS, REPORT_MANIFEST, REQUIREMENTS
    OUT.mkdir(parents=True, exist_ok=True)
    mrows = []
    for r in REQUIREMENTS:
        cited = []
        for c in ("existing_implementation", "relevant_configuration", "result_files", "figures_tables"):
            cited += split_paths(r[c])
        missing = [c for c in cited if not (ROOT / c.rstrip("/")).exists()]
        mrows.append({**r, "n_cited_paths": len(cited), "cited_paths_missing": "; ".join(missing)})
    write_csv(OUT / "requirements_matrix_q1_q5.csv", mrows, MATRIX_COLUMNS + ["n_cited_paths", "cited_paths_missing"])
    erows = []
    for r in REPORT_MANIFEST:
        p = r["path_or_item"]
        is_path = "/" in p and " " not in p and r["item_type"] in ("evidence", "figure", "table")
        erows.append({**r, "path_exists": (ROOT / p.rstrip("/")).exists() if is_path else ""})
    write_csv(OUT / "report_evidence_manifest.csv", erows, MANIFEST_COLUMNS + ["path_exists"])
    figs = figure_checks()
    write_csv(OUT / "figure_asset_checks.csv", figs)
    docs = doc_path_checks()
    write_csv(OUT / "documentation_path_checks.csv", docs)
    n_missing = sum(bool(m["cited_paths_missing"]) for m in mrows)
    print(f"evidence: {len(mrows)} requirement rows ({sum(m['n_cited_paths'] for m in mrows)} cited paths, rows with "
          f"missing paths: {n_missing}) | manifest rows {len(erows)} (missing: "
          f"{sum(e['path_exists'] is False for e in erows)}) | figures {len(figs)} (no PDF: "
          f"{sum(not f['pdf_variant'] for f in figs)}, dpi<300: {sum(not f['dpi_ge_300'] for f in figs)}, no caption: "
          f"{sum(not f['caption_in_figure_captions_json'] for f in figs)}) | doc path tokens {len(docs)} (unresolved: "
          f"{sum(not d['resolves'] for d in docs)})")
    return 0


# --------------------------------------------------------------------------- cleanup
def run_apply_cleanup() -> int:
    if APPLIED.exists():
        print("REFUSED: cleanup already applied (cleanup_applied.csv exists).", file=sys.stderr)
        return 2
    if not (DRY.exists() and INVENTORY.exists()):
        print("REFUSED: run --pre first.", file=sys.stderr)
        return 2
    inv = {r["path"]: r for r in read_csv(INVENTORY)}
    protected = {p for p, r in inv.items() if r["retention_category"] in ("A", "B", "C")}
    applied = []
    cols = ["removed_path", "kind", "file_count", "freed_bytes", "reason", "verification", "removed_utc"]

    def log(entry):  # written after EVERY removal, so an aborted run still leaves a complete log
        applied.append(entry)
        write_csv(APPLIED_PARTIAL, applied, cols)

    for row in read_csv(DRY):
        if row["action"] != "REMOVE":
            continue
        target = ROOT / row["path"]
        r = row["path"]
        # re-check: must be a disposable path, inside the project, outside .venv and results/, and not protected
        assert is_disposable(r) or r.endswith("__pycache__") or r == ".pytest_cache", r
        assert target.resolve().is_relative_to(ROOT) and not r.startswith(".venv"), r
        # inside results/ only Finder metadata that no hash record lists may be removed (dry run: action REMOVE)
        assert not r.startswith("results/") or (r.endswith("/.DS_Store") and row["in_hash_record_or_manifest"] == "False"), r
        if not target.exists():
            log({"removed_path": r, "kind": row["kind"], "file_count": row["file_count"], "freed_bytes": row["bytes"],
                 "reason": row["reason"],
                 "verification": "removed by the first --apply-cleanup attempt on 2026-12-08, which then stopped at a "
                                 "safety assertion (results/.DS_Store) before writing its log; counts taken from the "
                                 "dry run; absence confirmed here; post-cleanup hash comparison + imports + test suite",
                 "removed_utc": "first attempt (time not logged)"})
            continue
        files = [target] if target.is_file() else [p for p in target.rglob("*") if p.is_file()]
        assert all(is_disposable(rel(f)) for f in files), r
        assert not any(rel(f) in protected for f in files), r
        n, b = len(files), sum(f.stat().st_size for f in files)
        if target.is_dir():
            shutil.rmtree(target)
        else:
            target.unlink()
        log({"removed_path": r, "kind": row["kind"], "file_count": n, "freed_bytes": b, "reason": row["reason"],
             "verification": "pattern re-checked; no file in A/B/C inventory; post-cleanup hash comparison + "
                             "imports + test suite (post_cleanup_integrity_report.md)",
             "removed_utc": now()})
    write_csv(APPLIED, applied, cols)
    APPLIED_PARTIAL.unlink(missing_ok=True)
    print(f"cleanup applied: {len(applied)} paths, {sum(int(a['file_count']) for a in applied)} files, "
          f"{sum(int(a['freed_bytes']) for a in applied)} bytes")
    return 0


def compare_to_inventory() -> dict:
    inv = {r["path"]: r for r in read_csv(INVENTORY) if r["file_type"] != "directory-aggregate"}
    now_files = {rel(p): p for p in project_files()}
    changed, missing, new, d_present, expected_mod, d_kept = [], [], [], [], [], []
    removed = {a["removed_path"] for a in read_csv(APPLIED)} if APPLIED.exists() else set()
    for path, r in inv.items():
        if r["retention_category"] == "D":
            if path in now_files:
                # a disposable file is "still present" only if it belonged to a REMOVE row of the dry run
                in_removed = any(path == x or path.startswith(x + "/") for x in removed)
                (d_present if in_removed else d_kept).append(path)
            continue
        if path not in now_files:
            missing.append(path)
        elif sha256(now_files[path]) != r["sha256"]:
            # the Phase 9 audit code itself may be edited during the audit; everything else must be identical
            ok = path in EXPECTED_MODIFIED or path.startswith(EXPECTED_NEW_PREFIXES)
            (expected_mod if ok else changed).append(path)
    for path in now_files:
        if path not in inv and not is_disposable(path):
            new.append(path)
    unexpected_new = [p for p in new if not p.startswith(EXPECTED_NEW_PREFIXES)]
    return {"compared_files": sum(r["retention_category"] != "D" for r in inv.values()),
            "unexpected_changed": changed, "missing": missing, "expected_modified": expected_mod, "new_files": new,
            "unexpected_new": unexpected_new, "disposable_still_present": d_present,
            "disposable_kept_by_dry_run": d_kept}


def run_post() -> int:
    if not APPLIED.exists():
        print("REFUSED: run --apply-cleanup first.", file=sys.stderr)
        return 2
    env = {**os.environ, "PYTHONDONTWRITEBYTECODE": "1"}
    before_tests = compare_to_inventory()
    integ = integrity_checks()
    imports = import_check()
    static = static_guard_checks()
    t = subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider"], cwd=ROOT, capture_output=True,
                       text=True, env=env, timeout=1800)
    summary_line = [ln for ln in t.stdout.strip().splitlines() if " passed" in ln or " failed" in ln or " error" in ln][-1:]
    after_tests = compare_to_inventory()
    applied = read_csv(APPLIED)
    res = {"generated_utc": now(), "generator": "python -m src.run_phase9_audit --post",
           "comparison_before_tests": before_tests, "comparison_after_tests": after_tests,
           "integrity_checks": integ, "integrity_failed": [c["check"] for c in integ if not c["passed"]],
           "imports_failed": [i for i in imports if i["import"] != "ok"], "n_modules_imported": len(imports),
           "allow_test_true_outside_entry_points": [s["module"] for s in static if s["allow_test_true_calls"] and not s["allow_test_allowed_here"]],
           "risky_module_level_calls": [s for s in static if s["risky_module_level_calls"]],
           "pytest_returncode": t.returncode, "pytest_summary": summary_line,
           "cleanup": {"paths": len(applied), "files": sum(int(a["file_count"]) for a in applied),
                       "bytes": sum(int(a["freed_bytes"]) for a in applied)}}
    write_json(OUT / "post_cleanup_integrity.json", res)
    ok = lambda c: not (c["unexpected_changed"] or c["missing"] or c["unexpected_new"] or c["disposable_still_present"])
    L = ["# Phase 9 — post-cleanup integrity report", "",
         f"Generated by `python -m src.run_phase9_audit --post` at {res['generated_utc']} (with `PYTHONDONTWRITEBYTECODE=1`; "
         "pytest with `-p no:cacheprovider`, so the verification itself recreates no cache). Reference: the pre-cleanup "
         "inventory `project_inventory.csv` (SHA-256 of every non-`.venv` file).", "",
         "## Cleanup applied", "",
         f"- {res['cleanup']['paths']} paths removed, {res['cleanup']['files']} files, {res['cleanup']['bytes']:,} bytes "
         "(details: `cleanup_applied.csv`). Only `__pycache__`, `.pytest_cache` and `.DS_Store` were removed.", "",
         "## Hash comparison against the pre-cleanup snapshot", "",
         "| stage | files compared | unexpected changes | missing | unexpected new files | disposable files still present | result |",
         "|---|---:|---:|---:|---:|---:|---|"]
    for label, c in (("after cleanup, before tests", before_tests), ("after the test suite", after_tests)):
        L.append(f"| {label} | {c['compared_files']} | {len(c['unexpected_changed'])} | {len(c['missing'])} | "
                 f"{len(c['unexpected_new'])} | {len(c['disposable_still_present'])} | {'PASS' if ok(c) else 'FAIL'} |")
    L += ["", f"- Expected modifications (Phase 9 README / LLM-log updates and the audit code itself): "
              f"{', '.join(f'`{p}`' for p in after_tests['expected_modified']) or 'none'}.",
          f"- New files (all Phase 9 audit outputs / audit code): {len(after_tests['new_files'])}.",
          f"- Disposable file deliberately kept (listed in the Phase 7A protected-input hash record; the dry run marked it "
          f"KEEP): {', '.join(f'`{p}`' for p in after_tests['disposable_kept_by_dry_run']) or 'none'}.",
          "- Category A (raw data, splits, models, Phase 1-8 results, final test outputs, LLM logs, prompts, decision log) "
          "and category B files other than the two expected documents are byte-identical to the snapshot.", "",
          "## Saved-output integrity (no loader, no model, no predict)", "", "| check | result | detail |", "|---|---|---|"]
    for c in integ:
        d = c["detail"] if len(c["detail"]) < 160 else c["detail"][:157] + "..."
        L.append(f"| {c['check']} | {'PASS' if c['passed'] else 'FAIL'} | {d.replace('|', '/')} |")
    L += ["", "## Imports and static guards", "",
          f"- {res['n_modules_imported']} `src` modules imported in a fresh interpreter: "
          f"{'all OK' if not res['imports_failed'] else res['imports_failed']}. Importing runs no evaluation "
          "(entry points are behind `if __name__ == \"__main__\"`).",
          f"- `allow_test=True` calls outside `src/run_phase7b.py` / `src/run_phase8.py`: "
          f"{res['allow_test_true_outside_entry_points'] or 'none'}.",
          f"- Module-level calls to main / evaluate / get_xy / get_meta / predict / fit: "
          f"{[s['module'] for s in res['risky_module_level_calls']] or 'none'}.", "",
          "## Test suite", "",
          f"- `python -m pytest -q -p no:cacheprovider`: return code {res['pytest_returncode']}; summary: "
          f"`{res['pytest_summary'][0] if res['pytest_summary'] else 'n/a'}`.",
          "- The suite contains no call that performs a test-set evaluation: the Phase 7B / 8 tests block the data accessors "
          "and stub `evaluate`; post-execution tests read saved outputs only.", "",
          "## Verdict", "",
          ("PASS: no protected file changed; only disposable caches were removed." if ok(after_tests) and not res["integrity_failed"]
           and not res["imports_failed"] and res["pytest_returncode"] == 0 else "ATTENTION: see the failing rows above."), ""]
    (OUT / "post_cleanup_integrity_report.md").write_text("\n".join(L), encoding="utf-8")
    print(f"post: unexpected changes {len(after_tests['unexpected_changed'])}, missing {len(after_tests['missing'])}, "
          f"unexpected new {after_tests['unexpected_new']}, integrity failed {res['integrity_failed']}, "
          f"imports failed {len(res['imports_failed'])}, pytest {res['pytest_summary']}")
    return 0 if ok(after_tests) and not res["integrity_failed"] and res["pytest_returncode"] == 0 else 1


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--pre", action="store_true")
    g.add_argument("--evidence", action="store_true")
    g.add_argument("--apply-cleanup", action="store_true")
    g.add_argument("--post", action="store_true")
    a = ap.parse_args(argv)
    if a.pre:
        return run_pre()
    if a.evidence:
        return run_evidence()
    if a.apply_cleanup:
        return run_apply_cleanup()
    return run_post()


if __name__ == "__main__":
    sys.exit(main())
