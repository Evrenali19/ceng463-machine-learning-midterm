"""Shared rules for the CENG463 submission package (used by check_submission_readiness.py and build_submission.py).

Official requirement (assignment PDF, "Submission Format and Deliverables"): a single archive
CENG463_Midterm_<StudentID>.zip containing the LaTeX source report and its compiled PDF, executable notebooks or
Python scripts, a requirements.txt or environment file, reproduction instructions, saved tables and figures, a
compact hardware/software summary, and a public or access-granted GitHub/Colab repository link in the report.

The student ID is read from `--student-id`, the environment variable CENG463_STUDENT_ID, or the local, git-ignored
file `submission.local.json` ({"student_id": "..."}), so that it does not have to appear in tracked files.
"""

from __future__ import annotations

import csv
import hashlib
import json
import os
import re
import shutil
import subprocess
import zlib
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPORT_DIR = ROOT / "report"
DIST_DIR = ROOT / "dist"
REPO_INFO = ROOT / "docs" / "repository_info.md"
FIGURE_MANIFEST = ROOT / "results" / "09b_final_preparation" / "figure_table_manifest.csv"
LOCAL_CONFIG = ROOT / "submission.local.json"
ORIGINALS_DIR = ROOT / "private" / "originals"  # unredacted originals of files redacted in the public repository

# Top-level entries that go into the archive (everything else is ignored).
INCLUDE_TOP = ["README.md", "REPRODUCIBILITY.md", "ENVIRONMENT.md", "requirements.txt", "requirements-lock.txt",
               "pytest.ini", ".gitignore", "src", "tests", "scripts", "data", "phishing+websites", "results", "docs",
               "report"]
EXCLUDE_DIR_NAMES = {".venv", "venv", "__pycache__", ".pytest_cache", ".mypy_cache", ".ruff_cache", ".git",
                     ".ipynb_checkpoints", ".idea", ".vscode"}
EXCLUDE_PREFIXES = ("docs/assignment/",)  # the instructor's assignment PDF is not redistributed
EXCLUDE_SUFFIXES = (".pyc", ".pyo", ".aux", ".log", ".out", ".toc", ".lof", ".lot", ".fls", ".fdb_latexmk",
                    ".synctex.gz", ".bcf", ".run.xml", ".blg", ".nav", ".snm", ".vrb", ".xdv", ".swp")
KEEP_DS_STORE = {"results/06_gym_regression/.DS_Store"}  # listed in the Phase 7A protected-input hash record

REQUIRED_FILES = [
    "README.md", "REPRODUCIBILITY.md", "ENVIRONMENT.md", "requirements.txt", "requirements-lock.txt", "pytest.ini",
    "docs/llm_usage_log.md", "docs/experimental_decisions.md", "docs/FIGURE_AND_TABLE_INDEX.md",
    "docs/repository_info.md", "docs/references/datasets.md", "docs/references/bibliography.bib",
    "docs/references/source_verification.md", "docs/references/license_and_redistribution.md",
    "phishing+websites/Training Dataset.arff", "phishing+websites/Phishing Websites Features.docx",
    "data/processed/phishing_websites.csv", "data/processed/provenance.json", "data/splits/primary_split_manifest.csv",
    "data/raw/gym_crowdedness/data.csv", "results/06_gym_regression/splits/regression_split_manifest.csv",
    "results/07_robustness_model_selection/pretest_freeze/pretest_freeze_manifest.json",
    "results/07_robustness_model_selection/final_test_phase7b/phase7b_execution_record.json",
    "results/07_robustness_model_selection/final_test_phase7b/evaluation/test_model_metrics.csv",
    "results/07_robustness_model_selection/final_test_phase7b/evaluation/test_predictions.csv",
    "results/06_gym_regression/final_test/final_regression_selection_manifest.json",
    "results/06_gym_regression/final_test/phase8_execution_record.json",
    "results/06_gym_regression/final_test/evaluation/test_metrics.csv",
    "results/06_gym_regression/final_test/evaluation/test_predictions.csv",
    "results/09b_final_preparation/environment_snapshot.json",
    "results/09b_final_preparation/figure_table_manifest.csv",
]
REQUIRED_DIRS_MIN_FILES = {"src": 50, "tests": 15, "docs/prompts": 14, "results": 500}
# The nine report sections required by the PDF (checked as warnings: wording is the student's choice).
REPORT_SECTION_HINTS = ["introduction", "data audit", "method", "validation", "result", "error analysis",
                        "model selection", "llm usage disclosure", "reference"]

OK, PENDING, MISSING, WARNING = "OK", "PENDING", "MISSING", "WARNING"  # PENDING: expected, report not yet written


@dataclass
class Check:
    item: str
    status: str
    detail: str = ""


@dataclass
class Result:
    checks: list[Check] = field(default_factory=list)

    def add(self, item: str, status: str, detail: str = "") -> None:
        self.checks.append(Check(item, status, detail))

    @property
    def n_missing(self) -> int:
        return sum(c.status == MISSING for c in self.checks)

    @property
    def n_pending(self) -> int:
        return sum(c.status == PENDING for c in self.checks)

    def table(self) -> str:
        w = max(len(c.item) for c in self.checks)
        return "\n".join(f"{c.status[:9]:9s}  {c.item:{w}s}  {c.detail}" for c in self.checks)


# ----------------------------------------------------------------------------- student id
def student_id(cli_value: str | None = None) -> str | None:
    sid = cli_value or os.environ.get("CENG463_STUDENT_ID")
    if not sid and LOCAL_CONFIG.is_file():
        sid = json.loads(LOCAL_CONFIG.read_text(encoding="utf-8")).get("student_id")
    if sid and not re.fullmatch(r"\d{5,12}", str(sid)):
        raise ValueError(f"student id must be 5-12 digits, got {sid!r}")
    return str(sid) if sid else None


def archive_name(sid: str) -> str:
    return f"CENG463_Midterm_{sid}.zip"


# ----------------------------------------------------------------------------- file selection
def is_excluded(rel: str) -> bool:
    parts = rel.split("/")
    if any(p in EXCLUDE_DIR_NAMES for p in parts[:-1]):
        return True
    if rel.startswith(EXCLUDE_PREFIXES) or rel.endswith(EXCLUDE_SUFFIXES):
        return True
    if parts[-1] == ".DS_Store" and rel not in KEEP_DS_STORE:
        return True
    if parts[-1] == ".gitkeep" and len(parts) == 2 and parts[0] != "report":
        return True
    return False


def selected_files() -> list[tuple[str, Path]]:
    """(archive-relative path, source path), sorted; originals in private/originals/ replace redacted copies."""
    out = []
    for top in INCLUDE_TOP:
        p = ROOT / top
        files = [p] if p.is_file() else sorted(x for x in p.rglob("*") if x.is_file()) if p.is_dir() else []
        for f in files:
            rel = f.relative_to(ROOT).as_posix()
            if is_excluded(rel):
                continue
            original = ORIGINALS_DIR / rel
            out.append((rel, original if original.is_file() else f))
    return sorted(out)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def write_contents_manifest(path: Path, files: list[tuple[str, Path]], prefix: str) -> None:
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh, lineterminator="\n")
        w.writerow(["archive_path", "source_path", "size_bytes", "sha256", "source_note"])
        for rel, src in files:
            note = "unredacted original from private/originals/" if ORIGINALS_DIR in src.parents else ""
            w.writerow([prefix + rel, src.relative_to(ROOT).as_posix(), src.stat().st_size, sha256_file(src), note])


def estimate_zip_bytes(files: list[tuple[str, Path]], prefix: str) -> int:
    total = 22  # end of central directory
    for rel, src in files:
        data = src.read_bytes()
        comp = zlib.compressobj(9, zlib.DEFLATED, -15)
        n = len(comp.compress(data) + comp.flush())
        name = len((prefix + rel).encode())
        total += min(n, len(data)) + 30 + name + 46 + name
    return total


# ----------------------------------------------------------------------------- report / repository checks
def repository_url() -> str | None:
    if not REPO_INFO.is_file():
        return None
    m = re.search(r"^Repository URL:\s*(\S+)\s*$", REPO_INFO.read_text(encoding="utf-8"), re.M)
    if not m:
        return None
    url = m.group(1).strip("<>`")
    return url if re.match(r"^https://(github\.com|colab\.research\.google\.com)/\S+$", url) else None


def report_files() -> tuple[list[Path], list[Path]]:
    tex = sorted(p for p in REPORT_DIR.rglob("*.tex") if p.is_file()) if REPORT_DIR.is_dir() else []
    pdf = sorted(p for p in REPORT_DIR.rglob("*.pdf") if p.is_file()) if REPORT_DIR.is_dir() else []
    return tex, pdf


def check_report(res: Result, pre_report: bool, url: str | None) -> None:
    tex, pdf = report_files()
    absent = PENDING if pre_report else MISSING
    main_tex = [p for p in tex if "\\documentclass" in p.read_text(encoding="utf-8", errors="ignore")]
    if main_tex:
        res.add("LaTeX source report (report/*.tex with \\documentclass)", OK,
                ", ".join(p.relative_to(ROOT).as_posix() for p in main_tex))
    else:
        res.add("LaTeX source report (report/*.tex with \\documentclass)", absent, "no main .tex file in report/")
    compiled = [p for p in pdf if p.read_bytes()[:5] == b"%PDF-" and p.stat().st_size > 10_000]
    if compiled:
        res.add("Compiled report PDF (report/*.pdf)", OK, ", ".join(p.relative_to(ROOT).as_posix() for p in compiled))
        if main_tex and max(p.stat().st_mtime for p in tex) > max(p.stat().st_mtime for p in compiled):
            res.add("Compiled PDF newer than LaTeX sources", WARNING, "a .tex file is newer than the PDF: recompile")
    else:
        res.add("Compiled report PDF (report/*.pdf)", absent, "no compiled PDF (>10 kB, %PDF header) in report/")
    if not main_tex:
        res.add("Repository URL inside the LaTeX report", absent, "report not yet written")
        return
    text = "\n".join(p.read_text(encoding="utf-8", errors="ignore") for p in tex)
    if url and url in text:
        res.add("Repository URL inside the LaTeX report", OK, url)
    else:
        res.add("Repository URL inside the LaTeX report", MISSING,
                f"URL from docs/repository_info.md ({url}) not found in report/*.tex")
    if compiled and url and shutil.which("pdftotext"):
        pdf_text = subprocess.run(["pdftotext", str(compiled[0]), "-"], capture_output=True, text=True).stdout
        res.add("Repository URL inside the compiled PDF", OK if url in pdf_text.replace("\n", "") else WARNING,
                "checked with pdftotext")
    low = text.lower()
    missing_sections = [s for s in REPORT_SECTION_HINTS if s not in low]
    res.add("Nine required report sections (keyword check)", WARNING if missing_sections else OK,
            ("keywords not found: " + ", ".join(missing_sections)) if missing_sections else "all keywords found")


def run_checks(pre_report: bool) -> Result:
    res = Result()
    for rel in REQUIRED_FILES:
        res.add(f"required file {rel}", OK if (ROOT / rel).is_file() else MISSING)
    for rel, n_min in REQUIRED_DIRS_MIN_FILES.items():
        n = sum(1 for p in (ROOT / rel).rglob("*") if p.is_file() and not is_excluded(p.relative_to(ROOT).as_posix())) \
            if (ROOT / rel).is_dir() else 0
        res.add(f"directory {rel}/ (>= {n_min} files)", OK if n >= n_min else MISSING, f"{n} files")
    if FIGURE_MANIFEST.is_file():
        with open(FIGURE_MANIFEST, encoding="utf-8") as fh:
            rows = list(csv.DictReader(fh))
        missing = [r["path"] for r in rows if not (ROOT / r["path"]).is_file()]
        res.add(f"figure/table assets listed in {FIGURE_MANIFEST.relative_to(ROOT).as_posix()}",
                OK if not missing else MISSING, f"{len(rows)} listed, {len(missing)} missing"
                + (": " + ", ".join(missing[:5]) if missing else ""))
    url = repository_url()
    res.add("Verified repository URL in docs/repository_info.md", OK if url else MISSING,
            url or "no 'Repository URL: https://github.com/...' line")
    check_report(res, pre_report, url)
    stray = [p.relative_to(ROOT).as_posix() for p in ROOT.rglob("*")
             if p.is_file() and ".venv" not in p.parts and p.suffix == ".pyc"]
    res.add("No bytecode caches inside the selected file set", OK,
            f"{len(stray)} .pyc files exist locally and are excluded automatically")
    return res
