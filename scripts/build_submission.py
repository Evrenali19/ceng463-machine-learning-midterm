"""Build the official submission archive CENG463_Midterm_<StudentID>.zip (deterministic).

    python scripts/build_submission.py            # after report/*.tex and the compiled report PDF exist

Steps:
1. Run the FINAL readiness checks (report source, compiled PDF, repository URL in the report, required files,
   all figure/table assets). If anything is MISSING the script stops and writes nothing.
2. Collect the file set (see scripts/submission_common.py): code, tests, scripts, data, results, docs, report;
   excluding .venv, caches, .DS_Store (except one hash-recorded file), LaTeX build files, the instructor's
   assignment PDF and git metadata. Unredacted originals in private/originals/ replace redacted public copies.
3. Write dist/CENG463_Midterm_<StudentID>.zip deterministically: sorted entries, fixed timestamp
   1980-01-01 00:00:00, fixed permissions, DEFLATE level 9, one top-level folder CENG463_Midterm_<StudentID>/.
4. Validate the archive (CRC test, entry list and per-entry SHA-256 against the sources) and write
   dist/CENG463_Midterm_<StudentID>.zip.sha256 and dist/CENG463_Midterm_<StudentID>_contents.csv.

The archive is never created without the report. An existing archive is not overwritten unless --overwrite.
"""

from __future__ import annotations

import argparse
import hashlib
import sys
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import submission_common as S  # noqa: E402

FIXED_TIME = (1980, 1, 1, 0, 0, 0)


def build(files: list[tuple[str, Path]], prefix: str, out: Path) -> None:
    tmp = out.with_suffix(".zip.partial")
    with zipfile.ZipFile(tmp, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as zf:
        for rel, src in files:
            info = zipfile.ZipInfo(prefix + rel, date_time=FIXED_TIME)
            info.compress_type = zipfile.ZIP_DEFLATED
            info.external_attr = (0o100644 & 0xFFFF) << 16
            info.create_system = 3
            zf.writestr(info, src.read_bytes(), compress_type=zipfile.ZIP_DEFLATED, compresslevel=9)
    tmp.replace(out)


def validate(out: Path, files: list[tuple[str, Path]], prefix: str) -> list[str]:
    problems = []
    with zipfile.ZipFile(out) as zf:
        bad = zf.testzip()
        if bad:
            problems.append(f"CRC error in {bad}")
        names = zf.namelist()
        expected = [prefix + rel for rel, _ in files]
        if names != expected:
            problems.append("archive entry list differs from the selected file set")
        for (rel, src), name in zip(files, names):
            if hashlib.sha256(zf.read(name)).hexdigest() != S.sha256_file(src):
                problems.append(f"content mismatch: {name}")
        for must in ("report/", "README.md", "requirements.txt", "REPRODUCIBILITY.md", "ENVIRONMENT.md"):
            if not any(n.startswith(prefix + must) for n in names):
                problems.append(f"required entry missing in archive: {must}")
        if any("/.venv/" in n or "__pycache__" in n or n.endswith(".pyc") for n in names):
            problems.append("environment or cache files inside the archive")
    return problems


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--student-id", help="student ID (default: CENG463_STUDENT_ID or submission.local.json)")
    ap.add_argument("--out-dir", type=Path, default=S.DIST_DIR)
    ap.add_argument("--overwrite", action="store_true")
    a = ap.parse_args(argv)

    res = S.run_checks(pre_report=False)
    sid = S.student_id(a.student_id)
    if not sid:
        res.add("Student ID available for the archive name", S.MISSING, "use --student-id or submission.local.json")
    if res.n_missing:
        print(res.table())
        print(f"\nREFUSED: {res.n_missing} required item(s) MISSING. No archive was written. "
              "The report source (report/*.tex) and its compiled PDF must exist before the package is built.")
        return 2
    out = a.out_dir / S.archive_name(sid)
    if out.exists() and not a.overwrite:
        print(f"REFUSED: {out} already exists (use --overwrite to rebuild it).")
        return 2
    a.out_dir.mkdir(parents=True, exist_ok=True)
    prefix = S.archive_name(sid)[:-4] + "/"
    files = S.selected_files()
    build(files, prefix, out)
    problems = validate(out, files, prefix)
    if problems:
        out.rename(out.with_suffix(".zip.INVALID"))
        print("FAILED validation; archive renamed to *.INVALID:\n  " + "\n  ".join(problems))
        return 1
    digest = S.sha256_file(out)
    out.with_name(out.name + ".sha256").write_text(f"{digest}  {out.name}\n", encoding="utf-8")
    S.write_contents_manifest(out.with_name(out.stem + "_contents.csv"), files, prefix)
    print(res.table())
    print(f"\nwrote {out} ({out.stat().st_size / 1e6:.2f} MB, {len(files)} files)\nSHA-256 {digest}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
