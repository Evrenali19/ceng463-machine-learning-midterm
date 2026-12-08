"""Check whether the CENG463 submission package can be built.

    python scripts/check_submission_readiness.py --pre-report      # before the report exists: report items = PENDING
    python scripts/check_submission_readiness.py                   # final check: the report is required

Options:
    --estimate-size                 compress the selected files in memory and print the estimated ZIP size
    --write-manifest PATH           write the archive-content manifest (CSV) for the current file set

Exit code: 0 if nothing is MISSING (PENDING report items are allowed only with --pre-report), 1 otherwise.
The script reads files only; it never writes outside the --write-manifest path.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import submission_common as S  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pre-report", action="store_true", help="mark missing report files as PENDING (expected)")
    ap.add_argument("--student-id", help="student ID (default: CENG463_STUDENT_ID or submission.local.json)")
    ap.add_argument("--estimate-size", action="store_true")
    ap.add_argument("--write-manifest", type=Path)
    a = ap.parse_args(argv)

    res = S.run_checks(pre_report=a.pre_report)
    sid = S.student_id(a.student_id)
    res.add("Student ID available for the archive name", S.OK if sid else S.MISSING,
            S.archive_name(sid) if sid else "use --student-id, CENG463_STUDENT_ID or submission.local.json")
    files = S.selected_files()
    prefix = (S.archive_name(sid)[:-4] if sid else "CENG463_Midterm_<StudentID>") + "/"
    print(f"Submission readiness ({'pre-report' if a.pre_report else 'final'} check)\n")
    print(res.table())
    print(f"\nfiles selected for the archive: {len(files)} "
          f"({sum(src.stat().st_size for _, src in files) / 1e6:.2f} MB uncompressed)")
    if a.estimate_size:
        print(f"estimated ZIP size (DEFLATE level 9): {S.estimate_zip_bytes(files, prefix) / 1e6:.2f} MB")
    if a.write_manifest:
        # The manifest may be committed to the (public) repository: it always uses the placeholder prefix, never the
        # real student ID. build_submission.py writes the real archive listing to dist/ (git-ignored).
        S.write_contents_manifest(a.write_manifest, files, "CENG463_Midterm_<StudentID>/")
        print(f"archive-content manifest written: {a.write_manifest}")
    print(f"\nMISSING: {res.n_missing}   PENDING (report): {res.n_pending}")
    if res.n_missing == 0 and res.n_pending:
        print("All non-report deliverables are present. Add the LaTeX report and its compiled PDF, then run "
              "`python scripts/build_submission.py`.")
    return 1 if res.n_missing else 0


if __name__ == "__main__":
    sys.exit(main())
