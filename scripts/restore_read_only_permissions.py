"""Re-apply the read-only protection of the one-time Test outputs and the Gym CSV after a fresh clone.

Git stores file contents and the executable bit, but not "read-only" permissions. In the original project the
Phase 7B / Phase 8 one-time outputs and the raw Gym CSV are read-only, and the test suite checks that state.
This script only REMOVES write permission (chmod a-w) from the files listed in `scripts/read_only_files.txt`;
it never changes file contents and never grants permissions.

Usage (from the repository root):  python scripts/restore_read_only_permissions.py
"""

from __future__ import annotations

import stat
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LIST = Path(__file__).with_name("read_only_files.txt")


def listed_files() -> list[str]:
    return [line.strip() for line in LIST.read_text(encoding="utf-8").splitlines()
            if line.strip() and not line.startswith("#")]


def main() -> int:
    changed, already, missing = 0, 0, []
    for rel in listed_files():
        p = ROOT / rel
        if not p.is_file():
            missing.append(rel)
            continue
        mode = p.stat().st_mode
        if mode & (stat.S_IWUSR | stat.S_IWGRP | stat.S_IWOTH):
            p.chmod(mode & ~(stat.S_IWUSR | stat.S_IWGRP | stat.S_IWOTH))
            changed += 1
        else:
            already += 1
    print(f"read-only files: {changed} changed, {already} already read-only, {len(missing)} missing")
    for rel in missing:
        print(f"  missing (not restored): {rel}")
    return 1 if missing else 0


if __name__ == "__main__":
    sys.exit(main())
