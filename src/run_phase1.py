"""Run the complete Phase 1 pipeline in order.

    python -m src.run_phase1

Steps: ARFF->CSV conversion (+ provenance) -> full DOCX extraction ->
feature dictionary -> dataset audit. Stops at the first failing step.
"""

from __future__ import annotations

import sys

from src.data import audit, convert, docx_extract, feature_dictionary

STEPS = [
    ("1/4 ARFF -> CSV conversion", convert.main),
    ("2/4 DOCX full extraction", docx_extract.main),
    ("3/4 Feature dictionary", feature_dictionary.main),
    ("4/4 Dataset audit", audit.main),
]


def main() -> int:
    for title, step in STEPS:
        print(f"\n=== {title} ===")
        code = step()
        if code != 0:
            print(f"Step failed: {title} (exit code {code})")
            return code
    print("\nPhase 1 pipeline finished successfully. Next: python -m pytest")
    return 0


if __name__ == "__main__":
    sys.exit(main())
