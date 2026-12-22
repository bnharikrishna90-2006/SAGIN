#!/usr/bin/env python3
"""Verify all 10 worked calculations from Section VI-E of the CISHA-SAGIN paper."""

from __future__ import annotations

import json
import sys
from pathlib import Path

from cisha_sagin.evaluation.worked_calculations import run_all_worked_calculations


def main() -> int:
    results = run_all_worked_calculations()
    passed = sum(1 for r in results if r["passed"])
    total = len(results)

    print(f"CISHA-SAGIN Section VI-E Worked Calculations Audit: {passed}/{total} passed")
    print("-" * 82)
    print(f"{'Calculation':<48} {'Computed':>10} {'Paper':>10} {'Status':>10}")
    print("-" * 82)
    for row in results:
        status = "PASS" if row["passed"] else "FAIL"
        print(
            f"{row['calculation']:<48} {row['computed']:>10.4f} {row['paper_expected']:>10.4f} {status:>10}"
        )

    out_dir = Path("outputs/results")
    out_dir.mkdir(parents=True, exist_ok=True)
    audit_path = out_dir / "worked_calculations_audit.json"
    audit_path.write_text(
        json.dumps(
            {
                "note": "SYNTHETIC/ILLUSTRATIVE worked examples from Section VI-E of the paper.",
                "passed": passed,
                "total": total,
                "checks": results,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print("-" * 82)
    print(f"Saved audit JSON to {audit_path}")
    return 0 if passed == total else 1


if __name__ == "__main__":
    sys.exit(main())
