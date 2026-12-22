"""Verify all 10 worked calculations from Section VI-E."""

from __future__ import annotations

from cisha_sagin.evaluation.worked_calculations import run_all_worked_calculations


def test_all_worked_calculations_match_paper() -> None:
    results = run_all_worked_calculations()
    assert len(results) >= 40
    failures = [r for r in results if not r["passed"]]
    assert not failures, f"Failed worked calculations: {failures}"
