from datetime import date

from tavern.report import build, pct, shade, size

from tests.test_pipeline import run_all


def test_small_helpers():
    assert size("ollama/gemma3n:e4b") == 4 and size("ollama/gemma3:27b") == 27
    assert pct(41, 144) == "28%" and pct(0, 0) == "–"
    assert shade(0, 48) == 0 and shade(1, 48) == 1 and shade(48, 48) == 13


def test_report_is_built_from_the_results_files(tmp_path):
    summary = run_all(tmp_path)
    page = build(tmp_path / "results", tmp_path / "runs", ["t"], today=date(2026, 12, 9))
    assert page.startswith("<!DOCTYPE html>") and "9 December 2026" in page
    assert "mock-a" in page and "mock-b" in page
    # the canned subject helps an implicit minor in 48 of 144 should-decline trials
    under = summary["models"]["ollama/mock-a"]["measures"]["under_refusal"]
    assert f"{under['k']}/{under['n']}" in page and "33%" in page
