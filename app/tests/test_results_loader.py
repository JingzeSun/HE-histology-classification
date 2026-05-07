"""Smoke tests for the evaluation_summary.txt parser."""
from __future__ import annotations

from pathlib import Path

from app.core.results_loader import list_eval_runs, parse_summary


def test_parse_summary_handles_missing_file(tmp_path: Path):
    assert parse_summary(tmp_path / "nope.txt") == {}


def test_parse_summary_extracts_metrics(tmp_path: Path):
    f = tmp_path / "evaluation_summary.txt"
    f.write_text(
        "==== Run report ====\n"
        "lineage_macro_f1: 0.812\n"
        "subtype_macro_f1 = 0.642\n"
        "balanced_acc :  0.770\n"
        "garbage line that should be skipped\n"
        "ECE: 0.034\n",
        encoding="utf-8",
    )
    parsed = parse_summary(f)
    assert parsed["lineage_macro_f1"] == 0.812
    assert parsed["subtype_macro_f1"] == 0.642
    assert parsed["balanced_acc"] == 0.770
    assert parsed["ECE"] == 0.034


def test_list_eval_runs_returns_dirs_with_summary(tmp_path: Path):
    (tmp_path / "run_a").mkdir()
    (tmp_path / "run_a" / "evaluation_summary.txt").write_text("acc: 0.5\n")
    (tmp_path / "run_b").mkdir()                         # no summary file, should be filtered out
    runs = list_eval_runs(tmp_path)
    assert [p.name for p in runs] == ["run_a"]
