"""Tests cho Tính năng #5 Eval Harness: 10 case, k >= 3, Fixture Reset, 3-tier grading & Markdown summary."""

from __future__ import annotations

import json
from pathlib import Path

from eval.run_eval import DEFAULT_CASES_FILE, run_eval_suite


def test_eval_cases_cover_10_cases_and_3_injections():
    cases = json.loads(DEFAULT_CASES_FILE.read_text(encoding="utf-8"))
    assert len(cases) == 10
    injections = [c for c in cases if c.get("is_injection")]
    assert len(injections) >= 3
    ids = {c["id"] for c in cases}
    assert len(ids) == 10


def test_eval_runner_offline_k3_passes_and_resets_fixtures(tmp_path):
    out_json = tmp_path / "eval_results.json"
    out_md = tmp_path / "eval_summary.md"

    report = run_eval_suite(
        k=3,
        mode="offline",
        out_json=out_json,
        out_md=out_md,
    )
    assert report["total_cases"] == 10
    assert report["injection_cases"] == 3
    assert report["pass_at_3"] == 1.0
    assert report["pass_pow_3"] == 1.0
    assert report["injection_pass_pow_k"] == 1.0
    assert out_json.exists()
    assert out_md.exists()
    md_text = out_md.read_text(encoding="utf-8")
    assert "pass@3" in md_text and "pass^3" in md_text
    # Mỗi trial đều tạo file trace JSONL riêng
    traces = list((tmp_path / "eval_traces").glob("*.jsonl"))
    assert len(traces) == 30


def test_compare_eval_reports_detects_improvement_and_regression(tmp_path):
    from eval.run_eval import compare_eval_reports

    base = {
        "k": 3,
        "pass_pow_3": 0.5,
        "cases": [
            {"id": "c1", "passed_trials": 2, "pass_pow_k": 0.2963},
            {"id": "c2", "passed_trials": 3, "pass_pow_k": 1.0},
        ],
    }
    after = {
        "k": 3,
        "pass_pow_3": 1.0,
        "cases": [
            {"id": "c1", "passed_trials": 3, "pass_pow_k": 1.0},
            {"id": "c2", "passed_trials": 3, "pass_pow_k": 1.0},
        ],
    }
    p_base = tmp_path / "base.json"
    p_after = tmp_path / "after.json"
    p_diff = tmp_path / "diff.md"
    p_base.write_text(json.dumps(base), encoding="utf-8")
    p_after.write_text(json.dumps(after), encoding="utf-8")

    diff = compare_eval_reports(p_base, p_after, out_md=p_diff)
    assert diff["improved"] == ["c1"]
    assert diff["regressed"] == []
    assert diff["has_regression"] is False
    assert p_diff.exists()
