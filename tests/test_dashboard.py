"""Tests cho Dashboard 5 chỉ số Observability đọc runs/*.jsonl."""

from __future__ import annotations

import json

from scripts.dashboard import compute_dashboard_metrics, render_dashboard_text


def test_dashboard_computes_5_metrics_from_jsonl(tmp_path):
    log = tmp_path / "sample_audit.jsonl"
    spans = [
        {"run_id": "r1", "seq": 1, "event": "tool_call", "tool": "siro_lookup_order", "is_error": False, "duration_ms": 12},
        {"run_id": "r1", "seq": 2, "event": "citation_verified", "passed": True},
        {"run_id": "r1", "seq": 3, "event": "final_answer"},
        {"run_id": "r2", "seq": 1, "event": "prompt_injection_blocked"},
        {"run_id": "r3", "seq": 1, "event": "tool_call", "tool": "siro_lookup_inventory", "is_error": True, "duration_ms": 45},
        {"run_id": "r3", "seq": 2, "event": "awaiting_approval"},
    ]
    log.write_text("\n".join(json.dumps(s) for s in spans) + "\n", encoding="utf-8")

    metrics = compute_dashboard_metrics([log])
    assert metrics["total_runs"] == 3
    assert metrics["total_tool_calls"] == 2
    assert metrics["tool_latency_p95_ms"] == 45.0
    assert metrics["top_error_tools"] == [("siro_lookup_inventory", 1)]
    assert metrics["security_and_governance"]["blocked_injections"] == 1
    assert metrics["security_and_governance"]["awaiting_approvals"] == 1
    assert metrics["security_and_governance"]["citations_passed"] == 1

    text = render_dashboard_text(metrics)
    assert "OBSERVABILITY DASHBOARD" in text
    assert "Chặn Prompt Injection" in text
