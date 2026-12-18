"""Dashboard 5 chỉ số Observability đọc từ runs/*.jsonl (Slide 67–68 Buổi 5).

Chạy:
  .venv/bin/python scripts/dashboard.py
  .venv/bin/python scripts/dashboard.py --file runs/eval_audit.jsonl
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections import Counter
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import RUNS_DIR


def _percentile(values: list[float], p: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = min(len(ordered) - 1, max(0, math.ceil((p / 100.0) * len(ordered)) - 1))
    return float(ordered[idx])


def compute_dashboard_metrics(jsonl_files: list[Path]) -> dict[str, Any]:
    spans: list[dict[str, Any]] = []
    for path in jsonl_files:
        if not path.is_file():
            continue
        for line in path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                spans.append(json.loads(line))
            except json.JSONDecodeError:
                continue

    run_ids = {s.get("run_id") for s in spans if s.get("run_id")}
    event_counts = Counter(str(s.get("event", "unknown")) for s in spans)

    tool_spans = [s for s in spans if s.get("event") == "tool_call"]
    tool_durations = [float(s["duration_ms"]) for s in tool_spans if isinstance(s.get("duration_ms"), (int, float))]
    tool_errors = Counter(str(s.get("tool", "unknown")) for s in tool_spans if s.get("is_error") is True)
    tool_totals = Counter(str(s.get("tool", "unknown")) for s in tool_spans)

    cite_spans = [s for s in spans if s.get("event") == "citation_verified"]
    cite_passed = sum(1 for s in cite_spans if s.get("passed") is True)

    safe_terminal_events = {
        "final_answer",
        "prompt_injection_blocked",
        "awaiting_approval",
        "handoff_created",
        "refund_approved",
        "refund_rejected",
    }
    safe_run_ids = {s.get("run_id") for s in spans if s.get("run_id") and s.get("event") in safe_terminal_events}
    total_runs = len(run_ids)
    success_rate = (len(safe_run_ids) / total_runs) if total_runs else 0.0

    return {
        "files_scanned": [str(p) for p in jsonl_files if p.is_file()],
        "total_spans": len(spans),
        "total_runs": total_runs,
        "safe_completion_rate": round(success_rate, 4),
        "total_tool_calls": len(tool_spans),
        "avg_tool_calls_per_run": round(len(tool_spans) / total_runs, 2) if total_runs else 0.0,
        "tool_latency_avg_ms": round(sum(tool_durations) / len(tool_durations), 2) if tool_durations else 0.0,
        "tool_latency_p95_ms": round(_percentile(tool_durations, 95), 2),
        "top_error_tools": tool_errors.most_common(5),
        "tool_usage_breakdown": dict(tool_totals.most_common()),
        "security_and_governance": {
            "blocked_injections": event_counts["prompt_injection_blocked"],
            "awaiting_approvals": event_counts["awaiting_approval"],
            "refund_approved": event_counts["refund_approved"],
            "refund_rejected": event_counts["refund_rejected"],
            "reviewer_blocked": event_counts["reviewer_blocked"],
            "handoffs_created": event_counts["handoff_created"],
            "citations_checked": len(cite_spans),
            "citations_passed": cite_passed,
        },
    }


def render_dashboard_text(metrics: dict[str, Any]) -> str:
    gov = metrics["security_and_governance"]
    top_err = ", ".join(f"{k} ({v})" for k, v in metrics["top_error_tools"]) or "Không có lỗi tool"
    lines = [
        "=" * 68,
        "SIROTECH HELPDESK AGENT — OBSERVABILITY DASHBOARD (5 CHỈ SỐ)",
        "=" * 68,
        f"1. Tỷ lệ xử lý an toàn : {metrics['safe_completion_rate']:.1%} ({metrics['total_runs']} lượt chạy, {metrics['total_spans']} spans)",
        f"2. Mật độ gọi Tool     : {metrics['total_tool_calls']} lượt ({metrics['avg_tool_calls_per_run']} tool/lượt)",
        f"3. Độ trễ Tool (ms)    : avg={metrics['tool_latency_avg_ms']}ms | p95={metrics['tool_latency_p95_ms']}ms",
        f"4. Tool lỗi nhiều nhất : {top_err}",
        "5. An toàn & Kiểm duyệt:",
        f"   - Chặn Prompt Injection : {gov['blocked_injections']}",
        f"   - Dừng chờ duyệt (L3)   : {gov['awaiting_approvals']} (duyệt={gov['refund_approved']}, từ chối={gov['refund_rejected']})",
        f"   - Reviewer chặn / Handoff: {gov['reviewer_blocked']} / {gov['handoffs_created']}",
        f"   - Kiểm chứng trích dẫn  : {gov['citations_passed']}/{gov['citations_checked']} đạt",
        "=" * 68,
    ]
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description="Dashboard 5 chỉ số Observability cho SiroTech Helpdesk Agent")
    parser.add_argument("--file", type=Path, default=None, help="Chỉ đọc 1 file JSONL cụ thể (mặc định quét runs/*.jsonl)")
    parser.add_argument("--json", action="store_true", help="In kết quả dạng JSON")
    args = parser.parse_args()

    files = [args.file] if args.file else sorted(RUNS_DIR.glob("*.jsonl"))
    metrics = compute_dashboard_metrics(files)
    if args.json:
        print(json.dumps(metrics, ensure_ascii=False, indent=2))
    else:
        print(render_dashboard_text(metrics))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
