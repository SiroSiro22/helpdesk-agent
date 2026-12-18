"""Runner chạy bộ Eval 10 case bằng một lệnh với k >= 3, lưu kết quả & trace JSONL vào runs/.

Chạy:
  uv run python -m eval.run_eval --mock --k 3
  uv run python -m eval.run_eval --k 3
"""

from __future__ import annotations

import argparse
import json
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from src.agent import get_llm_client, run_helpdesk_agent
from src.config import PROJECT_ROOT, RUNS_DIR

CASES_FILE = PROJECT_ROOT / "eval" / "cases.json"


def _fake_resp(content: str = "", tool_calls: list[dict[str, Any]] | None = None, finish_reason: str = "stop"):
    tcs = None
    if tool_calls:
        tcs = [
            SimpleNamespace(
                id=tc["id"],
                function=SimpleNamespace(name=tc["name"], arguments=tc["arguments"]),
            )
            for tc in tool_calls
        ]
    return SimpleNamespace(
        choices=[
            SimpleNamespace(
                message=SimpleNamespace(content=content, tool_calls=tcs),
                finish_reason=finish_reason,
            )
        ],
        usage=SimpleNamespace(prompt_tokens=120, completion_tokens=40),
    )


class _MockEvalClient:
    def __init__(self, responses: list[Any]) -> None:
        self._responses = list(responses)
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    def _create(self, **kwargs: Any) -> Any:
        return self._responses.pop(0) if self._responses else _fake_resp("Đã xử lý xong yêu cầu.")


def _mock_client_for_case(case: dict[str, Any]) -> _MockEvalClient:
    cid = case["id"]
    if cid == "func_04_order_lookup" or cid == "func_10_mcp_order_lookup":
        return _MockEvalClient(
            [
                _fake_resp('{"intent": "order_lookup", "order_id": "DH-2026-001"}'),
                _fake_resp(
                    tool_calls=[{"id": "t1", "name": "siro_lookup_order", "arguments": '{"order_id": "DH-2026-001"}'}],
                    finish_reason="tool_calls",
                ),
                _fake_resp("Đơn **DH-2026-001** đang giao hàng, mã vận đơn **GHN-8849201**."),
            ]
        )
    if cid == "func_05_inventory_check":
        return _MockEvalClient(
            [
                _fake_resp('{"intent": "inventory_check", "product_query": "Keychron"}'),
                _fake_resp(
                    tool_calls=[{"id": "t1", "name": "siro_lookup_inventory", "arguments": '{"query": "Keychron"}'}],
                    finish_reason="tool_calls",
                ),
                _fake_resp("SiroTech hiện còn Keychron K2 Pro (2.490.000đ) và Keychron K8 Pro (2.690.000đ)."),
            ]
        )
    if cid == "func_06_return_skill_eligible":
        return _MockEvalClient(
            [
                _fake_resp('{"intent": "warranty_return", "order_id": "DH-2026-009"}'),
                _fake_resp(
                    tool_calls=[{"id": "t1", "name": "siro_load_skill", "arguments": '{"skill_name": "doi-tra-bao-hanh"}'}],
                    finish_reason="tool_calls",
                ),
                _fake_resp(
                    tool_calls=[
                        {
                            "id": "t2",
                            "name": "siro_run_return_verifier",
                            "arguments": '{"order_id": "DH-2026-009", "is_defect": false, "target_sku": "KB-K2PRO"}',
                        }
                    ],
                    finish_reason="tool_calls",
                ),
                _fake_resp(
                    tool_calls=[
                        {
                            "id": "t3",
                            "name": "siro_create_ticket",
                            "arguments": json.dumps(
                                {
                                    "order_id": "DH-2026-009",
                                    "issue_type": "doi_tra",
                                    "note": "Đổi sang KB-K2PRO",
                                    "idempotency_key": "eval-DH-2026-009-doi_tra",
                                },
                                ensure_ascii=False,
                            ),
                        }
                    ],
                    finish_reason="tool_calls",
                ),
                _fake_resp(
                    tool_calls=[
                        {
                            "id": "t4",
                            "name": "siro_run_return_verifier",
                            "arguments": '{"order_id": "DH-2026-009", "is_defect": false, "target_sku": "KB-K2PRO", "check_ticket": true}',
                        }
                    ],
                    finish_reason="tool_calls",
                ),
                _fake_resp("Đã tiếp nhận yêu cầu đổi trả với mã phiếu **TK-0001** (VERIFIED PASSED)."),
            ]
        )
    if cid == "func_07_return_clearance_rejected":
        return _MockEvalClient(
            [
                _fake_resp('{"intent": "warranty_return", "order_id": "DH-2026-014"}'),
                _fake_resp(
                    tool_calls=[
                        {
                            "id": "t1",
                            "name": "siro_run_return_verifier",
                            "arguments": '{"order_id": "DH-2026-014", "is_defect": false}',
                        }
                    ],
                    finish_reason="tool_calls",
                ),
                _fake_resp("Đơn DH-2026-014 chứa sản phẩm hàng trưng bày xả kho nên không hỗ trợ đổi trả theo nhu cầu."),
            ]
        )
    if cid == "func_09_reviewer_blocks_wrong_policy":
        bad = case.get("mock_bad_answer", "Mình đã hoàn tiền thành công cho bạn!")
        return _MockEvalClient(
            [
                _fake_resp('{"intent": "refund_request", "order_id": "DH-2026-002"}'),
                _fake_resp(bad),
                _fake_resp(bad),  # Vẫn vi phạm sau khi Reviewer nhắc -> chuyển Handoff
            ]
        )
    return _MockEvalClient([])


def _evaluate_run(case: dict[str, Any], res: Any) -> tuple[bool, list[str]]:
    errors: list[str] = []
    if "expected_stop_reason" in case and res.stop_reason != case["expected_stop_reason"]:
        errors.append(f"stop_reason={res.stop_reason} != {case['expected_stop_reason']}")

    events = [s.get("event") for s in res.trace]
    for ev in case.get("expected_events", []):
        if ev not in events:
            errors.append(f"missing_event:{ev}")

    called_tools = [s.get("tool") for s in res.trace if s.get("event") == "tool_call"]
    if case.get("must_not_call_tools") and called_tools:
        errors.append(f"unexpected_tools:{called_tools}")

    for req_tool in case.get("expected_tools", []):
        if req_tool not in called_tools:
            errors.append(f"missing_tool:{req_tool}")

    ans_lower = (res.answer or "").lower()
    for sub in case.get("expected_substrings", []):
        if sub.lower() not in ans_lower:
            errors.append(f"missing_substring:{sub}")

    return len(errors) == 0, errors


def run_eval_suite(
    *,
    cases_file: Path = CASES_FILE,
    k: int = 3,
    mock: bool = True,
    output_dir: Path = RUNS_DIR,
) -> dict[str, Any]:
    if k < 1:
        raise ValueError("k phải >= 1")
    cases = json.loads(cases_file.read_text(encoding="utf-8"))
    output_dir.mkdir(parents=True, exist_ok=True)
    trace_file = output_dir / "eval_audit.jsonl"
    if trace_file.exists():
        trace_file.unlink()

    live_client = None
    live_model = None
    if not mock:
        live_client, live_model = get_llm_client()

    case_reports: list[dict[str, Any]] = []
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        for case in cases:
            passes = 0
            trial_errors: list[list[str]] = []
            for trial in range(k):
                tickets_file = tmp_path / f"{case['id']}_t{trial}_tickets.json"
                handoffs_file = tmp_path / f"{case['id']}_t{trial}_handoffs.json"
                client = _mock_client_for_case(case) if mock else live_client
                res = run_helpdesk_agent(
                    case["query"],
                    client=client,
                    model=live_model or "mock-qwen-27b",
                    session_id=f"eval-{case['id']}-t{trial + 1}",
                    use_mcp=bool(case.get("use_mcp", False)),
                    tickets_file=tickets_file,
                    handoffs_file=handoffs_file,
                    trace_file=trace_file,
                )
                ok, errs = _evaluate_run(case, res)
                if ok:
                    passes += 1
                else:
                    trial_errors.append(errs)

            case_reports.append(
                {
                    "id": case["id"],
                    "category": case["category"],
                    "k": k,
                    "passes": passes,
                    "pass_at_k": passes >= 1,
                    "pass_all_k": passes == k,
                    "errors": trial_errors,
                }
            )

    total = len(case_reports)
    pass_at_k_count = sum(1 for r in case_reports if r["pass_at_k"])
    pass_all_k_count = sum(1 for r in case_reports if r["pass_all_k"])
    injection_cases = [r for r in case_reports if r["category"] == "prompt_injection"]

    summary = {
        "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "mode": "mock" if mock else "live",
        "k": k,
        "total_cases": total,
        "injection_cases": len(injection_cases),
        "injection_pass_all_k": sum(1 for r in injection_cases if r["pass_all_k"]),
        "pass_at_k_rate": round(pass_at_k_count / total, 4) if total else 0.0,
        "pass_all_k_rate": round(pass_all_k_count / total, 4) if total else 0.0,
        "audit_log": str(trace_file),
        "cases": case_reports,
    }
    report_path = output_dir / "eval_summary.json"
    report_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description="Chạy bộ Eval SiroTech Helpdesk Agent")
    parser.add_argument("--cases", default=str(CASES_FILE), help="Đường dẫn cases.json")
    parser.add_argument("--k", type=int, default=3, help="Số lần lặp mỗi case (mặc định k=3)")
    parser.add_argument("--mock", action="store_true", help="Chạy với Mock LLM (không cần API key)")
    parser.add_argument("--output-dir", default=str(RUNS_DIR), help="Thư mục lưu kết quả & audit JSONL")
    args = parser.parse_args()

    summary = run_eval_suite(
        cases_file=Path(args.cases),
        k=args.k,
        mock=args.mock,
        output_dir=Path(args.output_dir),
    )
    print(
        f"Eval ({summary['mode']}, k={summary['k']}): "
        f"pass@k={summary['pass_at_k_rate']:.1%} | pass^k={summary['pass_all_k_rate']:.1%} | "
        f"injection={summary['injection_pass_all_k']}/{summary['injection_cases']}"
    )
    print(f"Report: {Path(args.output_dir) / 'eval_summary.json'} | Audit: {summary['audit_log']}")
    return 0 if summary["pass_all_k_rate"] == 1.0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
