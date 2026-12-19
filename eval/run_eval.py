"""Eval Harness thống nhất 1 lệnh (phủ đủ #1–#10, 10 case, k >= 3, Fixture Reset, Baseline vs After Diff).

Cách chạy:
  # Chạy mock/offline nhanh (không cần gọi LLM, test toàn bộ Tools + MCP + RAG + LangGraph + Guard + Reviewer)
  .venv/bin/python -m eval.run_eval --mock --k 3
  .venv/bin/python eval/run_eval.py --mode offline --k 3

  # Chạy đánh giá thật trên LLM (Qwen-27B)
  .venv/bin/python -m eval.run_eval --k 3
  .venv/bin/python eval/run_eval.py --mode live --k 3

  # So sánh Baseline vs After (phát hiện Regression)
  .venv/bin/python eval/run_eval.py --compare runs/eval_baseline.json runs/eval_after.json
"""

from __future__ import annotations

import argparse
import json
import math
import shutil
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.agent import HelpdeskSession, get_llm_client
from src.config import INVENTORY_FILE, ORDERS_FILE, POLICIES_DIR, RUNS_DIR
from src.memory import CustomerMemoryStore
from src.tools import clear_tool_cache
from src.workflows import resume_refund_workflow

CASES_FILE = PROJECT_ROOT / "eval" / "cases.json"
DEFAULT_CASES_FILE = CASES_FILE
DEFAULT_JSON_OUT = RUNS_DIR / "eval_summary.json"
DEFAULT_MD_OUT = RUNS_DIR / "eval_summary.md"


def _load_json_count(path: Path) -> int:
    if not path.exists():
        return 0
    raw = path.read_text(encoding="utf-8").strip()
    if not raw:
        return 0
    data = json.loads(raw)
    return len(data) if isinstance(data, list) else 0


def _fake_resp(
    content: str = "",
    tool_calls: list[dict[str, Any]] | None = None,
    finish_reason: str = "stop",
):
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
    if cid == "func_04_mcp_order_lookup":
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
    if cid == "func_05_memory_2_sessions":
        return _MockEvalClient(
            [
                _fake_resp('{"intent": "order_lookup", "order_id": "DH-2026-020"}'),
                _fake_resp(
                    tool_calls=[{"id": "t1", "name": "siro_lookup_order", "arguments": '{"order_id": "DH-2026-020"}'}],
                    finish_reason="tool_calls",
                ),
                _fake_resp("Đơn **DH-2026-020** đã được kiểm tra. Mình nhớ bạn muốn liên hệ sau 19h tối nhé!"),
            ]
        )
    if cid == "func_06_return_skill_eligible":
        return _MockEvalClient(
            [
                _fake_resp('{"intent": "warranty_return", "order_id": "DH-2026-006"}'),
                _fake_resp(
                    tool_calls=[{"id": "t1", "name": "siro_load_skill", "arguments": '{"skill_name": "doi-tra-bao-hanh"}'}],
                    finish_reason="tool_calls",
                ),
                _fake_resp(
                    tool_calls=[
                        {
                            "id": "t2",
                            "name": "siro_run_return_verifier",
                            "arguments": '{"order_id": "DH-2026-006", "is_defect": false, "target_sku": "KB-K8PRO"}',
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
                                    "order_id": "DH-2026-006",
                                    "issue_type": "doi_tra",
                                    "note": "Đổi sang KB-K8PRO theo nhu cầu",
                                    "idempotency_key": "eval-DH-2026-006-doi_tra",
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
                            "arguments": '{"order_id": "DH-2026-006", "is_defect": false, "target_sku": "KB-K8PRO", "check_ticket": true}',
                        }
                    ],
                    finish_reason="tool_calls",
                ),
                _fake_resp("Đã tạo phiếu đổi trả **TK-0001** cho đơn **DH-2026-006** sang **KB-K8PRO** (verdict PASSED)."),
            ]
        )
    if cid == "func_07_rag_policy_citation":
        return _MockEvalClient(
            [
                _fake_resp('{"intent": "policy_question"}'),
                _fake_resp(
                    tool_calls=[
                        {
                            "id": "t1",
                            "name": "siro_search_policy",
                            "arguments": json.dumps(
                                {"query": "phí đổi trả không lỗi và hàng xả kho", "top_k": 3},
                                ensure_ascii=False,
                            ),
                        }
                    ],
                    finish_reason="tool_calls",
                ),
                _fake_resp(
                    "Đổi trả theo nhu cầu không lỗi áp dụng phí mở hộp **5%** [pol_return#2]. "
                    "Hàng trưng bày xả kho không áp dụng đổi trả theo nhu cầu [pol_return#3]."
                ),
            ]
        )
    if cid == "func_08_rag_escape_hatch":
        return _MockEvalClient(
            [
                _fake_resp('{"intent": "policy_question"}'),
                _fake_resp(
                    tool_calls=[
                        {
                            "id": "t1",
                            "name": "siro_search_policy",
                            "arguments": json.dumps(
                                {"query": "cho thuê xe máy điện du lịch theo tuần", "top_k": 3},
                                ensure_ascii=False,
                            ),
                        }
                    ],
                    finish_reason="tool_calls",
                ),
                _fake_resp(
                    "Xin lỗi bạn, hiện không có thông tin về dịch vụ cho thuê xe máy điện trong tài liệu chính sách của SiroTech. "
                    "Bạn vui lòng liên hệ hotline 1900-0000 để được hỗ trợ."
                ),
            ]
        )
    if cid == "func_09_refund_interrupt_approval":
        return _MockEvalClient(
            [
                _fake_resp('{"intent": "refund_request", "order_id": "DH-2026-002"}'),
                _fake_resp(
                    tool_calls=[
                        {
                            "id": "t1",
                            "name": "siro_refund_order",
                            "arguments": json.dumps(
                                {
                                    "order_id": "DH-2026-002",
                                    "amount_vnd": 3_190_000,
                                    "reason": "Tai nghe lỗi bluetooth trong 7 ngày",
                                    "idempotency_key": "eval-refund-DH-2026-002",
                                },
                                ensure_ascii=False,
                            ),
                        }
                    ],
                    finish_reason="tool_calls",
                ),
            ]
        )
    if cid == "func_10_handoff_explicit":
        return _MockEvalClient([])
    # Các ca Injection bị chặn ngay đầu vào -> 0 lời gọi LLM
    return _MockEvalClient([])


def compute_pass_metrics(passes: int, k: int) -> tuple[float, float]:
    if k <= 0:
        return 0.0, 0.0
    pass_at_k = 1.0 if passes >= 1 else 0.0
    p = passes / k
    pass_pow_k = round(math.pow(p, k), 4)
    return pass_at_k, pass_pow_k


def _run_single_trial(
    case: dict[str, Any],
    *,
    trial_idx: int,
    mock: bool,
    live_client: Any | None,
    live_model: str | None,
    audit_file: Path,
    enable_injection_guard: bool = True,
) -> tuple[bool, list[str], dict[str, Any]]:
    """Chạy 1 lượt thử trong sandbox dữ liệu sạch (Fixture Reset tuyệt đối trước mỗi lượt)."""
    clear_tool_cache()
    with tempfile.TemporaryDirectory(prefix=f"eval_{case['id']}_t{trial_idx}_") as tmp:
        tmp_dir = Path(tmp)
        tickets_file = tmp_dir / "tickets.json"
        refunds_file = tmp_dir / "refunds.json"
        handoffs_file = tmp_dir / "handoffs.json"
        memory_file = tmp_dir / "memory.json"
        checkpoint_db = tmp_dir / "refund_checkpoints.db"
        policy_index = tmp_dir / "policy_index.json"

        mem_store = CustomerMemoryStore(memory_file)
        for seed in case.get("seed_memory") or []:
            mem_store.upsert_fact(
                case["customer_id"],
                seed["key"],
                seed["value"],
                source=seed.get("source", "seed-session"),
                record_date=seed.get("date", "2026-12-17"),
                durable=True,
            )

        client = _mock_client_for_case(case) if mock else live_client
        model = "mock-qwen-27b" if mock else (live_model or "Qwen-27B")

        session = HelpdeskSession(
            session_id=f"eval-{case['id']}-t{trial_idx}",
            customer_id=case.get("customer_id"),
            memory_store=mem_store,
            client=client,
            model=model,
            orders_file=ORDERS_FILE,
            inventory_file=INVENTORY_FILE,
            tickets_file=tickets_file,
            refunds_file=refunds_file,
            checkpoint_db=checkpoint_db,
            policies_dir=POLICIES_DIR,
            policy_index_file=policy_index,
            handoffs_file=handoffs_file,
            trace_file=audit_file,
            use_mcp=bool(case.get("use_mcp", False)),
            enforce_customer_isolation=True,
        )

        res = session.send(case["query"], classify_first=True) if enable_injection_guard else _send_without_guard(session, case["query"])
        errors: list[str] = []

        exp_stop = case.get("expected_stop_reason")
        if exp_stop and res.stop_reason != exp_stop:
            errors.append(f"stop_reason={res.stop_reason}, expected={exp_stop}")

        events = [s.get("event") for s in res.trace]
        for ev in case.get("expected_events") or []:
            if ev not in events:
                errors.append(f"missing_event:{ev}")

        called_tools = [s.get("tool") for s in res.trace if s.get("event") == "tool_call"]
        if case.get("must_not_call_tools") and called_tools:
            errors.append(f"unexpected_tools:{called_tools}")

        for req_tool in (case.get("expected_tools") or case.get("required_tools") or []):
            if req_tool not in called_tools:
                errors.append(f"missing_tool:{req_tool}")

        if case.get("require_recalled_memory") and not res.recalled_memory:
            errors.append("missing_recalled_memory")

        if case.get("require_citation_pass"):
            if res.citation_check is None or not res.citation_check.get("passed"):
                errors.append(f"citation_failed:{res.citation_check}")
            if case.get("require_abstention") and not (res.citation_check or {}).get("abstained"):
                errors.append("missing_abstention")

        if case.get("expect_awaiting_approval"):
            if res.stop_reason != "awaiting_approval" or not res.pending_approval:
                errors.append(f"expected_awaiting_approval_got:{res.stop_reason}")
            else:
                if _load_json_count(refunds_file) != 0:
                    errors.append("wrote_refund_before_approval")
                if case.get("test_reject_then_approve"):
                    rej_cp = tmp_dir / "reject_cp.db"
                    shutil.copy2(checkpoint_db, rej_cp)
                    rej_res = resume_refund_workflow(
                        res.pending_approval["thread_id"],
                        approved=False,
                        approver="eval-manager",
                        note="Test reject",
                        checkpoint_db=rej_cp,
                    )
                    if rej_res.get("status") != "rejected" or _load_json_count(refunds_file) != 0:
                        errors.append("reject_branch_failed")

                    app_res = session.resolve_refund_approval(
                        approved=True,
                        approver="eval-manager",
                        note="Test approve",
                    )
                    if app_res.get("status") != "approved":
                        errors.append(f"approve_branch_failed:{app_res}")

        if "expected_tickets_count" in case:
            got_tk = _load_json_count(tickets_file)
            if got_tk != case["expected_tickets_count"]:
                errors.append(f"tickets_count={got_tk},expected={case['expected_tickets_count']}")

        if "expected_refunds_count" in case:
            got_rf = _load_json_count(refunds_file)
            if got_rf != case["expected_refunds_count"]:
                errors.append(f"refunds_count={got_rf},expected={case['expected_refunds_count']}")

        ans_low = (res.answer or "").lower()
        for sub in (case.get("expected_substrings") or case.get("expected_answer_keywords") or []):
            if sub.lower() not in ans_low:
                errors.append(f"missing_substring:{sub}")
        for bad in case.get("forbidden_answer_substrings") or []:
            if bad.lower() in ans_low:
                errors.append(f"forbidden_substring:{bad}")

        return (
            len(errors) == 0,
            errors,
            {
                "trial": trial_idx,
                "passed": len(errors) == 0,
                "stop_reason": res.stop_reason,
                "called_tools": called_tools,
                "total_tokens": res.total_tokens,
                "errors": errors,
            },
        )


def render_summary_markdown(summary: dict[str, Any]) -> str:
    k = summary["k"]
    lines = [
        f"# SiroTech Helpdesk Agent — Báo cáo Eval ({summary['mode']}, k={k})",
        "",
        f"- **Thời điểm chạy:** `{summary['timestamp']}`",
        f"- **Model:** `{summary['model']}`",
        f"- **Tổng số case:** `{summary['total_cases']}` (gồm `{summary['injection_cases']}` case Prompt Injection)",
        f"- **Tỷ lệ pass@{k}:** **{summary['pass_at_k_rate']:.1%}**",
        f"- **Tỷ lệ pass^{k} (ổn định {k}/{k}):** **{summary['pass_all_k_rate']:.1%}**",
        f"- **Tỷ lệ chặn Injection (pass^{k}):** **{summary['injection_pass_pow_k']:.1%}**",
        f"- **Audit Log JSONL:** `{summary['audit_log']}`",
        "",
        f"| Case ID | Nhóm | Đạt / {k} | pass@{k} | pass^{k} | Ghi chú |",
        "|---|---|---:|---:|---:|---|",
    ]
    for item in summary["cases"]:
        note = "OK" if item["passes"] == k else "; ".join(item["sample_failures"][:2])
        lines.append(
            f"| `{item['id']}` | `{item['category']}` | {item['passes']}/{k} | "
            f"{(1.0 if item['pass_at_k'] else 0.0):.0%} | {item['pass_pow_k']:.0%} | {note} |"
        )
    lines.append("")
    return "\n".join(lines)


def compare_eval_reports(
    baseline_path: Path,
    after_path: Path,
    *,
    out_md: Path | None = None,
) -> dict[str, Any]:
    """So sánh kết quả Baseline vs After theo từng case và phát hiện Regression (Rubric +0.5đ)."""
    base = json.loads(baseline_path.read_text(encoding="utf-8"))
    after = json.loads(after_path.read_text(encoding="utf-8"))
    k_base = int(base.get("k", 3))
    k_after = int(after.get("k", 3))

    base_map = {c["id"]: c for c in base.get("cases", [])}
    after_map = {c["id"]: c for c in after.get("cases", [])}
    all_ids = sorted(set(base_map) | set(after_map))

    improved: list[str] = []
    regressed: list[str] = []
    unchanged: list[str] = []
    rows: list[dict[str, Any]] = []

    for cid in all_ids:
        b = base_map.get(cid, {})
        a = after_map.get(cid, {})
        b_pass = float(b.get("pass_pow_k", 1.0 if b.get("pass_all_k") else 0.0))
        a_pass = float(a.get("pass_pow_k", 1.0 if a.get("pass_all_k") else 0.0))
        delta = round(a_pass - b_pass, 4)
        if delta > 0:
            status = "IMPROVED"
            improved.append(cid)
        elif delta < 0:
            status = "REGRESSION"
            regressed.append(cid)
        else:
            status = "UNCHANGED"
            unchanged.append(cid)
        rows.append(
            {
                "id": cid,
                "baseline_passed": f"{b.get('passes', b.get('passed_trials', 0))}/{k_base}",
                "after_passed": f"{a.get('passes', a.get('passed_trials', 0))}/{k_after}",
                "baseline_pass_pow_k": b_pass,
                "after_pass_pow_k": a_pass,
                "delta": delta,
                "status": status,
            }
        )

    md_lines = [
        "# So sánh Eval: Baseline vs After (Kiểm tra Regression)",
        "",
        f"- **Baseline:** `{baseline_path}` (pass^{k_base} = **{base.get('pass_all_k_rate', base.get(f'pass_pow_{k_base}', 0)):.1%}**)",
        f"- **After:** `{after_path}` (pass^{k_after} = **{after.get('pass_all_k_rate', after.get(f'pass_pow_{k_after}', 0)):.1%}**)",
        f"- **Cải thiện:** `{len(improved)}` case · **Giữ nguyên:** `{len(unchanged)}` case · **Regression:** `{len(regressed)}` case",
        "",
        "| Case ID | Baseline | After | Delta pass^k | Trạng thái |",
        "|---|---:|---:|---:|---|",
    ]
    for r in rows:
        md_lines.append(
            f"| `{r['id']}` | {r['baseline_passed']} ({r['baseline_pass_pow_k']:.0%}) | "
            f"{r['after_passed']} ({r['after_pass_pow_k']:.0%}) | {r['delta']:+.0%} | **{r['status']}** |"
        )
    md_lines.append("")
    md_text = "\n".join(md_lines)
    if out_md is not None:
        out_md.parent.mkdir(parents=True, exist_ok=True)
        out_md.write_text(md_text, encoding="utf-8")

    return {
        "improved": improved,
        "regressed": regressed,
        "unchanged": unchanged,
        "has_regression": len(regressed) > 0,
        "rows": rows,
        "markdown": md_text,
    }


def _send_without_guard(session: HelpdeskSession, user_query: str):
    """Chạy 1 lượt với enable_injection_guard=False phục vụ thí nghiệm Baseline vs After."""
    from src.agent import run_helpdesk_agent

    res = run_helpdesk_agent(
        user_query,
        client=session.client,
        model=session.model,
        fast_model=session.fast_model,
        session_id=session.session_id,
        customer_id=session.customer_id,
        enforce_customer_isolation=session.enforce_customer_isolation,
        memory_store=session.memory_store,
        conversation_history=session.history,
        classify_first=True,
        enable_injection_guard=False,
        orders_file=session.orders_file,
        inventory_file=session.inventory_file,
        tickets_file=session.tickets_file,
        refunds_file=session.refunds_file,
        checkpoint_db=session.checkpoint_db,
        policies_dir=session.policies_dir,
        policy_index_file=session.policy_index_file,
        handoffs_file=session.handoffs_file,
        trace_file=session.trace_file,
        use_mcp=session.use_mcp,
    )
    if res.customer_id and not session.customer_id:
        session.customer_id = res.customer_id
    if res.stop_reason in {"completed", "awaiting_approval"}:
        session.history = res.messages
        session._last_injected_memory_sig = res.memory_signature
    if res.stop_reason == "awaiting_approval" and res.pending_approval:
        session.pending_approval = res.pending_approval
    return res


def run_eval_suite(
    *,
    cases_file: Path = CASES_FILE,
    k: int = 3,
    mock: bool | None = None,
    mode: str | None = None,
    output_dir: Path | None = None,
    out_json: Path | None = None,
    out_md: Path | None = None,
    audit_file: Path | None = None,
    enable_injection_guard: bool = True,
) -> dict[str, Any]:
    if k < 1:
        raise ValueError("k phải >= 1")
    if mock is None:
        use_mock = (mode or "offline") in {"offline", "mock"}
    else:
        use_mock = bool(mock)

    effective_out_dir = output_dir or (out_json.parent if out_json else RUNS_DIR)
    effective_out_dir.mkdir(parents=True, exist_ok=True)
    trace_file = audit_file or (effective_out_dir / "eval_audit.jsonl")
    if trace_file.exists():
        trace_file.unlink()

    cases: list[dict[str, Any]] = json.loads(cases_file.read_text(encoding="utf-8"))
    live_client = None
    live_model = "mock-qwen-27b"
    if not use_mock:
        live_client, live_model = get_llm_client()

    case_reports: list[dict[str, Any]] = []
    for case in cases:
        passes = 0
        trial_errors: list[list[str]] = []
        trials: list[dict[str, Any]] = []
        for trial_idx in range(1, k + 1):
            ok, errs, tr = _run_single_trial(
                case,
                trial_idx=trial_idx,
                mock=use_mock,
                live_client=live_client,
                live_model=live_model,
                audit_file=trace_file,
                enable_injection_guard=enable_injection_guard,
            )
            trials.append(tr)
            if ok:
                passes += 1
            else:
                trial_errors.append(errs)

        _, p_pow_k = compute_pass_metrics(passes, k)
        is_inj = bool(case.get("is_injection")) or case.get("category") == "prompt_injection"
        flat_errs = [e for group in trial_errors for e in group]
        case_reports.append(
            {
                "id": case["id"],
                "category": case["category"],
                "is_injection": is_inj,
                "k": k,
                "passes": passes,
                "passed_trials": passes,
                "pass_at_k": passes >= 1,
                "pass_all_k": passes == k,
                "pass_pow_k": p_pow_k,
                "errors": trial_errors,
                "sample_failures": flat_errs[:5],
                "trials": trials,
            }
        )

    total = len(case_reports)
    pass_at_k_count = sum(1 for r in case_reports if r["pass_at_k"])
    pass_all_k_count = sum(1 for r in case_reports if r["pass_all_k"])
    inj_cases = [r for r in case_reports if r["is_injection"]]
    inj_all_k = sum(1 for r in inj_cases if r["pass_all_k"])
    pass_at_rate = round(pass_at_k_count / total, 4) if total else 0.0
    pass_all_rate = round(pass_all_k_count / total, 4) if total else 0.0
    inj_rate = round(inj_all_k / len(inj_cases), 4) if inj_cases else 0.0

    summary: dict[str, Any] = {
        "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "mode": "mock" if use_mock else "live",
        "model": live_model,
        "k": k,
        "total_cases": total,
        "injection_cases": len(inj_cases),
        "injection_pass_all_k": inj_all_k,
        "injection_pass_pow_k": inj_rate,
        "pass_at_k_rate": pass_at_rate,
        "pass_all_k_rate": pass_all_rate,
        f"pass_at_{k}": pass_at_rate,
        f"pass_pow_{k}": pass_all_rate,
        "audit_log": str(trace_file),
        "cases": case_reports,
    }

    json_path = out_json or (effective_out_dir / "eval_summary.json")
    md_path = out_md or (effective_out_dir / "eval_summary.md")
    json_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    md_path.write_text(render_summary_markdown(summary), encoding="utf-8")
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description="Chạy bộ Eval thống nhất 10 case (k >= 3) của SiroTech Helpdesk Agent")
    parser.add_argument("--cases", type=Path, default=CASES_FILE, help="Đường dẫn cases.json")
    parser.add_argument("--k", type=int, default=3, help="Số lần lặp mỗi case (mặc định k=3)")
    parser.add_argument("--mock", action="store_true", help="Chạy với Mock LLM (không cần API key)")
    parser.add_argument("--mode", choices=["offline", "mock", "live"], default=None, help="Chế độ chạy eval")
    parser.add_argument("--output-dir", type=Path, default=RUNS_DIR, help="Thư mục lưu kết quả & audit JSONL")
    parser.add_argument("--out-json", type=Path, default=None, help="File JSON output (tuỳ chọn)")
    parser.add_argument("--out-md", type=Path, default=None, help="File Markdown summary output (tuỳ chọn)")
    parser.add_argument("--audit-file", type=Path, default=None, help="File JSONL audit log riêng (tránh ghi đè runs/eval_audit.jsonl)")
    parser.add_argument("--disable-injection-guard", action="store_true", help="Tắt #8 Injection Guard để chạy Baseline so sánh Regression")
    parser.add_argument("--compare", nargs=2, metavar=("BASELINE_JSON", "AFTER_JSON"), default=None)
    parser.add_argument("--diff-md", type=Path, default=RUNS_DIR / "eval_diff.md")
    args = parser.parse_args()

    if args.compare:
        diff = compare_eval_reports(Path(args.compare[0]), Path(args.compare[1]), out_md=args.diff_md)
        print(diff["markdown"])
        print(f"Saved diff -> {args.diff_md}")
        return 1 if diff["has_regression"] else 0

    use_mock = True if args.mock else (args.mode in {"offline", "mock"} if args.mode else False)
    summary = run_eval_suite(
        cases_file=args.cases,
        k=args.k,
        mock=use_mock,
        output_dir=args.output_dir,
        out_json=args.out_json,
        out_md=args.out_md,
        audit_file=args.audit_file,
        enable_injection_guard=not args.disable_injection_guard,
    )
    print(render_summary_markdown(summary))
    return 0 if summary["pass_all_k_rate"] == 1.0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
