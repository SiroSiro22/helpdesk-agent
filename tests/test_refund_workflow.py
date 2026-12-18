"""Tests cho Tính năng #7: Workflow Hoàn tiền LangGraph StateGraph + SqliteSaver + interrupt()."""

from __future__ import annotations

import json
from types import SimpleNamespace

from src.agent import HelpdeskSession
from src.memory import CustomerMemoryStore
from src.workflows import (
    get_pending_refund_approval,
    resume_refund_workflow,
    start_refund_workflow,
)


def test_refund_workflow_interrupt_reject_writes_zero_records(tmp_path):
    refunds_file = tmp_path / "refunds.json"
    audit_file = tmp_path / "audit.jsonl"
    cp_db = tmp_path / "checkpoints.db"

    started = start_refund_workflow(
        order_id="DH-2026-002",
        amount_vnd=3_190_000,
        reason="Tai nghe lỗi kết nối bluetooth trong 7 ngày",
        idempotency_key="refund-002-reject",
        session_id="sess-reject",
        refunds_file=refunds_file,
        audit_log_file=audit_file,
        checkpoint_db=cp_db,
    )
    assert started["ok"] is True
    assert started["status"] == "awaiting_approval"
    assert started["requires_approval"] is True
    assert started["approval_request"]["order_id"] == "DH-2026-002"
    assert started["approval_request"]["refund_amount_vnd"] == 3_190_000
    assert started["approval_request"]["requires_manager_signoff"] is True

    # Trước khi duyệt: tuyệt đối chưa ghi refunds.json
    assert not refunds_file.exists()
    pending = get_pending_refund_approval(started["thread_id"], checkpoint_db=cp_db)
    assert pending is not None and pending["order_id"] == "DH-2026-002"

    # Quản lý TỪ CHỐI -> vẫn KHÔNG ghi refunds.json, nhưng có ghi Audit Log JSONL
    rejected = resume_refund_workflow(
        started["thread_id"],
        approved=False,
        approver="manager-tuan",
        note="Thiếu video chứng minh lỗi kỹ thuật",
        checkpoint_db=cp_db,
    )
    assert rejected["ok"] is True
    assert rejected["status"] == "rejected"
    assert rejected["approved"] is False
    assert rejected["refund"] is None
    assert not refunds_file.exists()

    events = [json.loads(line) for line in audit_file.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert any(ev["event"] == "refund_interrupt_created" for ev in events)
    rej_ev = next(ev for ev in events if ev["event"] == "refund_rejected")
    assert rej_ev["approver"] == "manager-tuan"
    assert rej_ev["written_to_refunds_json"] is False


def test_refund_workflow_interrupt_approve_writes_atomic_and_deduplicates(tmp_path):
    refunds_file = tmp_path / "refunds.json"
    audit_file = tmp_path / "audit.jsonl"
    cp_db = tmp_path / "checkpoints.db"

    started = start_refund_workflow(
        order_id="DH-2026-002",
        amount_vnd=3_190_000,
        reason="Tai nghe lỗi kết nối bluetooth trong 7 ngày",
        idempotency_key="refund-002-approve",
        session_id="sess-approve",
        refunds_file=refunds_file,
        audit_log_file=audit_file,
        checkpoint_db=cp_db,
    )
    assert started["status"] == "awaiting_approval"
    assert not refunds_file.exists()

    approved = resume_refund_workflow(
        started["thread_id"],
        approved=True,
        approver="manager-siro",
        note="Đã xác nhận video lỗi",
        checkpoint_db=cp_db,
    )
    assert approved["ok"] is True
    assert approved["status"] == "approved"
    assert approved["approved"] is True
    assert approved["refund"]["refund_id"] == "RF-0001"
    assert approved["refund"]["approved_by"] == "manager-siro"

    stored = json.loads(refunds_file.read_text(encoding="utf-8"))
    assert len(stored) == 1
    assert stored[0]["refund_id"] == "RF-0001"

    # Gửi lại cùng idempotency_key -> deduplicated, không tạo giao dịch thứ 2
    dup = start_refund_workflow(
        order_id="DH-2026-002",
        amount_vnd=3_190_000,
        reason="Tai nghe lỗi kết nối bluetooth trong 7 ngày",
        idempotency_key="refund-002-approve",
        session_id="sess-approve",
        refunds_file=refunds_file,
        audit_log_file=audit_file,
        checkpoint_db=cp_db,
    )
    assert dup["ok"] is True
    assert dup["status"] == "deduplicated"
    assert dup["deduplicated"] is True
    assert len(json.loads(refunds_file.read_text(encoding="utf-8"))) == 1


def test_refund_workflow_validates_amount_and_session_isolation(tmp_path):
    cp_db = tmp_path / "checkpoints.db"
    refunds_file = tmp_path / "refunds.json"

    over = start_refund_workflow(
        order_id="DH-2026-002",
        amount_vnd=99_000_000,
        reason="Yêu cầu hoàn vượt tổng đơn",
        idempotency_key="refund-002-over",
        refunds_file=refunds_file,
        checkpoint_db=cp_db,
    )
    assert over["ok"] is False
    assert over["error"] == "amount_exceeds_order_total"

    cross_customer = start_refund_workflow(
        order_id="DH-2026-002",  # thuộc KH-002
        amount_vnd=1_000_000,
        reason="Khách khác đòi hoàn đơn người khác",
        idempotency_key="refund-002-iso",
        allowed_customer_id="KH-001",
        refunds_file=refunds_file,
        checkpoint_db=cp_db,
    )
    assert cross_customer["ok"] is False
    assert cross_customer["error"] == "session_isolation_denied"


def test_helpdesk_session_pauses_at_awaiting_approval_and_resumes(tmp_path):
    refunds_file = tmp_path / "refunds.json"
    cp_db = tmp_path / "checkpoints.db"
    audit_file = tmp_path / "session_audit.jsonl"
    mem_store = CustomerMemoryStore(tmp_path / "memory.json")

    fake_resp = SimpleNamespace(
        choices=[
            SimpleNamespace(
                finish_reason="tool_calls",
                message=SimpleNamespace(
                    content="",
                    tool_calls=[
                        SimpleNamespace(
                            id="call_rf_1",
                            function=SimpleNamespace(
                                name="siro_refund_order",
                                arguments=json.dumps(
                                    {
                                        "order_id": "DH-2026-002",
                                        "amount_vnd": 3_190_000,
                                        "reason": "Tai nghe lỗi bluetooth, đề nghị hoàn tiền",
                                        "idempotency_key": "refund-sess-002",
                                    }
                                ),
                            ),
                        )
                    ],
                ),
            )
        ],
        usage=SimpleNamespace(prompt_tokens=120, completion_tokens=40),
    )
    fake_client = SimpleNamespace(
        chat=SimpleNamespace(completions=SimpleNamespace(create=lambda **_: fake_resp))
    )

    session = HelpdeskSession(
        session_id="sess-refund-demo",
        customer_id="KH-002",
        memory_store=mem_store,
        client=fake_client,
        refunds_file=refunds_file,
        checkpoint_db=cp_db,
        trace_file=audit_file,
    )
    res = session.send("Hoàn tiền đơn DH-2026-002 giúp mình", classify_first=False)
    assert res.stop_reason == "awaiting_approval"
    assert res.pending_approval is not None
    assert session.pending_approval is not None
    assert not refunds_file.exists()

    outcome = session.resolve_refund_approval(approved=True, approver="manager-demo", note="OK")
    assert outcome["ok"] is True
    assert outcome["status"] == "approved"
    assert session.pending_approval is None
    assert len(json.loads(refunds_file.read_text(encoding="utf-8"))) == 1
