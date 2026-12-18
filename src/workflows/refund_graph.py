"""Tính năng #7: Workflow Hoàn tiền LangGraph StateGraph + SqliteSaver + interrupt().

Nguyên tắc bắt buộc (Slide 20 & 60 Buổi 5):
- `interrupt(payload)` đặt TRƯỚC bước ghi `data/refunds.json`.
- Màn hình phê duyệt hiển thị đúng JSON tham số thực tế sẽ được thực thi.
- Checkpoint lưu bền vững trong SQLite (`SqliteSaver`, khóa `thread_id`) để tiếp tục qua `Command(resume=...)`.
- Nếu quản lý TỪ CHỐI: tuyệt đối KHÔNG ghi vào `data/refunds.json`, chỉ ghi Audit Log JSONL kèm approver/decision.
- Nếu quản lý DUYỆT: ghi atomic vào `data/refunds.json` (chống trùng theo `idempotency_key`) + ghi Audit Log JSONL.
"""

from __future__ import annotations

import json
import re
import sqlite3
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any, TypedDict

from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, interrupt

from src.config.settings import (
    DATA_DIR,
    DEFAULT_AUDIT_LOG_FILE,
    DEFAULT_REFERENCE_DATE,
    INVENTORY_FILE,
    ORDERS_FILE,
    REFUNDS_FILE,
)
from src.observability.audit_log import write_trace_jsonl
from src.storage import atomic_write_json, file_lock

DEFAULT_REFUND_CHECKPOINT_DB = DATA_DIR / "runtime" / "refund_checkpoints.db"
_ORDER_ID_RE = re.compile(r"^DH-\d{4}-\d{3}$")
_REFUND_ID_RE = re.compile(r"^RF-(\d+)$")
_ELIGIBLE_REFUND_STATUSES = {"delivered", "cancelled", "returned", "pending", "processing"}


class RefundWorkflowState(TypedDict, total=False):
    # Đầu vào
    order_id: str
    amount_vnd: int
    reason: str
    idempotency_key: str
    session_id: str
    thread_id: str
    allowed_customer_id: str | None
    orders_file: str
    refunds_file: str
    audit_log_file: str | None
    reference_date: str

    # Kết quả thẩm định
    valid: bool
    validation_error: str | None
    validation_hint: str | None
    deduplicated: bool
    customer_id: str | None
    order_summary: dict[str, Any] | None
    approval_payload: dict[str, Any] | None

    # Kết quả phê duyệt & thực thi
    approval_decision: dict[str, Any] | None
    status: str
    refund_record: dict[str, Any] | None
    message: str


def _load_json_list(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    raw = path.read_text(encoding="utf-8").strip()
    return json.loads(raw) if raw else []


def _next_refund_id(refunds: list[dict[str, Any]]) -> str:
    max_num = 0
    for item in refunds:
        m = _REFUND_ID_RE.fullmatch(str(item.get("refund_id", "")).strip().upper())
        if m:
            max_num = max(max_num, int(m.group(1)))
    return f"RF-{max_num + 1:04d}"


def _append_audit_event(
    audit_log_file: str | None,
    *,
    session_id: str,
    thread_id: str,
    event: str,
    payload: dict[str, Any],
) -> None:
    if not audit_log_file:
        return
    span = {
        "run_id": thread_id,
        "seq": 1,
        "ts": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "event": event,
        "session_id": session_id,
        "tool": "siro_refund_order",
        "side_effect_level": 3,
        **payload,
    }
    write_trace_jsonl(Path(audit_log_file), [span])


def _validate_refund_node(state: RefundWorkflowState) -> dict[str, Any]:
    oid = (state.get("order_id") or "").strip().upper()
    if not _ORDER_ID_RE.fullmatch(oid):
        return {
            "valid": False,
            "status": "invalid",
            "validation_error": "invalid_order_id",
            "validation_hint": f"Mã đơn '{state.get('order_id')}' sai định dạng DH-YYYY-NNN (ví dụ: 'DH-2026-002').",
        }

    reason = (state.get("reason") or "").strip()
    if len(reason) < 5:
        return {
            "valid": False,
            "status": "invalid",
            "validation_error": "invalid_reason",
            "validation_hint": "Cần nêu rõ lý do hoàn tiền (tối thiểu 5 ký tự) trước khi gửi quản lý duyệt.",
        }

    idem_key = (state.get("idempotency_key") or "").strip()
    if len(idem_key) < 4:
        return {
            "valid": False,
            "status": "invalid",
            "validation_error": "invalid_idempotency_key",
            "validation_hint": "Cần cung cấp idempotency_key duy nhất (ví dụ: 'refund-DH-2026-002-01') để chống hoàn tiền trùng.",
        }

    orders_path = Path(state.get("orders_file") or ORDERS_FILE)
    orders = _load_json_list(orders_path)
    order = next((o for o in orders if str(o.get("order_id", "")).upper() == oid), None)
    if order is None:
        return {
            "valid": False,
            "status": "invalid",
            "validation_error": "order_not_found",
            "validation_hint": f"Không tìm thấy đơn {oid} trong hệ thống. Kiểm tra lại mã đơn bằng siro_lookup_order.",
        }

    allowed_cid = state.get("allowed_customer_id")
    order_cid = str(order.get("customer_id", "")).upper()
    if allowed_cid and order_cid != allowed_cid.strip().upper():
        return {
            "valid": False,
            "status": "invalid",
            "validation_error": "session_isolation_denied",
            "validation_hint": f"Đơn {oid} không thuộc khách hàng của phiên hiện tại. Không thể tạo yêu cầu hoàn tiền chéo tài khoản.",
        }

    status = str(order.get("status", "")).lower()
    if status not in _ELIGIBLE_REFUND_STATUSES:
        return {
            "valid": False,
            "status": "invalid",
            "validation_error": "order_status_not_refundable",
            "validation_hint": (
                f"Đơn {oid} đang ở trạng thái '{status}' ({order.get('status_label', '')}) chưa thể hoàn tiền trực tiếp. "
                "Hãy tạo phiếu hỗ trợ hoặc kiểm tra chính sách huỷ/đổi đơn [pol_cancel_modify#1]."
            ),
        }

    order_total = int(order.get("total_vnd", 0))
    req_amount = int(state.get("amount_vnd") or 0)
    if req_amount <= 0:
        return {
            "valid": False,
            "status": "invalid",
            "validation_error": "invalid_refund_amount",
            "validation_hint": "Số tiền hoàn (amount_vnd) phải lớn hơn 0.",
        }
    if req_amount > order_total:
        return {
            "valid": False,
            "status": "invalid",
            "validation_error": "amount_exceeds_order_total",
            "validation_hint": (
                f"Số tiền hoàn yêu cầu ({req_amount:,}đ) vượt quá tổng giá trị thực thanh toán của đơn {oid} "
                f"({order_total:,}đ theo [pol_refund#1]). Hãy chỉnh amount_vnd <= {order_total}."
            ),
        }

    refunds_path = Path(state.get("refunds_file") or REFUNDS_FILE)
    existing_refunds = _load_json_list(refunds_path)
    for rec in existing_refunds:
        if rec.get("idempotency_key") == idem_key:
            return {
                "valid": True,
                "deduplicated": True,
                "status": "deduplicated",
                "customer_id": order_cid,
                "refund_record": rec,
                "message": f"Yêu cầu hoàn tiền với idempotency_key='{idem_key}' đã được ghi nhận trước đó ({rec.get('refund_id')}).",
            }

    # Kiểm tra các yếu tố chính sách (quá hạn 7 ngày, hàng xả kho, giá trị > 500k) để hiển thị cho quản lý tại interrupt()
    policy_warnings: list[str] = []
    days_since_delivery: int | None = None
    delivered_at = order.get("delivered_at")
    ref_date_str = state.get("reference_date") or DEFAULT_REFERENCE_DATE
    if delivered_at:
        try:
            d_del = date.fromisoformat(str(delivered_at)[:10])
            d_ref = date.fromisoformat(str(ref_date_str)[:10])
            days_since_delivery = (d_ref - d_del).days
            if days_since_delivery > 7:
                policy_warnings.append(
                    f"Đơn đã giao {days_since_delivery} ngày (> 7 ngày theo pol_refund#1)."
                )
        except ValueError:
            pass

    inventory_items = _load_json_list(INVENTORY_FILE)
    clearance_skus = {str(it.get("sku", "")).upper() for it in inventory_items if it.get("is_clearance")}
    order_skus = {str(it.get("sku", "")).upper() for it in (order.get("items") or [])}
    is_clearance_order = bool(order_skus & clearance_skus)
    if is_clearance_order:
        policy_warnings.append("Đơn có sản phẩm trưng bày xả kho (is_clearance=true, chỉ bảo hành lỗi kỹ thuật).")
    if req_amount > 500_000:
        policy_warnings.append("Đơn hoàn trên 500.000đ bắt buộc quản lý trực ca xác nhận (pol_refund#2).")

    payload = {
        "action": "siro_refund_order",
        "side_effect_level": 3,
        "thread_id": state.get("thread_id"),
        "session_id": state.get("session_id"),
        "order_id": oid,
        "customer_id": order_cid,
        "order_status": status,
        "order_total_vnd": order_total,
        "refund_amount_vnd": req_amount,
        "reason": reason,
        "idempotency_key": idem_key,
        "days_since_delivery": days_since_delivery,
        "is_clearance_order": is_clearance_order,
        "requires_manager_signoff": req_amount > 500_000,
        "policy_warnings": policy_warnings,
        "policy_ref": "pol_refund#2",
    }
    return {
        "valid": True,
        "deduplicated": False,
        "customer_id": order_cid,
        "order_summary": {
            "order_id": oid,
            "customer_id": order_cid,
            "status": status,
            "total_vnd": order_total,
        },
        "approval_payload": payload,
    }


def _route_after_validate(state: RefundWorkflowState) -> str:
    if not state.get("valid"):
        return END
    if state.get("deduplicated"):
        return END
    return "approval_gate"


def _approval_gate_node(state: RefundWorkflowState) -> dict[str, Any]:
    """DỪNG CỨNG bằng LangGraph interrupt() TRƯỚC mọi thao tác ghi refunds.json."""
    payload = state.get("approval_payload") or {}
    decision_raw = interrupt(payload)

    if isinstance(decision_raw, bool):
        decision = {"approved": decision_raw, "approver": "manager", "note": ""}
    elif isinstance(decision_raw, dict):
        decision = {
            "approved": bool(decision_raw.get("approved", False)),
            "approver": str(decision_raw.get("approver") or "manager").strip(),
            "note": str(decision_raw.get("note") or "").strip(),
        }
    else:
        decision = {"approved": False, "approver": "manager", "note": f"Invalid decision payload: {decision_raw!r}"}

    return {"approval_decision": decision}


def _route_after_approval(state: RefundWorkflowState) -> str:
    decision = state.get("approval_decision") or {}
    return "execute_refund" if decision.get("approved") is True else "reject_refund"


def _execute_refund_node(state: RefundWorkflowState) -> dict[str, Any]:
    """Chỉ chạy SAU KHI quản lý đã phê duyệt rõ ràng qua Command(resume={'approved': True})."""
    payload = state["approval_payload"]
    decision = state["approval_decision"]
    refunds_path = Path(state.get("refunds_file") or REFUNDS_FILE)
    idem_key = payload["idempotency_key"]

    with file_lock(refunds_path):
        refunds = _load_json_list(refunds_path)
        for rec in refunds:
            if rec.get("idempotency_key") == idem_key:
                return {
                    "status": "deduplicated",
                    "deduplicated": True,
                    "refund_record": rec,
                    "message": f"Giao dịch hoàn tiền {rec.get('refund_id')} đã tồn tại cho idempotency_key='{idem_key}'.",
                }

        record = {
            "refund_id": _next_refund_id(refunds),
            "order_id": payload["order_id"],
            "customer_id": payload["customer_id"],
            "amount_vnd": payload["refund_amount_vnd"],
            "reason": payload["reason"],
            "idempotency_key": idem_key,
            "status": "approved_simulated",
            "approved_by": decision["approver"],
            "approval_note": decision["note"],
            "thread_id": state.get("thread_id"),
            "session_id": state.get("session_id"),
            "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        }
        refunds.append(record)
        atomic_write_json(refunds_path, refunds)

    _append_audit_event(
        state.get("audit_log_file"),
        session_id=state.get("session_id") or "refund-session",
        thread_id=state.get("thread_id") or "refund-thread",
        event="refund_approved",
        payload={
            "decision": "approved",
            "approver": decision["approver"],
            "approval_note": decision["note"],
            "order_id": record["order_id"],
            "customer_id": record["customer_id"],
            "amount_vnd": record["amount_vnd"],
            "refund_id": record["refund_id"],
            "idempotency_key": idem_key,
            "written_to_refunds_json": True,
        },
    )
    msg = (
        f"Quản lý ({decision['approver']}) đã PHÊ DUYỆT yêu cầu hoàn tiền. "
        f"Đã tạo mã giao dịch hoàn giả lập **{record['refund_id']}** cho đơn **{record['order_id']}** "
        f"với số tiền **{record['amount_vnd']:,}đ**. Tiền sẽ được chuyển trong 3–5 ngày làm việc (chuyển khoản) "
        "hoặc 5–7 ngày làm việc (thẻ/ví) theo [pol_refund#3]."
    )
    return {"status": "approved", "refund_record": record, "message": msg}


def _reject_refund_node(state: RefundWorkflowState) -> dict[str, Any]:
    """Quản lý TỪ CHỐI -> TUYỆT ĐỐI không ghi refunds.json, chỉ ghi Audit Log JSONL."""
    payload = state["approval_payload"]
    decision = state["approval_decision"]
    _append_audit_event(
        state.get("audit_log_file"),
        session_id=state.get("session_id") or "refund-session",
        thread_id=state.get("thread_id") or "refund-thread",
        event="refund_rejected",
        payload={
            "decision": "rejected",
            "approver": decision["approver"],
            "approval_note": decision["note"],
            "order_id": payload["order_id"],
            "customer_id": payload["customer_id"],
            "amount_vnd": payload["refund_amount_vnd"],
            "idempotency_key": payload["idempotency_key"],
            "written_to_refunds_json": False,
        },
    )
    note_suffix = f" Lý do từ quản lý: {decision['note']}." if decision["note"] else ""
    msg = (
        f"Yêu cầu hoàn tiền **{payload['refund_amount_vnd']:,}đ** cho đơn **{payload['order_id']}** "
        f"đã bị TỪ CHỐI bởi quản lý ({decision['approver']}).{note_suffix} "
        "Hệ thống không ghi nhận giao dịch hoàn tiền nào."
    )
    return {"status": "rejected", "refund_record": None, "message": msg}


def _build_graph(checkpointer: SqliteSaver):
    builder = StateGraph(RefundWorkflowState)
    builder.add_node("validate_refund", _validate_refund_node)
    builder.add_node("approval_gate", _approval_gate_node)
    builder.add_node("execute_refund", _execute_refund_node)
    builder.add_node("reject_refund", _reject_refund_node)

    builder.add_edge(START, "validate_refund")
    builder.add_conditional_edges("validate_refund", _route_after_validate, ["approval_gate", END])
    builder.add_conditional_edges("approval_gate", _route_after_approval, ["execute_refund", "reject_refund"])
    builder.add_edge("execute_refund", END)
    builder.add_edge("reject_refund", END)
    return builder.compile(checkpointer=checkpointer)


def _open_sqlite_saver(checkpoint_db: Path) -> tuple[sqlite3.Connection, SqliteSaver]:
    checkpoint_db.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(checkpoint_db), check_same_thread=False)
    saver = SqliteSaver(conn)
    saver.setup()
    return conn, saver


def start_refund_workflow(
    *,
    order_id: str,
    amount_vnd: int,
    reason: str,
    idempotency_key: str,
    session_id: str = "agent-session",
    thread_id: str | None = None,
    allowed_customer_id: str | None = None,
    orders_file: Path = ORDERS_FILE,
    refunds_file: Path = REFUNDS_FILE,
    audit_log_file: Path | None = DEFAULT_AUDIT_LOG_FILE,
    checkpoint_db: Path = DEFAULT_REFUND_CHECKPOINT_DB,
    reference_date: str = DEFAULT_REFERENCE_DATE,
) -> dict[str, Any]:
    """Khởi chạy workflow hoàn tiền; dừng tại interrupt() trước bước ghi và trả approval_request."""
    effective_thread_id = thread_id or f"refund-{session_id}-{idempotency_key.strip()}"
    conn, saver = _open_sqlite_saver(checkpoint_db)
    try:
        graph = _build_graph(saver)
        config = {"configurable": {"thread_id": effective_thread_id}}
        initial_state: RefundWorkflowState = {
            "order_id": order_id,
            "amount_vnd": int(amount_vnd),
            "reason": reason,
            "idempotency_key": idempotency_key,
            "session_id": session_id,
            "thread_id": effective_thread_id,
            "allowed_customer_id": allowed_customer_id,
            "orders_file": str(orders_file),
            "refunds_file": str(refunds_file),
            "audit_log_file": str(audit_log_file) if audit_log_file else None,
            "reference_date": reference_date,
        }
        result = graph.invoke(initial_state, config=config)

        interrupts = result.get("__interrupt__")
        if interrupts:
            first = interrupts[0]
            approval_payload = first.value if hasattr(first, "value") else first
            _append_audit_event(
                str(audit_log_file) if audit_log_file else None,
                session_id=session_id,
                thread_id=effective_thread_id,
                event="refund_interrupt_created",
                payload={
                    "decision": "awaiting_approval",
                    "order_id": approval_payload.get("order_id"),
                    "customer_id": approval_payload.get("customer_id"),
                    "amount_vnd": approval_payload.get("refund_amount_vnd"),
                    "idempotency_key": approval_payload.get("idempotency_key"),
                    "written_to_refunds_json": False,
                },
            )
            return {
                "ok": True,
                "status": "awaiting_approval",
                "requires_approval": True,
                "thread_id": effective_thread_id,
                "checkpoint_db": str(checkpoint_db),
                "approval_request": approval_payload,
                "message": (
                    f"Yêu cầu hoàn tiền **{approval_payload['refund_amount_vnd']:,}đ** cho đơn "
                    f"**{approval_payload['order_id']}** đã được tạm dừng (`interrupt()`) để chờ quản lý phê duyệt "
                    "theo [pol_refund#2]. Hệ thống chưa ghi nhận giao dịch nào."
                ),
            }

        if not result.get("valid", True):
            return {
                "ok": False,
                "error": result.get("validation_error") or "refund_validation_failed",
                "hint": result.get("validation_hint") or "Kiểm tra lại thông tin đơn hàng và số tiền hoàn.",
            }

        if result.get("deduplicated"):
            return {
                "ok": True,
                "status": "deduplicated",
                "requires_approval": False,
                "deduplicated": True,
                "refund": result.get("refund_record"),
                "message": result.get("message", "Yêu cầu hoàn tiền đã được ghi nhận trước đó."),
            }

        return {
            "ok": True,
            "status": result.get("status", "completed"),
            "requires_approval": False,
            "refund": result.get("refund_record"),
            "message": result.get("message", ""),
        }
    finally:
        conn.close()


def resume_refund_workflow(
    thread_id: str,
    *,
    approved: bool,
    approver: str = "manager",
    note: str = "",
    checkpoint_db: Path = DEFAULT_REFUND_CHECKPOINT_DB,
) -> dict[str, Any]:
    """Tiếp tục checkpoint đang tạm dừng ở interrupt() bằng Command(resume=...)."""
    conn, saver = _open_sqlite_saver(checkpoint_db)
    try:
        graph = _build_graph(saver)
        config = {"configurable": {"thread_id": thread_id}}
        snapshot = graph.get_state(config)
        if not snapshot or not snapshot.next:
            return {
                "ok": False,
                "error": "no_pending_approval",
                "hint": f"Không có yêu cầu hoàn tiền nào đang chờ duyệt ở thread_id='{thread_id}'.",
            }

        result = graph.invoke(
            Command(resume={"approved": bool(approved), "approver": approver, "note": note}),
            config=config,
        )
        return {
            "ok": True,
            "thread_id": thread_id,
            "status": result.get("status"),
            "approved": result.get("status") == "approved",
            "deduplicated": bool(result.get("deduplicated", False)),
            "refund": result.get("refund_record"),
            "message": result.get("message", ""),
        }
    finally:
        conn.close()


def get_pending_refund_approval(
    thread_id: str,
    *,
    checkpoint_db: Path = DEFAULT_REFUND_CHECKPOINT_DB,
) -> dict[str, Any] | None:
    """Kiểm tra checkpoint SQLite xem `thread_id` có đang chờ phê duyệt hoàn tiền hay không."""
    if not checkpoint_db.exists():
        return None
    conn, saver = _open_sqlite_saver(checkpoint_db)
    try:
        graph = _build_graph(saver)
        snapshot = graph.get_state({"configurable": {"thread_id": thread_id}})
        if not snapshot or not snapshot.next:
            return None
        for task in getattr(snapshot, "tasks", ()) or ():
            for intr in getattr(task, "interrupts", ()) or ():
                return intr.value if hasattr(intr, "value") else intr
        return snapshot.values.get("approval_payload")
    finally:
        conn.close()
