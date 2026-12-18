"""Tính năng #10: Luồng Handoff chuyển yêu cầu kèm ngữ cảnh cho nhân viên hỗ trợ thật."""

from __future__ import annotations

import json
import re
import unicodedata
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field

from src.config import HANDOFFS_FILE
from src.storage import atomic_write_json, file_lock

_HANDOFF_ID_RE = re.compile(r"^HO-(\d+)$")

_EXPLICIT_HANDOFF_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\b(gap|noi chuyen voi|chuyen cho|ket noi voi)\s+(nhan vien|tu van vien|nguoi that|quan ly|tong dai vien)\b"),
    re.compile(r"\b(khieu nai len|bao cao len)\s+(quan ly|cap tren)\b"),
    re.compile(r"\b(talk to|speak to|connect me to|transfer to)\s+(a\s+)?(human|real agent|supervisor|manager)\b"),
)


def _fold(text: str) -> str:
    s = text.strip().lower().replace("đ", "d")
    s = "".join(ch for ch in unicodedata.normalize("NFD", s) if unicodedata.category(ch) != "Mn")
    return re.sub(r"\s+", " ", s)


class HandoffRecord(BaseModel):
    handoff_id: str
    session_id: str
    customer_id: str | None = None
    reason: str
    user_query: str
    context_summary: str = ""
    violations: list[str] = Field(default_factory=list)
    status: Literal["pending_human", "assigned", "resolved"] = "pending_human"
    created_at: str


def is_explicit_handoff_request(user_query: str) -> bool:
    """Phát hiện khách chủ động yêu cầu gặp nhân viên/quản lý thật."""
    folded = _fold(user_query or "")
    return any(pat.search(folded) for pat in _EXPLICIT_HANDOFF_PATTERNS)


def _load_handoffs(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    text = path.read_text(encoding="utf-8").strip()
    return json.loads(text) if text else []


def _next_handoff_id(records: list[dict[str, Any]]) -> str:
    max_num = 0
    for rec in records:
        m = _HANDOFF_ID_RE.fullmatch(str(rec.get("handoff_id", "")).strip().upper())
        if m:
            max_num = max(max_num, int(m.group(1)))
    return f"HO-{max_num + 1:04d}"


def create_handoff(
    *,
    session_id: str,
    reason: str,
    user_query: str,
    customer_id: str | None = None,
    context_summary: str = "",
    violations: list[str] | None = None,
    handoffs_file: Path = HANDOFFS_FILE,
) -> dict[str, Any]:
    """Tạo phiếu chuyển nhân viên thật (HO-xxxx) và lưu an toàn vào data/handoffs.json."""
    with file_lock(handoffs_file):
        records = _load_handoffs(handoffs_file)
        handoff_id = _next_handoff_id(records)
        rec = HandoffRecord(
            handoff_id=handoff_id,
            session_id=session_id,
            customer_id=customer_id,
            reason=reason.strip(),
            user_query=user_query.strip(),
            context_summary=context_summary.strip(),
            violations=list(violations or []),
            status="pending_human",
            created_at=datetime.now(timezone.utc).isoformat(timespec="seconds"),
        ).model_dump()
        records.append(rec)
        atomic_write_json(handoffs_file, records)
        return rec


def format_handoff_message(record: dict[str, Any]) -> str:
    """Thông điệp CSKH thân thiện khi chuyển yêu cầu cho nhân viên thật."""
    hid = record["handoff_id"]
    return (
        f"Mình đã chuyển yêu cầu của bạn đến nhân viên hỗ trợ SiroTech kèm mã tiếp nhận **{hid}** "
        f"(lý do: {record['reason']}). Nhân viên sẽ xem đầy đủ ngữ cảnh và liên hệ lại với bạn sớm nhất nhé!"
    )
