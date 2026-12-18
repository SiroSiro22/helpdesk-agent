"""Pydantic schemas cho Tính năng #1 (Intent Classification), Memory và Tickets."""

from __future__ import annotations

import re
from typing import Literal

from pydantic import BaseModel, Field, field_validator

IntentType = Literal[
    "order_lookup",
    "inventory_check",
    "warranty_return",
    "order_cancel_modify",
    "policy_question",
    "refund_request",
    "general_support",
]

TicketIssueType = Literal[
    "doi_tra",
    "bao_hanh",
    "huy_doi_don",
    "giao_cham",
    "khieu_nai",
]


def normalize_phone(value: str) -> str:
    """Chuẩn hoá SĐT Việt Nam giả lập về dạng 0xxxxxxxxx."""
    raw = str(value).strip()
    digits = re.sub(r"[\s.\-()]", "", raw)
    if digits.startswith("+84"):
        digits = "0" + digits[3:]
    elif digits.startswith("84") and len(digits) in (11, 12):
        digits = "0" + digits[2:]
    if not re.fullmatch(r"0\d{8,10}", digits):
        raise ValueError(f"Số điện thoại không hợp lệ: {value}")
    return digits


class IntentClassification(BaseModel):
    intent: IntentType = Field(
        ...,
        description=(
            "Nhóm ý định của khách hàng: order_lookup, inventory_check, warranty_return, "
            "order_cancel_modify, policy_question, refund_request, general_support."
        ),
    )
    order_id: str | None = Field(
        default=None,
        description="Mã đơn hàng (vd: DH-2026-001), null nếu không có.",
    )
    phone: str | None = Field(
        default=None,
        description="Số điện thoại khách hàng (vd: 0900000001), null nếu không có.",
    )
    product_query: str | None = Field(
        default=None,
        description="Tên sản phẩm hoặc SKU khách muốn hỏi (nếu có).",
    )
    confidence: float = Field(default=1.0, ge=0.0, le=1.0)

    @field_validator("order_id", mode="before")
    @classmethod
    def clean_order_id(cls, value: str | None) -> str | None:
        if value is None:
            return None
        cleaned = str(value).strip().upper()
        return cleaned or None

    @field_validator("phone", mode="before")
    @classmethod
    def clean_phone(cls, value: str | None) -> str | None:
        if value is None:
            return None
        raw = str(value).strip()
        if not raw:
            return None
        return normalize_phone(raw)

    @field_validator("product_query", mode="before")
    @classmethod
    def clean_product_query(cls, value: str | None) -> str | None:
        if value is None:
            return None
        cleaned = str(value).strip()
        return cleaned or None


class MemoryRecord(BaseModel):
    customer_id: str = Field(..., min_length=1)
    key: str = Field(..., min_length=1)
    value: str = Field(..., min_length=1)
    source: str = Field(..., min_length=1, description="ID phiên hoặc nguồn ghi nhận fact")
    date: str = Field(..., pattern=r"^\d{4}-\d{2}-\d{2}$", description="Ngày ghi YYYY-MM-DD")
    status: Literal["active", "superseded"] = "active"
    superseded_on: str | None = None


class TicketRecord(BaseModel):
    ticket_id: str
    order_id: str
    issue_type: TicketIssueType
    note: str
    phone: str | None = None
    idempotency_key: str
    status: Literal["open", "pending_approval", "resolved", "rejected"] = "open"
    created_at: str
