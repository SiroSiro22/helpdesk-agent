"""Tính năng #3: Persistent Customer Memory có vòng đời (source, date, active/superseded)."""

from __future__ import annotations

import json
from datetime import date
from pathlib import Path
from typing import Any

from src.config import MEMORY_FILE
from src.schemas import MemoryRecord
from src.storage import atomic_write_json, file_lock

DEFAULT_MEMORY_FILE = MEMORY_FILE

# Ánh xạ intent -> các key memory liên quan để lọc chọn lọc (tiết kiệm token)
INTENT_MEMORY_KEYS: dict[str, list[str] | None] = {
    "order_lookup": ["contact_preference", "shipping_address", "delivery_note"],
    "inventory_check": ["contact_preference", "budget", "os", "preferred_brand", "device_setup"],
    "warranty_return": ["contact_preference", "shipping_address", "past_issues", "device_setup"],
    "order_cancel_modify": ["contact_preference", "shipping_address", "delivery_note"],
    "policy_question": ["contact_preference"],
    "refund_request": ["contact_preference", "refund_method", "past_issues"],
    "general_support": None,  # Nạp toàn bộ fact active khi hỗ trợ chung
}


def relevant_keys_for_intent(intent: str | None) -> list[str] | None:
    """Trả danh sách key cần nạp theo intent (None = nạp tất cả fact active)."""
    if not intent:
        return None
    return INTENT_MEMORY_KEYS.get(intent, None)


def _atomic_write_json(path: Path, data: Any) -> None:
    atomic_write_json(path, data)


class CustomerMemoryStore:
    """Kho lưu trữ Persistent Memory cho khách hàng quay lại giữa nhiều phiên.

    - Mọi fact đều lưu rõ `source` (phiên/kênh) và `date` (YYYY-MM-DD).
    - Khi có fact mới trùng `key` của cùng `customer_id`, fact cũ được chuyển sang
      `status="superseded"` (không append mù quáng, không xoá lịch sử thay đổi).
    - Hỗ trợ quên có chủ đích (`durable=False`) với các trạng thái tạm thời.
    - Hỗ trợ nạp có chọn lọc (`relevant_keys`) theo Progressive Disclosure.
    """

    def __init__(self, path: Path | str = DEFAULT_MEMORY_FILE) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._records: list[dict[str, Any]] = self._load()

    def _load(self) -> list[dict[str, Any]]:
        if not self.path.exists():
            return []
        text = self.path.read_text(encoding="utf-8").strip()
        if not text:
            return []
        raw = json.loads(text)
        return [MemoryRecord.model_validate(item).model_dump() for item in raw]

    def _save(self) -> None:
        _atomic_write_json(self.path, self._records)

    @property
    def records(self) -> list[dict[str, Any]]:
        return list(self._records)

    def upsert_fact(
        self,
        customer_id: str,
        key: str,
        value: str,
        *,
        source: str,
        record_date: str | None = None,
        durable: bool = True,
    ) -> dict[str, Any] | None:
        """Ghi fact mới cho khách hàng; đánh dấu 'superseded' nếu xung đột fact cũ."""
        if not durable:
            return None

        cid = customer_id.strip().upper()
        k = key.strip().lower()
        v = value.strip()
        if not cid or not k or not v:
            raise ValueError("customer_id, key và value không được rỗng.")

        today = record_date or date.today().isoformat()
        with file_lock(self.path):
            # Nạp lại bản mới nhất từ đĩa trong vùng khóa để an toàn đa tiến trình
            self._records = self._load()
            for existing in self._records:
                if (
                    existing["customer_id"] == cid
                    and existing["key"] == k
                    and existing["status"] == "active"
                ):
                    if existing["value"] == v:
                        return dict(existing)
                    existing["status"] = "superseded"
                    existing["superseded_on"] = today

            new_record = MemoryRecord(
                customer_id=cid,
                key=k,
                value=v,
                source=source.strip(),
                date=today,
                status="active",
            ).model_dump()
            self._records.append(new_record)
            self._save()
            return dict(new_record)

    def recall(
        self,
        customer_id: str,
        *,
        relevant_keys: list[str] | None = None,
        include_superseded: bool = False,
    ) -> list[dict[str, Any]]:
        """Truy xuất có chọn lọc các fact của khách hàng."""
        cid = customer_id.strip().upper()
        key_filter = {k.strip().lower() for k in relevant_keys} if relevant_keys is not None else None
        out: list[dict[str, Any]] = []
        for rec in self._records:
            if rec["customer_id"] != cid:
                continue
            if not include_superseded and rec["status"] != "active":
                continue
            if key_filter is not None and rec["key"] not in key_filter:
                continue
            out.append(dict(rec))
        return out

    def format_for_context(
        self,
        customer_id: str,
        *,
        relevant_keys: list[str] | None = None,
    ) -> str:
        """Định dạng Memory gọn để chèn vào tin nhắn (chỉ nạp 1 lần khi chưa có/có thay đổi)."""
        facts = self.recall(customer_id, relevant_keys=relevant_keys)
        if not facts:
            return ""
        lines = [f"[Customer Memory — {customer_id.strip().upper()}]"]
        for f in facts:
            lines.append(f"- {f['key']}: {f['value']} (source={f['source']}, date={f['date']})")
        return "\n".join(lines)
