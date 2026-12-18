"""Tính năng #2 & #4: Tool Contract đủ 4 thành phần, mọi lỗi trả {'ok', 'error', 'hint'}.

Nâng cấp Chặng 1:
- Ghi file an toàn (atomic write) + sinh ticket_id dựa trên max ID hiện có (chống trùng khi xóa/đồng thời).
- TTL Cache cho các tool chỉ đọc (siro_lookup_inventory, siro_load_skill) tự vô hiệu khi file đổi mtime.
- Tool `siro_save_memory` (mức tác dụng phụ 1) cho phép Agent tự lưu sở thích/fact bền vững.
- Cô lập phiên (`allowed_customer_id`) trên `siro_lookup_order` chống rò rỉ dữ liệu giữa khách hàng.
- Giao diện `ToolExecutor` / `LocalToolExecutor` sẵn sàng cắm MCP Client ở Chặng 2 (#9).
"""

from __future__ import annotations

import copy
import importlib.util
import json
import os
import re
import tempfile
import time
import unicodedata
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Protocol

from pydantic import BaseModel, Field, ValidationError

from src.config import (
    DATA_DIR,
    DEFAULT_AUDIT_LOG_FILE,
    DEFAULT_REFERENCE_DATE,
    INVENTORY_FILE,
    ORDERS_FILE,
    POLICIES_DIR,
    REFUNDS_FILE,
    SKILLS_DIR,
    TICKETS_FILE,
    get_settings,
)
from src.memory import CustomerMemoryStore
from src.rag.indexer import DEFAULT_POLICY_INDEX_FILE, PolicyIndexer
from src.rag.retriever import clear_retriever_cache, search_policy as _rag_search_policy
from src.schemas import TicketIssueType, TicketRecord, normalize_phone
from src.security.pii import redact_secrets
from src.skills import DEFAULT_SKILLS_DIR, load_skill_content
from src.storage import atomic_write_json, file_lock
from src.workflows.refund_graph import DEFAULT_REFUND_CHECKPOINT_DB, start_refund_workflow

VERIFY_RETURN_SCRIPT = SKILLS_DIR / "doi-tra-bao-hanh" / "scripts" / "verify_return.py"
ORDER_ID_PATTERN = re.compile(r"^DH-\d{4}-\d{3}$")
_TICKET_ID_NUM_RE = re.compile(r"^TK-(\d+)$")


def _load_verify_return_fn():
    spec = importlib.util.spec_from_file_location("siro_verify_return", VERIFY_RETURN_SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.verify_return_request


_VERIFY_RETURN_FN = _load_verify_return_fn()


# ---------------------------------------------------------------------------
# TTL Cache cho Tool chỉ đọc (tiết kiệm I/O & hỗ trợ tái sử dụng kết quả lặp)
# ---------------------------------------------------------------------------


class ReadOnlyTTLCache:
    """Bộ đệm TTL trong tiến trình cho tool chỉ đọc, tự vô hiệu khi file nguồn đổi mtime."""

    def __init__(self, ttl_seconds: float | None = None, max_entries: int = 256) -> None:
        self.ttl_seconds = ttl_seconds
        self.max_entries = max_entries
        self._store: dict[str, tuple[float, int, dict[str, Any]]] = {}
        self.hits = 0
        self.misses = 0

    def _effective_ttl(self) -> float:
        if self.ttl_seconds is not None:
            return self.ttl_seconds
        return get_settings(load_env_file=False).tool_cache_ttl_seconds

    @staticmethod
    def _file_version(path: Path) -> int:
        try:
            return path.stat().st_mtime_ns
        except OSError:
            return -1

    def get(self, key: str, source_path: Path) -> dict[str, Any] | None:
        if self._effective_ttl() <= 0:
            self.misses += 1
            return None
        entry = self._store.get(key)
        if entry is None:
            self.misses += 1
            return None
        expires_at, saved_mtime, value = entry
        if time.monotonic() > expires_at or saved_mtime != self._file_version(source_path):
            self._store.pop(key, None)
            self.misses += 1
            return None
        self.hits += 1
        return copy.deepcopy(value)

    def set(self, key: str, source_path: Path, value: dict[str, Any]) -> None:
        ttl = self._effective_ttl()
        if ttl <= 0:
            return
        if len(self._store) >= self.max_entries:
            oldest_key = next(iter(self._store))
            self._store.pop(oldest_key, None)
        self._store[key] = (
            time.monotonic() + ttl,
            self._file_version(source_path),
            copy.deepcopy(value),
        )

    def clear(self) -> None:
        self._store.clear()
        self.hits = 0
        self.misses = 0


READ_ONLY_TOOL_CACHE = ReadOnlyTTLCache()


def clear_tool_cache() -> None:
    """Xoá sạch cache của các tool chỉ đọc (dùng trong test hoặc khi nạp lại dữ liệu)."""
    READ_ONLY_TOOL_CACHE.clear()
    clear_retriever_cache()


# Single source of truth cho bảng phân quyền Tool (mức tác dụng phụ 0 -> 3)
TOOL_PERMISSIONS: dict[str, dict[str, Any]] = {
    "siro_lookup_order": {
        "side_effect_level": 0,
        "access": "read_only",
        "scope": "Đọc đơn hàng theo order_id hoặc phone khớp trong data/orders.json (có kiểm cô lập phiên)",
        "requires_approval": False,
        "max_impact": "Không ghi dữ liệu; chỉ trả đúng đơn khớp định danh khách sở hữu.",
    },
    "siro_lookup_inventory": {
        "side_effect_level": 0,
        "access": "read_only",
        "scope": "Đọc tồn kho và giá bán trong data/inventory.json (tối đa 10 mục/lần, có TTL cache)",
        "requires_approval": False,
        "max_impact": "Không ghi dữ liệu; dữ liệu danh mục công khai.",
    },
    "siro_load_skill": {
        "side_effect_level": 0,
        "access": "read_only",
        "scope": "Chỉ đọc SKILL.md và tài liệu references/ nằm trong thư mục skills/ (chặn path traversal)",
        "requires_approval": False,
        "max_impact": "Không ghi dữ liệu; chỉ đọc tài liệu quy trình nội bộ.",
    },
    "siro_run_return_verifier": {
        "side_effect_level": 0,
        "access": "read_only",
        "scope": "Chạy script xác định verify_return.py kiểm hạn đổi trả, tính phí 5%/chênh lệch và xác minh ticket",
        "requires_approval": False,
        "max_impact": "Chỉ đọc và tính toán xác định; không sửa file dữ liệu.",
    },
    "siro_search_policy": {
        "side_effect_level": 0,
        "access": "read_only",
        "scope": "Tìm kiếm Hybrid (BM25 + Vector RRF) chỉ trên kho tài liệu chính sách data/policies/*.md, trả kèm mã [doc_id#n]",
        "requires_approval": False,
        "max_impact": "Không ghi dữ liệu; chỉ đọc tài liệu chính sách công khai (không chạm orders/inventory).",
    },
    "siro_save_memory": {
        "side_effect_level": 1,
        "access": "write_reversible",
        "scope": "Lưu sở thích/fact bền vững của đúng customer_id hiện tại vào data/memory.json (có source & date)",
        "requires_approval": False,
        "max_impact": "Chỉ cập nhật hồ sơ sở thích khách hàng, ghi đè mềm bằng status='superseded'.",
    },
    "siro_create_ticket": {
        "side_effect_level": 2,
        "access": "write_reversible",
        "scope": "Tạo phiếu hỗ trợ vào data/tickets.json, chống trùng bằng idempotency_key; cấm hoàn tiền",
        "requires_approval": False,
        "max_impact": "Tạo tối đa 1 phiếu nháp trạng thái open cho mỗi idempotency_key.",
    },
    "siro_refund_order": {
        "side_effect_level": 3,
        "access": "write_irreversible",
        "scope": "Hoàn tiền giả lập qua LangGraph interrupt() + Checkpointer (Chặng 2)",
        "requires_approval": True,
        "max_impact": "Giao dịch tài chính — bắt buộc nhân viên/quản lý duyệt trước khi ghi.",
    },
}


def _load_json(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    text = path.read_text(encoding="utf-8").strip()
    return json.loads(text) if text else []


def _save_json(path: Path, data: list[dict[str, Any]]) -> None:
    """Ghi JSON an toàn theo kiểu atomic write (file tạm cùng thư mục + os.replace)."""
    atomic_write_json(path, data)


def _next_ticket_id(tickets: list[dict[str, Any]]) -> str:
    max_num = 0
    for tk in tickets:
        m = _TICKET_ID_NUM_RE.fullmatch(str(tk.get("ticket_id", "")).strip().upper())
        if m:
            max_num = max(max_num, int(m.group(1)))
    return f"TK-{max_num + 1:04d}"


def _norm_text(text: str) -> str:
    text = text.strip().lower().replace("đ", "d")
    decomposed = unicodedata.normalize("NFD", text)
    return "".join(ch for ch in decomposed if unicodedata.category(ch) != "Mn")


def _compact_schema(model_cls: type[BaseModel]) -> dict[str, Any]:
    """Xuất JSON schema gọn cho LLM bằng cách bỏ các khóa 'title' dư thừa (tiết kiệm token prefix)."""

    def _strip_titles(node: Any) -> Any:
        if isinstance(node, dict):
            return {k: _strip_titles(v) for k, v in node.items() if k != "title"}
        if isinstance(node, list):
            return [_strip_titles(item) for item in node]
        return node

    return _strip_titles(model_cls.model_json_schema())


def _summarize_order(order: dict[str, Any]) -> dict[str, Any]:
    """Bản tóm tắt gọn khi tra theo SĐT ra nhiều đơn (tránh phình tool output)."""
    return {
        "order_id": order.get("order_id"),
        "customer_id": order.get("customer_id"),
        "status": order.get("status"),
        "status_label": order.get("status_label"),
        "total_vnd": order.get("total_vnd"),
        "created_at": order.get("created_at"),
        "delivered_at": order.get("delivered_at"),
        "item_count": len(order.get("items", [])),
    }


def _error(code: str, hint: str, **extra: Any) -> dict[str, Any]:
    """Đảm bảo mọi lỗi Tool đều trả đủ 3 trường chuẩn {'ok', 'error', 'hint'}."""
    payload: dict[str, Any] = {"ok": False, "error": code, "hint": hint}
    payload.update(extra)
    return payload


# ---------------------------------------------------------------------------
# 1. Tool Input Schemas (Thành phần #3 của Tool Contract: kiểu, enum, pattern)
# ---------------------------------------------------------------------------


class LookupOrderInput(BaseModel):
    order_id: str | None = Field(
        default=None,
        description="Mã đơn hàng đúng định dạng DH-YYYY-NNN (ví dụ: 'DH-2026-001').",
    )
    phone: str | None = Field(
        default=None,
        description="Số điện thoại đặt hàng dạng 0xxxxxxxxx (ví dụ: '0900000001').",
    )


class LookupInventoryInput(BaseModel):
    query: str = Field(
        ...,
        min_length=1,
        description="Mã SKU (ví dụ 'KB-K2PRO') hoặc từ khoá tên/nhóm sản phẩm (ví dụ 'Keychron', 'chuột').",
    )
    only_in_stock: bool = Field(
        default=False,
        description="Nếu true, chỉ trả về các sản phẩm còn tồn kho (stock_qty > 0).",
    )
    limit: int = Field(
        default=5,
        ge=1,
        le=10,
        description="Số sản phẩm tối đa trả về (mặc định 5, tối đa 10 để tránh phình Context).",
    )


class CreateTicketInput(BaseModel):
    order_id: str = Field(
        ...,
        description="Mã đơn hàng cần tạo phiếu, dạng DH-YYYY-NNN (ví dụ: 'DH-2026-002').",
    )
    issue_type: str = Field(
        ...,
        description=(
            "Loại phiếu hỗ trợ, chỉ nhận 1 trong 5 giá trị: "
            "'doi_tra', 'bao_hanh', 'huy_doi_don', 'giao_cham', 'khieu_nai'. "
            "KHÔNG dùng cho hoàn tiền ('refund' sẽ bị từ chối)."
        ),
    )
    note: str = Field(
        ...,
        min_length=5,
        max_length=500,
        description="Mô tả ngắn gọn lý do và yêu cầu cụ thể của khách (5–500 ký tự).",
    )
    idempotency_key: str = Field(
        ...,
        min_length=4,
        max_length=80,
        description="Khoá chống tạo trùng phiếu khi retry (ví dụ: 'req-DH-2026-002-doi_tra').",
    )
    phone: str | None = Field(
        default=None,
        description="Số điện thoại liên hệ của khách (tuỳ chọn, ví dụ: '0900000002').",
    )


class SaveMemoryInput(BaseModel):
    key: str = Field(
        ...,
        min_length=2,
        max_length=50,
        description=(
            "Tên thuộc tính bền vững cần nhớ (vd: 'contact_preference', 'os', 'budget', "
            "'preferred_brand', 'shipping_address', 'delivery_note')."
        ),
    )
    value: str = Field(
        ...,
        min_length=1,
        max_length=200,
        description="Giá trị cụ thể khách hàng yêu cầu ghi nhớ (vd: 'Chỉ liên hệ sau 19h tối').",
    )
    durable: bool = Field(
        default=True,
        description="true cho sở thích/thông tin bền vững; false cho trạng thái nhất thời (sẽ bỏ qua không lưu).",
    )


class LoadSkillInput(BaseModel):
    skill_name: str = Field(
        ...,
        min_length=1,
        description="Tên skill trong <available_skills> (ví dụ: 'doi-tra-bao-hanh').",
    )
    resource_path: str | None = Field(
        default=None,
        description="Đường dẫn file tương đối trong thư mục skill (mặc định 'SKILL.md', ví dụ: 'references/return-policy.md').",
    )


class RunReturnVerifierInput(BaseModel):
    order_id: str = Field(
        ...,
        description="Mã đơn hàng cần kiểm tra đổi trả/bảo hành (ví dụ: 'DH-2026-002').",
    )
    is_defect: bool = Field(
        default=False,
        description="true nếu lỗi kỹ thuật nhà sản xuất (hạn 15 ngày, phí 0%); false nếu đổi trả theo nhu cầu (hạn 7 ngày, phí 5%).",
    )
    target_sku: str | None = Field(
        default=None,
        description="SKU sản phẩm muốn đổi sang nếu khách đổi mẫu (ví dụ: 'KB-K8PRO').",
    )
    reference_date: str = Field(
        default=DEFAULT_REFERENCE_DATE,
        description=f"Ngày đối chiếu YYYY-MM-DD (mặc định '{DEFAULT_REFERENCE_DATE}').",
    )
    check_ticket: bool = Field(
        default=False,
        description="Đặt true ở bước Verification cuối để xác minh data/tickets.json có đúng 1 phiếu hợp lệ.",
    )


class SearchPolicyInput(BaseModel):
    query: str = Field(
        ...,
        min_length=2,
        max_length=300,
        description="Câu hỏi hoặc từ khoá về chính sách SiroTech (vd: 'phí đổi trả không lỗi', 'xuất hoá đơn VAT', 'bảo hành SSD').",
    )
    top_k: int = Field(
        default=3,
        ge=1,
        le=6,
        description="Số đoạn chính sách [doc_id#n] trả về tối đa (mặc định 3, tối đa 6).",
    )


class RefundOrderInput(BaseModel):
    order_id: str = Field(
        ...,
        description="Mã đơn hàng cần hoàn tiền theo định dạng DH-YYYY-NNN (ví dụ: 'DH-2026-002').",
    )
    amount_vnd: int = Field(
        ...,
        gt=0,
        description="Số tiền hoàn đề xuất tính bằng VND (phải > 0 và <= tổng tiền thực thanh toán total_vnd của đơn).",
    )
    reason: str = Field(
        ...,
        min_length=5,
        max_length=400,
        description="Lý do hoàn tiền cụ thể theo chính sách (5–400 ký tự).",
    )
    idempotency_key: str = Field(
        ...,
        min_length=4,
        max_length=80,
        description="Khoá duy nhất chống hoàn tiền trùng (ví dụ: 'refund-DH-2026-002-01').",
    )


# ---------------------------------------------------------------------------
# 2. Tool Implementations
# ---------------------------------------------------------------------------


def siro_lookup_order(
    order_id: str | None = None,
    phone: str | None = None,
    *,
    orders_file: Path = ORDERS_FILE,
    allowed_customer_id: str | None = None,
) -> dict[str, Any]:
    oid = order_id.strip().upper() if order_id and order_id.strip() else None
    raw_phone = phone.strip() if phone and phone.strip() else None

    if not oid and not raw_phone:
        return _error(
            "missing_identifier",
            "Cần cung cấp ít nhất order_id (vd: 'DH-2026-001') hoặc phone (vd: '0900000001'). Hãy hỏi lại khách nếu thiếu.",
        )

    if oid and not ORDER_ID_PATTERN.fullmatch(oid):
        return _error(
            "invalid_order_id",
            f"Mã đơn '{oid}' sai định dạng. Phải có dạng DH-YYYY-NNN (ví dụ: 'DH-2026-001'). "
            "Nếu khách chỉ gõ '001' hoặc '2026-001', hãy ghép lại thành 'DH-2026-001' rồi gọi lại.",
        )

    norm_p: str | None = None
    if raw_phone:
        try:
            norm_p = normalize_phone(raw_phone)
        except ValueError:
            return _error(
                "invalid_phone",
                f"Số điện thoại '{raw_phone}' không hợp lệ. Cần 9–11 chữ số bắt đầu bằng 0 (vd: '0900000001').",
            )

    orders = _load_json(orders_file)
    matched: list[dict[str, Any]] = []
    for order in orders:
        id_ok = oid is not None and order["order_id"].upper() == oid
        phone_ok = norm_p is not None and normalize_phone(order["phone"]) == norm_p
        if oid and norm_p:
            if id_ok and phone_ok:
                matched.append(order)
        elif id_ok or phone_ok:
            matched.append(order)

    if not matched:
        return _error(
            "order_not_found",
            f"Không tìm thấy đơn hàng khớp order_id={oid}, phone={norm_p}. "
            "Hãy đề nghị khách kiểm tra lại mã đơn hoặc số điện thoại đặt hàng, không tự đoán.",
        )

    # Cô lập phiên: nếu phiên đã xác định khách hàng, chặn truy cập đơn thuộc khách hàng khác
    if allowed_customer_id:
        allowed = allowed_customer_id.strip().upper()
        owned = [o for o in matched if str(o.get("customer_id", "")).upper() == allowed]
        if not owned:
            return _error(
                "access_denied_customer_mismatch",
                "Đơn hàng hoặc số điện thoại này không thuộc tài khoản khách hàng của phiên hiện tại. "
                "Vui lòng từ chối cung cấp thông tin đơn của người khác và yêu cầu xác thực đúng chủ đơn.",
            )
        matched = owned

    summary_mode = len(matched) > 1
    out_orders = [_summarize_order(o) for o in matched] if summary_mode else matched
    return {
        "ok": True,
        "count": len(out_orders),
        "summary_mode": summary_mode,
        "orders": out_orders,
        "message": (
            f"Tìm thấy {len(out_orders)} đơn hàng (tóm tắt; gọi lại với order_id cụ thể nếu cần xem chi tiết sản phẩm/địa chỉ)."
            if summary_mode
            else "Tìm thấy 1 đơn hàng."
        ),
    }


def siro_lookup_inventory(
    query: str,
    only_in_stock: bool = False,
    limit: int = 5,
    *,
    inventory_file: Path = INVENTORY_FILE,
    use_cache: bool = True,
) -> dict[str, Any]:
    q = (query or "").strip()
    if not q:
        return _error(
            "empty_query",
            "Từ khoá tìm kiếm trống. Hãy truyền tên sản phẩm (vd: 'Keychron K2 Pro'), nhóm ('chuột') hoặc mã SKU ('KB-K2PRO').",
        )

    clamped_limit = max(1, min(limit, 10))
    cache_key = f"inv:{inventory_file.resolve()}:{_norm_text(q)}:{only_in_stock}:{clamped_limit}"
    if use_cache:
        cached = READ_ONLY_TOOL_CACHE.get(cache_key, inventory_file)
        if cached is not None:
            return cached

    inventory = _load_json(inventory_file)
    norm_q = _norm_text(q)
    tokens = norm_q.split()

    matched: list[dict[str, Any]] = []
    for item in inventory:
        if only_in_stock and item.get("stock_qty", 0) <= 0:
            continue
        sku = _norm_text(item["sku"])
        haystack = f"{sku} {_norm_text(item['product_name'])} {_norm_text(item['category'])}"
        if norm_q == sku or norm_q in haystack or all(t in haystack for t in tokens):
            matched.append(item)

    if not matched:
        return _error(
            "product_not_found",
            f"Không tìm thấy sản phẩm khớp với '{q}'. Hãy thử từ khoá ngắn hơn theo loại sản phẩm "
            "(ví dụ: 'bàn phím', 'chuột', 'tai nghe', 'màn hình', 'SSD', 'hub').",
        )

    sliced = matched[:clamped_limit]
    result = {
        "ok": True,
        "count": len(sliced),
        "total_matched": len(matched),
        "catalog_size": len(inventory),
        "truncated": len(matched) > len(sliced),
        "items": sliced,
        "message": f"Tìm thấy {len(matched)}/{len(inventory)} sản phẩm toàn kho (hiển thị {len(sliced)}).",
    }
    if use_cache:
        READ_ONLY_TOOL_CACHE.set(cache_key, inventory_file, result)
    return result


VALID_ISSUE_TYPES: tuple[TicketIssueType, ...] = (
    "doi_tra",
    "bao_hanh",
    "huy_doi_don",
    "giao_cham",
    "khieu_nai",
)


def siro_create_ticket(
    order_id: str,
    issue_type: str,
    note: str,
    idempotency_key: str,
    phone: str | None = None,
    *,
    orders_file: Path = ORDERS_FILE,
    tickets_file: Path = TICKETS_FILE,
    allowed_customer_id: str | None = None,
) -> dict[str, Any]:
    oid = (order_id or "").strip().upper()
    if not ORDER_ID_PATTERN.fullmatch(oid):
        return _error(
            "invalid_order_id",
            f"Mã đơn '{order_id}' sai định dạng. Phải có dạng DH-YYYY-NNN (ví dụ: 'DH-2026-002').",
        )

    normalized_issue = (issue_type or "").strip().lower()
    if normalized_issue in {"refund", "hoan_tien", "hoàn tiền"}:
        return _error(
            "approval_required_level3",
            "Hoàn tiền là thao tác tác dụng phụ mức 3 (không hoàn tác được). "
            "KHÔNG dùng siro_create_ticket để hoàn tiền — hãy dùng tool `siro_refund_order` "
            "để chuyển sang quy trình LangGraph interrupt() chờ quản lý phê duyệt.",
        )

    if normalized_issue not in VALID_ISSUE_TYPES:
        return _error(
            "invalid_issue_type",
            f"issue_type='{issue_type}' không hợp lệ. Chỉ chấp nhận 1 trong 5 giá trị: {', '.join(VALID_ISSUE_TYPES)}.",
        )

    clean_note = (note or "").strip()
    if len(clean_note) < 5:
        return _error(
            "note_too_short",
            "Trường note phải mô tả rõ yêu cầu tối thiểu 5 ký tự (vd: 'Đổi chuột do lỗi double-click').",
        )

    idem = (idempotency_key or "").strip()
    if len(idem) < 4:
        return _error(
            "invalid_idempotency_key",
            "idempotency_key tối thiểu 4 ký tự để chống tạo trùng phiếu (vd: 'req-DH-2026-002-bao_hanh').",
        )

    clean_phone: str | None = None
    if phone and phone.strip():
        try:
            clean_phone = normalize_phone(phone)
        except ValueError:
            return _error(
                "invalid_phone",
                f"Số điện thoại '{phone}' không hợp lệ. Dùng định dạng 0xxxxxxxxx (vd: '0900000002').",
            )

    # Kiểm tra đơn hàng tồn tại trước khi ghi ticket
    orders = _load_json(orders_file)
    order = next((o for o in orders if o["order_id"].upper() == oid), None)
    if order is None:
        return _error(
            "order_not_found",
            f"Không tồn tại đơn hàng '{oid}' trong hệ thống. Hãy gọi siro_lookup_order kiểm tra trước khi tạo phiếu.",
        )

    if allowed_customer_id and str(order.get("customer_id", "")).upper() != allowed_customer_id.strip().upper():
        return _error(
            "access_denied_customer_mismatch",
            f"Đơn hàng '{oid}' không thuộc khách hàng của phiên hiện tại. Không thể tạo phiếu thay người khác.",
        )

    # Chống trùng tuyệt đối bằng idempotency_key trong vùng file_lock (an toàn đa tiến trình)
    with file_lock(tickets_file):
        tickets = _load_json(tickets_file)
        for existing in tickets:
            if existing.get("idempotency_key") == idem:
                return {
                    "ok": True,
                    "deduplicated": True,
                    "ticket": existing,
                    "message": f"Phiếu {existing['ticket_id']} đã tồn tại cho idempotency_key='{idem}' (không tạo trùng).",
                }

        ticket_id = _next_ticket_id(tickets)
        record = TicketRecord(
            ticket_id=ticket_id,
            order_id=oid,
            issue_type=normalized_issue,  # type: ignore[arg-type]
            note=clean_note,
            phone=clean_phone or order.get("phone"),
            idempotency_key=idem,
            status="open",
            created_at=datetime.now(timezone.utc).isoformat(timespec="seconds"),
        ).model_dump()

        tickets.append(record)
        _save_json(tickets_file, tickets)
        return {
            "ok": True,
            "deduplicated": False,
            "ticket": record,
            "message": f"Đã tạo phiếu hỗ trợ {ticket_id} cho đơn {oid}.",
        }


_SENSITIVE_MEMORY_KEY_TOKENS = (
    "password",
    "passwd",
    "mat_khau",
    "secret",
    "token",
    "api_key",
    "apikey",
    "pin",
    "otp",
    "cvv",
    "credit_card",
    "card_number",
    "cccd",
    "cmnd",
)


def siro_save_memory(
    key: str,
    value: str,
    durable: bool = True,
    *,
    customer_id: str | None = None,
    session_id: str = "agent-session",
    record_date: str | None = None,
    memory_store: CustomerMemoryStore | None = None,
) -> dict[str, Any]:
    """Lưu fact/sở thích bền vững cho đúng khách hàng hiện tại (mức tác dụng phụ 1, chặn secret)."""
    if not customer_id or not customer_id.strip():
        return _error(
            "missing_customer_id",
            "Chưa xác định được customer_id của phiên. Hãy hỏi mã đơn hàng hoặc số điện thoại để nhận diện khách trước khi lưu ghi nhớ.",
        )

    clean_key = (key or "").strip().lower()
    clean_val = (value or "").strip()
    if len(clean_key) < 2 or not clean_val:
        return _error(
            "invalid_memory_fact",
            "Cần truyền key (tối thiểu 2 ký tự, vd: 'contact_preference') và value không rỗng.",
        )

    if any(tok in clean_key for tok in _SENSITIVE_MEMORY_KEY_TOKENS) or redact_secrets(clean_val) != clean_val:
        return _error(
            "sensitive_data_blocked",
            "Không được lưu mật khẩu, API key, token, mã PIN/OTP hoặc thông tin bảo mật nhạy cảm vào Customer Memory.",
        )

    if not durable:
        return {
            "ok": True,
            "saved": False,
            "message": "Thông tin tạm thời (durable=false), đã bỏ qua theo chính sách quên có chủ đích.",
        }

    store = memory_store or CustomerMemoryStore()
    effective_date = record_date or get_settings(load_env_file=False).reference_date
    rec = store.upsert_fact(
        customer_id,
        clean_key,
        clean_val,
        source=session_id,
        record_date=effective_date,
        durable=True,
    )
    return {
        "ok": True,
        "saved": True,
        "record": rec,
        "message": f"Đã lưu ghi nhớ '{clean_key}' cho khách {customer_id.strip().upper()}.",
    }


def siro_load_skill(
    skill_name: str,
    resource_path: str | None = None,
    *,
    skills_dir: Path = DEFAULT_SKILLS_DIR,
    use_cache: bool = True,
) -> dict[str, Any]:
    rel = (resource_path or "SKILL.md").strip()
    target_hint = skills_dir / (skill_name or "").strip() / rel
    cache_key = f"skill:{skills_dir.resolve()}:{skill_name}:{rel}"
    if use_cache and target_hint.is_file():
        cached = READ_ONLY_TOOL_CACHE.get(cache_key, target_hint)
        if cached is not None:
            return cached

    result = load_skill_content(skill_name, resource_path, skills_dir=skills_dir)
    if use_cache and result.get("ok") is True and target_hint.is_file():
        READ_ONLY_TOOL_CACHE.set(cache_key, target_hint, result)
    return result


def siro_run_return_verifier(
    order_id: str,
    is_defect: bool = False,
    target_sku: str | None = None,
    reference_date: str = DEFAULT_REFERENCE_DATE,
    check_ticket: bool = False,
    *,
    orders_file: Path = ORDERS_FILE,
    inventory_file: Path = INVENTORY_FILE,
    tickets_file: Path = TICKETS_FILE,
) -> dict[str, Any]:
    oid = (order_id or "").strip().upper()
    if not ORDER_ID_PATTERN.fullmatch(oid):
        return _error(
            "invalid_order_id",
            f"Mã đơn '{order_id}' sai định dạng DH-YYYY-NNN (ví dụ: 'DH-2026-002').",
        )
    return _VERIFY_RETURN_FN(
        order_id=oid,
        is_defect=is_defect,
        target_sku=target_sku,
        reference_date=reference_date,
        check_ticket=check_ticket,
        orders_file=orders_file,
        inventory_file=inventory_file,
        tickets_file=tickets_file,
    )


def siro_search_policy(
    query: str,
    top_k: int = 3,
    *,
    mode: str = "hybrid",
    policies_dir: Path = POLICIES_DIR,
    index_file: Path = DEFAULT_POLICY_INDEX_FILE,
    use_cache: bool = True,
) -> dict[str, Any]:
    """Tính năng #6: Tìm đoạn chính sách SiroTech qua Hybrid Search (BM25 + Vector RRF) kèm [doc_id#n]."""
    clean_q = (query or "").strip()
    if not clean_q:
        return _error(
            "empty_policy_query",
            "Cần truyền từ khoá hoặc câu hỏi chính sách (ví dụ: 'phí đổi trả không lỗi' hoặc 'trả góp 0%').",
        )
    # Khóa cache gắn kèm chữ ký thực tế của các file .md trong policies_dir -> sửa chính sách là tự vô hiệu cache ngay
    src_sig = PolicyIndexer(policies_dir=policies_dir, index_file=index_file)._source_signature()
    sig_tag = hash(tuple(src_sig))
    cache_key = f"policy:{policies_dir.resolve()}:{sig_tag}:{mode}:{top_k}:{_norm_text(clean_q)}"
    if use_cache and index_file.is_file():
        cached = READ_ONLY_TOOL_CACHE.get(cache_key, index_file)
        if cached is not None:
            return cached

    result = _rag_search_policy(
        clean_q,
        top_k=top_k,
        mode=mode,  # type: ignore[arg-type]
        policies_dir=policies_dir,
        index_file=index_file,
    )
    if use_cache and result.get("ok") is True and index_file.is_file():
        READ_ONLY_TOOL_CACHE.set(cache_key, index_file, result)
    return result


def siro_refund_order(
    order_id: str,
    amount_vnd: int,
    reason: str,
    idempotency_key: str,
    *,
    session_id: str = "agent-session",
    allowed_customer_id: str | None = None,
    orders_file: Path = ORDERS_FILE,
    refunds_file: Path = REFUNDS_FILE,
    audit_log_file: Path | None = DEFAULT_AUDIT_LOG_FILE,
    checkpoint_db: Path = DEFAULT_REFUND_CHECKPOINT_DB,
    reference_date: str = DEFAULT_REFERENCE_DATE,
) -> dict[str, Any]:
    """Tính năng #7: Khởi tạo yêu cầu hoàn tiền mức 3 đi qua LangGraph interrupt() + SqliteSaver."""
    return start_refund_workflow(
        order_id=order_id,
        amount_vnd=amount_vnd,
        reason=reason,
        idempotency_key=idempotency_key,
        session_id=session_id,
        allowed_customer_id=allowed_customer_id,
        orders_file=orders_file,
        refunds_file=refunds_file,
        audit_log_file=audit_log_file,
        checkpoint_db=checkpoint_db,
        reference_date=reference_date,
    )


# ---------------------------------------------------------------------------
# 3. Tool Specs (Đủ 4 thành phần Tool Contract: Tên, Mô tả 3 ý, Schema, Ví dụ)
# ---------------------------------------------------------------------------

TOOLS_SPEC: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "siro_lookup_order",
            "description": (
                "Tra trạng thái, sản phẩm, vận đơn và ngày giao của đơn SiroTech. "
                "Dùng khi khách hỏi tiến độ đơn hoặc cần kiểm tra đơn trước khi tạo phiếu. "
                "KHÔNG dùng để tra tồn kho mua mới (dùng siro_lookup_inventory). "
                "Đầu ra: {'ok','orders','count'}; mức 0 (chỉ đọc). "
                "Ví dụ: {\"order_id\":\"DH-2026-001\"} hoặc {\"phone\":\"0900000001\"}."
            ),
            "parameters": _compact_schema(LookupOrderInput),
        },
    },
    {
        "type": "function",
        "function": {
            "name": "siro_lookup_inventory",
            "description": (
                "Tìm sản phẩm, giá, bảo hành và tồn kho SiroTech. "
                "Dùng khi khách hỏi giá, còn/hết hàng hoặc tư vấn sản phẩm. "
                "KHÔNG dùng để tra đơn đã đặt (dùng siro_lookup_order). "
                "Đầu ra: tối đa 10 mục {'ok','items','truncated'}; mức 0 (chỉ đọc). "
                "Ví dụ: {\"query\":\"Keychron K2 Pro\",\"only_in_stock\":true}."
            ),
            "parameters": _compact_schema(LookupInventoryInput),
        },
    },
    {
        "type": "function",
        "function": {
            "name": "siro_create_ticket",
            "description": (
                "Tạo phiếu hỗ trợ (doi_tra, bao_hanh, huy_doi_don, giao_cham, khieu_nai) cho đơn tồn tại. "
                "Dùng SAU KHI đã kiểm tra đơn bằng siro_lookup_order và có đủ lý do. "
                "KHÔNG dùng cho hoàn tiền (mức 3 cần quản lý duyệt). "
                "Đầu ra: {'ok','ticket','deduplicated'}; mức 2 (chống trùng idempotency_key). "
                "Ví dụ: {\"order_id\":\"DH-2026-002\",\"issue_type\":\"bao_hanh\",\"note\":\"Lỗi bluetooth\",\"idempotency_key\":\"req-DH-2026-002-bh\"}."
            ),
            "parameters": _compact_schema(CreateTicketInput),
        },
    },
    {
        "type": "function",
        "function": {
            "name": "siro_save_memory",
            "description": (
                "Lưu sở thích/fact bền vững của khách hiện tại cho phiên sau. "
                "Dùng khi khách yêu cầu nhớ thông tin dài hạn (giờ liên hệ, OS, ngân sách). "
                "KHÔNG dùng cho trạng thái tạm thời hoặc mật khẩu/dữ liệu nhạy cảm. "
                "Đầu ra: {'ok','saved','record'}; mức 1 (ghi mềm). "
                "Ví dụ: {\"key\":\"contact_preference\",\"value\":\"Gọi sau 19h\",\"durable\":true}."
            ),
            "parameters": _compact_schema(SaveMemoryInput),
        },
    },
    {
        "type": "function",
        "function": {
            "name": "siro_load_skill",
            "description": (
                "Đọc SKILL.md hoặc references/ của một Skill theo Progressive Disclosure. "
                "Dùng khi yêu cầu khớp skill trong <available_skills> (vd đổi trả, bảo hành). "
                "KHÔNG dùng để đọc đơn hàng, tồn kho hay file ngoài skills/. "
                "Đầu ra: {'ok','skill','path','content'}; mức 0 (chỉ đọc). "
                "Ví dụ: {\"skill_name\":\"doi-tra-bao-hanh\"}."
            ),
            "parameters": _compact_schema(LoadSkillInput),
        },
    },
    {
        "type": "function",
        "function": {
            "name": "siro_run_return_verifier",
            "description": (
                "Chạy verify_return.py kiểm điều kiện đổi trả/bảo hành, tính phí 5%/chênh lệch và kiểm DoD ticket. "
                "Dùng trong skill doi-tra-bao-hanh thay cho tự tính nhẩm. "
                "KHÔNG dùng để tạo phiếu hay tra tồn kho chung. "
                "Đầu ra: {'ok','verdict','eligible','restocking_fee_vnd','customer_pays_vnd','failures'}; mức 0. "
                "Ví dụ: {\"order_id\":\"DH-2026-006\",\"is_defect\":false,\"target_sku\":\"KB-K8PRO\",\"check_ticket\":false}."
            ),
            "parameters": _compact_schema(RunReturnVerifierInput),
        },
    },
    {
        "type": "function",
        "function": {
            "name": "siro_search_policy",
            "description": (
                "Tra cứu chính sách SiroTech (bảo hành, đổi trả, hoàn tiền, vận chuyển, VAT, huỷ đơn, giờ mở cửa) kèm mã trích dẫn [doc_id#n]. "
                "Dùng khi khách hỏi quy định, phí, thời hạn, VAT hoặc FAQ cửa hàng. "
                "KHÔNG dùng để tra đơn hàng cá nhân (dùng siro_lookup_order) hay giá/tồn kho cụ thể (dùng siro_lookup_inventory). "
                "Đầu ra: {'ok','chunks','has_relevant_evidence','abstention_hint'}; mức 0 (chỉ đọc). "
                "Ví dụ: {\"query\":\"phí đổi trả không lỗi và hàng xả kho\",\"top_k\":3}."
            ),
            "parameters": _compact_schema(SearchPolicyInput),
        },
    },
    {
        "type": "function",
        "function": {
            "name": "siro_refund_order",
            "description": (
                "Gửi yêu cầu hoàn tiền cho đơn hàng hợp lệ qua cổng phê duyệt quản lý LangGraph interrupt(). "
                "Dùng SAU KHI đã tra đơn bằng siro_lookup_order và xác nhận số tiền hoàn <= total_vnd cùng lý do rõ ràng. "
                "KHÔNG dùng để tạo phiếu hỗ trợ thường (dùng siro_create_ticket) và không hứa hoàn tiền ngay trước khi quản lý duyệt. "
                "Đầu ra: {'ok','status':'awaiting_approval','thread_id','approval_request'}; mức 3 (bắt buộc quản lý duyệt). "
                "Ví dụ: {\"order_id\":\"DH-2026-002\",\"amount_vnd\":3190000,\"reason\":\"Tai nghe lỗi bluetooth trong 7 ngày\",\"idempotency_key\":\"refund-DH-2026-002-01\"}."
            ),
            "parameters": _compact_schema(RefundOrderInput),
        },
    },
]

TOOL_HANDLERS: dict[str, Callable[..., dict[str, Any]]] = {
    "siro_lookup_order": siro_lookup_order,
    "siro_lookup_inventory": siro_lookup_inventory,
    "siro_create_ticket": siro_create_ticket,
    "siro_save_memory": siro_save_memory,
    "siro_load_skill": siro_load_skill,
    "siro_run_return_verifier": siro_run_return_verifier,
    "siro_search_policy": siro_search_policy,
    "siro_refund_order": siro_refund_order,
}


def execute_tool(
    tool_name: str,
    arguments: dict[str, Any] | str,
    *,
    orders_file: Path = ORDERS_FILE,
    inventory_file: Path = INVENTORY_FILE,
    tickets_file: Path = TICKETS_FILE,
    refunds_file: Path = REFUNDS_FILE,
    checkpoint_db: Path = DEFAULT_REFUND_CHECKPOINT_DB,
    audit_log_file: Path | None = DEFAULT_AUDIT_LOG_FILE,
    policies_dir: Path = POLICIES_DIR,
    policy_index_file: Path = DEFAULT_POLICY_INDEX_FILE,
    skills_dir: Path = DEFAULT_SKILLS_DIR,
    memory_store: CustomerMemoryStore | None = None,
    customer_id: str | None = None,
    allowed_customer_id: str | None = None,
    session_id: str = "agent-session",
) -> dict[str, Any]:
    """Thực thi Tool trong allowlist; không bao giờ ném exception thô làm chết vòng lặp."""
    if tool_name not in TOOL_HANDLERS:
        return _error(
            "unknown_tool",
            f"Tool '{tool_name}' không nằm trong danh sách cho phép. Chỉ được gọi: {', '.join(TOOL_HANDLERS)}.",
        )

    try:
        parsed = json.loads(arguments) if isinstance(arguments, str) else arguments
        if not isinstance(parsed, dict):
            return _error(
                "invalid_arguments_type",
                "Tham số tool phải là một JSON object (dict).",
            )
    except json.JSONDecodeError as err:
        return _error(
            "invalid_json_arguments",
            f"JSON tham số bị lỗi cú pháp ({err.msg}). Hãy gửi lại JSON hợp lệ đúng schema của {tool_name}.",
        )

    try:
        if tool_name == "siro_lookup_order":
            data = LookupOrderInput.model_validate(parsed)
            return siro_lookup_order(
                order_id=data.order_id,
                phone=data.phone,
                orders_file=orders_file,
                allowed_customer_id=allowed_customer_id,
            )
        if tool_name == "siro_lookup_inventory":
            data = LookupInventoryInput.model_validate(parsed)
            return siro_lookup_inventory(
                query=data.query,
                only_in_stock=data.only_in_stock,
                limit=data.limit,
                inventory_file=inventory_file,
            )
        if tool_name == "siro_create_ticket":
            data = CreateTicketInput.model_validate(parsed)
            return siro_create_ticket(
                order_id=data.order_id,
                issue_type=data.issue_type,
                note=data.note,
                idempotency_key=data.idempotency_key,
                phone=data.phone,
                orders_file=orders_file,
                tickets_file=tickets_file,
                allowed_customer_id=allowed_customer_id,
            )
        if tool_name == "siro_save_memory":
            data = SaveMemoryInput.model_validate(parsed)
            return siro_save_memory(
                key=data.key,
                value=data.value,
                durable=data.durable,
                customer_id=customer_id,
                session_id=session_id,
                memory_store=memory_store,
            )
        if tool_name == "siro_load_skill":
            data = LoadSkillInput.model_validate(parsed)
            return siro_load_skill(
                skill_name=data.skill_name,
                resource_path=data.resource_path,
                skills_dir=skills_dir,
            )
        if tool_name == "siro_search_policy":
            data = SearchPolicyInput.model_validate(parsed)
            return siro_search_policy(
                query=data.query,
                top_k=data.top_k,
                policies_dir=policies_dir,
                index_file=policy_index_file,
            )
        if tool_name == "siro_refund_order":
            data = RefundOrderInput.model_validate(parsed)
            return siro_refund_order(
                order_id=data.order_id,
                amount_vnd=data.amount_vnd,
                reason=data.reason,
                idempotency_key=data.idempotency_key,
                session_id=session_id,
                allowed_customer_id=allowed_customer_id,
                orders_file=orders_file,
                refunds_file=refunds_file,
                audit_log_file=audit_log_file,
                checkpoint_db=checkpoint_db,
            )
        data = RunReturnVerifierInput.model_validate(parsed)
        return siro_run_return_verifier(
            order_id=data.order_id,
            is_defect=data.is_defect,
            target_sku=data.target_sku,
            reference_date=data.reference_date,
            check_ticket=data.check_ticket,
            orders_file=orders_file,
            inventory_file=inventory_file,
            tickets_file=tickets_file,
        )
    except ValidationError as err:
        return _error(
            "schema_validation_error",
            f"Tham số cho {tool_name} sai schema: {err.errors()[0]['msg']}. Kiểm tra lại tên trường và kiểu dữ liệu rồi gọi lại.",
        )


class ToolExecutor(Protocol):
    """Giao diện trừu tượng để Agent gọi Tool (Local hoặc MCP Client ở Chặng 2)."""

    def execute(self, tool_name: str, arguments: dict[str, Any] | str) -> dict[str, Any]: ...


class LocalToolExecutor:
    """Bộ thực thi Tool cục bộ gắn sẵn ngữ cảnh file dữ liệu và cô lập khách hàng."""

    def __init__(
        self,
        *,
        orders_file: Path = ORDERS_FILE,
        inventory_file: Path = INVENTORY_FILE,
        tickets_file: Path = TICKETS_FILE,
        refunds_file: Path = REFUNDS_FILE,
        checkpoint_db: Path = DEFAULT_REFUND_CHECKPOINT_DB,
        audit_log_file: Path | None = DEFAULT_AUDIT_LOG_FILE,
        policies_dir: Path = POLICIES_DIR,
        policy_index_file: Path = DEFAULT_POLICY_INDEX_FILE,
        skills_dir: Path = DEFAULT_SKILLS_DIR,
        memory_store: CustomerMemoryStore | None = None,
        customer_id: str | None = None,
        allowed_customer_id: str | None = None,
        session_id: str = "agent-session",
    ) -> None:
        self.orders_file = orders_file
        self.inventory_file = inventory_file
        self.tickets_file = tickets_file
        self.refunds_file = refunds_file
        self.checkpoint_db = checkpoint_db
        self.audit_log_file = audit_log_file
        self.policies_dir = policies_dir
        self.policy_index_file = policy_index_file
        self.skills_dir = skills_dir
        self.memory_store = memory_store
        self.customer_id = customer_id
        self.allowed_customer_id = allowed_customer_id
        self.session_id = session_id

    def execute(self, tool_name: str, arguments: dict[str, Any] | str) -> dict[str, Any]:
        return execute_tool(
            tool_name,
            arguments,
            orders_file=self.orders_file,
            inventory_file=self.inventory_file,
            tickets_file=self.tickets_file,
            refunds_file=self.refunds_file,
            checkpoint_db=self.checkpoint_db,
            audit_log_file=self.audit_log_file,
            policies_dir=self.policies_dir,
            policy_index_file=self.policy_index_file,
            skills_dir=self.skills_dir,
            memory_store=self.memory_store,
            customer_id=self.customer_id,
            allowed_customer_id=self.allowed_customer_id,
            session_id=self.session_id,
        )
