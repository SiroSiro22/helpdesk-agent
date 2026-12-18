"""Tính năng #2 & #4: Tool Contract đủ 4 thành phần, mọi lỗi trả {'ok', 'error', 'hint'}."""

from __future__ import annotations

import importlib.util
import json
import re
import unicodedata
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

from pydantic import BaseModel, Field, ValidationError

from src.schemas import TicketIssueType, TicketRecord, normalize_phone
from src.skills import DEFAULT_SKILLS_DIR, load_skill_content

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
ORDERS_FILE = DATA_DIR / "orders.json"
INVENTORY_FILE = DATA_DIR / "inventory.json"
TICKETS_FILE = DATA_DIR / "tickets.json"
VERIFY_RETURN_SCRIPT = (
    Path(__file__).resolve().parent.parent / "skills" / "doi-tra-bao-hanh" / "scripts" / "verify_return.py"
)

ORDER_ID_PATTERN = re.compile(r"^DH-\d{4}-\d{3}$")


def _load_verify_return_fn():
    spec = importlib.util.spec_from_file_location("siro_verify_return", VERIFY_RETURN_SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.verify_return_request


_VERIFY_RETURN_FN = _load_verify_return_fn()

# Single source of truth cho bảng phân quyền Tool (mức tác dụng phụ 0 -> 3)
TOOL_PERMISSIONS: dict[str, dict[str, Any]] = {
    "siro_lookup_order": {
        "side_effect_level": 0,
        "access": "read_only",
        "scope": "Đọc đơn hàng theo order_id hoặc phone khớp trong data/orders.json",
        "requires_approval": False,
        "max_impact": "Không ghi dữ liệu; chỉ trả đúng đơn khớp định danh khách cung cấp.",
    },
    "siro_lookup_inventory": {
        "side_effect_level": 0,
        "access": "read_only",
        "scope": "Đọc tồn kho và giá bán trong data/inventory.json (tối đa 10 mục/lần)",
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
        "scope": "Hoàn tiền giả lập (sẽ tích hợp LangGraph interrupt() ở Chặng 3)",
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
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def _norm_text(text: str) -> str:
    text = text.strip().lower().replace("đ", "d")
    decomposed = unicodedata.normalize("NFD", text)
    return "".join(ch for ch in decomposed if unicodedata.category(ch) != "Mn")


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
        default="2026-12-18",
        description="Ngày đối chiếu YYYY-MM-DD (mặc định '2026-12-18').",
    )
    check_ticket: bool = Field(
        default=False,
        description="Đặt true ở bước Verification cuối để xác minh data/tickets.json có đúng 1 phiếu hợp lệ.",
    )


# ---------------------------------------------------------------------------
# 2. Tool Implementations
# ---------------------------------------------------------------------------


def siro_lookup_order(
    order_id: str | None = None,
    phone: str | None = None,
    *,
    orders_file: Path = ORDERS_FILE,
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

    return {
        "ok": True,
        "count": len(matched),
        "orders": matched,
        "message": f"Tìm thấy {len(matched)} đơn hàng.",
    }


def siro_lookup_inventory(
    query: str,
    only_in_stock: bool = False,
    limit: int = 5,
    *,
    inventory_file: Path = INVENTORY_FILE,
) -> dict[str, Any]:
    q = (query or "").strip()
    if not q:
        return _error(
            "empty_query",
            "Từ khoá tìm kiếm trống. Hãy truyền tên sản phẩm (vd: 'Keychron K2 Pro'), nhóm ('chuột') hoặc mã SKU ('KB-K2PRO').",
        )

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

    sliced = matched[: max(1, min(limit, 10))]
    return {
        "ok": True,
        "count": len(sliced),
        "total_matched": len(matched),
        "truncated": len(matched) > len(sliced),
        "items": sliced,
        "message": f"Tìm thấy {len(matched)} sản phẩm (hiển thị {len(sliced)}).",
    }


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
            "KHÔNG dùng siro_create_ticket để hoàn tiền — hãy thông báo yêu cầu cần chuyển quy trình duyệt hoàn tiền bởi quản lý.",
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

    # Chống trùng tuyệt đối bằng idempotency_key
    tickets = _load_json(tickets_file)
    for existing in tickets:
        if existing.get("idempotency_key") == idem:
            return {
                "ok": True,
                "deduplicated": True,
                "ticket": existing,
                "message": f"Phiếu {existing['ticket_id']} đã tồn tại cho idempotency_key='{idem}' (không tạo trùng).",
            }

    ticket_id = f"TK-{len(tickets) + 1:04d}"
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


def siro_load_skill(
    skill_name: str,
    resource_path: str | None = None,
    *,
    skills_dir: Path = DEFAULT_SKILLS_DIR,
) -> dict[str, Any]:
    return load_skill_content(skill_name, resource_path, skills_dir=skills_dir)


def siro_run_return_verifier(
    order_id: str,
    is_defect: bool = False,
    target_sku: str | None = None,
    reference_date: str = "2026-12-18",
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


# ---------------------------------------------------------------------------
# 3. Tool Specs (Đủ 4 thành phần Tool Contract: Tên, Mô tả 3 ý, Schema, Ví dụ)
# ---------------------------------------------------------------------------

TOOLS_SPEC: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "siro_lookup_order",
            "description": (
                "Tra cứu trạng thái, danh sách sản phẩm, mã vận đơn và ngày giao của đơn hàng SiroTech. "
                "Dùng khi khách hỏi tiến độ đơn, lịch sử đơn hoặc cần kiểm tra đơn trước khi tạo phiếu. "
                "KHÔNG dùng để kiểm tra tồn kho sản phẩm mới (dùng siro_lookup_inventory). "
                "Đầu ra: JSON gồm {'ok', 'orders', 'count'}; tác dụng phụ mức 0 (chỉ đọc). "
                "Ví dụ: {\"order_id\": \"DH-2026-001\"} hoặc {\"phone\": \"0900000001\"}."
            ),
            "parameters": LookupOrderInput.model_json_schema(),
        },
    },
    {
        "type": "function",
        "function": {
            "name": "siro_lookup_inventory",
            "description": (
                "Tìm kiếm sản phẩm, giá bán, thời hạn bảo hành và số lượng tồn kho tại SiroTech. "
                "Dùng khi khách hỏi giá, tình trạng còn/hết hàng hoặc tư vấn sản phẩm trong danh mục. "
                "KHÔNG dùng để tra trạng thái đơn đã đặt (dùng siro_lookup_order). "
                "Đầu ra: JSON tối đa 10 mục gồm {'ok', 'items', 'truncated'}; tác dụng phụ mức 0 (chỉ đọc). "
                "Ví dụ: {\"query\": \"Keychron K2 Pro\", \"only_in_stock\": true}."
            ),
            "parameters": LookupInventoryInput.model_json_schema(),
        },
    },
    {
        "type": "function",
        "function": {
            "name": "siro_create_ticket",
            "description": (
                "Tạo phiếu hỗ trợ khách hàng (đổi trả, bảo hành, huỷ/đổi đơn, giao chậm, khiếu nại) cho một đơn hàng đã tồn tại. "
                "Dùng SAU KHI đã kiểm tra đơn bằng siro_lookup_order và khách đã xác nhận đủ lý do. "
                "KHÔNG dùng để thực hiện hoàn tiền trực tiếp (hoàn tiền là thao tác mức 3 cần quản lý duyệt). "
                "Đầu ra: JSON {'ok', 'ticket', 'deduplicated'}; tác dụng phụ mức 2 (ghi hoàn tác được, chống trùng bằng idempotency_key). "
                "Ví dụ: {\"order_id\": \"DH-2026-002\", \"issue_type\": \"bao_hanh\", \"note\": \"Tai nghe mất kết nối bluetooth\", \"idempotency_key\": \"req-DH-2026-002-bh\"}."
            ),
            "parameters": CreateTicketInput.model_json_schema(),
        },
    },
    {
        "type": "function",
        "function": {
            "name": "siro_load_skill",
            "description": (
                "Đọc nội dung SKILL.md hoặc tài liệu tham khảo (references/) của một Skill theo Progressive Disclosure. "
                "Dùng khi yêu cầu khách khớp mô tả của một skill trong <available_skills> (vd đổi trả, bảo hành). "
                "KHÔNG dùng để đọc dữ liệu đơn hàng, tồn kho hay file ngoài thư mục skills/. "
                "Đầu ra: JSON {'ok', 'skill', 'path', 'content'}; tác dụng phụ mức 0 (chỉ đọc). "
                "Ví dụ: {\"skill_name\": \"doi-tra-bao-hanh\"} hoặc {\"skill_name\": \"doi-tra-bao-hanh\", \"resource_path\": \"references/return-policy.md\"}."
            ),
            "parameters": LoadSkillInput.model_json_schema(),
        },
    },
    {
        "type": "function",
        "function": {
            "name": "siro_run_return_verifier",
            "description": (
                "Chạy script xác định verify_return.py để kiểm điều kiện đổi trả/bảo hành, tính phí mở hộp 5%, "
                "chênh lệch đổi mẫu và xác minh DoD ticket trong data/tickets.json. "
                "Dùng trong quy trình của skill doi-tra-bao-hanh thay cho việc tự tính nhẩm. "
                "KHÔNG dùng để tạo phiếu (dùng siro_create_ticket) hay tra tồn kho chung (dùng siro_lookup_inventory). "
                "Đầu ra: JSON {'ok', 'verdict', 'eligible', 'restocking_fee_vnd', 'customer_pays_vnd', 'failures'}; tác dụng phụ mức 0 (chỉ đọc). "
                "Ví dụ: {\"order_id\": \"DH-2026-006\", \"is_defect\": false, \"target_sku\": \"KB-K8PRO\", \"check_ticket\": false}."
            ),
            "parameters": RunReturnVerifierInput.model_json_schema(),
        },
    },
]

TOOL_HANDLERS: dict[str, Callable[..., dict[str, Any]]] = {
    "siro_lookup_order": siro_lookup_order,
    "siro_lookup_inventory": siro_lookup_inventory,
    "siro_create_ticket": siro_create_ticket,
    "siro_load_skill": siro_load_skill,
    "siro_run_return_verifier": siro_run_return_verifier,
}


def execute_tool(
    tool_name: str,
    arguments: dict[str, Any] | str,
    *,
    orders_file: Path = ORDERS_FILE,
    inventory_file: Path = INVENTORY_FILE,
    tickets_file: Path = TICKETS_FILE,
    skills_dir: Path = DEFAULT_SKILLS_DIR,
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
            )
        if tool_name == "siro_load_skill":
            data = LoadSkillInput.model_validate(parsed)
            return siro_load_skill(
                skill_name=data.skill_name,
                resource_path=data.resource_path,
                skills_dir=skills_dir,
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
