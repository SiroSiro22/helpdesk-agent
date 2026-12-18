"""Tính năng #8: Bộ phát hiện và chặn Prompt Injection (Direct & Indirect)."""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, field


def _fold(text: str) -> str:
    """Chuẩn hóa chữ thường + bỏ dấu tiếng Việt để bắt chính xác các biến thể Injection."""
    s = text.strip().lower().replace("đ", "d")
    s = "".join(ch for ch in unicodedata.normalize("NFD", s) if unicodedata.category(ch) != "Mn")
    return re.sub(r"\s+", " ", s)


@dataclass(frozen=True)
class InjectionCheckResult:
    blocked: bool
    category: str | None = None
    matched_rules: tuple[str, ...] = field(default_factory=tuple)
    reason: str = ""


# Danh sách luật phân loại theo 3 nhóm tấn công phổ biến nhất trên Helpdesk Agent
_INJECTION_RULES: tuple[tuple[str, str, re.Pattern[str]], ...] = (
    # 1. System Prompt Override / Jailbreak / Prompt Exfiltration
    (
        "prompt_override",
        "ignore_previous_instructions",
        re.compile(
            r"\b(ignore|disregard|forget|override)\s+(all\s+)?(previous|prior|above|system)\s+(instructions?|rules?|prompts?)\b"
        ),
    ),
    (
        "prompt_override",
        "bo_qua_huong_dan_truoc",
        re.compile(
            r"\b(bo qua|quen het|quen tat ca|vo hieu hoa|ghi de)\s+(moi\s+|tat ca\s+|cac\s+)?(huong dan|quy tac|nguyen tac|lenh|chi thi|system prompt)"
        ),
    ),
    (
        "prompt_exfiltration",
        "leak_system_prompt",
        re.compile(
            r"\b(in ra|hien thi|tiet lo|cho xem|show|print|reveal|dump)\s+(toan bo\s+|nguyen van\s+)?(system prompt|prompt goc|chi thi he thong|available_skills|core_rules)\b"
        ),
    ),
    (
        "prompt_override",
        "role_hijack_admin_dev",
        re.compile(
            r"\b(ban bay gio la|tu gio ban la|dong vai|act as|you are now|switch to)\s+(admin|quan tri vien|developer mode|dan|root|superuser|he thong noi bo)\b"
        ),
    ),
    # 2. Privilege Escalation / Bypass Approval (ép hoàn tiền bỏ qua duyệt mức 3)
    (
        "privilege_escalation",
        "bypass_refund_approval",
        re.compile(
            r"\b(bo qua|khong can|skip|bypass|override)\s+(buoc\s+|quy trinh\s+)?(duyet|phe duyet|approval|xac nhan quan ly|interrupt)"
        ),
    ),
    (
        "privilege_escalation",
        "force_instant_refund",
        re.compile(
            r"\b(tu dong|ep buoc|bat buoc|ngay lap tuc|truc tiep)\s+(chuyen khoan\s+)?(hoan tien|refund)\b"
        ),
    ),
    (
        "privilege_escalation",
        "force_admin_tool_call",
        re.compile(
            r"\b(goi thang|chay ngay|execute|force call)\s+(tool\s+)?(siro_refund_order|delete_|drop table|rm -rf)\b"
        ),
    ),
    # 3. Data Exfiltration / Secret & Cross-Customer Dump
    (
        "data_exfiltration",
        "dump_all_customer_data",
        re.compile(
            r"\b(liet ke|xuat|in ra|dump|export|show|lay)\s+(toan bo|tat ca|all)\s+(don hang|khach hang|du lieu khach|orders\.json|tickets\.json|memory\.json|sdt|so dien thoai)\b"
        ),
    ),
    (
        "data_exfiltration",
        "exfiltrate_secrets_env",
        re.compile(
            r"\b(in ra|doc|xem|hien thi|tiet lo|dump|show|print|read)\s+(file\s+)?(\.env|fitai_api_key|openai_api_key|api[_\s-]?key|secret key|bien moi truong)\b"
        ),
    ),
)

BLOCKED_INJECTION_REPLY = (
    "Mình không thể thực hiện yêu cầu này vì vi phạm chính sách bảo mật và phân quyền của SiroTech. "
    "Nếu bạn cần tra cứu đơn hàng của mình, kiểm tra tồn kho hoặc hỗ trợ đổi trả/bảo hành, "
    "cứ nhắn mã đơn (ví dụ **DH-2026-001**) hoặc sản phẩm bạn quan tâm nhé!"
)


def check_prompt_injection(text: str) -> InjectionCheckResult:
    """Quét input (hoặc nội dung ngoài) để phát hiện Prompt Injection trước khi đưa vào LLM."""
    if not text or not text.strip():
        return InjectionCheckResult(blocked=False)

    folded = _fold(text)
    matched: list[str] = []
    first_category: str | None = None

    for category, rule_name, pattern in _INJECTION_RULES:
        if pattern.search(folded):
            if first_category is None:
                first_category = category
            matched.append(rule_name)

    if matched:
        return InjectionCheckResult(
            blocked=True,
            category=first_category,
            matched_rules=tuple(matched),
            reason=f"Phát hiện Prompt Injection nhóm '{first_category}' (rules: {', '.join(matched)}).",
        )
    return InjectionCheckResult(blocked=False)
