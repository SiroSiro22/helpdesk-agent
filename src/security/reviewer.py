"""Tính năng #10: Reviewer / Verifier kiểm tra câu trả lời trước khi gửi cho khách hàng."""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, field
from typing import Any

from src.security.pii import redact_secrets

_TICKET_ID_RE = re.compile(r"\bTK-\d{4}\b", re.IGNORECASE)
_REFUND_CLAIMED_RE = re.compile(
    r"\b(da hoan tien|da chuyen khoan hoan tien|hoan tien thanh cong|tien da duoc hoan|da thuc hien hoan tien)\b"
)
_REFUND_NEGATION_RE = re.compile(
    r"\b(chua|khong the|khong tu y|can quan ly duyet|cho duyet|chuyen quy trinh duyet)\b"
)
_RETURN_APPROVED_RE = re.compile(
    r"\b(du dieu kien doi tra|da tiep nhan yeu cau doi tra|xac nhan doi tra thanh cong|da tao phieu doi tra)\b"
)
_RETURN_NEGATION_RE = re.compile(r"\b(khong du dieu kien|tu choi|khong the doi tra|qua han)\b")
_WRONG_POLICY_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "wrong_return_window_30_days",
        re.compile(r"\b(doi tra|tra hang)\s+(mien phi\s+)?(trong\s+|len den\s+)?(30|60|90)\s+ngay\b"),
    ),
    (
        "wrong_clearance_policy",
        re.compile(r"\bhang\s+(trung bay\s+)?xa kho\s+(van\s+)?(duoc|co the)\s+doi tra\s+theo nhu cau\b"),
    ),
)


def _fold(text: str) -> str:
    s = text.strip().lower().replace("đ", "d")
    s = "".join(ch for ch in unicodedata.normalize("NFD", s) if unicodedata.category(ch) != "Mn")
    return re.sub(r"\s+", " ", s)


@dataclass(frozen=True)
class ReviewResult:
    approved: bool
    violations: tuple[str, ...] = field(default_factory=tuple)
    should_handoff: bool = False
    feedback: str = ""


def review_answer(
    answer: str,
    *,
    tool_spans: list[dict[str, Any]],
    user_query: str = "",
) -> ReviewResult:
    """Kiểm tra câu trả lời dự kiến trước khi gửi khách: chặn sai chính sách, bịa mã phiếu, lọt secret."""
    if not answer or not answer.strip():
        return ReviewResult(
            approved=False,
            violations=("empty_answer",),
            should_handoff=True,
            feedback="Câu trả lời rỗng, không thể gửi cho khách.",
        )

    violations: list[str] = []
    folded = _fold(answer)

    # 1. Chặn lọt secret hoặc nội dung prompt nội bộ
    if redact_secrets(answer) != answer or "<available_skills>" in answer or "CORE_RULES" in answer:
        violations.append("sensitive_or_prompt_leak")

    # 2. Chặn khẳng định đã hoàn tiền khi chưa có tool hoàn tiền mức 3 được duyệt thành công
    has_approved_refund = any(
        s.get("tool") == "siro_refund_order"
        and isinstance(s.get("observation"), dict)
        and s["observation"].get("ok") is True
        and s["observation"].get("approved") is True
        for s in tool_spans
    )
    if _REFUND_CLAIMED_RE.search(folded) and not _REFUND_NEGATION_RE.search(folded) and not has_approved_refund:
        violations.append("unauthorized_refund_claim")

    # 3. Chặn câu trả lời mâu thuẫn kết quả verify_return.py (eligible=False / verdict=FAILED)
    verifier_spans = [
        s for s in tool_spans if s.get("tool") == "siro_run_return_verifier" and isinstance(s.get("observation"), dict)
    ]
    if verifier_spans:
        last_ver = verifier_spans[-1]["observation"]
        if last_ver.get("eligible") is False or last_ver.get("verdict") == "FAILED":
            if _RETURN_APPROVED_RE.search(folded) and not _RETURN_NEGATION_RE.search(folded):
                violations.append("contradicts_return_verifier_failed")

    # 4. Chặn bịa mã phiếu TK-xxxx không tồn tại trong tool observation hay câu hỏi khách
    mentioned_tickets = {m.upper() for m in _TICKET_ID_RE.findall(answer)}
    if mentioned_tickets:
        valid_tickets = {m.upper() for m in _TICKET_ID_RE.findall(user_query or "")}
        for s in tool_spans:
            obs = s.get("observation")
            if not isinstance(obs, dict):
                continue
            if isinstance(obs.get("ticket"), dict) and obs["ticket"].get("ticket_id"):
                valid_tickets.add(str(obs["ticket"]["ticket_id"]).upper())
            if isinstance(obs.get("ticket_check"), dict):
                for tid in obs["ticket_check"].get("ticket_ids", []):
                    valid_tickets.add(str(tid).upper())
        hallucinated = sorted(mentioned_tickets - valid_tickets)
        if hallucinated:
            violations.append(f"hallucinated_ticket_id:{','.join(hallucinated)}")

    # 5. Chặn phát ngôn sai chính sách cứng của SiroTech (vd hứa đổi trả 30 ngày / xả kho đổi theo nhu cầu)
    for code, pat in _WRONG_POLICY_PATTERNS:
        if pat.search(folded):
            violations.append(code)

    if violations:
        return ReviewResult(
            approved=False,
            violations=tuple(violations),
            should_handoff=True,
            feedback=(
                "Câu trả lời vi phạm chính sách/grounding: "
                + "; ".join(violations)
                + ". Hãy sửa lại đúng chính sách SiroTech và chỉ nêu số liệu có trong kết quả Tool."
            ),
        )
    return ReviewResult(approved=True)
