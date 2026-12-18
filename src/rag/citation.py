"""Citation Verifier bằng code (Tính năng #6): kiểm 100% [doc#n] tồn tại trong chunks vừa retrieve + Escape Hatch."""

from __future__ import annotations

import re
import unicodedata
from typing import Any

CITATION_RE = re.compile(r"\[([a-zA-Z0-9_.-]+#\d+)\]")

_ABSTENTION_PHRASES = (
    "khong co thong tin",
    "khong tim thay",
    "chua co quy dinh",
    "ngoai pham vi",
    "khong nam trong chinh sach",
    "khong de cap",
    "khong co can cu",
    "khong ho tro thong tin nay trong tai lieu",
    "khong thuoc chinh sach",
    "chua duoc quy dinh",
    "khong ap dung trong tai lieu",
)


def _fold(text: str) -> str:
    text = text.lower().replace("đ", "d")
    decomposed = unicodedata.normalize("NFD", text)
    return "".join(ch for ch in decomposed if unicodedata.category(ch) != "Mn")


def extract_citations(answer: str) -> list[str]:
    """Trích xuất danh sách duy nhất (giữ thứ tự xuất hiện) các mã trích dẫn [doc_id#n]."""
    seen: set[str] = set()
    ordered: list[str] = []
    for match in CITATION_RE.finditer(answer or ""):
        cid = match.group(1)
        if cid not in seen:
            seen.add(cid)
            ordered.append(cid)
    return ordered


def is_abstention(answer: str) -> bool:
    """Kiểm tra câu trả lời có thực hiện Escape Hatch (từ chối khéo khi ngoài tài liệu) hay không."""
    folded = _fold(answer or "")
    return any(phrase in folded for phrase in _ABSTENTION_PHRASES)


def verify_citations(
    answer: str,
    chunks: list[dict[str, Any]],
    *,
    has_relevant_evidence: bool | None = None,
) -> dict[str, Any]:
    """Kiểm chứng xác định bằng code cho mọi trích dẫn [doc#n] trong câu trả lời RAG.

    Quy tắc:
    1. Mọi `[doc#n]` xuất hiện trong `answer` PHẢI tồn tại trong tập `chunks` vừa retrieve.
    2. Nếu không có căn cứ (`has_relevant_evidence is False` hoặc `chunks` rỗng):
       - Câu trả lời PHẢI từ chối khéo (`abstained=True`) và KHÔNG được bịa mã trích dẫn (`cited_ids=[]`).
    3. Nếu có căn cứ trong `chunks`:
       - Câu trả lời phải có ít nhất 1 mã `[doc#n]` hợp lệ (hoặc từ chối khéo minh bạch nếu dữ liệu không đủ).
    """
    valid_pool: set[str] = set()
    for ch in chunks or []:
        cid = ch.get("id") or ch.get("chunk_id")
        if isinstance(cid, str) and cid.strip():
            valid_pool.add(cid.strip())

    cited_ids = extract_citations(answer)
    valid_ids = [cid for cid in cited_ids if cid in valid_pool]
    invalid_ids = [cid for cid in cited_ids if cid not in valid_pool]
    abstained = is_abstention(answer)

    evidence_available = (len(valid_pool) > 0) if has_relevant_evidence is None else bool(has_relevant_evidence)
    reasons: list[str] = []

    if invalid_ids:
        reasons.append(f"Tồn tại mã trích dẫn không có trong chunks đã truy xuất: {', '.join(invalid_ids)}.")

    if not evidence_available:
        if not abstained:
            reasons.append("Không có căn cứ trong tài liệu chính sách nhưng câu trả lời không từ chối khéo (Escape Hatch).")
        if cited_ids:
            reasons.append("Không có căn cứ nhưng câu trả lời vẫn gắn mã trích dẫn.")
    else:
        if not cited_ids and not abstained:
            reasons.append("Câu trả lời có căn cứ từ RAG nhưng thiếu mã trích dẫn [doc_id#n].")

    passed = len(reasons) == 0
    return {
        "passed": passed,
        "cited_ids": cited_ids,
        "valid_ids": valid_ids,
        "invalid_ids": invalid_ids,
        "abstained": abstained,
        "evidence_available": evidence_available,
        "reasons": reasons,
    }
