"""Che PII (SĐT, địa chỉ, tên khách) và Secret/API Key trước khi ghi audit log / trace."""

from __future__ import annotations

import os
import re
from typing import Any

_PHONE_IN_TEXT_RE = re.compile(r"(?<!\d)(?:\+84|0)\d[\d\s.\-]{7,11}\d(?!\d)")
_SECRET_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\bsk-[A-Za-z0-9_\-]{12,}\b"),
    re.compile(r"(?i)(bearer\s+)[A-Za-z0-9._\-]{12,}"),
    re.compile(r"(?i)((?:api[_-]?key|secret|token|password)\s*[=:]\s*)[^\s,;\"']{8,}"),
)

_PII_PHONE_KEYS = {"phone", "customer_phone", "sdt"}
_PII_ADDRESS_KEYS = {"shipping_address", "address", "dia_chi"}
_PII_NAME_KEYS = {"customer_name", "full_name"}


def mask_phone(value: str) -> str:
    """Che số điện thoại: 0900000001 -> 090****001."""
    digits = re.sub(r"\D", "", value)
    if len(digits) < 7:
        return "***"
    return f"{digits[:3]}****{digits[-3:]}"


def mask_address(value: str) -> str:
    """Che phần số nhà/đường, chỉ giữ lại cấp Quận/Thành phố nếu có."""
    parts = [p.strip() for p in value.split(",") if p.strip()]
    if len(parts) >= 2:
        return f"[REDACTED], {', '.join(parts[-2:])}"
    return "[REDACTED_ADDRESS]"


def _mask_name(value: str) -> str:
    s = value.strip()
    if len(s) <= 2:
        return "***"
    return f"{s[:2]}***"


def redact_secrets(text: str) -> str:
    """Luôn xóa API key / token / secret khỏi chuỗi (bất kể TRACE_LOG_CONTENT)."""
    out = text
    for pat in _SECRET_PATTERNS:
        if pat.groups >= 1:
            out = pat.sub(r"\1[REDACTED_SECRET]", out)
        else:
            out = pat.sub("[REDACTED_SECRET]", out)

    # Nếu môi trường đang có key thật, đảm bảo không bao giờ lọt vào log
    for env_name in ("FITAI_API_KEY", "OPENAI_API_KEY"):
        secret_val = (os.getenv(env_name) or "").strip()
        if len(secret_val) >= 8 and secret_val in out:
            out = out.replace(secret_val, "[REDACTED_SECRET]")
    return out


def _redact_string(text: str, *, log_content: bool) -> str:
    out = redact_secrets(text)
    if not log_content:
        out = _PHONE_IN_TEXT_RE.sub(lambda m: mask_phone(m.group(0)), out)
    return out


def redact_pii(obj: Any, *, log_content: bool = False) -> Any:
    """Đệ quy che secrets (luôn bật) và PII (khi log_content=False) trên dict/list/str."""
    if isinstance(obj, str):
        return _redact_string(obj, log_content=log_content)
    if isinstance(obj, list):
        return [redact_pii(item, log_content=log_content) for item in obj]
    if isinstance(obj, dict):
        cleaned: dict[str, Any] = {}
        for k, v in obj.items():
            key_lower = str(k).lower()
            if isinstance(v, str) and not log_content:
                if key_lower in _PII_PHONE_KEYS:
                    cleaned[k] = mask_phone(v)
                    continue
                if key_lower in _PII_ADDRESS_KEYS:
                    cleaned[k] = mask_address(v)
                    continue
                if key_lower in _PII_NAME_KEYS:
                    cleaned[k] = _mask_name(v)
                    continue
            cleaned[k] = redact_pii(v, log_content=log_content)
        return cleaned
    return obj
