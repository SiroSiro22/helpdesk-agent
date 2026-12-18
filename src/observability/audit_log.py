"""Audit Logger ghi trace JSONL cho mọi lượt chạy và lời gọi Tool (tự che PII & Secret)."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from src.config import get_settings
from src.security.pii import redact_pii
from src.storage import file_lock


def write_trace_jsonl(
    trace_path: Path,
    spans: list[dict[str, Any]],
    *,
    log_content: bool | None = None,
) -> None:
    """Ghi danh sách span vào file JSONL an toàn đa tiến trình, tự động che secret và PII."""
    if log_content is None:
        log_content = get_settings(load_env_file=False).trace_log_content
    trace_path.parent.mkdir(parents=True, exist_ok=True)
    lines = [json.dumps(redact_pii(span, log_content=log_content), ensure_ascii=False) + "\n" for span in spans]
    with file_lock(trace_path):
        with trace_path.open("a", encoding="utf-8") as fh:
            fh.writelines(lines)


class AuditLogger:
    """Quản lý chuỗi span trong một lượt chạy và xuất JSONL an toàn."""

    def __init__(
        self,
        *,
        run_id: str,
        session_id: str | None = None,
        trace_file: Path | None = None,
        log_content: bool | None = None,
    ) -> None:
        self.run_id = run_id
        self.session_id = session_id
        self.trace_file = trace_file
        self.log_content = (
            log_content if log_content is not None else get_settings(load_env_file=False).trace_log_content
        )
        self._seq = 0
        self.spans: list[dict[str, Any]] = []

    def record(self, event: str, **payload: Any) -> dict[str, Any]:
        self._seq += 1
        span: dict[str, Any] = {
            "run_id": self.run_id,
            "seq": self._seq,
            "ts": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "event": event,
        }
        if self.session_id:
            span["session_id"] = self.session_id
        span.update(payload)
        self.spans.append(span)
        return span

    def flush(self) -> None:
        if self.trace_file is not None and self.spans:
            write_trace_jsonl(self.trace_file, self.spans, log_content=self.log_content)
