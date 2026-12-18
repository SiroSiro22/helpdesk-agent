"""Indexer cho kho RAG Chính sách SiroTech (chỉ index data/policies/*.md, upsert idempotent).

Nguyên tắc bắt buộc (Tính năng #6):
- Tuyệt đối CHỈ index các tài liệu Markdown trong `data/policies/*.md`.
- KHÔNG đưa dữ liệu giao dịch (`orders.json`, `inventory.json`, `tickets.json`, `memory.json`) vào kho RAG.
- Mỗi chunk mang ID xác định dạng `doc_id#n` (ví dụ: `pol_return#2`) + metadata `heading_path`, `status`, `content_hash`.
- Upsert idempotent: chạy lại nhiều lần không tạo trùng chunk.
"""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from src.config.settings import DATA_DIR, POLICIES_DIR
from src.storage import atomic_write_json, file_lock

DEFAULT_POLICY_INDEX_FILE = DATA_DIR / "runtime" / "policy_index.json"

_DOC_ID_RE = re.compile(r"\(doc_id:\s*([a-zA-Z0-9_.-]+)\)")
_H1_RE = re.compile(r"^#\s+(.+)$")
_H2_RE = re.compile(r"^##\s+(.+)$")


@dataclass(frozen=True)
class PolicyChunk:
    chunk_id: str
    doc_id: str
    doc_title: str
    heading: str
    heading_path: str
    source_file: str
    status: str
    content_hash: str
    updated_at: str
    text: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _sha256_short(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]


def parse_policy_markdown(path: Path) -> list[PolicyChunk]:
    """Tách 1 file chính sách Markdown theo tiêu đề cấp 2 (##) thành các chunk gắn [doc_id#n]."""
    if path.suffix.lower() != ".md":
        raise ValueError(f"Kho RAG chính sách chỉ chấp nhận file .md, từ chối: {path.name}")

    raw = path.read_text(encoding="utf-8").strip()
    if not raw:
        return []

    lines = raw.splitlines()
    doc_title = path.stem
    doc_id = path.stem
    start_idx = 0

    for idx, line in enumerate(lines):
        m_h1 = _H1_RE.match(line.strip())
        if m_h1:
            full_h1 = m_h1.group(1).strip()
            m_doc = _DOC_ID_RE.search(full_h1)
            if m_doc:
                doc_id = m_doc.group(1).strip()
                doc_title = _DOC_ID_RE.sub("", full_h1).strip()
            else:
                doc_title = full_h1
            start_idx = idx + 1
            break

    sections: list[tuple[str, list[str]]] = []
    current_heading = doc_title
    current_lines: list[str] = []

    for line in lines[start_idx:]:
        m_h2 = _H2_RE.match(line.strip())
        if m_h2:
            if current_lines and any(ln.strip() for ln in current_lines):
                sections.append((current_heading, current_lines))
            current_heading = m_h2.group(1).strip()
            current_lines = []
        else:
            current_lines.append(line)

    if current_lines and any(ln.strip() for ln in current_lines):
        sections.append((current_heading, current_lines))

    now_iso = datetime.now(timezone.utc).isoformat(timespec="seconds")
    chunks: list[PolicyChunk] = []
    for sec_idx, (heading, body_lines) in enumerate(sections, start=1):
        body = "\n".join(ln.rstrip() for ln in body_lines).strip()
        if not body:
            continue
        heading_path = f"{doc_title} > {heading}" if heading != doc_title else doc_title
        chunk_id = f"{doc_id}#{sec_idx}"
        full_text = f"[{chunk_id}] {heading_path}\n{body}"
        chunks.append(
            PolicyChunk(
                chunk_id=chunk_id,
                doc_id=doc_id,
                doc_title=doc_title,
                heading=heading,
                heading_path=heading_path,
                source_file=path.name,
                status="active",
                content_hash=_sha256_short(full_text),
                updated_at=now_iso,
                text=full_text,
            )
        )
    return chunks


class PolicyIndexer:
    """Quản lý index chính sách với cơ chế upsert idempotent theo chunk_id."""

    def __init__(
        self,
        *,
        policies_dir: Path = POLICIES_DIR,
        index_file: Path = DEFAULT_POLICY_INDEX_FILE,
    ) -> None:
        self.policies_dir = policies_dir
        self.index_file = index_file

    def _source_signature(self) -> list[tuple[str, int, int]]:
        if not self.policies_dir.exists():
            return []
        sig: list[tuple[str, int, int]] = []
        for p in sorted(self.policies_dir.glob("*.md")):
            st = p.stat()
            sig.append((p.name, st.st_mtime_ns, st.st_size))
        return sig

    def _read_store(self) -> dict[str, Any]:
        if not self.index_file.exists():
            return {"version": 1, "source_signature": [], "chunks": {}}
        raw = self.index_file.read_text(encoding="utf-8").strip()
        if not raw:
            return {"version": 1, "source_signature": [], "chunks": {}}
        return json.loads(raw)

    def index(self, *, force: bool = False) -> dict[str, Any]:
        """Upsert toàn bộ file `*.md` trong `policies_dir` vào `index_file` (idempotent)."""
        if not self.policies_dir.is_dir():
            raise FileNotFoundError(f"Không tìm thấy thư mục chính sách: {self.policies_dir}")

        md_files = sorted(p for p in self.policies_dir.iterdir() if p.is_file() and p.suffix.lower() == ".md")
        source_sig = self._source_signature()

        with file_lock(self.index_file):
            existing = self._read_store()
            if not force and existing.get("source_signature") == [list(x) for x in source_sig]:
                active = [c for c in existing.get("chunks", {}).values() if c.get("status") == "active"]
                return {
                    "ok": True,
                    "reindexed": False,
                    "documents": len(md_files),
                    "active_chunks": len(active),
                    "inserted": 0,
                    "updated": 0,
                    "unchanged": len(active),
                    "removed": 0,
                    "index_file": str(self.index_file),
                }

            old_chunks: dict[str, dict[str, Any]] = dict(existing.get("chunks", {}))
            new_chunks_map: dict[str, dict[str, Any]] = {}
            inserted = updated = unchanged = 0

            for md_path in md_files:
                for chunk in parse_policy_markdown(md_path):
                    cid = chunk.chunk_id
                    chunk_dict = chunk.to_dict()
                    prev = old_chunks.get(cid)
                    if prev is None:
                        inserted += 1
                    elif prev.get("content_hash") == chunk_dict["content_hash"] and prev.get("status") == "active":
                        # Giữ nguyên updated_at khi nội dung không đổi (tính idempotent tuyệt đối)
                        chunk_dict["updated_at"] = prev.get("updated_at", chunk_dict["updated_at"])
                        unchanged += 1
                    else:
                        updated += 1
                    new_chunks_map[cid] = chunk_dict

            removed = len(set(old_chunks.keys()) - set(new_chunks_map.keys()))
            payload = {
                "version": 1,
                "policies_dir": str(self.policies_dir),
                "source_signature": [list(x) for x in source_sig],
                "chunks": new_chunks_map,
            }
            atomic_write_json(self.index_file, payload)

        return {
            "ok": True,
            "reindexed": True,
            "documents": len(md_files),
            "active_chunks": len(new_chunks_map),
            "inserted": inserted,
            "updated": updated,
            "unchanged": unchanged,
            "removed": removed,
            "index_file": str(self.index_file),
        }

    def load_active_chunks(self) -> list[dict[str, Any]]:
        """Tự động đồng bộ index nếu file .md thay đổi rồi trả danh sách chunk active."""
        self.index(force=False)
        store = self._read_store()
        chunks = [c for c in store.get("chunks", {}).values() if c.get("status") == "active"]
        chunks.sort(key=lambda c: (c.get("source_file", ""), c.get("chunk_id", "")))
        return chunks


def index_policies(
    *,
    policies_dir: Path = POLICIES_DIR,
    index_file: Path = DEFAULT_POLICY_INDEX_FILE,
    force: bool = False,
) -> dict[str, Any]:
    return PolicyIndexer(policies_dir=policies_dir, index_file=index_file).index(force=force)


def load_policy_chunks(
    *,
    policies_dir: Path = POLICIES_DIR,
    index_file: Path = DEFAULT_POLICY_INDEX_FILE,
) -> list[dict[str, Any]]:
    return PolicyIndexer(policies_dir=policies_dir, index_file=index_file).load_active_chunks()
