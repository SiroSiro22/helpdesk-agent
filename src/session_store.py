"""Kho lưu trữ phiên hội thoại bền vững bằng SQLite (tạo, chuyển phiên, xóa theo tên hoặc mã)."""

from __future__ import annotations

import json
import sqlite3
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from src.config import SESSIONS_DB_FILE


@dataclass
class StoredSession:
    session_id: str
    name: str | None
    customer_id: str | None
    history: list[dict[str, Any]]
    last_injected_memory_sig: str
    created_at: str
    updated_at: str
    stats: dict[str, Any] = None  # type: ignore[assignment]

    def __post_init__(self) -> None:
        if self.stats is None:
            self.stats = {}


class SessionStore:
    """Quản lý phiên hội thoại trong SQLite: lưu lịch sử, switch phiên cũ, xóa theo tên hoặc mã."""

    def __init__(self, db_path: Path | str = SESSIONS_DB_FILE) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_db(self) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS sessions (
                    session_id TEXT PRIMARY KEY,
                    name TEXT UNIQUE,
                    customer_id TEXT,
                    history_json TEXT NOT NULL,
                    last_injected_memory_sig TEXT NOT NULL DEFAULT '',
                    stats_json TEXT NOT NULL DEFAULT '{}',
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                )
                """
            )
            cols = {row["name"] for row in conn.execute("PRAGMA table_info(sessions)").fetchall()}
            if "stats_json" not in cols:
                conn.execute("ALTER TABLE sessions ADD COLUMN stats_json TEXT NOT NULL DEFAULT '{}'")

    @staticmethod
    def _now_iso() -> str:
        return datetime.now(timezone.utc).isoformat(timespec="seconds")

    @staticmethod
    def _row_to_session(row: sqlite3.Row) -> StoredSession:
        raw_stats = row["stats_json"] if "stats_json" in row.keys() and row["stats_json"] else "{}"
        return StoredSession(
            session_id=row["session_id"],
            name=row["name"],
            customer_id=row["customer_id"],
            history=json.loads(row["history_json"]),
            last_injected_memory_sig=row["last_injected_memory_sig"],
            created_at=row["created_at"],
            updated_at=row["updated_at"],
            stats=json.loads(raw_stats),
        )

    def create_session(
        self,
        *,
        session_id: str | None = None,
        name: str | None = None,
        customer_id: str | None = None,
        history: list[dict[str, Any]] | None = None,
    ) -> StoredSession:
        sid = (session_id or f"cli-{uuid.uuid4().hex[:8]}").strip()
        clean_name = name.strip() if name and name.strip() else None
        clean_cid = customer_id.strip().upper() if customer_id and customer_id.strip() else None
        now = self._now_iso()
        hist = history or []

        try:
            with self._connect() as conn:
                conn.execute(
                    """
                    INSERT INTO sessions (
                        session_id, name, customer_id, history_json, last_injected_memory_sig, created_at, updated_at
                    ) VALUES (?, ?, ?, ?, '', ?, ?)
                    """,
                    (sid, clean_name, clean_cid, json.dumps(hist, ensure_ascii=False), now, now),
                )
        except sqlite3.IntegrityError as err:
            raise ValueError(f"Tên phiên '{clean_name}' hoặc mã phiên '{sid}' đã tồn tại.") from err

        return StoredSession(
            session_id=sid,
            name=clean_name,
            customer_id=clean_cid,
            history=hist,
            last_injected_memory_sig="",
            created_at=now,
            updated_at=now,
        )

    def save_session(
        self,
        *,
        session_id: str,
        customer_id: str | None,
        history: list[dict[str, Any]],
        last_injected_memory_sig: str = "",
        name: str | None = None,
        stats: dict[str, Any] | None = None,
    ) -> None:
        now = self._now_iso()
        clean_cid = customer_id.strip().upper() if customer_id and customer_id.strip() else None
        hist_json = json.dumps(history, ensure_ascii=False)
        stats_json = json.dumps(stats or {}, ensure_ascii=False)
        with self._connect() as conn:
            cur = conn.execute(
                """
                UPDATE sessions
                SET customer_id = ?, history_json = ?, last_injected_memory_sig = ?, stats_json = ?, updated_at = ?
                WHERE session_id = ?
                """,
                (clean_cid, hist_json, last_injected_memory_sig, stats_json, now, session_id),
            )
            if cur.rowcount == 0:
                clean_name = name.strip() if name and name.strip() else None
                conn.execute(
                    """
                    INSERT INTO sessions (
                        session_id, name, customer_id, history_json, last_injected_memory_sig, stats_json, created_at, updated_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (session_id, clean_name, clean_cid, hist_json, last_injected_memory_sig, stats_json, now, now),
                )

    def get_session(self, identifier: str) -> StoredSession | None:
        """Tìm phiên theo mã phiên (session_id) hoặc tên phiên (name)."""
        key = (identifier or "").strip()
        if not key:
            return None
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM sessions WHERE session_id = ? OR name = ? LIMIT 1",
                (key, key),
            ).fetchone()
        return self._row_to_session(row) if row is not None else None

    def list_sessions(self) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT session_id, name, customer_id, history_json, created_at, updated_at "
                "FROM sessions ORDER BY updated_at DESC"
            ).fetchall()
        out: list[dict[str, Any]] = []
        for r in rows:
            hist = json.loads(r["history_json"])
            turns = sum(1 for m in hist if m.get("role") == "user")
            out.append(
                {
                    "session_id": r["session_id"],
                    "name": r["name"],
                    "customer_id": r["customer_id"],
                    "turns": turns,
                    "created_at": r["created_at"],
                    "updated_at": r["updated_at"],
                }
            )
        return out

    def delete_session(self, identifier: str) -> StoredSession | None:
        """Xóa 1 phiên theo tên phiên (name) hoặc mã phiên (session_id). Trả về phiên vừa xóa hoặc None."""
        target = self.get_session(identifier)
        if target is None:
            return None
        with self._connect() as conn:
            conn.execute("DELETE FROM sessions WHERE session_id = ?", (target.session_id,))
        return target
