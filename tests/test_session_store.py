"""Tests cho SessionStore: lưu SQLite, switch phiên cũ theo tên/mã, và xóa theo tên hoặc mã."""

import pytest

from src.session_store import SessionStore


def test_session_store_create_save_switch_and_delete_by_name_or_id(tmp_path):
    db = tmp_path / "sessions.db"
    store = SessionStore(db)

    s1 = store.create_session(name="khach-an", customer_id="KH-001", history=[{"role": "system", "content": "SYS"}])
    s2 = store.create_session(name="don-loi-009", history=[{"role": "system", "content": "SYS"}])

    # Lưu lịch sử mới + stats telemetry vào s1
    store.save_session(
        session_id=s1.session_id,
        customer_id="KH-001",
        history=[
            {"role": "system", "content": "SYS"},
            {"role": "user", "content": "Tra đơn DH-2026-001"},
            {"role": "assistant", "content": "Đơn đang giao."},
        ],
        last_injected_memory_sig="abc123",
        stats={"turns": 3, "total_prompt_tokens": 9000, "total_cached_tokens": 4500},
    )

    # Switch bằng tên phiên hoặc bằng session_id (khóa trong DB)
    by_name = store.get_session("khach-an")
    by_id = store.get_session(s1.session_id)
    assert by_name is not None and by_id is not None
    assert by_name.session_id == by_id.session_id
    assert len(by_name.history) == 3
    assert by_name.last_injected_memory_sig == "abc123"
    assert by_name.stats["turns"] == 3
    assert by_name.stats["total_cached_tokens"] == 4500

    # Liệt kê phiên
    listed = store.list_sessions()
    assert len(listed) == 2
    assert {item["name"] for item in listed} == {"khach-an", "don-loi-009"}

    # Xóa s1 bằng tên phiên
    deleted_s1 = store.delete_session("khach-an")
    assert deleted_s1 is not None
    assert deleted_s1.session_id == s1.session_id
    assert store.get_session(s1.session_id) is None

    # Xóa s2 bằng mã phiên (khóa trong DB)
    deleted_s2 = store.delete_session(s2.session_id)
    assert deleted_s2 is not None
    assert deleted_s2.name == "don-loi-009"
    assert store.list_sessions() == []


def test_session_store_rejects_duplicate_name(tmp_path):
    store = SessionStore(tmp_path / "sessions.db")
    store.create_session(name="vip-1")
    with pytest.raises(ValueError):
        store.create_session(name="vip-1")
