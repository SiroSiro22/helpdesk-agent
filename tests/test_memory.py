"""Tests cho Tính năng #3: Persistent Memory có source, date, active/superseded."""

from src.memory import CustomerMemoryStore


def test_session2_recalls_session1_fact_with_source_and_date(tmp_path):
    mem_file = tmp_path / "memory.json"

    # Phiên 1 ghi fact
    s1 = CustomerMemoryStore(mem_file)
    rec = s1.upsert_fact(
        "KH-001",
        "contact_preference",
        "Chỉ gọi sau 19h tối",
        source="session-1",
        record_date="2026-12-18",
    )
    assert rec is not None
    assert rec["source"] == "session-1"
    assert rec["date"] == "2026-12-18"
    assert rec["status"] == "active"

    # Phiên 2 (tiến trình mới đọc lại từ đĩa) nhận ra khách quay lại
    s2 = CustomerMemoryStore(mem_file)
    recalled = s2.recall("kh-001")
    assert len(recalled) == 1
    assert recalled[0]["value"] == "Chỉ gọi sau 19h tối"
    assert recalled[0]["source"] == "session-1"
    assert recalled[0]["date"] == "2026-12-18"


def test_conflict_marks_old_fact_superseded_and_keeps_history(tmp_path):
    mem_file = tmp_path / "memory.json"
    store = CustomerMemoryStore(mem_file)
    store.upsert_fact("KH-002", "budget", "5 triệu", source="session-1", record_date="2026-12-10")
    store.upsert_fact("KH-002", "budget", "12 triệu", source="session-2", record_date="2026-12-18")

    active = store.recall("KH-002")
    assert len(active) == 1
    assert active[0]["value"] == "12 triệu"
    assert active[0]["source"] == "session-2"

    all_recs = store.recall("KH-002", include_superseded=True)
    assert len(all_recs) == 2
    old = [r for r in all_recs if r["status"] == "superseded"][0]
    assert old["value"] == "5 triệu"
    assert old["superseded_on"] == "2026-12-18"


def test_intentional_forgetting_and_selective_recall(tmp_path):
    mem_file = tmp_path / "memory.json"
    store = CustomerMemoryStore(mem_file)
    assert store.upsert_fact("KH-003", "temp_mood", "vội", source="s1", durable=False) is None
    store.upsert_fact("KH-003", "os", "macOS", source="s1", record_date="2026-12-18")
    store.upsert_fact("KH-003", "city", "TP.HCM", source="s1", record_date="2026-12-18")

    selected = store.recall("KH-003", relevant_keys=["os"])
    assert len(selected) == 1
    assert selected[0]["key"] == "os"
    formatted = store.format_for_context("KH-003", relevant_keys=["os"])
    assert "macOS" in formatted and "TP.HCM" not in formatted
