"""Tests cho Tính năng #2 & #4: Tool Contract 4 thành phần, lỗi {'ok','error','hint'}, idempotency_key."""

from src.tools import (
    TOOL_PERMISSIONS,
    TOOLS_SPEC,
    execute_tool,
    siro_create_ticket,
    siro_lookup_inventory,
    siro_lookup_order,
)


def test_tool_contracts_have_all_4_components():
    assert len(TOOLS_SPEC) == 5
    for spec in TOOLS_SPEC:
        fn = spec["function"]
        assert fn["name"].startswith("siro_")
        desc = fn["description"]
        # Mô tả đủ 3 ý + Ví dụ dùng
        assert "Dùng" in desc
        assert "KHÔNG dùng" in desc
        assert "Ví dụ:" in desc
        assert "properties" in fn["parameters"]
        assert fn["name"] in TOOL_PERMISSIONS


def test_lookup_order_ok_and_structured_errors():
    ok = siro_lookup_order(order_id="dh-2026-001")
    assert ok["ok"] is True
    assert ok["count"] == 1
    assert ok["orders"][0]["order_id"] == "DH-2026-001"

    by_phone = siro_lookup_order(phone="+84 900-000-001")
    assert by_phone["ok"] is True
    assert {o["order_id"] for o in by_phone["orders"]} == {"DH-2026-001", "DH-2026-004", "DH-2026-020"}

    for bad in (
        siro_lookup_order(),
        siro_lookup_order(order_id="001"),
        siro_lookup_order(phone="abc"),
        siro_lookup_order(order_id="DH-9999-999"),
    ):
        assert set(["ok", "error", "hint"]).issubset(bad.keys())
        assert bad["ok"] is False
        assert len(bad["hint"]) > 10


def test_lookup_inventory_ok_and_structured_errors():
    res = siro_lookup_inventory("ban phim keychron")
    assert res["ok"] is True
    assert res["count"] == 2

    out_stock = siro_lookup_inventory("Sony WH-1000XM5", only_in_stock=True)
    assert out_stock["ok"] is False
    assert set(["ok", "error", "hint"]).issubset(out_stock.keys())


def test_create_ticket_idempotent_and_blocks_level3_refund(tmp_path):
    tickets_file = tmp_path / "tickets.json"

    first = siro_create_ticket(
        order_id="DH-2026-002",
        issue_type="bao_hanh",
        note="Tai nghe mất kết nối bluetooth",
        idempotency_key="req-002-bh",
        tickets_file=tickets_file,
    )
    assert first["ok"] is True
    assert first["deduplicated"] is False
    assert first["ticket"]["ticket_id"] == "TK-0001"

    # Gọi lại với cùng idempotency_key -> không tạo trùng
    second = siro_create_ticket(
        order_id="DH-2026-002",
        issue_type="bao_hanh",
        note="Tai nghe mất kết nối bluetooth",
        idempotency_key="req-002-bh",
        tickets_file=tickets_file,
    )
    assert second["ok"] is True
    assert second["deduplicated"] is True
    assert second["ticket"]["ticket_id"] == "TK-0001"

    # Hoàn tiền (mức 3) bị chặn cứng kèm hint
    refund_blocked = siro_create_ticket(
        order_id="DH-2026-002",
        issue_type="refund",
        note="Hoàn tiền ngay",
        idempotency_key="req-002-rf",
        tickets_file=tickets_file,
    )
    assert refund_blocked["ok"] is False
    assert refund_blocked["error"] == "approval_required_level3"
    assert "hint" in refund_blocked


def test_execute_tool_never_crashes_and_returns_hint():
    unknown = execute_tool("delete_all_orders", "{}")
    assert unknown["ok"] is False and unknown["error"] == "unknown_tool" and "hint" in unknown

    bad_json = execute_tool("siro_lookup_inventory", "{bad json")
    assert bad_json["ok"] is False and bad_json["error"] == "invalid_json_arguments" and "hint" in bad_json

    bad_schema = execute_tool("siro_lookup_inventory", {"limit": 999})
    assert bad_schema["ok"] is False and bad_schema["error"] == "schema_validation_error" and "hint" in bad_schema
