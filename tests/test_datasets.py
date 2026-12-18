"""Kiểm chứng bộ dữ liệu giả lập đạt chuẩn yêu cầu đề bài."""

import json
from pathlib import Path

DATA_DIR = Path(__file__).resolve().parent.parent / "data"


def test_orders_dataset_meets_minimum_and_integrity():
    orders = json.loads((DATA_DIR / "orders.json").read_text(encoding="utf-8"))
    assert len(orders) >= 20, f"Cần tối thiểu 20 đơn, hiện có {len(orders)}"

    ids = [o["order_id"] for o in orders]
    assert len(ids) == len(set(ids)), "order_id bị trùng"

    statuses = {o["status"] for o in orders}
    assert {"pending", "processing", "in_transit", "delivered", "cancelled"}.issubset(statuses)

    for order in orders:
        assert order["phone"].startswith("09000000"), "Dùng SĐT giả lập 09000000xx"
        assert order["total_vnd"] > 0
        assert order["customer_id"].startswith("KH-")


def test_inventory_dataset_meets_minimum_and_integrity():
    items = json.loads((DATA_DIR / "inventory.json").read_text(encoding="utf-8"))
    assert len(items) >= 10, f"Cần tối thiểu 10 sản phẩm, hiện có {len(items)}"

    skus = [i["sku"] for i in items]
    assert len(skus) == len(set(skus)), "SKU bị trùng"
    assert any(i["stock_qty"] == 0 for i in items), "Cần ít nhất 1 sản phẩm hết hàng"
    assert any(i.get("is_clearance") is True for i in items), "Cần ít nhất 1 sản phẩm clearance"


def test_policies_dataset_count_and_non_empty():
    policies = sorted((DATA_DIR / "policies").glob("*.md"))
    assert 5 <= len(policies) <= 10, f"Cần 5–10 tài liệu chính sách/FAQ, hiện có {len(policies)}"
    for p in policies:
        text = p.read_text(encoding="utf-8").strip()
        assert len(text) > 200, f"Tài liệu {p.name} quá ngắn"
        assert "doc_id:" in text
