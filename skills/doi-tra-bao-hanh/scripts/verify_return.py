"""Script xác định 100% kiểm điều kiện đổi trả/bảo hành, tính phí và xác minh DoD ticket.

Có thể chạy trực tiếp bằng CLI:
  python skills/doi-tra-bao-hanh/scripts/verify_return.py --order DH-2026-002 --defect
  python skills/doi-tra-bao-hanh/scripts/verify_return.py --order DH-2026-006 --target-sku KB-K8PRO --check-ticket
"""

from __future__ import annotations

import argparse
import json
from datetime import date
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_DATA_DIR = PROJECT_ROOT / "data"
DEFAULT_REFERENCE_DATE = "2026-12-18"
RETURN_WINDOW_DAYS = 7
DEFECT_EXCHANGE_WINDOW_DAYS = 15
RESTOCKING_FEE_RATE = 0.05


def _load_json(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    text = path.read_text(encoding="utf-8").strip()
    return json.loads(text) if text else []


def verify_return_request(
    *,
    order_id: str,
    is_defect: bool = False,
    target_sku: str | None = None,
    reference_date: str = DEFAULT_REFERENCE_DATE,
    check_ticket: bool = False,
    orders_file: Path = DEFAULT_DATA_DIR / "orders.json",
    inventory_file: Path = DEFAULT_DATA_DIR / "inventory.json",
    tickets_file: Path = DEFAULT_DATA_DIR / "tickets.json",
) -> dict[str, Any]:
    oid = (order_id or "").strip().upper()
    orders = _load_json(orders_file)
    inventory = _load_json(inventory_file)
    inv_by_sku = {item["sku"].upper(): item for item in inventory}

    order = next((o for o in orders if o["order_id"].upper() == oid), None)
    if order is None:
        return {
            "ok": False,
            "eligible": False,
            "verdict": "FAILED",
            "error": "order_not_found",
            "hint": f"Không tìm thấy đơn {oid}. Hãy kiểm tra lại mã đơn bằng siro_lookup_order.",
            "failures": [f"Không tồn tại đơn hàng {oid}"],
        }

    failures: list[str] = []
    if order.get("status") != "delivered":
        failures.append(
            f"Đơn {oid} đang ở trạng thái '{order.get('status')}' ({order.get('status_label')}), "
            "chỉ đơn đã giao thành công (delivered) mới được xử lý đổi trả/bảo hành 1 đổi 1."
        )

    delivered_str = order.get("delivered_at")
    days_since_delivery: int | None = None
    max_days = DEFECT_EXCHANGE_WINDOW_DAYS if is_defect else RETURN_WINDOW_DAYS
    if delivered_str:
        d_deliv = date.fromisoformat(delivered_str)
        d_ref = date.fromisoformat(reference_date)
        days_since_delivery = (d_ref - d_deliv).days
        if days_since_delivery < 0:
            failures.append(f"Ngày tham chiếu ({reference_date}) nhỏ hơn ngày giao ({delivered_str}).")
        elif days_since_delivery > max_days:
            mode_label = "bảo hành 1 đổi 1 lỗi NSX" if is_defect else "đổi trả theo nhu cầu"
            failures.append(
                f"Đã quá hạn {mode_label}: {days_since_delivery} ngày kể từ ngày giao {delivered_str} (tối đa {max_days} ngày)."
            )
    elif order.get("status") == "delivered":
        failures.append("Đơn không có ngày giao hàng (delivered_at).")

    # Kiểm tra hàng trưng bày xả kho (is_clearance)
    has_clearance = any(
        inv_by_sku.get(item["sku"].upper(), {}).get("is_clearance") is True for item in order.get("items", [])
    )
    if has_clearance and not is_defect:
        failures.append(
            "Đơn chứa sản phẩm hàng trưng bày xả kho (is_clearance=true): không áp dụng đổi trả theo nhu cầu "
            "(chỉ hỗ trợ bảo hành nếu phát sinh lỗi kỹ thuật)."
        )

    # Tính phí mở hộp & chênh lệch đổi mẫu bằng Python xác định
    original_total = int(order.get("total_vnd", 0))
    restocking_fee_vnd = 0 if is_defect else round(original_total * RESTOCKING_FEE_RATE)
    price_diff_vnd = 0
    target_item_info: dict[str, Any] | None = None

    if target_sku and target_sku.strip():
        tsku = target_sku.strip().upper()
        target_item = inv_by_sku.get(tsku)
        if target_item is None:
            failures.append(f"Không tìm thấy sản phẩm muốn đổi sang với SKU '{tsku}'.")
        else:
            target_item_info = {
                "sku": target_item["sku"],
                "product_name": target_item["product_name"],
                "price_vnd": target_item["price_vnd"],
                "stock_qty": target_item["stock_qty"],
            }
            if target_item.get("stock_qty", 0) <= 0:
                failures.append(f"Sản phẩm muốn đổi sang '{tsku}' ({target_item['product_name']}) hiện đã hết hàng.")
            price_diff_vnd = max(0, int(target_item["price_vnd"]) - original_total)

    customer_pays_vnd = restocking_fee_vnd + price_diff_vnd
    eligible = len(failures) == 0

    # Bước Verification DoD: kiểm tra data/tickets.json có đúng 1 phiếu khớp order_id
    ticket_check: dict[str, Any] | None = None
    if check_ticket:
        tickets = _load_json(tickets_file)
        matching_tickets = [
            t
            for t in tickets
            if t.get("order_id", "").upper() == oid and t.get("issue_type") in {"doi_tra", "bao_hanh"}
        ]
        ticket_check = {
            "matching_count": len(matching_tickets),
            "ticket_ids": [t["ticket_id"] for t in matching_tickets],
        }
        if len(matching_tickets) != 1:
            failures.append(
                f"DoD Verification thất bại: kỳ vọng đúng 1 phiếu doi_tra/bao_hanh cho đơn {oid}, "
                f"nhưng tìm thấy {len(matching_tickets)} phiếu trong tickets.json."
            )

    verdict = "PASSED" if len(failures) == 0 else "FAILED"
    result: dict[str, Any] = {
        "ok": True,
        "verdict": verdict,
        "eligible": eligible,
        "order_id": oid,
        "is_defect": is_defect,
        "reference_date": reference_date,
        "delivered_at": delivered_str,
        "days_since_delivery": days_since_delivery,
        "max_allowed_days": max_days,
        "original_total_vnd": original_total,
        "restocking_fee_vnd": restocking_fee_vnd,
        "price_diff_vnd": price_diff_vnd,
        "customer_pays_vnd": customer_pays_vnd,
        "target_item": target_item_info,
        "ticket_check": ticket_check,
        "failures": failures,
    }
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Kiểm điều kiện & xác minh đổi trả/bảo hành SiroTech")
    parser.add_argument("--order", required=True, help="Mã đơn hàng (vd: DH-2026-002)")
    parser.add_argument("--defect", action="store_true", help="Bật nếu là lỗi kỹ thuật nhà sản xuất")
    parser.add_argument("--target-sku", default=None, help="SKU muốn đổi sang (nếu có)")
    parser.add_argument("--date", default=DEFAULT_REFERENCE_DATE, help="Ngày đối chiếu YYYY-MM-DD")
    parser.add_argument("--check-ticket", action="store_true", help="Kiểm chứng có đúng 1 ticket trong tickets.json")
    args = parser.parse_args()

    out = verify_return_request(
        order_id=args.order,
        is_defect=args.defect,
        target_sku=args.target_sku,
        reference_date=args.date,
        check_ticket=args.check_ticket,
    )
    print(json.dumps(out, ensure_ascii=False, indent=2))
    raise SystemExit(0 if out["verdict"] == "PASSED" else 1)


if __name__ == "__main__":
    main()
