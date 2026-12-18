"""MCP Server expose API đơn hàng, tồn kho và tạo ticket của SiroTech qua stdio transport.

Chạy độc lập:
  uv run python -m src.mcp_service.server
"""

from __future__ import annotations

import json
import os
from pathlib import Path

from mcp.server.mcpserver import MCPServer

from src.config import INVENTORY_FILE, ORDERS_FILE, TICKETS_FILE
from src.tools import siro_create_ticket, siro_lookup_inventory, siro_lookup_order

mcp_server = MCPServer("sirotech-orders")


def _resolve_file(env_name: str, default_path: Path) -> Path:
    raw = (os.getenv(env_name) or "").strip()
    return Path(raw) if raw else default_path


@mcp_server.tool(name="siro_lookup_order")
def mcp_lookup_order(
    order_id: str | None = None,
    phone: str | None = None,
    allowed_customer_id: str | None = None,
) -> str:
    """Tra cứu đơn hàng SiroTech theo order_id hoặc phone qua MCP Server."""
    res = siro_lookup_order(
        order_id=order_id,
        phone=phone,
        orders_file=_resolve_file("SIRO_ORDERS_FILE", ORDERS_FILE),
        allowed_customer_id=allowed_customer_id,
    )
    return json.dumps(res, ensure_ascii=False)


@mcp_server.tool(name="siro_lookup_inventory")
def mcp_lookup_inventory(
    query: str,
    only_in_stock: bool = False,
    limit: int = 5,
) -> str:
    """Tra cứu tồn kho & giá sản phẩm SiroTech qua MCP Server."""
    res = siro_lookup_inventory(
        query=query,
        only_in_stock=only_in_stock,
        limit=limit,
        inventory_file=_resolve_file("SIRO_INVENTORY_FILE", INVENTORY_FILE),
    )
    return json.dumps(res, ensure_ascii=False)


@mcp_server.tool(name="siro_create_ticket")
def mcp_create_ticket(
    order_id: str,
    issue_type: str,
    note: str,
    idempotency_key: str,
    phone: str | None = None,
    allowed_customer_id: str | None = None,
) -> str:
    """Tạo phiếu hỗ trợ khách hàng (chống trùng idempotency_key) qua MCP Server."""
    res = siro_create_ticket(
        order_id=order_id,
        issue_type=issue_type,
        note=note,
        idempotency_key=idempotency_key,
        phone=phone,
        orders_file=_resolve_file("SIRO_ORDERS_FILE", ORDERS_FILE),
        tickets_file=_resolve_file("SIRO_TICKETS_FILE", TICKETS_FILE),
        allowed_customer_id=allowed_customer_id,
    )
    return json.dumps(res, ensure_ascii=False)


def main() -> None:
    mcp_server.run(transport="stdio")


if __name__ == "__main__":
    main()
