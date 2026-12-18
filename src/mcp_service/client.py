"""MCP Client adapter triển khai giao diện ToolExecutor để Agent gọi Tool qua MCP thay vì import trực tiếp."""

from __future__ import annotations

import asyncio
import json
import os
import sys
from pathlib import Path
from typing import Any

from mcp import ClientSession
from mcp.client.stdio import StdioServerParameters, stdio_client

from src.config import (
    DEFAULT_AUDIT_LOG_FILE,
    INVENTORY_FILE,
    ORDERS_FILE,
    POLICIES_DIR,
    PROJECT_ROOT,
    REFUNDS_FILE,
    TICKETS_FILE,
)
from src.memory import CustomerMemoryStore
from src.rag.indexer import DEFAULT_POLICY_INDEX_FILE
from src.skills import DEFAULT_SKILLS_DIR
from src.tools import LocalToolExecutor
from src.workflows.refund_graph import DEFAULT_REFUND_CHECKPOINT_DB

MCP_REMOTE_TOOLS: frozenset[str] = frozenset(
    {
        "siro_lookup_order",
        "siro_lookup_inventory",
        "siro_create_ticket",
    }
)


def _extract_json_from_mcp_result(result: Any) -> dict[str, Any]:
    """Đọc payload JSON từ kết quả `session.call_tool(...)` của MCP 2.x."""
    if getattr(result, "isError", False):
        texts = [getattr(c, "text", str(c)) for c in (getattr(result, "content", None) or [])]
        return {
            "ok": False,
            "error": "mcp_tool_error",
            "hint": " ".join(texts) or "Lỗi thực thi tool trên MCP Server.",
        }
    for block in getattr(result, "content", None) or []:
        text = getattr(block, "text", None)
        if text:
            try:
                parsed = json.loads(text)
                if isinstance(parsed, dict):
                    return parsed
            except json.JSONDecodeError:
                return {"ok": True, "message": text}
    return {"ok": False, "error": "empty_mcp_response", "hint": "MCP Server không trả về dữ liệu."}


class MCPToolExecutor:
    """Thực thi các API đơn hàng/tồn kho/ticket qua MCP Server (stdio), giữ nguyên giao diện ToolExecutor."""

    def __init__(
        self,
        *,
        orders_file: Path = ORDERS_FILE,
        inventory_file: Path = INVENTORY_FILE,
        tickets_file: Path = TICKETS_FILE,
        refunds_file: Path = REFUNDS_FILE,
        checkpoint_db: Path = DEFAULT_REFUND_CHECKPOINT_DB,
        audit_log_file: Path | None = DEFAULT_AUDIT_LOG_FILE,
        policies_dir: Path = POLICIES_DIR,
        policy_index_file: Path = DEFAULT_POLICY_INDEX_FILE,
        skills_dir: Path = DEFAULT_SKILLS_DIR,
        memory_store: CustomerMemoryStore | None = None,
        customer_id: str | None = None,
        allowed_customer_id: str | None = None,
        session_id: str = "agent-session",
        python_executable: str | None = None,
    ) -> None:
        self.orders_file = Path(orders_file)
        self.inventory_file = Path(inventory_file)
        self.tickets_file = Path(tickets_file)
        self.allowed_customer_id = allowed_customer_id
        self.python_executable = python_executable or sys.executable
        self._local_fallback = LocalToolExecutor(
            orders_file=self.orders_file,
            inventory_file=self.inventory_file,
            tickets_file=self.tickets_file,
            refunds_file=refunds_file,
            checkpoint_db=checkpoint_db,
            audit_log_file=audit_log_file,
            policies_dir=policies_dir,
            policy_index_file=policy_index_file,
            skills_dir=skills_dir,
            memory_store=memory_store,
            customer_id=customer_id,
            allowed_customer_id=allowed_customer_id,
            session_id=session_id,
        )

    def _server_params(self) -> StdioServerParameters:
        env = dict(os.environ)
        env["SIRO_ORDERS_FILE"] = str(self.orders_file)
        env["SIRO_INVENTORY_FILE"] = str(self.inventory_file)
        env["SIRO_TICKETS_FILE"] = str(self.tickets_file)
        env["PYTHONPATH"] = str(PROJECT_ROOT)
        return StdioServerParameters(
            command=self.python_executable,
            args=["-m", "src.mcp_service.server"],
            env=env,
            cwd=str(PROJECT_ROOT),
        )

    async def _list_tools_async(self) -> list[str]:
        async with stdio_client(self._server_params()) as (read, write):
            async with ClientSession(read, write) as session:
                await session.initialize()
                resp = await session.list_tools()
                return [t.name for t in resp.tools]

    def list_remote_tools(self) -> list[str]:
        """Khám phá danh sách tool mà MCP Server đang expose."""
        return asyncio.run(self._list_tools_async())

    async def _call_tool_async(self, tool_name: str, arguments: dict[str, Any]) -> dict[str, Any]:
        async with stdio_client(self._server_params()) as (read, write):
            async with ClientSession(read, write) as session:
                await session.initialize()
                result = await session.call_tool(tool_name, arguments=arguments)
                return _extract_json_from_mcp_result(result)

    def execute(self, tool_name: str, arguments: dict[str, Any] | str) -> dict[str, Any]:
        if tool_name not in MCP_REMOTE_TOOLS:
            return self._local_fallback.execute(tool_name, arguments)

        try:
            parsed = json.loads(arguments) if isinstance(arguments, str) else dict(arguments)
            if not isinstance(parsed, dict):
                return {
                    "ok": False,
                    "error": "invalid_arguments_type",
                    "hint": "Tham số tool phải là một JSON object (dict).",
                }
        except json.JSONDecodeError as err:
            return {
                "ok": False,
                "error": "invalid_json_arguments",
                "hint": f"JSON tham số bị lỗi cú pháp ({err.msg}). Hãy gửi lại JSON hợp lệ.",
            }

        # Đảm bảo cô lập phiên luôn được thực thi kể cả khi gọi qua MCP Server
        if tool_name in {"siro_lookup_order", "siro_create_ticket"} and self.allowed_customer_id:
            parsed["allowed_customer_id"] = self.allowed_customer_id

        try:
            out = asyncio.run(self._call_tool_async(tool_name, parsed))
            out.setdefault("transport", "mcp")
            return out
        except Exception as err:
            return {
                "ok": False,
                "error": "mcp_transport_error",
                "hint": f"Không thể gọi '{tool_name}' qua MCP Server ({err}). Hãy báo rõ cho khách hoặc thử lại.",
            }
