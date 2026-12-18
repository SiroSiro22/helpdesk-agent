"""Tính năng #9: MCP Server & Client expose API đơn hàng / tồn kho / ticket qua chuẩn MCP."""

from src.mcp_service.client import MCP_REMOTE_TOOLS, MCPToolExecutor

__all__ = ["MCP_REMOTE_TOOLS", "MCPToolExecutor"]
