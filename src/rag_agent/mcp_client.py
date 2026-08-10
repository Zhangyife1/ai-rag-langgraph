"""MCP Client 适配层：让 LangGraph Agent 外接任意 MCP Server 的工具。

支持 stdio 传输（本地子进程）；把 MCP 工具（JSON Schema）转换为
LangChain StructuredTool，可直接加入 ToolNode。
"""

from __future__ import annotations

import json
import os
import sys
from contextlib import suppress
from pathlib import Path
from typing import Any, Dict, List, Optional

from langchain_core.tools import BaseTool, StructuredTool
from pydantic import BaseModel, create_model

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


_JSON_TYPE_MAP = {
    "string": (str, ...),
    "integer": (int, ...),
    "number": (float, ...),
    "boolean": (bool, ...),
}


def mcp_schema_to_model(name: str, schema: Dict[str, Any]) -> type[BaseModel]:
    """把 MCP 工具 inputSchema（JSON Schema）转成 Pydantic 模型。"""
    properties = schema.get("properties", {}) or {}
    required = set(schema.get("required", []) or [])
    fields: Dict[str, Any] = {}
    for prop_name, prop in properties.items():
        json_type = prop.get("type", "string")
        py_type, _default = _JSON_TYPE_MAP.get(json_type, (str, ...))
        fields[prop_name] = (
            py_type,
            ... if prop_name in required else None,
        )
    return create_model(f"MCP_{name}", **fields)


class MCPClientManager:
    """管理一组 MCP Server 连接，暴露 LangChain 工具列表。"""

    def __init__(self, servers: Optional[Dict[str, Dict[str, Any]]] = None) -> None:
        self.servers: Dict[str, Dict[str, Any]] = servers or {}
        self._contexts: List[Any] = []
        self._sessions: List[Any] = []
        self._tools: List[BaseTool] = []
        self._connected = False

    @property
    def connected(self) -> bool:
        return self._connected

    async def connect(self) -> None:
        """连接所有配置的 MCP Server 并加载工具。"""
        if self._connected:
            return
        from mcp import ClientSession, StdioServerParameters
        from mcp.client.stdio import stdio_client

        for name, server in self.servers.items():
            command = server.get("command", sys.executable)
            args = server.get("args", [])
            env = dict(os.environ)
            env.update(server.get("env", {}) or {})
            params = StdioServerParameters(
                command=command,
                args=args,
                env=env,
                cwd=server.get("cwd"),
            )
            context = stdio_client(params)
            self._contexts.append(context)
            read, write = await context.__aenter__()
            session = ClientSession(read, write)
            self._sessions.append(session)
            await session.__aenter__()
            await session.initialize()
            listed = await session.list_tools()
            for mcp_tool in listed.tools:
                schema = dict(mcp_tool.inputSchema or {})
                tool = self._to_langchain_tool(
                    name,
                    mcp_tool.name,
                    mcp_tool.description or "",
                    schema,
                    session,
                )
                self._tools.append(tool)
        self._connected = True

    @staticmethod
    def _to_langchain_tool(
        server_name: str,
        tool_name: str,
        description: str,
        schema: Dict[str, Any],
        session: Any,
    ) -> BaseTool:
        args_schema = mcp_schema_to_model(tool_name, schema)

        async def _call(**kwargs: Any) -> str:
            result = await session.call_tool(tool_name, arguments=kwargs)
            return _extract_text(result)

        return StructuredTool.from_function(
            coroutine=_call,
            name=f"{server_name}__{tool_name}",
            description=description or f"MCP 工具 {tool_name}",
            args_schema=args_schema,
        )

    async def get_tools(self) -> List[BaseTool]:
        if not self._connected:
            await self.connect()
        return list(self._tools)

    async def close(self) -> None:
        for session in self._sessions:
            with suppress(Exception):
                await session.__aexit__(None, None, None)
        for context in self._contexts:
            with suppress(Exception):
                await context.__aexit__(None, None, None)
        self._sessions.clear()
        self._contexts.clear()
        self._tools.clear()
        self._connected = False


def _extract_text(result: Any) -> str:
    """从 MCP CallToolResult 中提取文本。"""
    content = getattr(result, "content", None) or []
    parts = []
    for item in content:
        text = getattr(item, "text", None)
        if text:
            parts.append(str(text))
    if not parts:
        structured = getattr(result, "structuredContent", None)
        if structured:
            parts.append(json.dumps(structured, ensure_ascii=False))
    return "\n".join(parts) or "（MCP 工具无返回内容）"
