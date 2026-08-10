"""MCP Server：把本项目工具暴露给任意 MCP 客户端。

运行（stdio）：
    python -m src.rag_agent.mcp_server

暴露工具：knowledge_search / get_order_status / calculator。
"""

from __future__ import annotations

import sys
from pathlib import Path

from mcp.server.fastmcp import FastMCP

from .config import get_settings
from .retriever import build_retriever
from .tools import calculator_impl, knowledge_search_impl, order_status_impl

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


mcp = FastMCP("ai-rag-langgraph")

_retriever = None


def _get_retriever():
    global _retriever
    if _retriever is None:
        _retriever = build_retriever(get_settings())
    return _retriever


@mcp.tool()
def knowledge_search(query: str) -> str:
    """从企业知识库检索与 query 相关的资料，返回带来源的文本片段。"""
    return knowledge_search_impl(_get_retriever(), query)


@mcp.tool()
def get_order_status(order_id: str) -> str:
    """根据订单号查询订单状态。支持 A1001、A1002、A1003 等示例订单。"""
    return order_status_impl(order_id)


@mcp.tool()
def calculator(expression: str) -> str:
    """执行安全的数学计算，例如 '12*5+3' 或 '(10+5)/3'。"""
    return calculator_impl(expression)


if __name__ == "__main__":
    mcp.run(transport="stdio")
