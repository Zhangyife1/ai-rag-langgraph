"""Agent 工具：知识检索 / 计算器 / 订单查询。"""

from __future__ import annotations

import ast
import operator
from typing import Any

from langchain_core.tools import tool


def knowledge_search_impl(retriever: Any, query: str) -> str:
    """知识库检索纯实现（LangChain 工具与 MCP 工具共用）。"""
    docs = retriever.invoke(query)
    if not docs:
        return "知识库中没有找到相关内容。"
    blocks = []
    for i, doc in enumerate(docs[:5], 1):
        source = doc.metadata.get("source", "unknown")
        blocks.append(f"[{i}]（来源：{source}）\n{doc.page_content}")
    return "\n\n".join(blocks)


def build_knowledge_search(retriever: Any):
    """创建知识库检索 LangChain 工具（闭包注入检索器）。"""

    @tool
    def knowledge_search(query: str) -> str:
        """从企业知识库检索与 query 相关的资料，返回带来源的文本片段。"""
        return knowledge_search_impl(retriever, query)

    return knowledge_search


_ORDER_DB = {
    "A1001": "已发货，承运商顺丰速运，运单号 SF1234567890，预计 2 天内送达。",
    "A1002": "待支付，请尽快完成支付，超时 24 小时订单将自动取消。",
    "A1003": "已签收，签收时间 2026-08-01 18:30。",
}


@tool
def get_order_status(order_id: str) -> str:
    """根据订单号查询订单状态。支持 A1001、A1002、A1003 等示例订单。"""
    return order_status_impl(order_id)


def order_status_impl(order_id: str) -> str:
    """订单查询纯实现。"""
    return _ORDER_DB.get(order_id.upper(), f"未找到订单 {order_id}，请核对订单号。")


_OPERATORS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.Pow: operator.pow,
    ast.USub: operator.neg,
}


@tool
def calculator(expression: str) -> str:
    """执行安全的数学计算，例如 '12*5+3' 或 '(10+5)/3'。"""
    return calculator_impl(expression)


def calculator_impl(expression: str) -> str:
    """计算器纯实现。"""
    try:
        tree = ast.parse(expression, mode="eval")
        result = _safe_eval(tree.body)
        return f"{expression} = {result}"
    except Exception as exc:
        return f"计算失败：{exc}"


def _safe_eval(node: ast.AST) -> float:
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return node.value
    if isinstance(node, ast.BinOp) and type(node.op) in _OPERATORS:
        return _OPERATORS[type(node.op)](_safe_eval(node.left), _safe_eval(node.right))
    if isinstance(node, ast.UnaryOp) and type(node.op) in _OPERATORS:
        return _OPERATORS[type(node.op)](_safe_eval(node.operand))
    raise ValueError("不支持的表达式")


def build_tools(retriever: Any) -> list:
    return [build_knowledge_search(retriever), get_order_status, calculator]
