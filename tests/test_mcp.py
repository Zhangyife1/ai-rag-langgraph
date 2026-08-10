"""MCP 适配层与工具纯实现测试。"""

from __future__ import annotations

from src.rag_agent.mcp_client import mcp_schema_to_model
from src.rag_agent.tools import calculator_impl, order_status_impl


def test_schema_to_model_required_and_optional():
    schema = {
        "type": "object",
        "properties": {
            "order_id": {"type": "string"},
            "count": {"type": "integer"},
            "note": {"type": "string"},
        },
        "required": ["order_id", "count"],
    }
    model = mcp_schema_to_model("test_tool", schema)
    instance = model(order_id="A1", count=2)
    assert instance.order_id == "A1"
    assert instance.count == 2
    assert instance.note is None


def test_pure_implementations():
    assert "顺丰" in order_status_impl("A1001")
    assert "未找到订单" in order_status_impl("X1")
    assert "= 63" in calculator_impl("12*5+3")
    assert "计算失败" in calculator_impl("os.system('x')")
