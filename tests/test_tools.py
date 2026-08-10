"""工具函数测试。"""

from __future__ import annotations

from langchain_core.documents import Document

from src.rag_agent.tools import build_knowledge_search, calculator, get_order_status


def test_calculator_safe_eval():
    assert "= 63" in calculator.invoke("12*5+3")
    assert "= 5" in calculator.invoke("(10+5)/3")
    assert "计算失败" in calculator.invoke("__import__('os').system('echo hi')")


def test_order_status_mock():
    assert "顺丰" in get_order_status.invoke("A1001")
    assert "未找到订单" in get_order_status.invoke("X9999")


def test_knowledge_search_returns_sources():
    docs = [
        Document(page_content="RAG 是检索增强生成技术。", metadata={"source": "a.md"}),
        Document(page_content="LangGraph 用于编排 Agent。", metadata={"source": "b.md"}),
    ]

    class FakeRetriever:
        def invoke(self, query):
            return docs

    tool = build_knowledge_search(FakeRetriever())
    text = tool.invoke("什么是RAG")
    assert "a.md" in text
    assert "检索增强生成" in text


def test_knowledge_search_empty():
    class FakeRetriever:
        def invoke(self, query):
            return []

    tool = build_knowledge_search(FakeRetriever())
    assert "没有找到" in tool.invoke("不存在的问题")
