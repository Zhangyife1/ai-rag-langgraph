"""LangGraph 图测试（桩组件）。"""

from __future__ import annotations

import pytest
from langchain_core.documents import Document
from langchain_core.retrievers import BaseRetriever
from langchain_core.callbacks import CallbackManagerForRetrieverRun
from langchain_core.runnables import RunnableLambda

from src.rag_agent.agent import RAGAgent
from src.rag_agent.config import Settings
from src.rag_agent.llm import stub_answer
from src.rag_agent.graph import build_rag_graph


class FakeRetriever(BaseRetriever):
    docs: list

    def _get_relevant_documents(
        self, query: str, *, run_manager=None
    ) -> list:
        return self.docs


def _stub_llm():
    return RunnableLambda(stub_answer)


@pytest.mark.asyncio
async def test_rag_graph_ainvoke():
    retriever = FakeRetriever(
        docs=[
            Document(
                page_content="RAG 是检索增强生成技术。",
                metadata={"source": "a.md"},
            )
        ]
    )
    graph = build_rag_graph(retriever, _stub_llm(), top_k=3)
    result = await graph.ainvoke({"question": "什么是RAG？"})
    assert result["answer"]
    assert "占位回答" in result["answer"]
    assert result["docs"][0].page_content.startswith("RAG")
    assert "RAG 是检索增强生成技术" in result["context"]


@pytest.mark.asyncio
async def test_rag_graph_stream():
    retriever = FakeRetriever(
        docs=[Document(page_content="内容", metadata={"source": "a.md"})]
    )
    graph = build_rag_graph(retriever, _stub_llm(), top_k=3)
    events = [e async for e in graph.astream_events(
        {"question": "问题"}, version="v2"
    )]
    assert events


@pytest.mark.asyncio
async def test_agent_falls_back_to_rag_without_key():
    settings = Settings(
        llm_api_key="sk-placeholder",
        tools_enabled=True,
        reranker_enabled=False,
    )
    retriever = FakeRetriever(
        docs=[Document(page_content="知识库内容", metadata={"source": "a.md"})]
    )
    agent = RAGAgent(settings=settings, retriever=retriever)
    assert agent.agent_graph is None
    result = await agent.answer("什么是RAG？", mode="auto")
    assert result["mode"] == "rag"
    assert result["answer"]
    assert result["sources"]
    assert result["sources"][0]["content"].startswith("知识库内容")
