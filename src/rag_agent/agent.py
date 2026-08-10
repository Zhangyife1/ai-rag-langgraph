"""RAGAgent 门面：统一 answer / stream 接口。"""

from __future__ import annotations

from typing import Any, AsyncIterator, Dict, Optional

from langchain_core.messages import HumanMessage

from .config import Settings, get_settings
from .compressors import BGERerankCompressor
from .graph import build_agent_graph, build_rag_graph
from .llm import build_chat_model, is_real_llm
from .retriever import build_retriever
from .tools import build_tools


class RAGAgent:
    """LangChain + LangGraph 版 RAG / Agent 门面。"""

    def __init__(
        self,
        *,
        settings: Optional[Settings] = None,
        retriever: Any = None,
        llm: Any = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.retriever = retriever or build_retriever(self.settings)
        self.llm = llm or build_chat_model(self.settings)
        self.reranker = (
            BGERerankCompressor(
                model_name=self.settings.reranker_model,
                top_n=self.settings.top_k,
            )
            if self.settings.reranker_enabled
            else None
        )
        self.rag_graph = build_rag_graph(
            self.retriever,
            self.llm,
            reranker=self.reranker,
            top_k=self.settings.top_k,
        )
        self.tools = build_tools(self.retriever) if self.settings.tools_enabled else []
        self.agent_graph = (
            build_agent_graph(self.llm, self.tools, max_steps=self.settings.max_agent_steps)
            if is_real_llm(self.llm)
            else None
        )

    async def answer(
        self,
        question: str,
        *,
        mode: str = "auto",
    ) -> Dict[str, Any]:
        """回答问题。mode: auto / rag / agent。"""
        if mode == "auto":
            mode = "agent" if self.agent_graph is not None else "rag"

        if mode == "agent":
            result = await self.agent_graph.ainvoke(
                {"messages": [HumanMessage(content=question)]}
            )
            return {
                "answer": result["answer"],
                "sources": [],
                "mode": "agent",
            }

        result = await self.rag_graph.ainvoke({"question": question})
        return {
            "answer": result["answer"],
            "sources": [dict(d.metadata) for d in result["docs"]],
            "context": result.get("context", ""),
            "mode": "rag",
        }

    async def stream(self, question: str) -> AsyncIterator[str]:
        """SSE 式流式输出（RAG 模式）。"""
        emitted = False
        async for event in self.rag_graph.astream_events(
            {"question": question}, version="v2"
        ):
            if event["event"] == "on_chat_model_stream":
                chunk = event["data"].get("chunk")
                content = getattr(chunk, "content", "") if chunk else ""
                if content:
                    emitted = True
                    yield content
        if not emitted:
            result = await self.rag_graph.ainvoke({"question": question})
            yield result["answer"]
