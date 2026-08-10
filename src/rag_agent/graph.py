"""LangGraph 图：RAG 流水线 + Agent 工具循环。"""

from __future__ import annotations

import asyncio
from typing import Any, Dict, List

from langchain_core.documents import Document
from langchain_core.messages import AIMessage, HumanMessage
from langgraph.graph import END, START, StateGraph
from langgraph.prebuilt import ToolNode

from .prompts import AGENT_SYSTEM, RAG_PROMPT
from .state import AgentState, RAGState


def format_docs(docs: List[Document]) -> str:
    blocks = []
    for i, doc in enumerate(docs, 1):
        source = doc.metadata.get("source", "unknown")
        blocks.append(f"[{i}]（来源：{source}）\n{doc.page_content}")
    return "\n\n".join(blocks)


def build_rag_graph(
    retriever: Any,
    llm: Any,
    *,
    reranker: Any = None,
    top_k: int = 5,
):
    """RAG 流水线：retrieve -> rerank(可选) -> generate。"""

    async def retrieve(state: RAGState) -> Dict[str, Any]:
        return {"docs": await retriever.ainvoke(state["question"])}

    async def rerank(state: RAGState) -> Dict[str, Any]:
        docs = await asyncio.to_thread(
            reranker.compress_documents,
            state["docs"],
            state["question"],
        )
        return {"docs": list(docs)[:top_k]}

    async def generate(state: RAGState) -> Dict[str, Any]:
        context = format_docs(state["docs"])
        prompt = RAG_PROMPT.invoke(
            {"context": context, "question": state["question"]}
        )
        response = await llm.ainvoke(prompt)
        answer = response.content if hasattr(response, "content") else str(response)
        return {"answer": answer, "context": context}

    graph = StateGraph(RAGState)
    graph.add_node("retrieve", retrieve)
    if reranker is not None:
        graph.add_node("rerank", rerank)
    graph.add_node("generate", generate)
    graph.add_edge(START, "retrieve")
    if reranker is not None:
        graph.add_edge("retrieve", "rerank")
        graph.add_edge("rerank", "generate")
    else:
        graph.add_edge("retrieve", "generate")
    graph.add_edge("generate", END)
    return graph.compile()


def build_agent_graph(llm: Any, tools: List[Any], *, max_steps: int = 5):
    """Agent 工具循环：agent(决策) <-> tools(执行)，无工具调用时生成最终答案。"""
    llm_with_tools = llm.bind_tools(tools)
    tool_node = ToolNode(tools)

    async def agent(state: AgentState) -> Dict[str, Any]:
        messages = [
            ("system", AGENT_SYSTEM),
            *state["messages"],
        ]
        response = await llm_with_tools.ainvoke(messages)
        return {"messages": [response]}

    async def generate(state: AgentState) -> Dict[str, Any]:
        last = state["messages"][-1]
        answer = getattr(last, "content", "") or str(last)
        return {"answer": answer}

    def should_continue(state: AgentState) -> str:
        last = state["messages"][-1]
        return "tools" if getattr(last, "tool_calls", None) else "generate"

    graph = StateGraph(AgentState)
    graph.add_node("agent", agent)
    graph.add_node("tools", tool_node)
    graph.add_node("generate", generate)
    graph.add_edge(START, "agent")
    graph.add_conditional_edges(
        "agent",
        should_continue,
        {"tools": "tools", "generate": "generate"},
    )
    graph.add_edge("tools", "agent")
    graph.add_edge("generate", END)
    return graph.compile()
