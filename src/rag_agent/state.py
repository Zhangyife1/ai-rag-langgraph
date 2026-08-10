"""LangGraph State 定义。"""

from __future__ import annotations

from typing import Annotated, List, TypedDict

from langchain_core.documents import Document
from langchain_core.messages import BaseMessage
from langgraph.graph.message import add_messages


class RAGState(TypedDict):
    """RAG 流水线状态。"""

    question: str
    docs: List[Document]
    context: str
    answer: str


class AgentState(TypedDict):
    """Agent 工具循环状态。"""

    messages: Annotated[List[BaseMessage], add_messages]
    answer: str
