"""FastAPI 服务：/health、/query（SSE 流式 / 非流式）。"""

from __future__ import annotations

import json
from contextlib import asynccontextmanager
from typing import Optional

from fastapi import FastAPI, Request
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from .agent import RAGAgent


class QueryRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=4096)
    mode: str = Field(default="auto", description="auto / rag / agent")
    stream: bool = Field(default=False)


class QueryResponse(BaseModel):
    answer: str
    mode: str
    sources: list = Field(default_factory=list)


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.agent = RAGAgent()
    await app.state.agent.connect_mcp()
    yield
    await app.state.agent.close_mcp()


app = FastAPI(title="AI RAG LangGraph", version="0.1.0", lifespan=lifespan)


@app.get("/api/v1/health")
async def health(request: Request):
    agent: RAGAgent = request.app.state.agent
    vectorstore = getattr(agent.retriever, "base_retriever", agent.retriever)
    return {
        "status": "healthy",
        "version": "0.1.0",
        "engine": "langgraph",
        "agent_mode": agent.agent_graph is not None,
        "mcp_connected": agent.mcp_manager.connected if agent.mcp_manager else False,
        "mcp_tools": len(agent.mcp_tools),
    }


@app.post("/api/v1/query", response_model=QueryResponse)
async def query(request: Request, req: QueryRequest):
    agent: RAGAgent = request.app.state.agent
    if req.stream:
        return StreamingResponse(
            _stream(request, req),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "Connection": "keep-alive",
                "X-Accel-Buffering": "no",
            },
        )
    result = await agent.answer(req.query, mode=req.mode)
    return QueryResponse(
        answer=result["answer"],
        mode=result["mode"],
        sources=result.get("sources", []),
    )


async def _stream(request: Request, req: QueryRequest):
    agent: RAGAgent = request.app.state.agent
    yield _sse({"event": "start"})
    try:
        async for token in agent.stream(req.query):
            yield _sse({"event": "token", "content": token})
        yield _sse({"event": "done"})
    except Exception as exc:
        yield _sse({"event": "error", "detail": str(exc)})
        yield _sse({"event": "done"})


def _sse(data: dict) -> str:
    return f"data: {json.dumps(data, ensure_ascii=False)}\n\n"


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("src.rag_agent.api:app", host="0.0.0.0", port=8000)
