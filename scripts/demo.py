"""CLI 演示：RAG 与 Agent 两种模式。"""

from __future__ import annotations

import argparse
import asyncio
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.rag_agent.agent import RAGAgent  # noqa: E402


async def main() -> None:
    parser = argparse.ArgumentParser(description="AI RAG LangGraph 演示")
    parser.add_argument("--question", default="什么是RAG技术？")
    parser.add_argument("--mode", default="auto", choices=["auto", "rag", "agent"])
    parser.add_argument("--stream", action="store_true")
    args = parser.parse_args()

    agent = RAGAgent()
    print(f"引擎: LangGraph | Agent 模式可用: {agent.agent_graph is not None}")

    if args.stream:
        print("== 流式输出 ==")
        async for token in agent.stream(args.question):
            print(token, end="", flush=True)
        print()
        return

    result = await agent.answer(args.question, mode=args.mode)
    print(f"== 回答（{result['mode']}）==")
    print(result["answer"])
    if result.get("sources"):
        print(f"\n来源 {len(result['sources'])} 条:")
        for i, s in enumerate(result["sources"][:3], 1):
            print(f"  [{i}] {s.get('source', '')} score={s.get('rerank_score', '')}")


if __name__ == "__main__":
    asyncio.run(main())
