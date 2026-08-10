"""MCP 演示：把本项目自己的 MCP Server 作为外部服务接入 MCP Client。

演示内容：
1. 通过 stdio 连接本地 MCP Server（src/rag_agent/mcp_server.py）
2. 列出并调用其工具（get_order_status / calculator / knowledge_search）
3. （可选，需 LLM Key）把 MCP 工具注入 LangGraph Agent 的 ToolNode
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.rag_agent.mcp_client import MCPClientManager  # noqa: E402


def _demo_server() -> dict:
    return {
        "command": sys.executable,
        "args": ["-m", "src.rag_agent.mcp_server"],
        "cwd": str(REPO_ROOT),
        "env": {
            "HF_HUB_OFFLINE": "1",
            "HF_HUB_DISABLE_TELEMETRY": "1",
            "PYTHONIOENCODING": "utf-8",
        },
    }


def parse_args(raw: str) -> dict:
    """兼容 JSON 与 key=value 两种参数格式。"""
    try:
        return json.loads(raw)
    except Exception:
        result = {}
        for part in raw.split(","):
            if "=" in part:
                key, value = part.split("=", 1)
                result[key.strip()] = value.strip()
        return result


async def main() -> None:
    parser = argparse.ArgumentParser(description="MCP 接入演示")
    parser.add_argument(
        "--tool",
        default="get_order_status",
        choices=["list", "get_order_status", "calculator", "knowledge_search"],
    )
    parser.add_argument("--args", default='{"order_id": "A1001"}')
    parser.add_argument("--agent", action="store_true", help="把 MCP 工具注入 LangGraph Agent")
    parser.add_argument("--question", default="帮我查询订单 A1001 的状态")
    args = parser.parse_args()

    manager = MCPClientManager({"demo": _demo_server()})
    await manager.connect()
    tools = await manager.get_tools()
    by_name = {t.name: t for t in tools}
    print(f"MCP 已连接，工具列表: {list(by_name)}")

    if args.tool == "list":
        await manager.close()
        return

    name = f"demo__{args.tool}"
    if name in by_name:
        tool_args = parse_args(args.args)
        print(f"\n== 调用 MCP 工具 {name} ==")
        print("参数:", tool_args)
        print("结果:", await by_name[name].ainvoke(tool_args))
    else:
        print(f"工具不存在: {name}")

    if args.agent:
        print("\n== 把 MCP 工具注入 LangGraph Agent ==")
        from src.rag_agent.agent import RAGAgent
        from src.rag_agent.config import get_settings

        agent = RAGAgent(settings=get_settings())
        agent.mcp_tools = tools
        agent.refresh_agent_graph()
        if agent.agent_graph is None:
            print("Agent 模式需要配置 LLM_API_KEY（当前为占位模式）")
        else:
            result = await agent.answer(args.question, mode="agent")
            print("Agent 回答:", result["answer"])

    await manager.close()


if __name__ == "__main__":
    asyncio.run(main())
