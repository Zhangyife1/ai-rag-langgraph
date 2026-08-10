# AI RAG LangGraph

> 面向 1-2 年 AI 应用工程师的 LangChain + LangGraph 重构版 RAG 项目。
> 参考实现：[enterprise-rag-system](https://github.com/Zhangyifei1/enterprise-rag-system)（自研版），
> 本仓库用框架原生能力重写编排、检索、Agent 与流式链路。

## 架构

```mermaid
flowchart TD
    START --> R[retrieve: 混合检索]
    R --> C[rerank: Cross-Encoder 精排]
    C --> P[build_prompt: 上下文+Prompt]
    P --> G[generate: LLM 生成]
    G --> END
```

Agent 模式（需配置 LLM API Key）：

```mermaid
flowchart TD
    START --> A[agent: LLM 决策]
    A -->|tool_calls| T[tools: ToolNode]
    T --> A
    A -->|no tool_calls| F[generate: 综合回答]
    F --> END
```

## 技术栈

| 层 | 选型 | 说明 |
|---|---|---|
| 编排 | LangGraph StateGraph | RAG 流水线（retrieve -> rerank -> generate）与 Agent 工具循环 |
| 管道 | LangChain Retriever / LCEL | 自研 HybridRetriever 实现 BaseRetriever 接口（RRF 融合） |
| 稠密检索 | FAISS + BGE-large-zh (HuggingFaceEmbeddings) | 向量索引本地持久化 |
| 稀疏检索 | rank-bm25 + jieba（自研 Retriever） | 关键词精确匹配 |
| 重排 | sentence-transformers CrossEncoder（自研 Compressor） | LangGraph 显式 rerank 节点 |
| LLM | langchain-openai ChatOpenAI | OpenAI 兼容（DeepSeek/通义）；无 Key 自动降级 |
| 服务 | FastAPI + SSE | 流式与非流式问答 |

## 快速开始

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
pip install -r requirements.txt

cp .env.example .env   # 填入 LLM_API_KEY（可选，不填走占位模式）

# 1. 导入文档（构建 FAISS + BM25 索引）
python scripts/ingest.py

# 2. CLI 演示
python scripts/demo.py --question "什么是RAG技术？"
python scripts/demo.py --question "帮我查询订单 A1001 的状态" --mode auto

# 3. 启动服务
uvicorn src.rag_agent.api:app --port 8000

# 4. 测试
pytest tests/ -q
```

> 面试演示建议设置 `HF_HUB_OFFLINE=1`（模型已本地缓存时跳过网络检查，避免无谓重试延迟）：
> PowerShell：`$env:HF_HUB_OFFLINE = "1"`；Linux/macOS：`export HF_HUB_OFFLINE=1`

## MCP 扩展（双方向）

本项目同时实现 MCP 的**客户端**与**服务端**两个方向：

**1. MCP Server（本项目工具对外暴露）**

```bash
python -m src.rag_agent.mcp_server    # stdio 传输
```

暴露 `knowledge_search` / `get_order_status` / `calculator` 三个工具，
任意 MCP 客户端（Claude、其他 Agent 框架）都可以调用。

**2. MCP Client（外接任意 MCP Server）**

`src/rag_agent/mcp_client.py` 把 MCP 工具（JSON Schema）转换为 LangChain
`StructuredTool`，可注入 LangGraph Agent 的 `ToolNode`：

```python
from src.rag_agent.mcp_client import MCPClientManager

manager = MCPClientManager({
    "demo": {"command": "python", "args": ["-m", "src.rag_agent.mcp_server"]}
})
await manager.connect()
tools = await manager.get_tools()     # -> List[BaseTool]
```

演示（自连自测，无需 LLM Key）：

```bash
python scripts/demo_mcp.py --tool get_order_status --args "order_id=A1001"
python scripts/demo_mcp.py --tool calculator --args "expression=12*5+3"
python scripts/demo_mcp.py --agent --question "帮我查询订单 A1001 的状态"
```

> `--args` 支持 JSON 或 `key=value` 两种格式；PowerShell 下推荐 `key=value` 避免引号转义问题。

## RAGAS 评测

评测依赖与主环境（langchain 1.x）隔离，使用独立虚拟环境：

```bash
python -m venv evalvenv
evalvenv\Scripts\activate
pip install -r requirements-eval.txt

# 先启动 RAG 服务（另一个终端）
uvicorn src.rag_agent.api:app --port 8000

# 运行正式评测（12 题，四类问题）
evalvenv\Scripts\python scripts/evaluate.py \
  --test-file data/testset_eval.json --api-url http://localhost:8000
```

评测 LLM 通过环境变量配置（默认复用 `LLM_*`）：`LLM_EVAL_MODEL` /
`LLM_EVAL_BASE_URL` / `LLM_EVAL_API_KEY`，支持 OpenAI / DeepSeek / 通义等
OpenAI 兼容接口。报告输出到 `reports/eval/`（已 gitignore，不入库）。

## 目录

```
src/rag_agent/
├── config.py        # 环境变量配置
├── llm.py           # ChatOpenAI / 占位 LLM
├── prompts.py       # ChatPromptTemplate（RAG + Agent）
├── retriever.py     # 混合检索（Ensemble + 压缩）
├── compressors.py   # BGE CrossEncoder 重排 Compressor
├── tools.py         # Agent 工具（知识检索/计算器/订单查询）
├── state.py         # LangGraph State 定义
├── graph.py         # RAG Graph + Agent Graph
├── agent.py         # RAGAgent 门面（answer / stream）
└── api.py           # FastAPI 服务
```

## 面试要点速记

- 为什么自研稀疏检索 Retriever 与 HybridRetriever：LangChain 1.x 已把 EnsembleRetriever
  移入 legacy 包，这里用相同思路实现 BaseRetriever 接口（RRF 融合），既保留可控性又符合框架接口；
- 为什么用 LangGraph：状态显式化、可断点/回放/分支，Agent 工具循环是框架最典型的场景；
- 为什么保留自研重排 Compressor：LangChain 的扩展点（BaseDocumentCompressor）就是为这类定制设计的。
