# AI RAG LangGraph

LangChain + LangGraph RAG 项目。
参考实现：[enterprise-rag-system](https://github.com/Zhangyifei1/enterprise-rag-system)（自研版），
本仓库用框架原生能力重写编排、检索、Agent 与流式链路。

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
