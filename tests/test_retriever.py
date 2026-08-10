"""检索器测试（使用 FakeEmbeddings，不加载真实模型）。"""

from __future__ import annotations

from langchain_core.documents import Document
from langchain_core.embeddings import FakeEmbeddings

from src.rag_agent.config import Settings
from src.rag_agent.retriever import BM25RetrieverLang, build_retriever, load_raw_documents


DOCS = [
    Document(
        page_content="RAG 是检索增强生成技术，通过检索知识库减少幻觉。",
        metadata={"source": "a.md"},
    ),
    Document(
        page_content="FAISS 是向量检索库，支持大规模向量搜索。",
        metadata={"source": "a.md"},
    ),
    Document(
        page_content="BM25 是经典的稀疏检索算法，擅长关键词精确匹配。",
        metadata={"source": "b.md"},
    ),
]


def test_bm25_retriever_returns_relevant_doc():
    retriever = BM25RetrieverLang.from_documents(DOCS, k=3)
    docs = retriever.invoke("幻觉")
    assert docs
    assert docs[0].page_content == DOCS[0].page_content
    assert "bm25_score" in docs[0].metadata


def test_load_raw_documents(tmp_path):
    settings = Settings(raw_dir=tmp_path)
    md = tmp_path / "x.md"
    md.write_text("# 标题\n\n## 小节\n\n内容内容内容。", encoding="utf-8")
    docs = load_raw_documents(settings)
    assert docs
    assert docs[0].metadata.get("source") == "x.md"


def test_build_retriever_with_fake_embeddings(tmp_path):
    settings = Settings(
        index_dir=tmp_path,
        raw_dir=tmp_path,
        reranker_enabled=False,
        candidate_k=5,
        top_k=3,
    )
    retriever = build_retriever(settings, docs=DOCS, embedder=FakeEmbeddings(size=16))
    docs = retriever.invoke("幻觉")
    assert docs
