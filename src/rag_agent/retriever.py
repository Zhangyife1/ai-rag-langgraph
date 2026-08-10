"""混合检索：FAISS 稠密 + BM25 稀疏，RRF 融合（自研 BaseRetriever 实现）。"""

from __future__ import annotations

import json
import asyncio
from pathlib import Path
from typing import Any, List, Optional

import jieba
from langchain_core.documents import Document
from langchain_core.retrievers import BaseRetriever
from langchain_core.callbacks import CallbackManagerForRetrieverRun
from langchain_text_splitters import MarkdownHeaderTextSplitter, RecursiveCharacterTextSplitter

from .config import Settings


def load_raw_documents(settings: Settings) -> List[Document]:
    """加载 data/raw 下的 Markdown 文档并按标题层级分块。"""
    header_splitter = MarkdownHeaderTextSplitter(
        headers_to_split_on=[("#", "H1"), ("##", "H2"), ("###", "H3")]
    )
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=512,
        chunk_overlap=128,
        separators=["\n\n", "\n", "。", "！", "？", " ", ""],
    )
    docs: List[Document] = []
    for path in sorted(settings.raw_dir.glob("*.md")):
        text = path.read_text(encoding="utf-8")
        for section in header_splitter.split_text(text):
            for chunk in text_splitter.split_text(section.page_content):
                docs.append(
                    Document(
                        page_content=chunk,
                        metadata={
                            **section.metadata,
                            "source": path.name,
                        },
                    )
                )
    return docs


def build_embedder():
    from langchain_huggingface import HuggingFaceEmbeddings

    return HuggingFaceEmbeddings(
        model_name="BAAI/bge-large-zh-v1.5",
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True},
    )


def build_vectorstore(
    docs: List[Document], settings: Settings, embedder: Any = None
):
    """构建或加载 FAISS 索引。"""
    from langchain_community.vectorstores import FAISS

    embedder = embedder or build_embedder()
    faiss_dir = settings.index_dir / "faiss"
    if faiss_dir.exists():
        return FAISS.load_local(
            str(faiss_dir),
            embedder,
            allow_dangerous_deserialization=True,
        )
    vectorstore = FAISS.from_documents(docs, embedder)
    faiss_dir.mkdir(parents=True, exist_ok=True)
    vectorstore.save_local(str(faiss_dir))
    return vectorstore


class BM25RetrieverLang(BaseRetriever):
    """自研 BM25 Retriever：rank-bm25 + jieba，实现 LangChain Retriever 接口。"""

    docs: List[Document]
    k: int = 10

    _bm25: Any = None
    _corpus: List[List[str]] = None  # type: ignore[assignment]
    _doc_tokens: List[List[str]] = None  # type: ignore[assignment]

    @classmethod
    def from_documents(cls, docs: List[Document], *, k: int = 10) -> "BM25RetrieverLang":
        return cls(docs=docs, k=k)

    def _tokenize(self, text: str) -> List[str]:
        return [
            tok.lower()
            for tok in jieba.lcut(text)
            if tok.strip() and len(tok.strip()) > 1
        ]

    def _build(self) -> None:
        from rank_bm25 import BM25Okapi

        self._doc_tokens = [self._tokenize(d.page_content) for d in self.docs]
        valid: List[List[str]] = []
        self._valid_map = []
        for tokens in self._doc_tokens:
            if tokens:
                self._valid_map.append(len(valid))
                valid.append(tokens)
            else:
                self._valid_map.append(None)
        self._bm25 = BM25Okapi(valid) if valid else None

    def _get_relevant_documents(
        self, query: str, *, run_manager: Optional[CallbackManagerForRetrieverRun] = None
    ) -> List[Document]:
        if self._bm25 is None:
            self._build()
        assert self._bm25 is not None
        q_tokens = self._tokenize(query)
        if not q_tokens:
            return []
        scores = self._bm25.get_scores(q_tokens)
        indexed = [
            (idx, score)
            for idx, score in enumerate(scores)
            if self._valid_map[idx] is not None and score > 0
        ]
        indexed.sort(key=lambda x: x[1], reverse=True)
        result = []
        for idx, score in indexed[: self.k]:
            doc = self.docs[idx]
            meta = dict(doc.metadata)
            meta["bm25_score"] = float(score)
            result.append(Document(page_content=doc.page_content, metadata=meta))
        return result

    def save(self, path: Path) -> None:
        payload = [
            {"page_content": d.page_content, "metadata": d.metadata} for d in self.docs
        ]
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: Path, *, k: int = 10) -> "BM25RetrieverLang":
        payload = json.loads(path.read_text(encoding="utf-8"))
        docs = [Document(page_content=p["page_content"], metadata=p["metadata"]) for p in payload]
        return cls.from_documents(docs, k=k)


class HybridRetriever(BaseRetriever):
    """稠密 + 稀疏混合检索（RRF 融合）。

    LangChain 1.x 已将 EnsembleRetriever 移入 legacy 包，这里用相同思路实现
    一个 BaseRetriever：两路检索结果按 rank 融合，公式与原版一致。
    """

    dense: Any
    sparse: Any
    k: int = 5
    candidate_k: int = 20
    rrf_k: int = 60
    dense_weight: float = 1.0
    sparse_weight: float = 1.0

    def _get_relevant_documents(
        self, query: str, *, run_manager=None
    ) -> list:
        return self._fuse(
            self.dense.invoke(query),
            self.sparse.invoke(query),
        )

    async def _aget_relevant_documents(
        self, query: str, *, run_manager=None
    ) -> list:
        dense_docs, sparse_docs = await asyncio.gather(
            self.dense.ainvoke(query),
            self.sparse.ainvoke(query),
        )
        return self._fuse(dense_docs, sparse_docs)

    def _fuse(self, dense_docs: list, sparse_docs: list) -> list:
        rank: dict = {}
        for docs, weight in ((dense_docs, self.dense_weight), (sparse_docs, self.sparse_weight)):
            for i, doc in enumerate(docs, start=1):
                cid = id(doc.page_content)
                entry = rank.setdefault(cid, [0.0, doc])
                entry[0] += weight / (self.rrf_k + i)

        ranked = sorted(rank.values(), key=lambda x: x[0], reverse=True)[: self.k]
        result = []
        for score, doc in ranked:
            meta = dict(doc.metadata)
            meta["fusion_score"] = round(float(score), 6)
            result.append(Document(page_content=doc.page_content, metadata=meta))
        return result


def build_retriever(
    settings: Settings,
    docs: Optional[List[Document]] = None,
    embedder: Any = None,
):
    """构建混合检索器：FAISS 稠密 + BM25 稀疏 + RRF 融合。"""

    if docs is None:
        docs = load_raw_documents(settings)
    vectorstore = build_vectorstore(docs, settings, embedder=embedder)
    dense = vectorstore.as_retriever(
        search_kwargs={"k": settings.candidate_k}
    )

    bm25_path = settings.index_dir / "bm25_docs.json"
    if bm25_path.exists():
        sparse = BM25RetrieverLang.load(bm25_path, k=settings.candidate_k)
    else:
        sparse = BM25RetrieverLang.from_documents(docs, k=settings.candidate_k)
        sparse.save(bm25_path)

    return HybridRetriever(
        dense=dense,
        sparse=sparse,
        k=settings.top_k,
        candidate_k=settings.candidate_k,
    )
