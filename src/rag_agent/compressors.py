"""自研 BGE CrossEncoder 重排器（LangGraph rerank 节点使用）。"""

from __future__ import annotations

from typing import Any, Sequence

from langchain_core.documents import Document


class BGERerankCompressor:
    """基于 sentence-transformers CrossEncoder 的二阶段精排。

    提供与 LangChain DocumentCompressor 相同的 ``compress_documents(docs, query)``
    接口，在 LangGraph 中作为显式 rerank 节点调用。
    """

    def __init__(
        self,
        model_name: str = "BAAI/bge-reranker-large",
        top_n: int = 5,
        batch_size: int = 16,
        max_length: int = 512,
    ) -> None:
        self.model_name = model_name
        self.top_n = top_n
        self.batch_size = batch_size
        self.max_length = max_length
        self._model: Any = None

    def _ensure_model(self) -> None:
        if self._model is None:
            from sentence_transformers import CrossEncoder

            self._model = CrossEncoder(self.model_name, max_length=self.max_length)

    def compress_documents(
        self,
        documents: Sequence[Document],
        query: str,
    ) -> Sequence[Document]:
        if not documents:
            return []
        self._ensure_model()
        pairs = [[query, d.page_content] for d in documents]
        scores = self._model.predict(
            pairs, batch_size=self.batch_size, convert_to_numpy=True
        )
        ranked = sorted(
            zip(documents, [float(s) for s in scores]),
            key=lambda x: x[1],
            reverse=True,
        )[: self.top_n]
        result = []
        for doc, score in ranked:
            meta = dict(doc.metadata)
            meta["rerank_score"] = score
            result.append(Document(page_content=doc.page_content, metadata=meta))
        return result
