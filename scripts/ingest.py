"""构建检索索引：解析 data/raw -> FAISS + BM25。"""

from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.rag_agent.config import get_settings  # noqa: E402
from src.rag_agent.retriever import (  # noqa: E402
    BM25RetrieverLang,
    build_vectorstore,
    load_raw_documents,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="构建 RAG 检索索引")
    parser.add_argument("--rebuild", action="store_true", help="删除旧索引后重建")
    args = parser.parse_args()

    settings = get_settings()
    if args.rebuild:
        index_dir = settings.index_dir.resolve()
        project_root = REPO_ROOT.resolve()
        if not str(index_dir).startswith(str(project_root)):
            raise SystemExit("拒绝删除非项目目录下的索引")
        if index_dir.exists():
            shutil.rmtree(index_dir)
            print(f"已删除旧索引: {index_dir}")

    docs = load_raw_documents(settings)
    print(f"文档分块完成: {len(docs)} chunks")

    vectorstore = build_vectorstore(docs, settings)
    print(f"FAISS 索引就绪: {vectorstore.index.ntotal} 条向量 -> {settings.index_dir / 'faiss'}")

    bm25 = BM25RetrieverLang.from_documents(docs, k=settings.candidate_k)
    bm25_path = settings.index_dir / "bm25_docs.json"
    bm25.save(bm25_path)
    print(f"BM25 索引就绪: {len(docs)} 篇 -> {bm25_path}")


if __name__ == "__main__":
    main()
