"""RAGAS 评测：调用运行中的 RAG API 获取回答与检索上下文，再计算四项指标。

建议在独立虚拟环境运行（见 requirements-eval.txt），避免与 langchain 1.x 冲突：

    python -m venv evalvenv
    evalvenv\\Scripts\\pip install -r requirements-eval.txt
    evalvenv\\Scripts\\python scripts/evaluate.py --test-file data/testset_eval.json --api-url http://localhost:8000
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import time
from pathlib import Path
from typing import Any, Dict, List

import httpx
from datasets import Dataset
from ragas import evaluate
from ragas.metrics import (
    answer_relevancy,
    context_precision,
    context_recall,
    faithfulness,
)

DEFAULT_METRICS = [
    "faithfulness",
    "answer_relevancy",
    "context_precision",
    "context_recall",
]

METRIC_MAP = {
    "faithfulness": faithfulness,
    "answer_relevancy": answer_relevancy,
    "context_precision": context_precision,
    "context_recall": context_recall,
}


def build_judge() -> Any:
    """构建 RAGAS 评测 LLM（OpenAI 兼容）。"""
    from langchain_openai import ChatOpenAI

    api_key = (
        os.getenv("LLM_EVAL_API_KEY")
        or os.getenv("OPENAI_API_KEY")
        or os.getenv("LLM_API_KEY", "")
    )
    base_url = (
        os.getenv("LLM_EVAL_BASE_URL")
        or os.getenv("OPENAI_BASE_URL")
        or os.getenv("LLM_BASE_URL", "")
    )
    model = os.getenv("LLM_EVAL_MODEL") or os.getenv("LLM_MODEL", "gpt-4o-mini")
    if not api_key or api_key.startswith("sk-placeholder") or "your-key" in api_key:
        raise SystemExit(
            "未配置有效的评测 LLM API Key（LLM_EVAL_API_KEY / OPENAI_API_KEY / LLM_API_KEY）"
        )
    return ChatOpenAI(model=model, temperature=0, api_key=api_key, base_url=base_url or None)


async def query_case(client: httpx.AsyncClient, case: Dict[str, Any], api_url: str):
    payload = {"query": case["question"], "mode": "rag", "stream": False}
    resp = await client.post(f"{api_url}/api/v1/query", json=payload, timeout=120)
    resp.raise_for_status()
    data = resp.json()
    contexts = [
        s.get("content", "") for s in data.get("sources", []) if s.get("content")
    ]
    return data.get("answer", ""), contexts


async def run(
    test_file: str,
    api_url: str,
    metrics: List[str],
    output_dir: str,
) -> None:
    cases = json.loads(Path(test_file).read_text(encoding="utf-8"))
    judge = build_judge()
    rows = []
    async with httpx.AsyncClient() as client:
        for case in cases:
            answer, contexts = await query_case(client, case, api_url)
            rows.append(
                {
                    "question": case["question"],
                    "answer": answer,
                    "contexts": contexts,
                    "ground_truth": case.get("ground_truth", ""),
                    "ground_truth_contexts": case.get("ground_truth_contexts")
                    or [case.get("ground_truth", "")],
                }
            )

    dataset = Dataset.from_list(rows)
    ragas_metrics = [METRIC_MAP[m] for m in metrics if m in METRIC_MAP]
    result = evaluate(dataset, metrics=ragas_metrics, llm=judge)

    summary: Dict[str, float] = {}
    for name in metrics:
        if name in result:
            summary[name] = round(float(result[name]), 4)

    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    ts = time.strftime("%Y%m%d_%H%M%S")
    json_path = out / f"eval_report_{ts}.json"
    md_path = out / f"eval_report_{ts}.md"

    report = {
        "summary": summary,
        "total_cases": len(cases),
        "results": rows,
        "api_url": api_url,
        "test_file": test_file,
    }
    json_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    lines = ["# RAG 评测报告", "", "| 指标 | 得分 |", "|---|---|"]
    for name, score in summary.items():
        lines.append(f"| {name} | {score} |")
    lines.append(f"| total_cases | {len(cases)} |")
    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    print(f"\n评测完成: {json_path}")
    for name, score in summary.items():
        print(f"  {name}: {score}")


def main() -> None:
    parser = argparse.ArgumentParser(description="RAGAS 评测")
    parser.add_argument("--test-file", default="data/testset_eval.json")
    parser.add_argument("--api-url", default="http://localhost:8000")
    parser.add_argument("--metrics", nargs="+", default=DEFAULT_METRICS)
    parser.add_argument("--output-dir", default="reports/eval")
    parser.add_argument("--eval-model", default=None)
    parser.add_argument("--eval-base-url", default=None)
    parser.add_argument("--eval-api-key", default=None)
    args = parser.parse_args()

    if args.eval_model:
        os.environ["LLM_EVAL_MODEL"] = args.eval_model
    if args.eval_base_url:
        os.environ["LLM_EVAL_BASE_URL"] = args.eval_base_url
    if args.eval_api_key:
        os.environ["LLM_EVAL_API_KEY"] = args.eval_api_key

    asyncio.run(run(args.test_file, args.api_url, args.metrics, args.output_dir))


if __name__ == "__main__":
    main()
