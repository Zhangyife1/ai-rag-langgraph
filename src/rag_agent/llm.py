"""LLM 构建：ChatOpenAI（OpenAI 兼容）或占位实现。"""

from __future__ import annotations

from typing import Any

from langchain_core.runnables import RunnableLambda

from .config import Settings


def stub_answer(value: Any) -> str:
    """无 API Key 时的占位回答（从注入的 Prompt 中抽取上下文片段）。"""
    text = value.to_string() if hasattr(value, "to_string") else str(value)
    lines = [
        ln.strip()
        for ln in text.splitlines()
        if len(ln.strip()) > 20
        and not ln.strip().startswith(("System:", "Human:", "system", "human", "你是", "请", "##", "用户问题", "参考资料："))
    ]
    preview = "\n".join(lines[:3])[:500]
    return (
        "【占位回答】检索链路已正常运行，以下是从知识库检索并注入 Prompt 的上下文：\n\n"
        f"{preview or '（未提取到上下文）'}\n\n"
        "配置 LLM_API_KEY / LLM_BASE_URL 后即可获得真实 LLM 回答。"
    )


def build_chat_model(settings: Settings):
    """返回 ChatOpenAI；无有效 Key 时返回占位 Runnable。"""
    if not settings.has_llm_key:
        return RunnableLambda(stub_answer)
    from langchain_openai import ChatOpenAI

    return ChatOpenAI(
        model=settings.llm_model,
        base_url=settings.llm_base_url or None,
        api_key=settings.llm_api_key,
        temperature=settings.llm_temperature,
        streaming=True,
        max_retries=2,
        request_timeout=60,
    )


def is_real_llm(llm: Any) -> bool:
    """占位 Runnable 不算真实 LLM（不能 bind_tools）。"""
    return not isinstance(llm, RunnableLambda)
