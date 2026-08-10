"""Prompt 模板（ChatPromptTemplate 原生实现）。"""

from langchain_core.prompts import ChatPromptTemplate


RAG_SYSTEM = (
    "你是一个专业的企业知识库问答助手。请仅基于提供的参考资料回答，"
    "不要编造信息；如果资料不足，请明确说明无法回答。"
    "回答要简洁、准确、有条理，涉及数据或参数时标注来源编号 [1]、[2]。"
)

RAG_HUMAN = "参考资料：\n{context}\n\n用户问题：{question}"

RAG_PROMPT = ChatPromptTemplate.from_messages(
    [("system", RAG_SYSTEM), ("human", RAG_HUMAN)]
)

AGENT_SYSTEM = (
    "你是一个智能客服助手。你可以使用工具查询订单、检索知识库或执行计算。"
    "请基于工具返回的真实信息回答；如果工具没有返回有效结果，请如实说明。"
)
