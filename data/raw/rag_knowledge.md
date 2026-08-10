# RAG 检索增强生成技术文档

## 什么是 RAG

RAG（Retrieval-Augmented Generation，检索增强生成）是一种结合信息检索与文本生成的技术架构。
它通过从外部知识库检索相关文档，将检索结果作为上下文输入到大语言模型中，从而生成更准确、更可靠的回答。
RAG 有效解决了大语言模型的幻觉问题、知识时效性问题和领域知识不足问题。

## 系统架构

整个 RAG 系统的检索流程如下：
1. 用户输入查询
2. Query 预处理（清洗、归一化、关键词提取）
3. 查询向量化 + 混合检索（FAISS + BM25）
4. 重排序（Cross-Encoder 精排）
5. 上下文管理与 Prompt 填充
6. LLM 生成回答

## 嵌入模型

本项目使用 BAAI/bge-large-zh-v1.5 嵌入模型，输出 1024 维向量，支持中文和英文。
嵌入模型对查询文本会自动添加 "query: " 前缀，这是 BGE 模型的要求。

## 向量检索（FAISS）

FAISS（Facebook AI Similarity Search）是 Facebook 开源的高效向量检索库。
本项目使用 IndexFlatIP 索引，基于内积相似度进行精确检索。
由于输入向量已做 L2 归一化，内积等价于余弦相似度。

## 稀疏检索（BM25）

BM25（Best Matching 25）是信息检索领域最经典的相关性评分算法。
它基于 TF-IDF 的改进，引入了文档长度归一化和词频饱和函数。
中文文本使用 jieba 分词，英文按空格切分。

## 混合检索与融合

混合检索同时使用 FAISS 稠密向量检索和 BM25 稀疏关键词检索。
LangChain 的 EnsembleRetriever 支持按权重融合两路结果，兼顾语义匹配与关键词精确匹配。

## 重排序

Cross-Encoder 将 [Query, Document] 拼接后同时输入 Transformer，利用 self-attention 实现深层交互。
相比 Bi-Encoder，Cross-Encoder 精度更高但无法预计算，只能逐对推理，因此作为二阶段精排。

## 评测指标

使用 RAGAS 框架进行系统评估，主要指标包括：
- Faithfulness（忠实度）：回答是否忠于检索到的上下文
- Answer Relevancy（回答相关性）：回答与问题的相关程度
- Context Precision（上下文精确率）：检索结果中相关文档的比例
- Context Recall（上下文召回率）：相关文档被检索到的比例
