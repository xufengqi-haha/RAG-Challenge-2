"""LLM 重排模块 — 使用 DeepSeek 对检索结果进行相关性评分与重排"""
from concurrent.futures import ThreadPoolExecutor
from src.llm_client import LLMClient


class LLMReranker:
    """基于 DeepSeek 的检索结果重排器"""

    def __init__(self):
        self.llm = LLMClient()

    def rerank_documents(
        self,
        query: str,
        documents: list,
        documents_batch_size: int = 3,
        llm_weight: float = 0.7,
    ) -> list:
        """对文档列表重排，结合向量距离 + LLM 相关性分数做加权融合。

        Args:
            query: 查询文本
            documents: [{"text": ..., "distance": ..., "page": ...}, ...]
            documents_batch_size: 每批送入 LLM 的文档数
            llm_weight: LLM 评分的权重 (0-1)，剩余归向量距离
        Returns:
            按组合分数降序排列的文档列表
        """
        if not documents:
            return []

        vector_weight = 1 - llm_weight
        batches = [
            documents[i: i + documents_batch_size]
            for i in range(0, len(documents), documents_batch_size)
        ]

        def _process(batch):
            texts = [d["text"] for d in batch]
            ranking = self.llm.rerank_batch(query, texts)
            block_rankings = ranking.get("block_rankings", [])

            # 补齐缺失的评分
            while len(block_rankings) < len(batch):
                block_rankings.append({"relevance_score": 0.0, "reasoning": "missing"})

            results = []
            for doc, rank in zip(batch, block_rankings):
                r = dict(doc)
                r["relevance_score"] = rank.get("relevance_score", 0)
                r["combined_score"] = round(
                    llm_weight * r["relevance_score"]
                    + vector_weight * doc["distance"],
                    4,
                )
                results.append(r)
            return results

        # 串行执行以保证 DeepSeek 调用稳定
        all_results = []
        for batch in batches:
            all_results.extend(_process(batch))

        all_results.sort(key=lambda x: x["combined_score"], reverse=True)
        return all_results
