"""检索模块 — 向量检索 + BM25 + 混合检索，使用本地 BGE embedding"""
import json
import pickle
import numpy as np
import faiss
from pathlib import Path
from typing import List, Dict
from src.embedding import embed_query
from src.llm_client import LLMClient
from src.reranking import LLMReranker


class VectorRetriever:
    """基于 FAISS 的向量检索，使用本地 BGE 模型做 query embedding"""

    def __init__(self, vector_db_dir: Path, documents_dir: Path):
        self.vector_db_dir = Path(vector_db_dir)
        self.documents_dir = Path(documents_dir)
        self.all_dbs = self._load_dbs()

    def _load_dbs(self) -> List[dict]:
        dbs = []
        doc_paths = list(self.documents_dir.glob("*.json"))
        db_files = {p.stem: p for p in self.vector_db_dir.glob("*.faiss")}
        for dp in doc_paths:
            stem = dp.stem
            if stem not in db_files:
                continue
            try:
                with open(dp, "r", encoding="utf-8") as f:
                    doc = json.load(f)
                vector_db = faiss.read_index(str(db_files[stem]))
                dbs.append({"name": stem, "vector_db": vector_db, "document": doc})
            except Exception as e:
                print(f"加载失败 {dp.name}: {e}")
        return dbs

    def _find_report(self, company_name: str) -> dict:
        for r in self.all_dbs:
            meta = r.get("document", {}).get("metainfo", {})
            if meta.get("company_name") == company_name:
                return r
        raise ValueError(f"未找到公司 '{company_name}' 的报告")

    def retrieve_by_company_name(
        self,
        company_name: str,
        query: str,
        top_n: int = 10,
        return_parent_pages: bool = False,
    ) -> List[Dict]:
        report = self._find_report(company_name)
        chunks = report["document"]["content"]["chunks"]
        pages = report["document"]["content"]["pages"]
        vector_db = report["vector_db"]

        actual_n = min(top_n, len(chunks))
        q_emb = embed_query(query)
        vec = np.array(q_emb, dtype=np.float32).reshape(1, -1)
        distances, indices = vector_db.search(vec, actual_n)

        results = []
        seen = set()
        for dist, idx in zip(distances[0], indices[0]):
            chunk = chunks[idx]
            if return_parent_pages:
                parent = next(p for p in pages if p["page"] == chunk["page"])
                if parent["page"] not in seen:
                    seen.add(parent["page"])
                    results.append({
                        "distance": round(float(dist), 4),
                        "page": parent["page"],
                        "text": parent["text"],
                    })
            else:
                results.append({
                    "distance": round(float(dist), 4),
                    "page": chunk["page"],
                    "text": chunk["text"],
                })
        return results

    def retrieve_all(self, company_name: str) -> List[Dict]:
        report = self._find_report(company_name)
        pages = report["document"]["content"]["pages"]
        return [
            {"distance": 0.5, "page": p["page"], "text": p["text"]}
            for p in sorted(pages, key=lambda x: x["page"])
        ]


class BM25Retriever:
    """BM25 关键词检索"""

    def __init__(self, bm25_db_dir: Path, documents_dir: Path):
        self.bm25_db_dir = Path(bm25_db_dir)
        self.documents_dir = Path(documents_dir)

    def _find_report(self, company_name: str):
        for dp in self.documents_dir.glob("*.json"):
            with open(dp, "r", encoding="utf-8") as f:
                doc = json.load(f)
            if doc["metainfo"]["company_name"] == company_name:
                sha1 = doc["metainfo"]["sha1_name"]
                with open(self.bm25_db_dir / f"{sha1}.pkl", "rb") as f:
                    bm25 = pickle.load(f)
                return doc, bm25
        raise ValueError(f"未找到公司 '{company_name}' 的报告")

    def retrieve_by_company_name(
        self, company_name: str, query: str, top_n: int = 10,
        return_parent_pages: bool = False,
    ) -> List[Dict]:
        doc, bm25 = self._find_report(company_name)
        chunks = doc["content"]["chunks"]
        pages = doc["content"]["pages"]

        scores = bm25.get_scores(query.split())
        actual = min(top_n, len(scores))
        top_idx = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:actual]

        results = []
        seen = set()
        for idx in top_idx:
            chunk = chunks[idx]
            if return_parent_pages:
                parent = next(p for p in pages if p["page"] == chunk["page"])
                if parent["page"] not in seen:
                    seen.add(parent["page"])
                    results.append({
                        "distance": round(float(scores[idx]), 4),
                        "page": parent["page"],
                        "text": parent["text"],
                    })
            else:
                results.append({
                    "distance": round(float(scores[idx]), 4),
                    "page": chunk["page"],
                    "text": chunk["text"],
                })
        return results


class HybridRetriever:
    """向量检索 + LLM 重排的混合检索器"""

    def __init__(self, vector_db_dir: Path, documents_dir: Path):
        self.vector = VectorRetriever(vector_db_dir, documents_dir)
        self.reranker = LLMReranker()

    def retrieve_by_company_name(
        self,
        company_name: str,
        query: str,
        llm_reranking_sample_size: int = 30,
        top_n: int = 10,
        return_parent_pages: bool = False,
    ) -> List[Dict]:
        vec_results = self.vector.retrieve_by_company_name(
            company_name=company_name,
            query=query,
            top_n=llm_reranking_sample_size,
            return_parent_pages=return_parent_pages,
        )
        if not vec_results:
            return []
        reranked = self.reranker.rerank_documents(
            query=query,
            documents=vec_results,
            documents_batch_size=3,
            llm_weight=0.7,
        )
        return reranked[:top_n]
