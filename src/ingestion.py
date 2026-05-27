"""向量库 & BM25 索引构建 — 使用本地 BGE embedding + FAISS"""
import json
import pickle
import numpy as np
from pathlib import Path
from typing import List
from tqdm import tqdm
import faiss
from rank_bm25 import BM25Okapi
from src.embedding import embed_documents


class VectorDBIngestor:
    """用本地 BGE 模型生成嵌入，构建 FAISS 向量库（内积=余弦相似度）"""

    def __init__(self):
        pass

    def _create_vector_db(self, embeddings: List[np.ndarray]) -> faiss.Index:
        arr = np.array(embeddings, dtype=np.float32)
        dim = arr.shape[1]
        index = faiss.IndexFlatIP(dim)  # inner product, requires normalized vectors
        index.add(arr)
        return index

    def _process_report(self, report: dict) -> faiss.Index:
        texts = [chunk["text"] for chunk in report["content"]["chunks"]]
        embs = embed_documents(texts)
        return self._create_vector_db(embs)

    def process_reports(self, all_reports_dir: Path, output_dir: Path):
        output_dir.mkdir(parents=True, exist_ok=True)
        report_paths = list(all_reports_dir.glob("*.json"))

        for rp in tqdm(report_paths, desc="构建向量库"):
            with open(rp, "r", encoding="utf-8") as f:
                report = json.load(f)
            index = self._process_report(report)
            sha1 = report["metainfo"]["sha1_name"]
            faiss.write_index(index, str(output_dir / f"{sha1}.faiss"))

        print(f"已构建 {len(report_paths)} 个向量库")


class BM25Ingestor:
    """BM25 索引构建"""

    def process_reports(self, all_reports_dir: Path, output_dir: Path):
        output_dir.mkdir(parents=True, exist_ok=True)
        report_paths = list(all_reports_dir.glob("*.json"))

        for rp in tqdm(report_paths, desc="构建BM25"):
            with open(rp, "r", encoding="utf-8") as f:
                report = json.load(f)
            texts = [chunk["text"] for chunk in report["content"]["chunks"]]
            tokenized = [t.split() for t in texts]
            bm25 = BM25Okapi(tokenized)
            sha1 = report["metainfo"]["sha1_name"]
            with open(output_dir / f"{sha1}.pkl", "wb") as f:
                pickle.dump(bm25, f)

        print(f"已构建 {len(report_paths)} 个 BM25 索引")
