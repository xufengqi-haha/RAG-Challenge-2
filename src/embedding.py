"""本地 Embedding 模块 — 使用 BAAI/bge-small-zh-v1.5，CPU 友好，免费"""
import os
import numpy as np
from typing import Union, List

# 国内自动使用 HF 镜像，避免被墙
if "HF_ENDPOINT" not in os.environ:
    os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"

# 懒加载，避免启动时就必须装好依赖
_embedding_model = None
_MODEL_NAME = "BAAI/bge-small-zh-v1.5"


def _get_model():
    global _embedding_model
    if _embedding_model is None:
        from sentence_transformers import SentenceTransformer
        _embedding_model = SentenceTransformer(_MODEL_NAME)
    return _embedding_model


def embed(texts: Union[str, List[str]]) -> np.ndarray:
    """将文本转为向量。单条文本返回 shape=(dim,)，多条返回 shape=(n, dim)。"""
    model = _get_model()
    single = isinstance(texts, str)
    if single:
        texts = [texts]
    # BGE 模型建议对 queries 加前缀以获得更好的检索效果
    embeddings = model.encode(texts, normalize_embeddings=True, show_progress_bar=False)
    if single:
        return embeddings[0]
    return embeddings


def embed_query(query: str) -> np.ndarray:
    """对查询文本做嵌入。BGE 模型建议 query 加 instruction 前缀。"""
    model = _get_model()
    return model.encode(
        [query],
        normalize_embeddings=True,
        show_progress_bar=False,
    )[0]


def embed_documents(docs: List[str]) -> np.ndarray:
    """对文档文本批量嵌入，不需要前缀。"""
    model = _get_model()
    return model.encode(docs, normalize_embeddings=True, show_progress_bar=False)


@property
def dim(self) -> int:
    return _get_model().get_sentence_embedding_dimension()
