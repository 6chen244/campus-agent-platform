"""Embedding 可插拔：生产用 BGE-M3，缺依赖时确定性降级。

为什么要有 HashEmbedding 这个降级：
1. BGE-M3 首次运行要下 ~2GB 权重，CI / 无网环境跑不起来；
2. 降级实现是**确定性**的（blake2b 哈希，不依赖 PYTHONHASHSEED），同参数同结果，
   评测可复现；
3. 它仍然是真实的向量检索（字符 n-gram 哈希 + 亚线性 TF + L2 归一化），
   不是关键词匹配伪装成向量。

诚实边界：HashEmbedding 的语义泛化能力明显弱于 BGE-M3，代码里通过
`Embedder.name` 暴露实际后端，接口 `/api/metrics/summary` 与 README 都会显示，
不会让评测结果看起来像是 BGE-M3 的成绩。
"""

from __future__ import annotations

import hashlib
import re
from functools import lru_cache
from typing import Protocol

import numpy as np

from ..core.config import get_settings
from ..core.logging import get_logger

logger = get_logger("rag.embedding")

CLEAN = re.compile(r"\s+")


class Embedder(Protocol):
    name: str
    dim: int

    def encode(self, texts: list[str]) -> np.ndarray: ...


def _normalize(mat: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(mat, axis=1, keepdims=True)
    return mat / np.clip(norms, 1e-9, None)


class HashEmbedding:
    """字符 unigram + bigram 哈希到固定维度，亚线性 TF，L2 归一化。"""

    def __init__(self, dim: int = 512) -> None:
        self.dim = dim
        self.name = f"hash-{dim}"

    @staticmethod
    def _tokens(text: str) -> list[str]:
        text = CLEAN.sub(" ", text).strip().lower()
        chars = [c for c in text if c != " "]
        bigrams = [a + b for a, b in zip(chars, chars[1:])]
        return chars + bigrams

    def _index(self, token: str) -> int:
        digest = hashlib.blake2b(token.encode("utf-8"), digest_size=8).digest()
        return int.from_bytes(digest, "big") % self.dim

    def encode(self, texts: list[str]) -> np.ndarray:
        mat = np.zeros((len(texts), self.dim), dtype=np.float32)
        for row, text in enumerate(texts):
            for token in self._tokens(text):
                mat[row, self._index(token)] += 1.0
        mat = np.sign(mat) * np.log1p(np.abs(mat))
        return _normalize(mat)


class BGEEmbedding:
    def __init__(self, model_name: str) -> None:
        from sentence_transformers import SentenceTransformer  # 延迟导入

        self.model = SentenceTransformer(model_name)
        self.dim = int(self.model.get_sentence_embedding_dimension())
        self.name = f"bge:{model_name}"

    def encode(self, texts: list[str]) -> np.ndarray:
        vecs = self.model.encode(texts, normalize_embeddings=True, batch_size=16, show_progress_bar=False)
        return np.asarray(vecs, dtype=np.float32)


@lru_cache(maxsize=1)
def get_embedder() -> Embedder:
    settings = get_settings()
    backend = settings.embedding_backend
    if backend in {"auto", "bge"}:
        try:
            emb = BGEEmbedding(settings.embedding_model)
            logger.info("embedding backend = %s (dim=%d)", emb.name, emb.dim)
            return emb
        except Exception as exc:  # noqa: BLE001 - 依赖缺失/模型下载失败都走降级
            if backend == "bge":
                logger.warning("BGE 后端不可用，仍降级到 hash：%s", exc)
            else:
                logger.info("BGE 不可用，降级 hash embedding：%s", type(exc).__name__)
    emb = HashEmbedding(settings.embedding_dim)
    logger.info("embedding backend = %s (dim=%d)", emb.name, emb.dim)
    return emb


def encode_one(text: str) -> np.ndarray:
    return get_embedder().encode([text])[0]
