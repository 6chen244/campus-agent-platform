"""混合检索：向量召回 + BM25 召回 → RRF 融合。

为什么用 RRF（Reciprocal Rank Fusion）而不是加权求和：
向量余弦分与 BM25 分数量纲不同，权重需要按语料调；RRF 只用名次
（1/(k+rank)），对两路分数的绝对值不敏感，是小语料最稳的默认融合方式。
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from functools import lru_cache
from typing import Any

import numpy as np

from ..core.config import get_settings
from ..core.logging import get_logger
from .bm25 import BM25
from .embedding import encode_one
from .store import all_chunks, vector_search

logger = get_logger("rag.retriever")

# BM25 在小语料校园问答上更稳（专有名词、楼号、金额都是精确串），
# 给一个温和的权重倾斜，避免 hash/BGE 向量把「学费」召回到「宿舍费用」问题里。
VEC_WEIGHT = 1.0
BM25_WEIGHT = 1.15


@dataclass
class RetrievedChunk:
    chunk_id: str
    doc_id: str
    title: str
    category: str
    text: str
    score: float = 0.0
    vec_score: float = 0.0
    bm25_score: float = 0.0
    rank_vec: int | None = None
    rank_bm25: int | None = None

    def citation(self) -> dict[str, Any]:
        snippet = self.text if len(self.text) <= 120 else self.text[:118] + "…"
        return {
            "doc_id": self.doc_id,
            "chunk_id": self.chunk_id,
            "title": self.title,
            "category": self.category,
            "snippet": snippet,
            "score": round(self.score, 4),
        }


@dataclass
class RetrievalResult:
    chunks: list[RetrievedChunk] = field(default_factory=list)
    hit: bool = False
    top_score: float = 0.0
    took_ms: float = 0.0
    vector_candidates: int = 0
    bm25_candidates: int = 0

    @property
    def citations(self) -> list[dict[str, Any]]:
        return [c.citation() for c in self.chunks]

    def context(self, max_chars: int = 2400) -> str:
        parts: list[str] = []
        used = 0
        for i, c in enumerate(self.chunks, start=1):
            block = f"[{i}] 《{c.title}》（{c.category}）\n{c.text}"
            if used + len(block) > max_chars:
                break
            parts.append(block)
            used += len(block)
        return "\n\n".join(parts)


@lru_cache(maxsize=1)
def _bm25_index(version: float) -> BM25:
    rows = all_chunks()
    logger.info("构建 BM25 索引：%d chunk", len(rows))
    return BM25([f"{r['title']} {r['text']}" for r in rows])


def _bm25(version: float) -> tuple[BM25, list[dict[str, Any]]]:
    return _bm25_index(version), all_chunks()


def retrieve(query: str, top_k: int | None = None, bm25_top_k: int | None = None) -> RetrievalResult:
    settings = get_settings()
    top_k = top_k or settings.top_k
    bm25_top_k = bm25_top_k or settings.bm25_top_k
    started = time.perf_counter()

    query = (query or "").strip()
    if not query:
        return RetrievalResult(took_ms=0.0)

    qvec = encode_one(query)
    vec_hits = vector_search(qvec, top_k=top_k)

    try:
        index_path = settings.index_path
        version = index_path.stat().st_mtime if index_path.exists() else 0.0
        bm25, rows = _bm25(version)
    except Exception:  # noqa: BLE001 - 索引不可用时退化为纯向量检索
        bm25, rows = None, []

    merged: dict[str, RetrievedChunk] = {}

    for rank, (row, score) in enumerate(vec_hits, start=1):
        item = merged.setdefault(
            row["chunk_id"],
            RetrievedChunk(
                chunk_id=row["chunk_id"],
                doc_id=row["doc_id"],
                title=row["title"],
                category=row["category"],
                text=row["text"],
            ),
        )
        item.vec_score = score
        item.rank_vec = rank
        item.score += VEC_WEIGHT / (settings.rrf_k + rank)

    bm25_count = 0
    if bm25 is not None and rows:
        for rank, (idx, score) in enumerate(bm25.search(query, top_k=bm25_top_k), start=1):
            row = rows[idx]
            bm25_count += 1
            item = merged.setdefault(
                row["chunk_id"],
                RetrievedChunk(
                    chunk_id=row["chunk_id"],
                    doc_id=row["doc_id"],
                    title=row["title"],
                    category=row["category"],
                    text=row["text"],
                ),
            )
            item.bm25_score = score
            item.rank_bm25 = rank
            item.score += BM25_WEIGHT / (settings.rrf_k + rank)

    ranked = sorted(merged.values(), key=lambda c: (-c.score, -c.vec_score))[:top_k]
    best = ranked[0] if ranked else None
    hit = bool(
        best
        and (best.vec_score >= settings.min_vector_score or best.bm25_score > 0)
    )
    took_ms = (time.perf_counter() - started) * 1000
    logger.info(
        "检索完成",
        extra={
            "extra_fields": {
                "query": query[:60],
                "hit": hit,
                "vec": len(vec_hits),
                "bm25": bm25_count,
                "took_ms": round(took_ms, 1),
            }
        },
    )
    return RetrievalResult(
        chunks=ranked,
        hit=hit,
        top_score=round(best.score, 5) if best else 0.0,
        took_ms=round(took_ms, 1),
        vector_candidates=len(vec_hits),
        bm25_candidates=bm25_count,
    )


def query_vector(query: str) -> np.ndarray:
    return encode_one(query)
