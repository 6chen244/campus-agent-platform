"""知识入库：kb_docs/*.md → 切分 → 向量化 → 索引。"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from ..core.config import get_settings
from ..core.logging import get_logger
from .chunker import chunk_documents
from .embedding import get_embedder
from .store import build_index

logger = get_logger("rag.ingest")


def load_docs(kb_dir: Path | None = None) -> list[dict[str, Any]]:
    kb_dir = kb_dir or get_settings().kb_dir
    index_file = kb_dir / "docs.json"
    if not index_file.exists():
        raise FileNotFoundError(f"缺少 {index_file}，请先运行 scripts/extract_kb.py")
    payload = json.loads(index_file.read_text(encoding="utf-8"))
    return payload["docs"]


def ingest(rebuild: bool = True) -> dict[str, Any]:
    settings = get_settings()
    docs = load_docs()
    chunks = chunk_documents(docs, size=settings.chunk_size, overlap=settings.chunk_overlap)
    stats = build_index(chunks, get_embedder()) if rebuild else {}

    purged = 0
    if rebuild:
        try:
            from ..store.db import clear_answer_cache

            purged = clear_answer_cache()
        except Exception as exc:  # noqa: BLE001 - 缓存清理失败不应阻断入库
            logger.warning("清理语义缓存失败：%s", exc)

    logger.info(
        "知识入库完成",
        extra={"extra_fields": {"docs": len(docs), "chunks": len(chunks), "cache_purged": purged, **(stats or {})}},
    )
    return {
        "docs": len(docs),
        "chunks": len(chunks),
        "avg_chars": round(sum(len(c.text) for c in chunks) / max(1, len(chunks)), 1),
        "embedder": get_embedder().name,
        "cache_purged": purged,
        **(stats or {}),
    }
