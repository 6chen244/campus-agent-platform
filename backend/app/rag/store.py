"""向量索引：SQLite 存文本 + float32 二进制向量，进程内 numpy 矩阵算余弦。

为什么不用 Chroma：本项目语料量级是百级 chunk，全量点积是微秒级，
引入 Chroma 只会让部署多一个服务、让 CI 多一个下载。索引层做了接口隔离，
换 Chroma/pgvector 只需要替换 `vector_search` 与 `build_index` 两个函数
（README 的「扩展点」一节有说明）。
"""

from __future__ import annotations

import sqlite3
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np

from ..core.config import get_settings
from ..core.logging import get_logger
from .chunker import Chunk
from .embedding import Embedder

logger = get_logger("rag.store")

SCHEMA = """
CREATE TABLE IF NOT EXISTS chunks (
    chunk_id  TEXT PRIMARY KEY,
    doc_id    TEXT NOT NULL,
    title     TEXT NOT NULL,
    category  TEXT NOT NULL,
    ord       INTEGER DEFAULT 0,
    text      TEXT NOT NULL,
    vec       BLOB NOT NULL
);
CREATE TABLE IF NOT EXISTS meta (
    key TEXT PRIMARY KEY,
    val TEXT
);
"""

_CACHE: dict[str, Any] = {"version": 0.0, "rows": [], "matrix": None}


def _connect(path: Path) -> sqlite3.Connection:
    conn = sqlite3.connect(path, timeout=10)
    conn.row_factory = sqlite3.Row
    return conn


def build_index(chunks: list[Chunk], embedder: Embedder, path: Path | None = None) -> dict[str, Any]:
    path = path or get_settings().index_path
    path.parent.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    vecs = embedder.encode([c.text for c in chunks])

    conn = _connect(path)
    try:
        conn.executescript(SCHEMA)
        conn.execute("DELETE FROM chunks")
        conn.executemany(
            "INSERT INTO chunks(chunk_id, doc_id, title, category, ord, text, vec) VALUES(?,?,?,?,?,?,?)",
            [
                (c.chunk_id, c.doc_id, c.title, c.category, c.index, c.text, vecs[i].astype(np.float32).tobytes())
                for i, c in enumerate(chunks)
            ],
        )
        meta = {
            "built_at": str(time.time()),
            "embedder": embedder.name,
            "dim": str(vecs.shape[1]),
            "chunks": str(len(chunks)),
            "docs": str(len({c.doc_id for c in chunks})),
            "build_ms": f"{(time.perf_counter() - started) * 1000:.1f}",
        }
        conn.executemany("INSERT OR REPLACE INTO meta(key, val) VALUES(?,?)", list(meta.items()))
        conn.commit()
    finally:
        conn.close()

    _CACHE["version"] = 0.0
    logger.info("索引已重建", extra={"extra_fields": meta})
    return {k: (v if k != "chunks" else len(chunks)) for k, v in meta.items()} | {"chunk_count": len(chunks)}


def _load(path: Path) -> tuple[list[dict[str, Any]], np.ndarray | None]:
    version = path.stat().st_mtime if path.exists() else 0.0
    if _CACHE["version"] == version and _CACHE["matrix"] is not None or (_CACHE["version"] == version and not path.exists()):
        return _CACHE["rows"], _CACHE["matrix"]

    if not path.exists():
        _CACHE.update({"version": version, "rows": [], "matrix": None})
        return [], None

    conn = _connect(path)
    try:
        try:
            rows = [dict(r) for r in conn.execute("SELECT * FROM chunks ORDER BY doc_id, ord").fetchall()]
        except sqlite3.OperationalError:
            rows = []
    finally:
        conn.close()

    matrix = np.vstack([np.frombuffer(r["vec"], dtype=np.float32) for r in rows]) if rows else None
    _CACHE.update({"version": version, "rows": rows, "matrix": matrix})
    return rows, matrix


def vector_search(vec: np.ndarray, top_k: int = 4, path: Path | None = None) -> list[tuple[dict[str, Any], float]]:
    rows, matrix = _load(path or get_settings().index_path)
    if matrix is None or not rows:
        return []
    q = vec.astype(np.float32)
    q = q / (np.linalg.norm(q) + 1e-9)
    if q.shape[0] != matrix.shape[1]:
        logger.warning("向量维度不匹配（query=%d / index=%d），需重建索引", q.shape[0], matrix.shape[1])
        return []
    scores = matrix @ q
    order = np.argsort(-scores)[:top_k]
    out: list[tuple[dict[str, Any], float]] = []
    for idx in order:
        row = dict(rows[int(idx)])
        row.pop("vec", None)
        out.append((row, float(scores[int(idx)])))
    return out


def all_chunks(path: Path | None = None) -> list[dict[str, Any]]:
    rows, _ = _load(path or get_settings().index_path)
    return [{k: v for k, v in r.items() if k != "vec"} for r in rows]


def stats(path: Path | None = None) -> dict[str, Any]:
    path = path or get_settings().index_path
    if not path.exists():
        return {"ready": False, "chunks": 0, "docs": 0, "embedder": None, "dim": 0, "built_at": None}
    conn = _connect(path)
    try:
        conn.executescript(SCHEMA)
        meta = {r["key"]: r["val"] for r in conn.execute("SELECT * FROM meta").fetchall()}
    finally:
        conn.close()
    return {
        "ready": bool(meta.get("chunks")),
        "chunks": int(meta.get("chunks", 0)),
        "docs": int(meta.get("docs", 0)),
        "embedder": meta.get("embedder"),
        "dim": int(meta.get("dim", 0)),
        "built_at": float(meta["built_at"]) if meta.get("built_at") else None,
        "build_ms": float(meta.get("build_ms", 0) or 0),
    }


def chunk_to_dict(chunk: Chunk) -> dict[str, Any]:
    return asdict(chunk)
