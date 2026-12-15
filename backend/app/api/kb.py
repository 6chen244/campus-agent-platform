"""知识库接口：查看统计、上传文档、重建索引。"""

from __future__ import annotations

import json
import re
import time
from pathlib import Path
from typing import Any

from fastapi import APIRouter, File, HTTPException, UploadFile
from pydantic import BaseModel

from ..core.config import get_settings
from ..core.logging import get_logger
from ..rag import ingest as ingest_mod
from ..rag import store as store_mod

router = APIRouter(prefix="/api/kb", tags=["knowledge-base"])
logger = get_logger("api.kb")

TEXT_SUFFIXES = {".txt", ".md", ".markdown"}
MAX_BYTES = 2 * 1024 * 1024


class ReindexResponse(BaseModel):
    ok: bool
    docs: int
    chunks: int
    avg_chars: float
    embedder: str
    build_ms: float = 0.0


@router.get("/stats", summary="索引与文档统计")
def stats() -> dict[str, Any]:
    settings = get_settings()
    index_stats = store_mod.stats()
    docs = []
    docs_file = settings.kb_dir / "docs.json"
    if docs_file.exists():
        payload = json.loads(docs_file.read_text(encoding="utf-8"))
        docs = [{"id": d["id"], "category": d["category"], "title": d["title"], "bullets": len(d["bullets"])} for d in payload["docs"]]
    return {
        "index": index_stats,
        "documents": docs,
        "doc_count": len(docs),
        "bullet_count": sum(d["bullets"] for d in docs),
        "categories": sorted({d["category"] for d in docs}),
        "chunk_size": settings.chunk_size,
        "chunk_overlap": settings.chunk_overlap,
    }


@router.get("/chunks", summary="查看切分结果（调试用）")
def chunks(limit: int = 5) -> dict[str, Any]:
    limit = max(1, min(limit, 50))
    rows = store_mod.all_chunks()[:limit]
    return {"count": len(rows), "chunks": rows}


@router.post("/upload", response_model=ReindexResponse, summary="上传 txt/md 文档并重建索引")
async def upload(file: UploadFile = File(...)) -> ReindexResponse:
    settings = get_settings()
    suffix = Path(file.filename or "upload.txt").suffix.lower()
    if suffix not in TEXT_SUFFIXES:
        raise HTTPException(
            status_code=415,
            detail=f"当前仅支持 {sorted(TEXT_SUFFIXES)}；PDF 解析需要额外依赖（pypdf），未启用。",
        )
    raw = await file.read()
    if len(raw) > MAX_BYTES:
        raise HTTPException(status_code=413, detail="文件超过 2MB 限制")
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError:
        raise HTTPException(status_code=415, detail="文件需为 UTF-8 编码的纯文本") from None

    title = Path(file.filename or "未命名文档").stem
    bullets = [line.strip().lstrip("-*•").strip() for line in text.splitlines() if line.strip()]
    bullets = [b for b in bullets if b and not b.startswith("#")]
    if not bullets:
        raise HTTPException(status_code=422, detail="文档没有可用内容（去除空行与标题后为空）")

    category = "用户上传"
    docs_file = settings.kb_dir / "docs.json"
    payload = json.loads(docs_file.read_text(encoding="utf-8"))
    doc_id = f"up{int(time.time())}"
    payload["docs"].append(
        {
            "id": doc_id,
            "category": category,
            "title": title,
            "file": f"{doc_id}-{re.sub(r'[^0-9A-Za-z一-龥]+', '-', title)}.md",
            "bullets": bullets,
            "content": "\n".join(f"- {b}" for b in bullets),
        }
    )
    payload["count"] = len(payload["docs"])
    docs_file.write_text(json.dumps(payload, ensure_ascii=False, indent=1), encoding="utf-8")
    logger.info("文档已入库", extra={"extra_fields": {"doc_id": doc_id, "title": title, "bullets": len(bullets)}})

    result = ingest_mod.ingest()
    return ReindexResponse(
        ok=True,
        docs=result["docs"],
        chunks=result["chunks"],
        avg_chars=result["avg_chars"],
        embedder=result["embedder"],
        build_ms=float(result.get("build_ms", 0) or 0),
    )


@router.post("/reindex", response_model=ReindexResponse, summary="全量重建索引")
def reindex() -> ReindexResponse:
    result = ingest_mod.ingest()
    return ReindexResponse(
        ok=True,
        docs=result["docs"],
        chunks=result["chunks"],
        avg_chars=result["avg_chars"],
        embedder=result["embedder"],
        build_ms=float(result.get("build_ms", 0) or 0),
    )
