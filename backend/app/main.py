"""FastAPI 入口： lifespan 建库 + 建索引，挂载四个路由，统一异常出口。"""

from __future__ import annotations

import time
from contextlib import asynccontextmanager
from typing import Any, AsyncIterator

from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from .api import chat, eval_api, kb, metrics
from .core.config import get_settings
from .core.logging import get_logger
from .core.ratelimit import RULES, SlidingWindowLimiter, classify, client_ip
from .rag import ingest as ingest_mod
from .rag import store as store_mod
from .rag.embedding import get_embedder
from .store.db import init_db

logger = get_logger("app")
APP_STARTED = time.time()


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    settings = get_settings()
    init_db()
    index = store_mod.stats()
    if not index["ready"]:
        logger.info("索引为空，启动时自动入库")
        try:
            ingest_mod.ingest()
        except FileNotFoundError as exc:
            logger.warning("知识库缺失，跳过自动入库：%s", exc)
    logger.info(
        "服务启动",
        extra={
            "extra_fields": {
                "mode": settings.mode,
                "embedder": get_embedder().name,
                "model": settings.llm_model if settings.llm_enabled else None,
                "db": str(settings.db_path),
            }
        },
    )
    yield
    logger.info("服务关闭")


app = FastAPI(
    title="Campus Agent Platform",
    description="校园知识库 Agent 平台：FastAPI + 混合检索 RAG + 工具调用 Agent + 评测与指标",
    version="1.0.0",
    lifespan=lifespan,
)

_settings = get_settings()
_static_dir = _settings.static_dir
app.add_middleware(
    CORSMiddleware,
    allow_origins=list(_settings.cors_origins) or ["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(chat.router)
app.include_router(kb.router)
app.include_router(eval_api.router)
app.include_router(metrics.router)

_limiter = SlidingWindowLimiter()


@app.middleware("http")
async def rate_limit_middleware(request: Request, call_next):
    """按路由桶限流：公网部署时保护模型费用与索引重建。"""
    if get_settings().ratelimit_enabled and request.url.path.startswith("/api/"):
        bucket = classify(request.url.path)
        limit, window = RULES[bucket]
        host = request.client.host if request.client else "unknown"
        ip = client_ip(dict(request.headers), host)
        ok, retry = _limiter.allow(f"{bucket}:{ip}", limit, window)
        if not ok:
            return JSONResponse(
                status_code=429,
                content={"error": "rate_limited", "detail": f"请求过于频繁，请 {retry} 秒后再试", "bucket": bucket},
                headers={"Retry-After": str(retry)},
            )
    return await call_next(request)


@app.get("/health", tags=["ops"], summary="健康检查")
def health() -> dict[str, Any]:
    index = store_mod.stats()
    return {
        "status": "ok" if index["ready"] else "degraded",
        "uptime_s": round(time.time() - APP_STARTED, 1),
        "index_ready": index["ready"],
        "chunks": index["chunks"],
    }


@app.get("/api/meta", tags=["ops"], summary="运行模式与索引信息")
def meta() -> dict[str, Any]:
    settings = get_settings()
    return {
        "mode": settings.mode,
        "llm": {
            "enabled": settings.llm_enabled,
            "base_url": settings.llm_base_url if settings.llm_enabled else None,
            "model": settings.llm_model if settings.llm_enabled else None,
        },
        "rag": {
            "embedder": get_embedder().name,
            "chunk_size": settings.chunk_size,
            "chunk_overlap": settings.chunk_overlap,
            "top_k": settings.top_k,
            "bm25_top_k": settings.bm25_top_k,
            "rrf_k": settings.rrf_k,
            "index": store_mod.stats(),
        },
        "agent": {"max_steps": settings.max_steps, "tools": ["search_campus_kb", "get_class_schedule", "calculate", "escalate_to_staff"]},
        "cache": {"enabled": settings.cache_enabled, "threshold": settings.cache_threshold, "entries": metrics.db.cache_size()},
        "guard": {
            "ratelimit_enabled": settings.ratelimit_enabled,
            "daily_token_budget": settings.daily_token_budget,
            "tokens_today": metrics.db.tokens_today(),
            "static_ui": (_static_dir / "index.html").exists(),
        },
    }


@app.exception_handler(RequestValidationError)
async def validation_handler(request: Request, exc: RequestValidationError) -> JSONResponse:
    return JSONResponse(
        status_code=422,
        content={"error": "invalid_request", "detail": exc.errors()[:3], "path": str(request.url.path)},
    )


@app.exception_handler(Exception)
async def unhandled_handler(request: Request, exc: Exception) -> JSONResponse:
    logger.error("未处理异常", extra={"extra_fields": {"path": str(request.url.path), "err": type(exc).__name__}})
    return JSONResponse(
        status_code=500,
        content={"error": "internal_error", "detail": f"{type(exc).__name__}: {str(exc)[:200]}"},
    )


# ---- 单端口模式：同时托管前端构建产物（免 nginx，便于云托管 / 单容器部署） ----
# 仅在 backend/static 存在时生效；docker compose 仍由 nginx 托管前端并反代 /api。
if (_static_dir / "index.html").exists():
    if (_static_dir / "assets").is_dir():
        app.mount("/assets", StaticFiles(directory=_static_dir / "assets"), name="assets")

    @app.get("/{full_path:path}", include_in_schema=False)
    def spa_fallback(full_path: str):
        if full_path.startswith(("api/", "health", "docs", "redoc", "openapi.json")):
            raise HTTPException(status_code=404, detail="Not Found")
        base = _static_dir.resolve()
        candidate = (base / full_path).resolve()
        try:
            candidate.relative_to(base)
        except ValueError:
            raise HTTPException(status_code=404, detail="Not Found") from None
        if full_path and candidate.is_file():
            return FileResponse(candidate, headers={"Cache-Control": "public, max-age=86400"})
        return FileResponse(base / "index.html", headers={"Cache-Control": "no-cache"})
