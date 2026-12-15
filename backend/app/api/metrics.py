"""指标接口：任务成功率、P95 延迟、成本、缓存命中、检索命中。"""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Query

from ..core.config import get_settings
from ..rag.embedding import get_embedder
from ..rag import store as store_mod
from ..store import db

router = APIRouter(prefix="/api/metrics", tags=["metrics"])


@router.get("/summary", summary="聚合指标（默认近 24h）")
def summary(window_hours: int = Query(default=24, ge=1, le=8760)) -> dict[str, Any]:
    payload = db.metrics_summary(window_hours=window_hours)
    payload["mode"] = get_settings().mode
    payload["embedder"] = get_embedder().name
    payload["index"] = store_mod.stats()
    payload["cache_entries"] = db.cache_size()
    payload["metric_definitions"] = {
        "success_rate": "success=1 的请求 / 全部对话请求；success 的定义是产生了非空回答且未触发异常",
        "p95_latency_ms": "全部对话请求耗时的 95 分位（含规划、检索、生成）",
        "avg_ttft_ms": "首个 token 到达时间均值，缓存命中时等于总耗时",
        "retrieval_hit_rate": "检索结果通过阈值（向量分或 BM25 命中）的请求占比",
        "refusal_rate": "回答中含「无法确认」等边界话术的请求占比",
        "avg_cost_cny": "按输入/输出 token 单价估算的单次成本，不含检索与基础设施",
    }
    return payload
