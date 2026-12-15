"""轻量限流：内存滑动窗口，按「路由桶 + 客户端 IP」计数。

公网演示必须先有这一层：`/api/eval/run` 一次会发起 60 次模型调用，
`/api/kb/reindex` 会重建索引，不设限在公开链接上等于把账单交给路人。
单实例内存计数零依赖；多实例部署应换成 Redis 或在网关层限流。
"""

from __future__ import annotations

import threading
import time
from collections import defaultdict, deque

# bucket -> (window 内最大请求数, 窗口秒数)
RULES: dict[str, tuple[int, float]] = {
    "eval": (3, 300.0),      # 评测一次 30 条 × 2 次调用，限制最严
    "write": (10, 60.0),     # 重建索引 / 上传文档
    "chat": (30, 60.0),      # 对话（含 SSE）
    "default": (120, 60.0),  # 其余只读接口
}

MAX_KEYS = 5000


def classify(path: str) -> str:
    if path.startswith("/api/eval/run"):
        return "eval"
    if path in ("/api/kb/reindex", "/api/kb/upload"):
        return "write"
    if path.startswith("/api/chat/"):
        return "chat"
    return "default"


class SlidingWindowLimiter:
    def __init__(self) -> None:
        self._hits: dict[str, deque[float]] = defaultdict(deque)
        self._lock = threading.Lock()

    def allow(self, key: str, limit: int, window: float, now: float | None = None) -> tuple[bool, int]:
        """返回 (是否放行, 建议重试秒数)。"""
        ts = time.monotonic() if now is None else now
        cutoff = ts - window
        with self._lock:
            q = self._hits[key]
            while q and q[0] <= cutoff:
                q.popleft()
            if len(q) >= limit:
                retry = max(1, int(window - (ts - q[0])) + 1)
                return False, retry
            q.append(ts)
            if len(self._hits) > MAX_KEYS:
                stale = [k for k, v in self._hits.items() if not v or v[-1] <= cutoff]
                for k in stale[: MAX_KEYS // 2]:
                    self._hits.pop(k, None)
            return True, 0

    def reset(self) -> None:
        with self._lock:
            self._hits.clear()


def client_ip(headers: dict[str, str], fallback: str) -> str:
    """取真实客户端 IP：优先 X-Forwarded-For 首段（云托管/nginx 都会带）。"""
    xff = headers.get("x-forwarded-for") or headers.get("X-Forwarded-For")
    if xff:
        first = xff.split(",")[0].strip()
        if first:
            return first
    real = headers.get("x-real-ip") or headers.get("X-Real-IP")
    if real:
        return real.strip()
    return fallback or "unknown"
