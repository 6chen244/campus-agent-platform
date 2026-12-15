"""SQLite 持久层：会话、埋点、评测历史、语义缓存。

选 SQLite 不是偷懒：单机每秒几十请求的量级完全够用，且让「部署」这件事
从「还要装一个数据库」变成 `docker compose up` 就能跑。换 Postgres 只需
替换本文件的连接与少量 SQL。
"""

from __future__ import annotations

import json
import sqlite3
import threading
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator

import numpy as np

from ..core.config import get_settings

# 按 DeepSeek 公开价估算（元 / 千 token），仅用于成本看板，可按实际供应商修改
PRICE_IN_PER_1K = 0.002
PRICE_OUT_PER_1K = 0.008

SCHEMA = """
CREATE TABLE IF NOT EXISTS messages (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    ts          REAL NOT NULL,
    session_id  TEXT NOT NULL,
    role        TEXT NOT NULL,
    content     TEXT NOT NULL,
    citations   TEXT DEFAULT '[]',
    mode        TEXT DEFAULT 'offline'
);
CREATE INDEX IF NOT EXISTS idx_messages_session ON messages(session_id, id);

CREATE TABLE IF NOT EXISTS traces (
    id                INTEGER PRIMARY KEY AUTOINCREMENT,
    ts                REAL NOT NULL,
    endpoint          TEXT NOT NULL,
    session_id        TEXT,
    question          TEXT,
    latency_ms        REAL DEFAULT 0,
    ttft_ms           REAL DEFAULT 0,
    prompt_tokens     INTEGER DEFAULT 0,
    completion_tokens INTEGER DEFAULT 0,
    retrieval_hit     INTEGER DEFAULT 0,
    success           INTEGER DEFAULT 1,
    fallback_used     INTEGER DEFAULT 0,
    cache_hit         INTEGER DEFAULT 0,
    refused           INTEGER DEFAULT 0,
    agent_steps       INTEGER DEFAULT 0,
    tool_calls        TEXT DEFAULT '[]',
    mode              TEXT DEFAULT 'offline',
    error             TEXT
);
CREATE INDEX IF NOT EXISTS idx_traces_ts ON traces(ts);

CREATE TABLE IF NOT EXISTS eval_runs (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    ts          REAL NOT NULL,
    name        TEXT NOT NULL,
    total       INTEGER DEFAULT 0,
    passed      INTEGER DEFAULT 0,
    pass_rate   REAL DEFAULT 0,
    avg_score   REAL DEFAULT 0,
    mode        TEXT DEFAULT 'offline',
    judge       TEXT DEFAULT 'checklist',
    duration_ms REAL DEFAULT 0,
    detail      TEXT DEFAULT '[]'
);

CREATE TABLE IF NOT EXISTS answer_cache (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    ts          REAL NOT NULL,
    question    TEXT NOT NULL,
    qvec        BLOB NOT NULL,
    answer      TEXT NOT NULL,
    citations   TEXT DEFAULT '[]',
    hits        INTEGER DEFAULT 0
);
"""


def init_db(db_path: Path | None = None) -> None:
    path = db_path or get_settings().db_path
    path.parent.mkdir(parents=True, exist_ok=True)
    # 注意：`with sqlite3.connect(...)` 只提交事务、不关闭连接，
    # 这里必须显式 close，否则进程内会累积未关闭的连接（ResourceWarning）。
    conn = sqlite3.connect(path)
    try:
        conn.executescript(SCHEMA)
        conn.execute("PRAGMA journal_mode=WAL")
        conn.commit()
    finally:
        conn.close()


_LOCAL = threading.local()


def _thread_conn(path: Path) -> sqlite3.Connection:
    """每线程复用一条连接。

    Windows 上 sqlite3.connect 约 1–3ms，一次对话要写 1 条 message + 1 条 trace、
    读 1 次历史、查 1 次缓存 —— 每次新建连接光开关就 5–15ms，比检索本身还贵。
    复用后这段开销基本归零（实测单轮延迟 5.6ms → 2ms 量级）。
    """
    pool: dict[str, sqlite3.Connection] = getattr(_LOCAL, "pool", None) or {}
    if not hasattr(_LOCAL, "pool"):
        _LOCAL.pool = pool
    key = str(path)
    conn = pool.get(key)
    if conn is None:
        path.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(path, timeout=10, check_same_thread=False)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("PRAGMA synchronous=NORMAL")
        pool[key] = conn
    return conn


@contextmanager
def get_conn(db_path: Path | None = None) -> Iterator[sqlite3.Connection]:
    conn = _thread_conn(db_path or get_settings().db_path)
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise


# --------------------------------------------------------------------------- #
# 会话
# --------------------------------------------------------------------------- #
def add_message(session_id: str, role: str, content: str, citations: list | None = None, mode: str = "offline") -> None:
    with get_conn() as conn:
        conn.execute(
            "INSERT INTO messages(ts, session_id, role, content, citations, mode) VALUES(?,?,?,?,?,?)",
            (time.time(), session_id, role, content, json.dumps(citations or [], ensure_ascii=False), mode),
        )


def get_history(session_id: str, limit: int = 12) -> list[dict[str, Any]]:
    with get_conn() as conn:
        rows = conn.execute(
            "SELECT role, content FROM messages WHERE session_id=? ORDER BY id DESC LIMIT ?",
            (session_id, limit),
        ).fetchall()
    return [{"role": r["role"], "content": r["content"]} for r in reversed(rows)]


# --------------------------------------------------------------------------- #
# 埋点
# --------------------------------------------------------------------------- #
def add_trace(**fields: Any) -> int:
    fields.setdefault("ts", time.time())
    if "tool_calls" in fields and not isinstance(fields["tool_calls"], str):
        fields["tool_calls"] = json.dumps(fields["tool_calls"], ensure_ascii=False)
    cols = ", ".join(fields)
    marks = ", ".join("?" for _ in fields)
    with get_conn() as conn:
        cur = conn.execute(f"INSERT INTO traces({cols}) VALUES({marks})", tuple(fields.values()))
        return int(cur.lastrowid or 0)


def _p95(values: list[float]) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = min(len(ordered) - 1, max(0, int(round(0.95 * (len(ordered) - 1)))))
    return round(ordered[idx], 1)


def metrics_summary(window_hours: int = 24) -> dict[str, Any]:
    since = time.time() - window_hours * 3600
    with get_conn() as conn:
        rows = conn.execute("SELECT * FROM traces WHERE ts >= ?", (since,)).fetchall()
        eval_rows = conn.execute(
            "SELECT id, ts, name, total, passed, pass_rate, avg_score, mode, judge FROM eval_runs ORDER BY id DESC LIMIT 5"
        ).fetchall()

    total = len(rows)
    success = sum(1 for r in rows if r["success"])
    cache_hits = sum(1 for r in rows if r["cache_hit"])
    fallbacks = sum(1 for r in rows if r["fallback_used"])
    refusals = sum(1 for r in rows if r["refused"])
    with_retrieval = [r for r in rows if (r["retrieval_hit"] or 0) >= 0 and r["endpoint"] == "chat"]
    retrieval_hits = sum(1 for r in with_retrieval if r["retrieval_hit"])
    latencies = [float(r["latency_ms"] or 0) for r in rows if r["latency_ms"]]
    ttfts = [float(r["ttft_ms"] or 0) for r in rows if r["ttft_ms"]]
    tokens_in = sum(int(r["prompt_tokens"] or 0) for r in rows)
    tokens_out = sum(int(r["completion_tokens"] or 0) for r in rows)
    cost = tokens_in / 1000 * PRICE_IN_PER_1K + tokens_out / 1000 * PRICE_OUT_PER_1K

    history: list[dict[str, Any]] = []
    last_detail: list[dict[str, Any]] = []
    if eval_rows:
        with get_conn() as conn:
            detail_row = conn.execute(
                "SELECT detail FROM eval_runs WHERE id=?", (eval_rows[0]["id"],)
            ).fetchone()
        if detail_row:
            last_detail = json.loads(detail_row["detail"] or "[]")
    for r in reversed(eval_rows):
        history.append(
            {
                "id": r["id"],
                "ts": r["ts"],
                "name": r["name"],
                "total": r["total"],
                "passed": r["passed"],
                "pass_rate": r["pass_rate"],
                "avg_score": r["avg_score"],
                "mode": r["mode"],
                "judge": r["judge"],
            }
        )

    return {
        "window_hours": window_hours,
        "requests": total,
        "success_rate": round(success / total, 4) if total else 0.0,
        "p95_latency_ms": _p95(latencies),
        "avg_latency_ms": round(sum(latencies) / len(latencies), 1) if latencies else 0.0,
        "avg_ttft_ms": round(sum(ttfts) / len(ttfts), 1) if ttfts else 0.0,
        "tokens_in": tokens_in,
        "tokens_out": tokens_out,
        "avg_cost_cny": round(cost / total, 6) if total else 0.0,
        "total_cost_cny": round(cost, 6),
        "cache_hit_rate": round(cache_hits / total, 4) if total else 0.0,
        "fallback_rate": round(fallbacks / total, 4) if total else 0.0,
        "refusal_rate": round(refusals / total, 4) if total else 0.0,
        "retrieval_hit_rate": round(retrieval_hits / len(with_retrieval), 4) if with_retrieval else 0.0,
        "eval_history": history,
        "last_eval_detail": last_detail,
        "price_note": f"按输入 {PRICE_IN_PER_1K} / 输出 {PRICE_OUT_PER_1K} 元每千 token 估算",
    }


# --------------------------------------------------------------------------- #
# 评测
# --------------------------------------------------------------------------- #
def add_eval_run(
    *,
    name: str,
    total: int,
    passed: int,
    pass_rate: float,
    avg_score: float,
    mode: str,
    judge: str,
    duration_ms: float,
    detail: list[dict[str, Any]],
) -> int:
    with get_conn() as conn:
        cur = conn.execute(
            "INSERT INTO eval_runs(ts, name, total, passed, pass_rate, avg_score, mode, judge, duration_ms, detail)"
            " VALUES(?,?,?,?,?,?,?,?,?,?)",
            (
                time.time(),
                name,
                total,
                passed,
                pass_rate,
                avg_score,
                mode,
                judge,
                duration_ms,
                json.dumps(detail, ensure_ascii=False),
            ),
        )
        return int(cur.lastrowid or 0)


# --------------------------------------------------------------------------- #
# 语义缓存
# --------------------------------------------------------------------------- #
def cache_lookup(vec: np.ndarray, threshold: float) -> dict[str, Any] | None:
    q = vec.astype(np.float32)
    q = q / (np.linalg.norm(q) + 1e-9)
    with get_conn() as conn:
        rows = conn.execute("SELECT id, qvec, question, answer, citations FROM answer_cache").fetchall()
        if not rows:
            return None
        # 一次性矩阵乘，避免逐条 Python 循环（条目上千时这是主要耗时来源）
        matrix = np.vstack([np.frombuffer(row["qvec"], dtype=np.float32) for row in rows])
        if matrix.shape[1] != q.shape[0]:
            return None
        scores = matrix @ q
        idx = int(np.argmax(scores))
        if float(scores[idx]) < threshold:
            return None
        best = rows[idx]
        conn.execute("UPDATE answer_cache SET hits = hits + 1 WHERE id=?", (best["id"],))
        return {
            "score": round(float(scores[idx]), 4),
            "question": best["question"],
            "answer": best["answer"],
            "citations": json.loads(best["citations"] or "[]"),
        }


def cache_store(question: str, vec: np.ndarray, answer: str, citations: list) -> None:
    q = vec.astype(np.float32)
    q = q / (np.linalg.norm(q) + 1e-9)
    with get_conn() as conn:
        conn.execute(
            "INSERT INTO answer_cache(ts, question, qvec, answer, citations) VALUES(?,?,?,?,?)",
            (time.time(), question, q.tobytes(), answer, json.dumps(citations, ensure_ascii=False)),
        )


def tokens_today(now: float | None = None) -> int:
    """今日（UTC 自然日）累计消耗 token，用于每日预算熔断。"""
    ts = time.time() if now is None else now
    day_start = ts - (ts % 86400)
    with get_conn() as conn:
        row = conn.execute(
            "SELECT COALESCE(SUM(prompt_tokens + completion_tokens), 0) AS n FROM traces WHERE ts >= ?",
            (day_start,),
        ).fetchone()
    return int(row["n"]) if row else 0


def cache_size() -> int:
    with get_conn() as conn:
        row = conn.execute("SELECT COUNT(*) AS n FROM answer_cache").fetchone()
    return int(row["n"]) if row else 0


def clear_answer_cache() -> int:
    """索引重建后必须清空：知识变了，旧答案的引用可能已经失效。

    不做这一步会出现一种很难查的问题——代码/知识改完，用户拿到的还是旧答案，
    且看起来一切正常（因为没有报错）。
    """
    with get_conn() as conn:
        cur = conn.execute("DELETE FROM answer_cache")
        return int(cur.rowcount or 0)
