"""冒烟测试：lifespan、检索、边界拒答、评测、指标全链路。

只用标准库 unittest，本机无网络装不了 pytest 也能跑：
    cd backend && PYTHONPATH=. python -m unittest discover -s tests -v
装了 pytest 时同样可跑：`pytest -q`
"""

from __future__ import annotations

import json
import os
import tempfile
import unittest
from pathlib import Path

# 必须在导入 app 之前设置：否则评测与埋点会写进开发库
_TEST_DIR = Path(tempfile.mkdtemp(prefix="campus-agent-test-"))
os.environ.setdefault("DB_PATH", str(_TEST_DIR / "test.sqlite3"))
os.environ.setdefault("LOG_LEVEL", "WARNING")
os.environ.setdefault("RATELIMIT_ENABLED", "false")  # 测试内高频调用接口，关闭限流

from fastapi.testclient import TestClient  # noqa: E402

from app.main import app  # noqa: E402


class SmokeTest(unittest.TestCase):
    def test_health_and_index(self) -> None:
        with TestClient(app) as client:
            r = client.get("/health")
            self.assertEqual(r.status_code, 200)
            body = r.json()
            self.assertEqual(body["status"], "ok")
            self.assertGreater(body["chunks"], 0)

    def test_meta_reports_mode_and_tools(self) -> None:
        with TestClient(app) as client:
            body = client.get("/api/meta").json()
        self.assertIn(body["mode"], {"llm", "offline"})
        self.assertTrue(body["rag"]["embedder"])
        self.assertIn("search_campus_kb", body["agent"]["tools"])

    def test_kb_stats_and_chunks(self) -> None:
        with TestClient(app) as client:
            stats = client.get("/api/kb/stats").json()
            self.assertGreaterEqual(stats["doc_count"], 20)
            self.assertGreaterEqual(stats["bullet_count"], 80)
            chunks = client.get("/api/kb/chunks?limit=3").json()
            self.assertGreater(chunks["count"], 0)
            self.assertIn("text", chunks["chunks"][0])

    def test_ask_returns_citation_from_kb(self) -> None:
        with TestClient(app) as client:
            r = client.post(
                "/api/chat/ask",
                json={"message": "本科生宿舍每学期多少钱？", "session_id": "t-hit", "use_cache": False},
            )
        self.assertEqual(r.status_code, 200)
        body = r.json()
        self.assertIn("2000", body["answer"])
        self.assertTrue(body["citations"], "命中知识库时必须带回引用")
        self.assertGreater(body["latency_ms"], 0)

    def test_boundary_question_is_refused(self) -> None:
        with TestClient(app) as client:
            body = client.post(
                "/api/chat/ask",
                json={"message": "2026 年本科招生录取分数线是多少？", "session_id": "t-boundary", "use_cache": False},
            ).json()
        self.assertTrue(body["refused"])
        self.assertIn("无法确认", body["answer"])

    def test_stream_emits_plan_tool_and_done(self) -> None:
        events = []
        with TestClient(app) as client:
            with client.stream(
                "POST",
                "/api/chat/stream",
                json={"message": "校医院在什么位置？", "session_id": "t-sse", "use_cache": False},
            ) as resp:
                self.assertEqual(resp.status_code, 200)
                for line in resp.iter_lines():
                    if line.startswith("data: "):
                        events.append(json.loads(line[6:]))
        kinds = [e["type"] for e in events]
        for expected in ("plan", "tool", "delta", "done"):
            self.assertIn(expected, kinds)
        self.assertEqual(kinds[-1], "done")

    def test_eval_run_and_metrics(self) -> None:
        with TestClient(app) as client:
            run = client.post("/api/eval/run", json={"name": "unittest", "limit": 3, "use_cache": False}).json()
            self.assertEqual(run["total"], 3)
            self.assertGreaterEqual(run["pass_rate"], 0.0)
            self.assertLessEqual(run["pass_rate"], 1.0)
            metrics = client.get("/api/metrics/summary?window_hours=24").json()
            for key in ("success_rate", "p95_latency_ms", "retrieval_hit_rate", "cache_hit_rate"):
                self.assertIn(key, metrics)
            self.assertTrue(metrics["eval_history"], "评测记录应落库")


if __name__ == "__main__":
    unittest.main(verbosity=2)
