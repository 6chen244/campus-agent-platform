"""部署防护单测：限流滑动窗口 + 每日 token 预算熔断 + 单端口 SPA 托管。"""

from __future__ import annotations

import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

_TEST_DIR = Path(tempfile.mkdtemp(prefix="campus-agent-guard-"))
os.environ.setdefault("DB_PATH", str(_TEST_DIR / "guard.sqlite3"))
os.environ.setdefault("LOG_LEVEL", "WARNING")
os.environ.setdefault("RATELIMIT_ENABLED", "false")

from app.core.ratelimit import SlidingWindowLimiter, classify, client_ip  # noqa: E402
from app.core.config import get_settings  # noqa: E402
from app.llm.client import LLMClient, Usage  # noqa: E402


def _client_with_budget(budget: int) -> LLMClient:
    c = LLMClient.__new__(LLMClient)
    c.settings = mock.Mock(daily_token_budget=budget)
    c.last_usage = Usage()
    c._client = object()  # 模拟已配置密钥
    c._budget_ok = None
    return c


class RateLimitTest(unittest.TestCase):
    def test_sliding_window_blocks_then_recovers(self) -> None:
        limiter = SlidingWindowLimiter()
        for i in range(3):
            ok, retry = limiter.allow("chat:1.2.3.4", limit=3, window=10.0, now=100.0 + i)
            self.assertTrue(ok)
            self.assertEqual(retry, 0)
        ok, retry = limiter.allow("chat:1.2.3.4", limit=3, window=10.0, now=104.0)
        self.assertFalse(ok)
        self.assertGreaterEqual(retry, 1)
        # 窗口滑过后恢复
        ok, _ = limiter.allow("chat:1.2.3.4", limit=3, window=10.0, now=111.0)
        self.assertTrue(ok)

    def test_buckets_isolated_by_ip(self) -> None:
        limiter = SlidingWindowLimiter()
        self.assertTrue(limiter.allow("chat:a", limit=1, window=60.0, now=1.0)[0])
        self.assertFalse(limiter.allow("chat:a", limit=1, window=60.0, now=2.0)[0])
        self.assertTrue(limiter.allow("chat:b", limit=1, window=60.0, now=2.0)[0])

    def test_classify_and_ip(self) -> None:
        self.assertEqual(classify("/api/eval/run"), "eval")
        self.assertEqual(classify("/api/kb/reindex"), "write")
        self.assertEqual(classify("/api/chat/stream"), "chat")
        self.assertEqual(classify("/api/meta"), "default")
        self.assertEqual(client_ip({"x-forwarded-for": "1.2.3.4, 10.0.0.1"}, "127.0.0.1"), "1.2.3.4")
        self.assertEqual(client_ip({}, "127.0.0.1"), "127.0.0.1")


class TokenBudgetTest(unittest.TestCase):
    def test_unlimited_when_budget_zero(self) -> None:
        c = _client_with_budget(0)
        self.assertTrue(c.available)

    def test_exhausted_budget_degrades(self) -> None:
        c = _client_with_budget(1000)
        with mock.patch("app.store.db.tokens_today", return_value=1500):
            self.assertFalse(c.available)
        c2 = _client_with_budget(1000)
        with mock.patch("app.store.db.tokens_today", return_value=200):
            self.assertTrue(c2.available)

    def test_no_key_always_unavailable(self) -> None:
        c = _client_with_budget(0)
        c._client = None
        self.assertFalse(c.available)


class SinglePortTest(unittest.TestCase):
    def test_static_ui_served_when_built(self) -> None:
        static_dir = get_settings().static_dir
        if not (static_dir / "index.html").exists():
            self.skipTest("未构建 backend/static，跳过单端口测试")
        from fastapi.testclient import TestClient

        from app.main import app

        with TestClient(app) as tc:
            home = tc.get("/")
            self.assertEqual(home.status_code, 200)
            self.assertIn('id="root"', home.text)
            spa = tc.get("/some/deep/route")
            self.assertEqual(spa.status_code, 200)
            self.assertIn('id="root"', spa.text)
            missing = tc.get("/api/not-exist")
            self.assertEqual(missing.status_code, 404)


if __name__ == "__main__":
    unittest.main()
