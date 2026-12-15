"""MCP server 协议级测试：用真实 MCP Client 走 stdio，抓日志污染 stdout 这类问题。"""

from __future__ import annotations

import asyncio
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path

try:
    from mcp import ClientSession
    from mcp.client.stdio import StdioServerParameters, stdio_client

    _HAS_MCP = True
except Exception:  # noqa: BLE001 - 未安装 mcp 时跳过，不影响其余测试
    _HAS_MCP = False

BACKEND_DIR = Path(__file__).resolve().parent.parent


def _payload(res) -> dict:
    data = getattr(res, "structured_content", None) or getattr(res, "structuredContent", None)
    if data:
        return data  # type: ignore[return-value]
    return json.loads(res.content[0].text)


async def _with_session(fn):
    """起一个 stdio 子进程 MCP server，跑完 fn 后干净关闭。

    用同步 TestCase + asyncio.run 而不是 IsolatedAsyncioTestCase：
    后者在 Windows 上若 setUp 报错，teardown 会卡在 anyio 的 cancel scope 上。
    """
    tmp = Path(tempfile.mkdtemp(prefix="campus-mcp-test-"))
    env = {
        **os.environ,
        "PYTHONPATH": str(BACKEND_DIR),
        "LOG_STREAM": "stderr",
        "LOG_LEVEL": "ERROR",
        "EMBEDDING_BACKEND": "hash",
        "INDEX_PATH": str(tmp / "index.sqlite3"),
        "DB_PATH": str(tmp / "app.sqlite3"),
    }
    params = StdioServerParameters(
        command=sys.executable, args=["-m", "mcp_server"], cwd=str(BACKEND_DIR), env=env
    )
    async with stdio_client(params) as (read, write):
        async with ClientSession(read, write) as session:
            await session.initialize()
            return await fn(session)


@unittest.skipUnless(_HAS_MCP, "mcp SDK 未安装")
class McpServerTest(unittest.TestCase):
    def test_list_tools_schema(self) -> None:
        async def check(session: ClientSession):
            tools = await session.list_tools()
            return [t.name for t in tools.tools], tools.tools

        names, tools = asyncio.run(_with_session(check))
        for expected in ("search_campus_kb", "get_document", "list_documents", "calculate", "escalate_to_staff"):
            self.assertIn(expected, names)
        search = next(t for t in tools if t.name == "search_campus_kb")
        schema = getattr(search, "input_schema", None) or getattr(search, "inputSchema", None)
        self.assertIn("query", schema["properties"])
        self.assertIn("query", schema["required"])

    def test_call_search_and_calculate(self) -> None:
        async def check(session: ClientSession):
            search = _payload(await session.call_tool("search_campus_kb", {"query": "研究生宿舍每学期多少钱", "top_k": 3}))
            calc = _payload(await session.call_tool("calculate", {"expression": "1234*56.7"}))
            doc = _payload(await session.call_tool("get_document", {"title": "宿舍管理规定"}))
            return search, calc, doc

        search, calc, doc = asyncio.run(_with_session(check))
        self.assertTrue(search["hit"])
        self.assertIn("宿舍管理规定", [r["title"] for r in search["results"]])
        self.assertTrue(search["citations"])
        self.assertEqual(calc, {"ok": True, "output": "69967.8"})
        self.assertTrue(doc["found"])
        self.assertIn("本科生宿舍", doc["content"])


if __name__ == "__main__":
    unittest.main()
