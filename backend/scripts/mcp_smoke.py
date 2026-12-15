"""MCP stdio 冒烟验证：以真实 MCP Client 身份挂载 server，列工具并调用三个工具。

    cd backend && PYTHONPATH=. python scripts/mcp_smoke.py

验证的是协议层（initialize / tools/list / tools/call 走 stdout JSON-RPC），
而不是直接 import 函数，能抓到日志污染 stdout 这类问题。
"""

from __future__ import annotations

import asyncio
import json
import os
import sys
from pathlib import Path

from mcp import ClientSession
from mcp.client.stdio import StdioServerParameters, stdio_client

BACKEND_DIR = Path(__file__).resolve().parent.parent


def _payload(res):
    """mcp 2.x 字段为 structured_content；兼容 1.x 的 structuredContent。"""
    return getattr(res, "structured_content", None) or getattr(res, "structuredContent", None)


async def run() -> None:
    env = {
        **os.environ,
        "PYTHONPATH": str(BACKEND_DIR),
        "LOG_STREAM": "stderr",
        "LOG_LEVEL": "WARNING",
        "EMBEDDING_BACKEND": os.environ.get("EMBEDDING_BACKEND", "hash"),
    }
    params = StdioServerParameters(
        command=sys.executable,
        args=["-m", "mcp_server"],
        cwd=str(BACKEND_DIR),
        env=env,
    )
    async with stdio_client(params) as (read, write):
        async with ClientSession(read, write) as session:
            init = await session.initialize()
            print("server:", init.server_info.name, init.server_info.version)
            tools = await session.list_tools()
            print("tools:", [t.name for t in tools.tools])
            for tool in tools.tools:
                print(f"  - {tool.name}: {(tool.description or '')[:48]}")

            res = await session.call_tool("search_campus_kb", {"query": "本科生宿舍和研究生宿舍的费用、位置", "top_k": 3})
            payload = _payload(res) or json.loads(res.content[0].text)
            print("\nsearch_campus_kb hit=", payload.get("hit"), "titles=", [r["title"] for r in payload.get("results", [])])
            print("  top snippet:", payload["results"][0]["text"][:80].replace("\n", " ") if payload.get("results") else "-")

            res = await session.call_tool("calculate", {"expression": "1234*56.7"})
            print("calculate:", (_payload(res) or res.content[0].text))

            res = await session.call_tool("get_document", {"title": "宿舍管理规定"})
            payload = _payload(res) or json.loads(res.content[0].text)
            print("get_document found=", payload.get("found"), "chars=", len(payload.get("content") or ""))

            res = await session.call_tool("list_documents", {})
            payload = _payload(res) or json.loads(res.content[0].text)
            print("list_documents count=", payload.get("count"))


if __name__ == "__main__":
    asyncio.run(run())
