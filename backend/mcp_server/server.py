"""把校园知识库能力封装成 MCP server（stdio 传输）。

任何 MCP Host（Claude Desktop / WorkBuddy / Cursor / 自研 Agent）都可以直接挂载：
    {"mcpServers": {"campus-kb": {"command": "python", "args": ["-m", "mcp_server"],
                                   "cwd": "<backend 目录>"}}}

设计约束：
- 工具实现全部复用 `app.agent.tools` / `app.rag.retriever`，不复制业务逻辑——
  HTTP 接口与 MCP 工具共用同一份检索与工具代码，行为一致，修一处两边都生效。
- stdio 协议用 stdout 传 JSON-RPC，日志必须在导入 `app.*` 之前切到 stderr，
  否则一行 JSON 日志就会让 Host 解析失败（`LOG_STREAM=stderr`，见 `app/core/logging.py`）。
"""

from __future__ import annotations

import os

# 必须在导入 app.* 之前设置：logging 在首次 get_logger() 时就把 handler 绑定到 stdout/stderr
os.environ.setdefault("LOG_STREAM", "stderr")

from typing import Any  # noqa: E402

from mcp.server.mcpserver import MCPServer  # noqa: E402

from app.agent.tools import run_tool  # noqa: E402
from app.core.logging import get_logger  # noqa: E402
from app.rag import store as store_mod  # noqa: E402
from app.rag.ingest import ingest, load_docs  # noqa: E402
from app.rag.retriever import retrieve  # noqa: E402
from app.store.db import init_db  # noqa: E402

logger = get_logger("mcp.server")

SERVER_NAME = "campus-kb"
SERVER_VERSION = "1.0.0"

INSTRUCTIONS = (
    "校园已审核知识库（29 篇文档 / 89 条条款）。回答学校事实前先调用 search_campus_kb，"
    "需要完整文档时用 get_document；只依据工具返回的内容回答，缺失信息明确说无法确认，"
    "不要编造金额、电话、时间；回答末尾注明来源文档标题。"
)

mcp = MCPServer(
    name=SERVER_NAME,
    instructions=INSTRUCTIONS,
    version=SERVER_VERSION,
)


def ensure_ready() -> dict[str, Any]:
    """MCP server 不走 FastAPI lifespan：启动时自己建库、索引为空时自动入库。"""
    init_db()
    index = store_mod.stats()
    rebuilt = False
    if not index["ready"]:
        stats = ingest()
        index = store_mod.stats()
        rebuilt = True
        logger.info("MCP 启动时自动入库", extra={"extra_fields": stats})
    return {"chunks": index["chunks"], "embedder": index.get("embedder"), "rebuilt": rebuilt}


@mcp.tool(
    name="search_campus_kb",
    description=(
        "检索校园已审核知识库（混合检索：向量 + BM25，RRF 融合）。输入自然语言问题或关键词，"
        "返回命中的条款片段及其来源文档标题、分类与分数。"
    ),
)
def search_campus_kb(query: str, top_k: int = 5) -> dict[str, Any]:
    """检索校园知识库。

    Args:
        query: 用户问题或检索关键词，尽量保留问题里的实体（如「研究生宿舍 费用」）。
        top_k: 返回片段数，1~10，默认 5。
    """
    query = (query or "").strip()
    if not query:
        return {"hit": False, "query": query, "results": [], "citations": [], "error": "query 不能为空"}
    limit = max(1, min(int(top_k or 5), 10))
    result = retrieve(query, top_k=limit)
    logger.info(
        "MCP search_campus_kb",
        extra={"extra_fields": {"query": query, "hit": result.hit, "chunks": len(result.chunks)}},
    )
    return {
        "hit": result.hit,
        "query": query,
        "took_ms": round(result.took_ms, 2),
        "results": [
            {
                "rank": rank,
                "title": chunk.title,
                "category": chunk.category,
                "score": round(chunk.score, 4),
                "text": chunk.text,
            }
            for rank, chunk in enumerate(result.chunks, start=1)
        ],
        "citations": result.citations,
    }


@mcp.tool(
    name="list_documents",
    description="列出知识库里的全部文档标题、分类与字数，供 Host 先了解知识库覆盖范围。",
)
def list_documents() -> dict[str, Any]:
    docs = load_docs()
    return {
        "count": len(docs),
        "documents": [
            {
                "id": d.get("id"),
                "title": d.get("title"),
                "category": d.get("category"),
                "bullets": len(d.get("bullets") or []),
                "chars": len(d.get("content") or ""),
            }
            for d in docs
        ],
    }


@mcp.tool(
    name="get_document",
    description="按标题取一篇知识库文档的完整内容；标题需与 list_documents 返回的一致（支持包含匹配）。",
)
def get_document(title: str) -> dict[str, Any]:
    docs = load_docs()
    needle = (title or "").strip()
    if not needle:
        return {"found": False, "error": "title 不能为空"}
    exact = next((d for d in docs if d.get("title") == needle), None)
    partial = [d for d in docs if needle in (d.get("title") or "")] if exact is None else []
    doc = exact or (partial[0] if len(partial) == 1 else None)
    if doc is None:
        return {
            "found": False,
            "error": "未找到匹配文档" if not partial else f"匹配到 {len(partial)} 篇，请写更完整的标题",
            "titles": [d.get("title") for d in (partial or docs)],
        }
    return {
        "found": True,
        "id": doc.get("id"),
        "title": doc.get("title"),
        "category": doc.get("category"),
        "content": doc.get("content"),
        "citations": [{"title": doc.get("title"), "category": doc.get("category"), "doc_id": doc.get("id")}],
    }


@mcp.tool(
    name="get_class_schedule",
    description="查询选课、补退选、考试周等教务时间节点相关的条款。",
)
def get_class_schedule(topic: str) -> dict[str, Any]:
    outcome = run_tool("get_class_schedule", {"topic": topic})
    return {
        "ok": outcome.ok,
        "output": outcome.output,
        "citations": outcome.retrieval.citations if outcome.retrieval else [],
    }


@mcp.tool(
    name="calculate",
    description="安全计算四则运算表达式（只允许数字与 + - * / ( ) 和小数，不做 eval）。",
)
def calculate(expression: str) -> dict[str, Any]:
    outcome = run_tool("calculate", {"expression": expression})
    return {"ok": outcome.ok, "output": outcome.output}


@mcp.tool(
    name="escalate_to_staff",
    description="问题涉及投诉、申诉、转人工时，返回对应部门的官方渠道并标记 escalated。",
)
def escalate_to_staff(topic: str) -> dict[str, Any]:
    outcome = run_tool("escalate_to_staff", {"topic": topic})
    return {"ok": outcome.ok, "escalated": outcome.escalated, "output": outcome.output}


def main() -> None:
    info = ensure_ready()
    logger.info("MCP server 启动", extra={"extra_fields": {"transport": "stdio", "name": SERVER_NAME, **info}})
    mcp.run("stdio")


if __name__ == "__main__":
    main()
