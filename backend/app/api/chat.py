"""对话接口：SSE 流式 + 非流式 + 历史查询。"""

from __future__ import annotations

import json
from typing import Any, Iterator

from fastapi import APIRouter, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from ..agent.router import run_answer, stream_answer
from ..store import db

router = APIRouter(prefix="/api/chat", tags=["chat"])

SSE_HEADERS = {
    "Cache-Control": "no-cache, no-transform",
    "Connection": "keep-alive",
    "X-Accel-Buffering": "no",
}


class ChatRequest(BaseModel):
    message: str = Field(min_length=1, max_length=2000, description="用户问题")
    session_id: str = Field(default="anonymous", max_length=64)
    use_cache: bool = True


class ChatResponse(BaseModel):
    answer: str
    citations: list[dict[str, Any]] = []
    mode: str = "offline"
    refused: bool = False
    fallback: bool = False
    latency_ms: float = 0.0
    ttft_ms: float = 0.0
    usage: dict[str, int] = {}
    agent_steps: int = 1
    tool: str = ""


def _sse(event: dict[str, Any]) -> str:
    return f"data: {json.dumps(event, ensure_ascii=False)}\n\n"


@router.post("/stream", summary="流式对话（SSE）")
def chat_stream(req: ChatRequest) -> StreamingResponse:
    history = db.get_history(req.session_id, limit=12)

    def gen() -> Iterator[str]:
        try:
            for event in stream_answer(req.message, history, session_id=req.session_id, use_cache=req.use_cache):
                yield _sse(event)
        except Exception as exc:  # noqa: BLE001 - 流内异常必须以事件形式告知前端
            yield _sse({"type": "error", "message": f"服务异常：{type(exc).__name__}", "detail": str(exc)[:300]})
            yield _sse({"type": "done", "mode": "error", "latency_ms": 0, "citations": []})

    return StreamingResponse(gen(), media_type="text/event-stream", headers=SSE_HEADERS)


@router.post("/ask", response_model=ChatResponse, summary="非流式对话")
def chat_ask(req: ChatRequest) -> ChatResponse:
    history = db.get_history(req.session_id, limit=12)
    payload = run_answer(req.message, history, session_id=req.session_id, use_cache=req.use_cache)
    return ChatResponse(
        answer=payload.get("answer", ""),
        citations=payload.get("citations", []),
        mode=payload.get("mode", "offline"),
        refused=payload.get("refused", False),
        fallback=payload.get("fallback", False),
        latency_ms=payload.get("latency_ms", 0.0),
        ttft_ms=payload.get("ttft_ms", 0.0),
        usage=payload.get("usage", {}),
        agent_steps=payload.get("agent_steps", 1),
        tool=payload.get("tool", ""),
    )


@router.get("/history/{session_id}", summary="会话历史")
def history(session_id: str, limit: int = 20) -> dict[str, Any]:
    if limit < 1 or limit > 100:
        raise HTTPException(status_code=400, detail="limit 需在 1~100 之间")
    rows = db.get_history(session_id, limit=limit)
    return {"session_id": session_id, "count": len(rows), "messages": rows}
