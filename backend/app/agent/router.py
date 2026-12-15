"""Agent 编排：分诊（plan）→ 工具执行（tool）→ 检索（retrieval）→ 生成（generate）。

这个顺序是刻意的：把"决定去查什么"和"生成回答"拆成两个阶段，才能同时拿到
Agent 的工具决策能力和 token 级流式输出。代价是首字延迟多一次规划成本，
换来的是每一步都可埋点、可降级、可解释——这也是任务成功率能被定义的前提。
"""

from __future__ import annotations

import re
import time
from dataclasses import dataclass, field
from typing import Any, Iterator

from ..core.config import get_settings
from ..core.logging import get_logger
from ..core.prompt import build_messages
from ..llm import offline
from ..llm.client import LLMClient, Usage, estimate_tokens
from ..rag.embedding import encode_one
from ..rag.retriever import RetrievalResult, retrieve
from ..store import db
from .tools import TOOL_SPECS, ToolOutcome, run_tool

logger = get_logger("agent.router")

MULTI_TURN_HINT = re.compile(r"^(那|还有|这个|那个|它|他|她)|呢[？?]?$|也|上面|刚才")
CALC_HINT = re.compile(r"^\s*[\d.()\s]+\s*[\+\-\*/]\s*[\d.()\s]+\s*$")
SCHEDULE_HINT = re.compile(r"选课|补退选|考试周|考试安排|上课时间|第几周")
STAFF_HINT = re.compile(r"投诉|申诉|转人工|找谁|哪个部门|联系哪个")


@dataclass
class Plan:
    tool: str
    args: dict[str, Any]
    query: str
    reason: str
    source: str = "heuristic"

    def event(self) -> dict[str, Any]:
        return {"type": "plan", "tool": self.tool, "query": self.query, "reason": self.reason, "source": self.source}


@dataclass
class Generation:
    """生成阶段的运行状态：流式产出文本，同时记录 mode / usage / 是否拒答。"""

    mode: str = "offline"
    usage: Usage = field(default_factory=Usage)
    refused: bool = False
    fallback: bool = False
    model: str = ""
    error: str | None = None


def rewrite_query(question: str, history: list[dict[str, Any]] | None) -> str:
    """多轮指代消解：短问题 + 指代词时，拼上上一轮用户问题。"""
    question = (question or "").strip()
    if not history or len(question) > 18 or not MULTI_TURN_HINT.search(question):
        return question
    last_user = next((h["content"] for h in reversed(history) if h.get("role") == "user"), "")
    if not last_user:
        return question
    merged = f"{last_user} {question}"
    logger.info("多轮改写", extra={"extra_fields": {"from": question, "to": merged[:80]}})
    return merged


def plan_heuristic(question: str) -> Plan:
    if CALC_HINT.match(question):
        return Plan("calculate", {"expression": question.strip()}, question, "问题是一个纯算式，直接计算", "heuristic")
    if SCHEDULE_HINT.search(question):
        return Plan("get_class_schedule", {"topic": question}, question, "问题涉及教务时间节点", "heuristic")
    if STAFF_HINT.search(question):
        return Plan("escalate_to_staff", {"topic": question}, question, "问题需要人工/部门渠道", "heuristic")
    calc = re.search(r"(\d+(?:\.\d+)?)\s*[\-\+\*/]\s*(\d+(?:\.\d+)?)", question)
    if calc and re.search(r"便宜|贵|差|多少元", question):
        return Plan("calculate", {"expression": f"{calc.group(1)}-{calc.group(2)}"}, question, "问题包含金额比较", "heuristic")
    return Plan("search_campus_kb", {"query": question}, question, "默认走知识库检索", "heuristic")


def plan_llm(client: LLMClient, question: str, history: list[dict[str, Any]] | None) -> Plan:
    """用 function calling 决定调哪个工具；失败或不选工具时退回检索。"""
    messages = build_messages(question, context="（待检索）", history=history)
    result = client.chat(messages, tools=TOOL_SPECS)
    calls = getattr(result, "tool_calls", None) or []
    if not calls:
        return Plan("search_campus_kb", {"query": question}, question, "模型未选择工具，默认检索", "llm")
    call = calls[0]
    name = call.function.name
    import json

    try:
        args = json.loads(call.function.arguments or "{}")
    except json.JSONDecodeError:
        args = {}
    if name == "search_campus_kb":
        # 实测发现：规划模型会把复合问句改写成更短的检索词（如“校园巴士多久一班？坐地铁去市中心方便吗？”
        # → “校园巴士 班次 时刻”），第二个子问题在检索阶段直接消失，导致模型只能诚实拒答。
        # 工具名采纳模型的决策，检索 query 仍用完整问题（此前已完成多轮指代消解），避免有损改写。
        args["query"] = question
    elif name == "get_class_schedule":
        args.setdefault("topic", question)
    elif name == "calculate":
        args.setdefault("expression", question)
    elif name == "escalate_to_staff":
        args.setdefault("topic", question)
    else:
        name, args = "search_campus_kb", {"query": question}
    return Plan(name, args, str(args.get("query") or args.get("topic") or question), f"模型选择工具 {name}", "llm")


def build_plan(question: str, history: list[dict[str, Any]] | None, client: LLMClient) -> Plan:
    if client.available:
        try:
            return plan_llm(client, question, history)
        except Exception as exc:  # noqa: BLE001 - 规划失败不影响主链路
            logger.warning("LLM 规划失败，退回启发式：%s", exc)
    return plan_heuristic(question)


def _generate_stream(
    question: str,
    history: list[dict[str, Any]] | None,
    plan: Plan,
    outcome: ToolOutcome,
    retrieval: RetrievalResult,
    client: LLMClient,
    state: Generation,
) -> Iterator[str]:
    if client.available:
        state.mode = "llm"
        state.model = client.settings.llm_model
        messages = build_messages(
            question,
            context=retrieval.context(),
            history=history,
            tool_result=outcome.output if outcome.name != "search_campus_kb" else None,
        )
        produced = 0
        try:
            for piece in client.stream(messages):
                produced += len(piece)
                yield piece
            state.usage = client.last_usage
            if state.usage.prompt_tokens == 0:
                state.usage = Usage(
                    prompt_tokens=estimate_tokens(str(messages)),
                    completion_tokens=estimate_tokens(str(produced)),
                )
            return
        except Exception as exc:  # noqa: BLE001 - 流式中断不能吞掉已生成内容
            state.fallback = True
            state.error = str(exc)[:200]
            logger.warning("LLM 流式失败，降级离线引擎：%s", exc)
            if produced:
                yield "\n\n（模型服务中断，以上内容仅部分生成，请重试或参考来源文档。）"
                return

    state.mode = "offline"
    text, refused = offline.answer(question, retrieval, history)
    state.refused = refused
    for i in range(0, len(text), 12):
        yield text[i : i + 12]
    state.usage = Usage(prompt_tokens=estimate_tokens(retrieval.context() + question), completion_tokens=estimate_tokens(text))


def stream_answer(
    question: str,
    history: list[dict[str, Any]] | None = None,
    session_id: str = "anonymous",
    use_cache: bool = True,
    record: bool = True,
) -> Iterator[dict[str, Any]]:
    """SSE 事件流：plan → tool → retrieval → delta* → citations → done。"""
    settings = get_settings()
    started = time.perf_counter()
    client = LLMClient()

    raw_question = (question or "").strip()
    query = rewrite_query(raw_question, history)
    plan = build_plan(query, history, client)
    yield plan.event() | {"raw_question": raw_question, "query": query}

    outcome = run_tool(plan.tool, plan.args)
    retrieval = outcome.retrieval or retrieve(plan.query)
    yield {"type": "tool", "tool": outcome.name, "ok": outcome.ok, "output": outcome.output[:600], "escalated": outcome.escalated}
    yield {
        "type": "retrieval",
        "hit": retrieval.hit,
        "took_ms": retrieval.took_ms,
        "chunks": len(retrieval.chunks),
        "citations": retrieval.citations,
    }

    if use_cache and settings.cache_enabled and not bool(offline.detect_boundary(query)):
        try:
            hit = db.cache_lookup(encode_one(query), settings.cache_threshold)
        except Exception:  # noqa: BLE001 - 缓存不可用不影响主链路
            hit = None
        if hit:
            for i in range(0, len(hit["answer"]), 12):
                yield {"type": "delta", "text": hit["answer"][i : i + 12]}
            total_ms = (time.perf_counter() - started) * 1000
            yield {
                "type": "done",
                "mode": "cache",
                "cache_hit": True,
                "refused": False,
                "fallback": False,
                "latency_ms": round(total_ms, 1),
                "ttft_ms": round(total_ms, 1),
                "usage": {"prompt_tokens": 0, "completion_tokens": 0},
                "citations": hit["citations"] or retrieval.citations,
                "cached_question": hit["question"],
                "cache_score": hit["score"],
                "agent_steps": 1,
                "tool": outcome.name,
            }
            if record:
                db.add_trace(
                    endpoint="chat",
                    session_id=session_id,
                    question=raw_question,
                    latency_ms=total_ms,
                    ttft_ms=total_ms,
                    retrieval_hit=int(retrieval.hit),
                    success=1,
                    fallback_used=0,
                    cache_hit=1,
                    refused=0,
                    agent_steps=1,
                    tool_calls=[outcome.name],
                    mode="cache",
                )
            return

    state = Generation()
    text_parts: list[str] = []
    ttft = 0.0
    for piece in _generate_stream(raw_question, history, plan, outcome, retrieval, client, state):
        if not text_parts:
            ttft = (time.perf_counter() - started) * 1000
        text_parts.append(piece)
        yield {"type": "delta", "text": piece}

    answer_text = "".join(text_parts)
    refused = state.refused or "无法确认" in answer_text
    total_ms = (time.perf_counter() - started) * 1000
    citations = retrieval.citations

    yield {
        "type": "done",
        "mode": state.mode,
        "model": state.model,
        "cache_hit": False,
        "refused": refused,
        "fallback": state.fallback,
        "error": state.error,
        "latency_ms": round(total_ms, 1),
        "ttft_ms": round(ttft, 1),
        "usage": {"prompt_tokens": state.usage.prompt_tokens, "completion_tokens": state.usage.completion_tokens},
        "citations": citations,
        "agent_steps": 1,
        "tool": outcome.name,
    }

    if record:
        db.add_message(session_id, "user", raw_question)
        db.add_message(session_id, "assistant", answer_text, citations, state.mode)
        db.add_trace(
            endpoint="chat",
            session_id=session_id,
            question=raw_question,
            latency_ms=total_ms,
            ttft_ms=ttft,
            prompt_tokens=state.usage.prompt_tokens,
            completion_tokens=state.usage.completion_tokens,
            retrieval_hit=int(retrieval.hit),
            success=int(bool(answer_text.strip())),
            fallback_used=int(state.fallback),
            cache_hit=0,
            refused=int(refused),
            agent_steps=1,
            tool_calls=[outcome.name],
            mode=state.mode,
            error=state.error,
        )

    if (
        use_cache
        and settings.cache_enabled
        and state.mode != "cache"
        and answer_text.strip()
        and not refused
        and not state.fallback
    ):
        # use_cache=False（评测）时既不读也不写缓存：
        # 否则跑一次评测就把评测答案灌进线上缓存，cache_hit_rate 会瞬间失真。
        try:
            db.cache_store(query, encode_one(query), answer_text, citations)
        except Exception:  # noqa: BLE001
            pass


def run_answer(
    question: str,
    history: list[dict[str, Any]] | None = None,
    session_id: str = "eval",
    use_cache: bool = False,
    record: bool = True,
) -> dict[str, Any]:
    """非流式封装：评测与单测用同一份逻辑，避免出现两套行为。"""
    text_parts: list[str] = []
    done: dict[str, Any] = {}
    for event in stream_answer(question, history, session_id=session_id, use_cache=use_cache, record=record):
        if event["type"] == "delta":
            text_parts.append(event["text"])
        elif event["type"] == "done":
            done = event
    done["answer"] = "".join(text_parts)
    return done
