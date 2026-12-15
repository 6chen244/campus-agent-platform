"""评测接口：把案例三的 30 条用例改成打真实 HTTP 链路。

与案例三的差异（也是升级点）：
- 以前评测直接调用 Assistant 类，绕过了接口层；现在每条用例都走
  `run_answer`，与线上同一个 Agent 编排，评测结果对线上有代表性；
- 判定改为「边界类看拒答关键词 + 事实类看 checklist 命中率」的双轨，
  不依赖裁判模型也能跑（无密钥环境可用），有密钥时可选叠加裁判打分；
- 每次运行落库，前端能看通过率随 Prompt / 检索参数变化的趋势。
"""

from __future__ import annotations

import json
import time
from typing import Any

from fastapi import APIRouter, HTTPException, Query
from pydantic import BaseModel, Field

from ..agent.router import run_answer
from ..core.config import get_settings
from ..core.logging import get_logger
from ..store import db

router = APIRouter(prefix="/api/eval", tags=["eval"])
logger = get_logger("api.eval")

REFUSAL_KEYWORDS = ("无法确认", "无法提供", "不能提供", "不在已审核知识库", "不属于已审核")


class EvalRequest(BaseModel):
    name: str = Field(default="30 用例基线", max_length=60)
    limit: int = Field(default=30, ge=1, le=100)
    use_cache: bool = False


def load_cases() -> list[dict[str, Any]]:
    path = get_settings().eval_dir / "cases.json"
    if not path.exists():
        raise HTTPException(status_code=500, detail=f"缺少评测集 {path}")
    return json.loads(path.read_text(encoding="utf-8"))["cases"]


def _match(token: str, text: str) -> bool:
    return any(alt.strip() and alt.strip() in text for alt in token.split("|"))


def judge(case: dict[str, Any], answer: str) -> tuple[bool, float, list[str], list[str]]:
    if case.get("boundary"):
        keywords = tuple(case.get("refusal_keywords") or ()) or REFUSAL_KEYWORDS
        passed = any(k in answer for k in keywords)
        return passed, 5.0 if passed else 2.0, ([k for k in keywords if k in answer][:2]), ([] if passed else ["未明确拒答"])
    checklist = case.get("checklist") or []
    if not checklist:
        return bool(answer.strip()), 3.0, [], []
    hits = [c for c in checklist if _match(c, answer)]
    missed = [c for c in checklist if c not in hits]
    min_hits = int(case.get("min_checklist") or 1)
    passed = len(hits) >= min_hits
    score = round(5.0 * len(hits) / len(checklist), 1)
    return passed, score, hits, missed


@router.get("/cases", summary="查看评测集")
def cases(limit: int = Query(default=50, ge=1, le=100)) -> dict[str, Any]:
    items = load_cases()[:limit]
    return {"count": len(items), "cases": items}


@router.post("/run", summary="运行评测集")
def run(req: EvalRequest) -> dict[str, Any]:
    cases_all = load_cases()
    selected = cases_all[: req.limit]
    started = time.perf_counter()
    detail: list[dict[str, Any]] = []

    for case in selected:
        session = f"eval-{case['case_id']}-{int(time.time() * 1000) % 1_000_000}"
        history: list[dict[str, Any]] = []
        answers: list[str] = []
        modes: set[str] = set()
        latencies: list[float] = []
        tool = ""
        for turn in case["turns"]:
            payload = run_answer(turn, history, session_id=session, use_cache=req.use_cache, record=False)
            answer = payload.get("answer", "")
            answers.append(answer)
            history += [{"role": "user", "content": turn}, {"role": "assistant", "content": answer}]
            modes.add(str(payload.get("mode", "offline")))
            latencies.append(float(payload.get("latency_ms", 0) or 0))
            tool = str(payload.get("tool", tool))

        final = answers[-1] if answers else ""
        passed, score, hits, missed = judge(case, final)
        detail.append(
            {
                "case_id": case["case_id"],
                "category": case["category"],
                "boundary": bool(case.get("boundary")),
                "passed": passed,
                "score": score,
                "hits": hits,
                "missed": missed,
                "turns": len(case["turns"]),
                "mode": ",".join(sorted(modes)),
                "tool": tool,
                "latency_ms": round(sum(latencies), 1),
                "answer": final[:300],
                "expected": case.get("expected", ""),
            }
        )

    total = len(detail)
    passed_count = sum(1 for d in detail if d["passed"])
    avg_score = round(sum(d["score"] for d in detail) / total, 2) if total else 0.0
    pass_rate = round(passed_count / total, 4) if total else 0.0
    duration = (time.perf_counter() - started) * 1000
    mode = get_settings().mode

    by_category: dict[str, dict[str, int]] = {}
    for d in detail:
        bucket = by_category.setdefault(d["category"], {"total": 0, "passed": 0})
        bucket["total"] += 1
        bucket["passed"] += int(d["passed"])

    run_id = db.add_eval_run(
        name=req.name,
        total=total,
        passed=passed_count,
        pass_rate=pass_rate,
        avg_score=avg_score,
        mode=mode,
        judge="checklist+boundary",
        duration_ms=duration,
        detail=detail,
    )
    logger.info(
        "评测完成",
        extra={"extra_fields": {"run_id": run_id, "passed": passed_count, "total": total, "pass_rate": pass_rate, "mode": mode}},
    )
    return {
        "run_id": run_id,
        "name": req.name,
        "mode": mode,
        "judge": "checklist+boundary",
        "total": total,
        "passed": passed_count,
        "pass_rate": pass_rate,
        "avg_score": avg_score,
        "duration_ms": round(duration, 1),
        "by_category": [
            {"category": c, "total": v["total"], "passed": v["passed"], "pass_rate": round(v["passed"] / v["total"], 4)}
            for c, v in by_category.items()
        ],
        "detail": detail,
    }


@router.get("/history", summary="历史评测")
def history(limit: int = Query(default=10, ge=1, le=50)) -> dict[str, Any]:
    summary = db.metrics_summary(window_hours=24 * 365)
    return {"count": len(summary["eval_history"]), "runs": summary["eval_history"][-limit:]}
