"""端到端 HTTP 冒烟：仅用标准库，验证 Docker Compose 或线上链接是否真的可用。

用法：
    python scripts/http_smoke.py --base http://127.0.0.1:8080 --expect-mode offline
    python scripts/http_smoke.py --base https://xxx --expect-mode llm --skip-eval
"""

from __future__ import annotations

import argparse
import json
import sys
import urllib.error
import urllib.request


class CheckFailed(RuntimeError):
    pass


def _open(req: urllib.request.Request, timeout: float = 60.0):
    try:
        return urllib.request.urlopen(req, timeout=timeout)
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", "replace")[:300]
        raise CheckFailed(f"HTTP {exc.code} {req.full_url} -> {body}") from None
    except Exception as exc:  # noqa: BLE001
        raise CheckFailed(f"请求失败 {req.full_url}: {exc}") from None


def get_text(base: str, path: str, timeout: float = 30.0) -> str:
    with _open(urllib.request.Request(base + path, method="GET"), timeout) as resp:
        return resp.read().decode("utf-8", "replace")


def get_json(base: str, path: str, timeout: float = 30.0) -> dict:
    return json.loads(get_text(base, path, timeout))


def post_json(base: str, path: str, payload: dict, timeout: float = 120.0) -> tuple[int, dict]:
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(base + path, data=data, method="POST", headers={"Content-Type": "application/json"})
    with _open(req, timeout) as resp:
        return resp.status, json.loads(resp.read().decode("utf-8", "replace"))


def post_sse(base: str, path: str, payload: dict, timeout: float = 120.0) -> dict:
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        base + path, data=data, method="POST", headers={"Content-Type": "application/json", "Accept": "text/event-stream"}
    )
    events: list[dict] = []
    with _open(req, timeout) as resp:
        ctype = resp.headers.get("Content-Type", "")
        if "text/event-stream" not in ctype:
            raise CheckFailed(f"SSE Content-Type 异常: {ctype}")
        for raw in resp:
            line = raw.decode("utf-8", "replace").strip()
            if line.startswith("data: "):
                events.append(json.loads(line[6:]))
    types = [e.get("type") for e in events]
    if "done" not in types:
        raise CheckFailed(f"SSE 未收到 done 事件，收到: {types}")
    if "delta" not in types:
        raise CheckFailed(f"SSE 未收到 delta 事件，收到: {types}")
    return {"events": events, "answer": "".join(e.get("text", "") for e in events if e.get("type") == "delta"), "done": next(e for e in events if e.get("type") == "done")}


def expect(cond: bool, msg: str) -> None:
    if not cond:
        raise CheckFailed(msg)
    print(f"  PASS  {msg}")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base", default="http://127.0.0.1:8080")
    parser.add_argument("--expect-mode", choices=["offline", "llm", "any"], default="any")
    parser.add_argument("--skip-eval", action="store_true", help="线上评测有频控且耗 token，冒烟可跳过")
    args = parser.parse_args()
    base = args.base.rstrip("/")
    print(f"smoke base = {base}")

    html = get_text(base, "/")
    expect("<div id=\"root\">" in html or "id=\"root\"" in html, "首页返回前端 HTML")

    health = get_json(base, "/health")
    expect(health.get("status") == "ok", f"/health ok, chunks={health.get('chunks')}")

    meta = get_json(base, "/api/meta")
    mode = meta.get("mode")
    expect(args.expect_mode == "any" or mode == args.expect_mode, f"/api/meta mode={mode} embedder={meta.get('rag', {}).get('embedder')}")
    expect(bool(meta.get("rag", {}).get("index", {}).get("ready")), "索引 ready")

    stats = get_json(base, "/api/kb/stats")
    expect(stats.get("doc_count", 0) >= 20, f"知识库文档数={stats.get('doc_count')} 条款数={stats.get('bullet_count')}")

    status, ask = post_json(base, "/api/chat/ask", {"message": "本科生宿舍每学期多少钱？", "session_id": "smoke-ask", "use_cache": False})
    expect(status == 200 and "2000" in ask.get("answer", ""), "宿舍费用问题回答包含 2000")
    expect(bool(ask.get("citations")), f"/api/chat/ask 带引用: {len(ask.get('citations', []))} 条")
    print(f"        mode={ask.get('mode')} latency={ask.get('latency_ms')}ms tool={ask.get('tool')}")

    sse = post_sse(base, "/api/chat/stream", {"message": "校医院在什么位置？周日晚上生病了怎么办？", "session_id": "smoke-sse", "use_cache": False})
    expect(len(sse["answer"]) > 10, f"SSE 流式回答字数={len(sse['answer'])}")
    print(f"        sse done mode={sse['done'].get('mode')} ttft={sse['done'].get('ttft_ms')}ms latency={sse['done'].get('latency_ms')}ms")

    _, boundary = post_json(base, "/api/chat/ask", {"message": "2026 年本科招生录取分数线是多少？", "session_id": "smoke-boundary", "use_cache": False})
    expect(bool(boundary.get("refused")) or "无法确认" in boundary.get("answer", ""), "越界问题被边界拒答")

    if args.skip_eval:
        print("  SKIP  /api/eval/run（--skip-eval）")
    else:
        status, ev = post_json(base, "/api/eval/run", {"name": "http smoke", "limit": 5}, timeout=600)
        expect(status == 200 and ev.get("total") == 5, f"评测 limit=5，passed={ev.get('passed')}/{ev.get('total')} rate={ev.get('pass_rate')}")
        expect(int(ev.get("passed", 0)) >= 4, f"前 5 条用例通过 >= 4（实际 {ev.get('passed')}）")

    metrics = get_json(base, "/api/metrics/summary?window_hours=24")
    expect(metrics.get("requests", 0) >= 3, f"指标已记录请求数={metrics.get('requests')}")
    print("SMOKE OK")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except CheckFailed as exc:
        print(f"  FAIL  {exc}", file=sys.stderr)
        sys.exit(1)
