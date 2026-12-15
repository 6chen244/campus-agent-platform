"""LLM 客户端：统一接入 + 重试退避 + 7 类异常中文映射 + token 计量。

异常映射沿用案例二/三的实测分类：把 SDK 抛出的底层异常翻译成用户能看懂的
中文提示，同时保留 `kind` 供埋点聚合（哪种失败最常见，直接决定先修什么）。
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Iterator

from ..core.config import get_settings
from ..core.logging import get_logger

logger = get_logger("llm.client")

RETRYABLE = {"rate_limit", "timeout", "connection", "server"}


class LLMError(RuntimeError):
    def __init__(self, kind: str, message: str) -> None:
        super().__init__(message)
        self.kind = kind
        self.message = message


@dataclass
class Usage:
    prompt_tokens: int = 0
    completion_tokens: int = 0

    @property
    def total(self) -> int:
        return self.prompt_tokens + self.completion_tokens


@dataclass
class LLMResult:
    text: str = ""
    usage: Usage = field(default_factory=Usage)
    model: str = ""
    fallback: bool = False
    error: str | None = None


def _map_exception(exc: Exception) -> LLMError:
    name = type(exc).__name__
    text = str(exc)[:200]
    if "Authentication" in name:
        return LLMError("auth", "API 密钥无效或已过期，请检查 LLM_API_KEY。")
    if "RateLimit" in name:
        return LLMError("rate_limit", "请求过于频繁（限流），请稍后重试。")
    if "Timeout" in name:
        return LLMError("timeout", "模型响应超时，请重试或缩短问题。")
    if "Connection" in name:
        return LLMError("connection", "无法连接模型服务，请检查网络或 BASE_URL。")
    if "BadRequest" in name:
        return LLMError("bad_request", f"请求不合法（可能是上下文过长）：{text}")
    if "InternalServer" in name or "5" == str(getattr(exc, "status_code", ""))[:1]:
        return LLMError("server", "模型服务端错误，请稍后重试。")
    return LLMError("unknown", f"调用失败：{text or name}")


def estimate_tokens(text: str) -> int:
    """粗估：中文约 1 字 1 token，英文约 4 字符 1 token。"""
    if not text:
        return 0
    zh = sum(1 for c in text if "\u4e00" <= c <= "\u9fff")
    other = len(text) - zh
    return int(zh + other / 4) + 1


class LLMClient:
    def __init__(self) -> None:
        self.settings = get_settings()
        self.last_usage = Usage()
        self._client = None
        self._budget_ok: bool | None = None
        if self.settings.llm_enabled:
            from openai import OpenAI

            self._client = OpenAI(
                api_key=self.settings.llm_api_key,
                base_url=self.settings.llm_base_url,
                timeout=self.settings.llm_timeout,
                max_retries=0,  # 由本类控制退避节奏，便于埋点记录重试次数
            )

    @property
    def available(self) -> bool:
        """密钥可用且未超出每日预算时才走模型；超预算自动降级离线引擎。"""
        if self._client is None:
            return False
        budget = self.settings.daily_token_budget
        if budget <= 0:
            return True
        if self._budget_ok is None:
            from ..store import db

            try:
                used = db.tokens_today()
            except Exception:  # noqa: BLE001 - 读取失败不阻断，按可用处理
                used = 0
            self._budget_ok = used < budget
            if not self._budget_ok:
                logger.warning(
                    "当日 token 预算已用尽，降级离线引擎",
                    extra={"extra_fields": {"used": used, "budget": budget}},
                )
        return self._budget_ok

    def _call(self, messages: list[dict[str, Any]], stream: bool, tools: list[dict] | None = None):
        attempts = self.settings.llm_max_retries + 1
        delay = 1.0
        last: LLMError | None = None
        for attempt in range(1, attempts + 1):
            try:
                kwargs: dict[str, Any] = {
                    "model": self.settings.llm_model,
                    "messages": messages,
                    "temperature": self.settings.llm_temperature,
                    "max_tokens": self.settings.llm_max_tokens,
                    "stream": stream,
                }
                if tools:
                    kwargs["tools"] = tools
                    kwargs["tool_choice"] = "auto"
                if stream:
                    kwargs["stream_options"] = {"include_usage": True}
                return self._client.chat.completions.create(**kwargs)  # type: ignore[union-attr]
            except Exception as exc:  # noqa: BLE001 - 统一映射后按类别决定是否重试
                err = _map_exception(exc)
                last = err
                logger.warning(
                    "LLM 调用失败",
                    extra={"extra_fields": {"attempt": attempt, "kind": err.kind, "msg": err.message}},
                )
                if err.kind not in RETRYABLE or attempt >= attempts:
                    raise err from exc
                time.sleep(min(delay, 8.0))
                delay *= 2
        raise last or LLMError("unknown", "调用失败")

    def chat(self, messages: list[dict[str, Any]], tools: list[dict] | None = None) -> LLMResult:
        resp = self._call(messages, stream=False, tools=tools)
        choice = resp.choices[0]
        usage = Usage(
            prompt_tokens=getattr(resp.usage, "prompt_tokens", 0) or 0,
            completion_tokens=getattr(resp.usage, "completion_tokens", 0) or 0,
        )
        self.last_usage = usage
        result = LLMResult(
            text=choice.message.content or "",
            usage=usage,
            model=getattr(resp, "model", self.settings.llm_model),
        )
        setattr(result, "tool_calls", getattr(choice.message, "tool_calls", None))
        return result

    def stream(self, messages: list[dict[str, Any]]) -> Iterator[str]:
        """流式产出文本片段；usage 在流结束后写入 self.last_usage。"""
        stream = self._call(messages, stream=True)
        usage = Usage()
        for chunk in stream:  # type: ignore[union-attr]
            if getattr(chunk, "usage", None):
                usage = Usage(
                    prompt_tokens=getattr(chunk.usage, "prompt_tokens", 0) or 0,
                    completion_tokens=getattr(chunk.usage, "completion_tokens", 0) or 0,
                )
            if not chunk.choices:
                continue
            delta = chunk.choices[0].delta
            piece = getattr(delta, "content", None)
            if piece:
                yield piece
        self.last_usage = usage
