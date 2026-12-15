"""结构化日志：一行一个 JSON，方便后续被采集到 Loki / ELK。"""

from __future__ import annotations

import json
import logging
import os
import sys
import time
from typing import Any

from .config import get_settings

_CONFIGURED = False


class JsonFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, Any] = {
            "ts": round(time.time(), 3),
            "level": record.levelname,
            "logger": record.name,
            "msg": record.getMessage(),
        }
        extra = getattr(record, "extra_fields", None)
        if isinstance(extra, dict):
            payload.update(extra)
        if record.exc_info:
            payload["exc"] = self.formatException(record.exc_info)
        return json.dumps(payload, ensure_ascii=False)


def setup_logging() -> None:
    global _CONFIGURED
    if _CONFIGURED:
        return
    # MCP stdio 传输用 stdout 走 JSON-RPC，日志必须让到 stderr，否则一行 JSON 日志就会污染协议。
    # 默认仍是 stdout（便于容器日志采集），仅在 LOG_STREAM=stderr 时切换。
    stream = sys.stderr if os.getenv("LOG_STREAM", "stdout").strip().lower() == "stderr" else sys.stdout
    handler = logging.StreamHandler(stream)
    handler.setFormatter(JsonFormatter())
    root = logging.getLogger()
    root.handlers = [handler]
    root.setLevel(get_settings().log_level)
    _CONFIGURED = True


def get_logger(name: str) -> logging.Logger:
    setup_logging()
    return logging.getLogger(name)


def log_event(logger: logging.Logger, msg: str, **fields: Any) -> None:
    logger.info(msg, extra={"extra_fields": fields})
