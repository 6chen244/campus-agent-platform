"""单端口启动入口：uvicorn 同时托管 /api 与前端静态资源（云托管 / 单容器用）。

本地开发仍推荐前后端分离（uvicorn --reload + vite dev）；
没有 nginx 或只想起一个进程时使用：
    cd frontend && npm run build && rm -rf ../backend/static && cp -r dist ../backend/static
    cd backend && PORT=8000 python serve.py
"""

from __future__ import annotations

import os

import uvicorn

if __name__ == "__main__":
    port = int(os.getenv("PORT", "8000"))
    uvicorn.run(
        "app.main:app",
        host="0.0.0.0",
        port=port,
        proxy_headers=True,
        forwarded_allow_ips="*",
        log_level=os.getenv("UVICORN_LOG_LEVEL", "warning"),
    )
