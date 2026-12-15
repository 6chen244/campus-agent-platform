"""测试用临时数据库，避免把测试埋点写进开发库。"""

from __future__ import annotations

import os
import tempfile
from pathlib import Path

_tmp = Path(tempfile.mkdtemp(prefix="campus-agent-test-"))
os.environ.setdefault("DB_PATH", str(_tmp / "test.sqlite3"))
os.environ.setdefault("LOG_LEVEL", "WARNING")
os.environ.setdefault("RATELIMIT_ENABLED", "false")
