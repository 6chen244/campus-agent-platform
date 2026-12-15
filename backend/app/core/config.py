"""全局配置：只依赖标准库，避免 pydantic-settings 额外依赖。

所有配置都可用环境变量覆盖（见 `.env.example`）。本机没有 LLM 密钥时
`llm_enabled` 为 False，服务会切到离线抽取式引擎，仍可完整跑通端到端链路。
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

BACKEND_DIR = Path(__file__).resolve().parent.parent.parent


def _load_dotenv(path: Path) -> None:
    """极简 .env 读取：KEY=VALUE，忽略注释与已存在的环境变量。"""
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if key and key not in os.environ:
            os.environ[key] = value


def _bool(name: str, default: bool) -> bool:
    raw = os.getenv(name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def _int(name: str, default: int) -> int:
    try:
        return int(os.getenv(name, "").strip() or default)
    except ValueError:
        return default


def _float(name: str, default: float) -> float:
    try:
        return float(os.getenv(name, "").strip() or default)
    except ValueError:
        return default


@dataclass(frozen=True)
class Settings:
    # 路径
    backend_dir: Path
    data_dir: Path
    kb_dir: Path
    eval_dir: Path
    db_path: Path
    index_path: Path
    # LLM
    llm_base_url: str
    llm_api_key: str
    llm_model: str
    llm_temperature: float
    llm_max_tokens: int
    llm_timeout: float
    llm_max_retries: int
    # RAG
    embedding_backend: str  # auto | hash | bge
    embedding_model: str
    embedding_dim: int
    chunk_size: int
    chunk_overlap: int
    top_k: int
    bm25_top_k: int
    rrf_k: int
    min_vector_score: float
    # Agent
    max_steps: int
    # 缓存
    cache_enabled: bool
    cache_threshold: float
    # 服务
    cors_origins: tuple[str, ...]
    log_level: str
    static_dir: Path
    ratelimit_enabled: bool
    daily_token_budget: int

    @property
    def llm_enabled(self) -> bool:
        return bool(self.llm_api_key)

    @property
    def mode(self) -> str:
        return "llm" if self.llm_enabled else "offline"


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    _load_dotenv(BACKEND_DIR / ".env")
    data_dir = Path(os.getenv("DATA_DIR", BACKEND_DIR / "data")).resolve()
    origins = os.getenv("CORS_ORIGINS", "http://localhost:5173,http://127.0.0.1:5173")
    return Settings(
        backend_dir=BACKEND_DIR,
        data_dir=data_dir,
        kb_dir=data_dir / "kb_docs",
        eval_dir=data_dir / "eval",
        db_path=Path(os.getenv("DB_PATH", data_dir / "app.sqlite3")),
        index_path=Path(os.getenv("INDEX_PATH", data_dir / "kb_index.sqlite3")),
        llm_base_url=os.getenv("LLM_BASE_URL", "https://api.deepseek.com/v1").rstrip("/"),
        llm_api_key=os.getenv("LLM_API_KEY", "").strip(),
        llm_model=os.getenv("LLM_MODEL", "deepseek-chat"),
        llm_temperature=_float("LLM_TEMPERATURE", 0.3),
        llm_max_tokens=_int("LLM_MAX_TOKENS", 700),
        llm_timeout=_float("LLM_TIMEOUT", 60.0),
        llm_max_retries=_int("LLM_MAX_RETRIES", 2),
        embedding_backend=os.getenv("EMBEDDING_BACKEND", "auto").strip().lower(),
        embedding_model=os.getenv("EMBEDDING_MODEL", "BAAI/bge-m3"),
        embedding_dim=_int("EMBEDDING_DIM", 512),
        chunk_size=_int("CHUNK_SIZE", 500),
        chunk_overlap=_int("CHUNK_OVERLAP", 80),
        top_k=_int("TOP_K", 5),
        bm25_top_k=_int("BM25_TOP_K", 6),
        rrf_k=_int("RRF_K", 60),
        min_vector_score=_float("MIN_VECTOR_SCORE", 0.05),
        max_steps=_int("MAX_AGENT_STEPS", 5),
        cache_enabled=_bool("CACHE_ENABLED", True),
        cache_threshold=_float("CACHE_THRESHOLD", 0.95),
        cors_origins=tuple(o.strip() for o in origins.split(",") if o.strip()),
        log_level=os.getenv("LOG_LEVEL", "INFO").upper(),
        static_dir=Path(os.getenv("STATIC_DIR", BACKEND_DIR / "static")).resolve(),
        ratelimit_enabled=_bool("RATELIMIT_ENABLED", True),
        daily_token_budget=_int("DAILY_TOKEN_BUDGET", 0),
    )
