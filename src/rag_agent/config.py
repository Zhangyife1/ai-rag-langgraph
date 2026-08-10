"""应用配置（环境变量驱动）。"""

from __future__ import annotations

import os
import json
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()


def _bool(name: str, default: bool) -> bool:
    return os.getenv(name, str(default)).lower() in ("1", "true", "yes")


def _float(name: str, default: float) -> float:
    return float(os.getenv(name, str(default)))


def _int(name: str, default: int) -> int:
    return int(os.getenv(name, str(default)))


@dataclass
class Settings:
    """全局配置。"""

    llm_api_key: str = os.getenv("LLM_API_KEY") or os.getenv("OPENAI_API_KEY", "")
    llm_base_url: str = os.getenv("LLM_BASE_URL") or os.getenv("OPENAI_BASE_URL", "")
    llm_model: str = os.getenv("LLM_MODEL", "gpt-4o-mini")
    llm_temperature: float = _float("LLM_TEMPERATURE", 0.3)

    embedding_model: str = os.getenv("EMBEDDING_MODEL", "BAAI/bge-large-zh-v1.5")
    reranker_model: str = os.getenv("RERANKER_MODEL", "BAAI/bge-reranker-large")
    reranker_enabled: bool = _bool("RERANKER_ENABLED", True)

    top_k: int = _int("TOP_K", 5)
    candidate_k: int = _int("CANDIDATE_K", 20)
    index_dir: Path = Path(os.getenv("INDEX_DIR", "data/index"))
    raw_dir: Path = Path(os.getenv("RAW_DIR", "data/raw"))

    tools_enabled: bool = _bool("TOOLS_ENABLED", True)
    max_agent_steps: int = _int("MAX_AGENT_STEPS", 5)
    mcp_servers: dict = None  # type: ignore[assignment]

    def __post_init__(self) -> None:
        raw = os.getenv("MCP_SERVERS_JSON", "")
        if raw.strip():
            try:
                self.mcp_servers = json.loads(raw)
            except json.JSONDecodeError:
                self.mcp_servers = {}
        else:
            self.mcp_servers = {}

    @property
    def has_llm_key(self) -> bool:
        key = self.llm_api_key
        return bool(key) and not key.startswith("sk-placeholder") and "your-key" not in key


def get_settings() -> Settings:
    return Settings()
