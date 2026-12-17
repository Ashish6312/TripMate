"""Central configuration. Values come from environment variables (.env), never hardcoded."""

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parents[2]
load_dotenv(PROJECT_ROOT / ".env")


@dataclass(frozen=True)
class Settings:
    groq_api_key: str = os.getenv("GROQ_API_KEY", "")
    groq_model: str = os.getenv("GROQ_MODEL", "openai/gpt-oss-120b")
    embedding_model: str = os.getenv("EMBEDDING_MODEL", "sentence-transformers/all-mpnet-base-v2")
    log_level: str = os.getenv("LOG_LEVEL", "INFO")

    data_dir: Path = PROJECT_ROOT / "data" / "destination_guides"
    index_dir: Path = PROJECT_ROOT / "data" / "index"
    log_file: Path = PROJECT_ROOT / "logs" / "trace.jsonl"

    rag_top_k: int = 3
    weather_timeout_s: float = 8.0
    max_agent_steps: int = 6  # hard cap on LLM<->tool loop iterations


settings = Settings()
