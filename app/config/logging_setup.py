"""Structured JSON logging. Every event is one JSON line in logs/trace.jsonl."""

import json
import logging
from contextvars import ContextVar
from datetime import datetime, timezone

from app.config.settings import settings

# Request ID is set once per user query and attached to every log line automatically.
request_id_var: ContextVar[str] = ContextVar("request_id", default="-")


class JsonFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        entry = {
            "ts": datetime.now(timezone.utc).isoformat(timespec="milliseconds"),
            "level": record.levelname,
            "request_id": request_id_var.get(),
            "event": record.getMessage(),
        }
        entry.update(getattr(record, "data", {}))
        return json.dumps(entry, ensure_ascii=False, default=str)


def get_logger(name: str = "tripmate") -> logging.Logger:
    logger = logging.getLogger(name)
    if logger.handlers:
        return logger
    logger.setLevel(settings.log_level)
    settings.log_file.parent.mkdir(parents=True, exist_ok=True)
    handler = logging.FileHandler(settings.log_file, encoding="utf-8")
    handler.setFormatter(JsonFormatter())
    logger.addHandler(handler)
    logger.propagate = False
    return logger


def log_event(event: str, **data) -> None:
    """Log a structured event, e.g. log_event("tool_call", tool="weather", args={...})."""
    get_logger().info(event, extra={"data": data})
