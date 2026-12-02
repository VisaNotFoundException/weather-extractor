from __future__ import annotations

import json
import logging
from datetime import UTC, datetime


class _JsonLogFormatter(logging.Formatter):
    """Single-line JSON formatter safe for log aggregation (Vector/Datadog)."""

    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, object] = {
            "ts": datetime.now(UTC).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "msg": record.getMessage(),
        }
        request_id = getattr(record, "request_id", None)
        if request_id:
            payload["request_id"] = request_id
        if record.exc_info:
            payload["error"] = self.formatException(record.exc_info)
        return json.dumps(payload, ensure_ascii=False)


def configure_logging(json_format: bool = True, level: int = logging.INFO) -> None:
    """Configure root handler with structured JSON or plain console formatting."""
    handler = logging.StreamHandler()
    formatter: logging.Formatter = (
        _JsonLogFormatter()
        if json_format
        else logging.Formatter("%(asctime)s [%(levelname)s] %(name)s: %(message)s")
    )
    handler.setFormatter(formatter)
    root = logging.getLogger("weather_extractor")
    root.handlers.clear()
    root.addHandler(handler)
    root.setLevel(level)
    root.propagate = False
