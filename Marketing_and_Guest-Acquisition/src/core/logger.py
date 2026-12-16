"""Structured JSON logging to outputs/logs/ plus readable console output."""
from __future__ import annotations

import json
import logging
import os
import sys
from datetime import datetime, timezone
from logging.handlers import RotatingFileHandler
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def output_dir(*parts: str) -> Path:
    """outputs/<parts>, created on demand. HMO_OUTPUT_DIR redirects it (tests)."""
    path = Path(os.environ.get("HMO_OUTPUT_DIR") or ROOT / "outputs").joinpath(*parts)
    path.mkdir(parents=True, exist_ok=True)
    return path


class JsonFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        entry = {
            "ts": datetime.fromtimestamp(record.created, tz=timezone.utc).isoformat(timespec="milliseconds"),
            "level": record.levelname,
            "logger": record.name,
            "msg": record.getMessage(),
        }
        entry.update(getattr(record, "data", {}))
        if record.exc_info:
            entry["exception"] = self.formatException(record.exc_info)
        return json.dumps(entry, default=str)


def get_logger(channel: str = "pipeline") -> logging.Logger:
    logger = logging.getLogger(f"hmo.{channel}")
    if logger.handlers:
        return logger
    fh = RotatingFileHandler(output_dir("logs") / f"{channel}.jsonl", maxBytes=2_000_000, backupCount=3)
    fh.setFormatter(JsonFormatter())
    ch = logging.StreamHandler(sys.stderr)
    ch.setFormatter(logging.Formatter("%(asctime)s %(levelname)-7s [%(name)s] %(message)s", "%H:%M:%S"))
    logger.addHandler(fh)
    logger.addHandler(ch)
    logger.setLevel(logging.INFO)
    logger.propagate = False
    return logger
