"""Structured JSON logging to outputs/logs/ plus readable console output."""
from __future__ import annotations

import json
import logging
import sys
from datetime import datetime, timezone
from logging.handlers import RotatingFileHandler
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
LOG_DIR = ROOT / "outputs" / "logs"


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
    """channel: pipeline | solver | api (see config/logging_config.yaml)."""
    logger = logging.getLogger(f"rms.{channel}")
    if logger.handlers:
        return logger
    cfg = yaml.safe_load((ROOT / "config" / "logging_config.yaml").read_text())
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    fh = RotatingFileHandler(LOG_DIR / cfg["files"][channel], maxBytes=cfg["max_bytes"],
                             backupCount=cfg["backup_count"])
    fh.setFormatter(JsonFormatter())
    ch = logging.StreamHandler(sys.stdout)
    ch.setFormatter(logging.Formatter("%(asctime)s %(levelname)-7s [%(name)s] %(message)s", "%H:%M:%S"))
    logger.addHandler(fh)
    logger.addHandler(ch)
    logger.setLevel(cfg["level"])
    logger.propagate = False
    return logger
