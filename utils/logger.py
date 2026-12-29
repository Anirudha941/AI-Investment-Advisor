import logging
import os
import threading
from pathlib import Path
from typing import Any, Dict, List, Optional

from utils.config import now_iso


class RunLogCollector:
    """Thread-safe collector for structured stage logs of a single analysis run."""

    def __init__(self) -> None:
        self.entries: List[Dict[str, Any]] = []
        self._lock = threading.Lock()

    def add(
        self,
        stage: str,
        message: str,
        *,
        symbol: str = "-",
        level: str = "INFO",
        data: Optional[Dict[str, Any]] = None,
    ) -> None:
        entry = {
            "timestamp": now_iso(),
            "level": level.upper(),
            "stage": stage,
            "symbol": symbol,
            "message": message,
            "data": data or {},
        }
        with self._lock:
            self.entries.append(entry)


def get_logger(name: str = "ai_advisor") -> logging.Logger:
    """Return a configured logger writing to console and logs/advisor.log."""
    logger = logging.getLogger(name)
    if logger.handlers:
        return logger

    level_name = os.getenv("LOG_LEVEL", "INFO").upper()
    logger.setLevel(getattr(logging, level_name, logging.INFO))

    formatter = logging.Formatter(
        "%(asctime)s | %(levelname)s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    console_handler = logging.StreamHandler()
    console_handler.setFormatter(formatter)
    logger.addHandler(console_handler)

    try:
        log_dir = Path("logs")
        log_dir.mkdir(exist_ok=True)
        file_handler = logging.FileHandler(log_dir / "advisor.log", encoding="utf-8")
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)
    except OSError:
        pass

    logger.propagate = False
    return logger
