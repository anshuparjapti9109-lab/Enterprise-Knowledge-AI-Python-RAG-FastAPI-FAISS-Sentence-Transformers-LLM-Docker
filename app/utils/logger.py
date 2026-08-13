"""
Structured application logging.

Wraps Loguru to provide consistent, structured (JSON-capable) logging across
the entire application: uploads, queries, retrieval timing, LLM timing,
warnings and errors all flow through this single configured logger.
"""
from __future__ import annotations

import sys
from pathlib import Path

from loguru import logger as _logger

from app.utils.config import get_settings

_CONFIGURED = False


def configure_logging() -> None:
    """Configure Loguru sinks exactly once (console + rotating file)."""
    global _CONFIGURED
    if _CONFIGURED:
        return

    settings = get_settings()
    settings.log_dir.mkdir(parents=True, exist_ok=True)
    log_file: Path = settings.log_dir / "app.log"

    _logger.remove()  # remove default handler

    # Human-readable console sink
    _logger.add(
        sys.stdout,
        level=settings.log_level,
        colorize=True,
        format=(
            "<green>{time:YYYY-MM-DD HH:mm:ss}</green> | "
            "<level>{level: <8}</level> | "
            "<cyan>{name}</cyan>:<cyan>{function}</cyan>:<cyan>{line}</cyan> "
            "- <level>{message}</level>"
        ),
    )

    # Rotating file sink, JSON-serialized for downstream log aggregation
    _logger.add(
        log_file,
        level=settings.log_level,
        rotation="10 MB",
        retention="14 days",
        compression="zip",
        serialize=True,
        enqueue=True,
        backtrace=True,
        diagnose=False,
    )

    _CONFIGURED = True


def get_logger(name: str):
    """Return a Loguru logger bound with a `component` name for filtering."""
    configure_logging()
    return _logger.bind(component=name)
