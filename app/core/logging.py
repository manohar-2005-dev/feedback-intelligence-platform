"""
app/core/logging.py

Structured logging setup for the entire platform.

WHY STRUCTLOG:
- Produces JSON logs in production (machine readable)
- Produces colored readable logs in development (human readable)
- Adds context automatically (timestamp, level, service name)
- Industry standard for Python production systems

LOGGING LEVELS (in order of severity):
- DEBUG    → detailed development info, disabled in production
- INFO     → normal operations ("feedback received", "processing started")
- WARNING  → something unexpected but not breaking ("retry attempt 2/3")
- ERROR    → something broke but system continues ("LLM call failed")
- CRITICAL → system-level failure ("database connection lost")
"""

import logging
import sys
import structlog
from app.core.config import settings


def setup_logging() -> None:
    """
    Configure structured logging for the entire application.
    Called ONCE at application startup in main.py.

    Development → colored, readable console output
    Production  → JSON output for log aggregation systems
    """

    # ─────────────────────────────────────────
    # LOG LEVEL
    # DEBUG in development (verbose)
    # INFO in production (only important events)
    # ─────────────────────────────────────────
    log_level = logging.DEBUG if settings.debug else logging.INFO

    # ─────────────────────────────────────────
    # SHARED PROCESSORS
    # These run on every single log entry
    # Think of them as a pipeline each log passes through
    # ─────────────────────────────────────────
    shared_processors = [
        # Adds current timestamp to every log
        structlog.stdlib.add_log_level,

        # Adds log level name (INFO, ERROR etc)
        structlog.stdlib.add_logger_name,

        # Adds timestamp in ISO format
        structlog.processors.TimeStamper(fmt="iso"),

        # If an exception is being logged, formats the traceback
        structlog.processors.StackInfoRenderer(),

        # Formats exception info if present
        structlog.processors.format_exc_info,
    ]

    # ─────────────────────────────────────────
    # CONFIGURE STRUCTLOG
    # ─────────────────────────────────────────
    structlog.configure(
        processors=shared_processors + [
            # In development: colored, pretty output
            # In production: JSON output
            structlog.dev.ConsoleRenderer()
            if settings.debug
            else structlog.processors.JSONRenderer()
        ],
        # Use standard Python logging as the backend
        wrapper_class=structlog.stdlib.BoundLogger,
        context_class=dict,
        logger_factory=structlog.stdlib.LoggerFactory(),
        cache_logger_on_first_use=True,
    )

    # ─────────────────────────────────────────
    # CONFIGURE STANDARD PYTHON LOGGING
    # This ensures libraries (sqlalchemy, uvicorn etc)
    # also use our logging setup
    # ─────────────────────────────────────────
    logging.basicConfig(
        format="%(message)s",
        stream=sys.stdout,
        level=log_level,
    )

    # ─────────────────────────────────────────
    # SILENCE NOISY LIBRARIES
    # Some libraries log too much irrelevant info
    # We silence them to keep logs clean
    # ─────────────────────────────────────────
    logging.getLogger("uvicorn.access").setLevel(logging.WARNING)
    logging.getLogger("sqlalchemy.engine").setLevel(logging.WARNING)
    logging.getLogger("httpx").setLevel(logging.WARNING)
    # Silence noisy HTTP libraries
    logging.getLogger("httpcore").setLevel(logging.WARNING)
    logging.getLogger("httpx").setLevel(logging.WARNING)
    logging.getLogger("groq").setLevel(logging.WARNING)


def get_logger(name: str) -> structlog.stdlib.BoundLogger:
    """
    Get a logger instance for a specific module.

    USAGE in any file:
        from app.core.logging import get_logger
        logger = get_logger(__name__)

        logger.info("feedback_received", feedback_id="abc123", source="api")
        logger.error("processing_failed", error=str(e), feedback_id="abc123")

    WHY __name__?
    __name__ is the Python module path e.g. "app.services.feedback_service"
    This tells you EXACTLY which file the log came from.
    """
    return structlog.get_logger(name)
