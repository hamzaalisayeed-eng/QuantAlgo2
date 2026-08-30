"""Lightweight structured logging shared across the system.

Console + rotating file handler under ``logs/``. Level via ``QUANTALGO_LOG_LEVEL``
(default INFO). Kept intentionally small -- alerts (not logs) are the loud channel.
"""
from __future__ import annotations

import logging
import os
from logging.handlers import RotatingFileHandler

from common import paths

_CONFIGURED: set[str] = set()


def get_logger(name: str = "quantalgo") -> logging.Logger:
    logger = logging.getLogger(name)
    if name in _CONFIGURED:
        return logger
    level = getattr(logging, os.environ.get("QUANTALGO_LOG_LEVEL", "INFO").upper(), logging.INFO)
    logger.setLevel(level)
    fmt = logging.Formatter("%(asctime)s %(levelname)-7s %(name)s: %(message)s")

    ch = logging.StreamHandler()
    ch.setFormatter(fmt)
    logger.addHandler(ch)

    try:
        paths.ensure_dirs()
        fh = RotatingFileHandler(paths.LOGS_DIR / "quantalgo.log", maxBytes=2_000_000, backupCount=3)
        fh.setFormatter(fmt)
        logger.addHandler(fh)
    except OSError:
        pass  # console-only if the log dir is unwritable

    logger.propagate = False
    _CONFIGURED.add(name)
    return logger
