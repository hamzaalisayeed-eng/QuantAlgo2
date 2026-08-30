"""Canonical project paths, resolved relative to the repo root.

Everything else imports these instead of guessing at relative paths, so scripts
work regardless of the current working directory.
"""
from __future__ import annotations

from pathlib import Path

# common/paths.py -> common/ -> repo root
ROOT = Path(__file__).resolve().parent.parent

CONFIG_DIR = ROOT / "config"
STRATEGY_CONFIG_DIR = CONFIG_DIR / "strategies"
DATA_DIR = ROOT / "data"
STORAGE_DIR = DATA_DIR / "storage"
SCHEMA_SQL = STORAGE_DIR / "schema.sql"
LOGS_DIR = ROOT / "logs"


def ensure_dirs() -> None:
    """Create runtime directories that are gitignored and may not exist yet."""
    STORAGE_DIR.mkdir(parents=True, exist_ok=True)
    LOGS_DIR.mkdir(parents=True, exist_ok=True)
