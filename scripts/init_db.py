"""Create the local SQLite database from schema.sql.

Usage:
    python scripts/init_db.py
"""
from __future__ import annotations

import sys
from pathlib import Path

# Allow running as a plain script without `pip install -e .`
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from common import config, paths  # noqa: E402
from data.storage.db import Database  # noqa: E402


def main() -> None:
    paths.ensure_dirs()
    db_path = config.resolve_db_path()
    with Database(db_path) as db:
        db.init_schema()
    print(f"Initialized database at {db_path}")


if __name__ == "__main__":
    main()
