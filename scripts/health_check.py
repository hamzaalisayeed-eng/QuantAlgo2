"""Run all health checks once and dispatch any alerts (cron / scheduled).

Usage:
    python scripts/health_check.py
Discord delivery requires DISCORD_WEBHOOK_URL in .env; otherwise alerts are
persisted to the DB (delivered=0) and printed here.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from common import config  # noqa: E402
from data.storage.db import Database  # noqa: E402
from monitoring.alerting import AlertDispatcher  # noqa: E402
from monitoring.health_checks import HealthMonitor  # noqa: E402


def main() -> None:
    sys_cfg = config.load_system_config()
    with Database() as db:
        dispatcher = AlertDispatcher.from_config(db)
        delivering = "Discord" if dispatcher.webhook_url else "DB-only (no DISCORD_WEBHOOK_URL)"
        print(f"Running health checks... delivery: {delivering}\n")
        alerts = HealthMonitor(db, sys_cfg, dispatcher).run_all()
        if not alerts:
            print("  All checks passed -- no alerts.")
        for severity, source, message in alerts:
            print(f"  [{severity.upper():<8}] {source}: {message}")
        print(f"\n{len(alerts)} alert(s). See the `alerts` table for history.")


if __name__ == "__main__":
    main()
