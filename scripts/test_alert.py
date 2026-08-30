"""Send a test alert to verify the Discord webhook is configured correctly.

Usage:
    python scripts/test_alert.py                 # sends an INFO test alert
    python scripts/test_alert.py --severity warning

It goes through the SAME AlertDispatcher the live system uses, so a success here
means real alerts (kill-switch, stale feed, retrain failures) will deliver too.
The alert is always persisted to the DB; delivery to Discord requires
DISCORD_WEBHOOK_URL in .env and severity >= notifications.min_severity.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from common import config  # noqa: E402
from data.storage.db import Database  # noqa: E402
from monitoring.alerting import AlertDispatcher  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description="Send a test Discord alert")
    ap.add_argument("--severity", default="info", choices=["info", "warning", "critical"])
    ap.add_argument("--message", default="Test alert from QuantAlgo - if you can read this in "
                                         "Discord, alerting is wired up correctly.")
    args = ap.parse_args()

    webhook = config.get_secret("DISCORD_WEBHOOK_URL")
    min_sev = config.load_system_config().get("notifications", {}).get("min_severity", "info")

    if not webhook:
        print("DISCORD_WEBHOOK_URL is NOT set.")
        print("  1. In Discord: Channel -> Edit Channel -> Integrations -> Webhooks -> New Webhook -> Copy URL")
        print("  2. Copy .env.example to .env (if you haven't) and set:")
        print("       DISCORD_WEBHOOK_URL=https://discord.com/api/webhooks/....")
        print("  The alert will still be saved to the DB, just not delivered.")
    else:
        tail = webhook[-6:]
        print(f"Webhook configured (...{tail}); min_severity={min_sev}; sending '{args.severity}' alert...")

    db = Database()
    db.init_schema()
    try:
        dispatcher = AlertDispatcher.from_config(db)
        delivered = dispatcher.dispatch(args.severity, "test", args.message)
    finally:
        db.close()

    if delivered:
        print("DELIVERED - check your Discord channel. Alerting is working.")
        return 0
    if webhook and __severity_below_min(args.severity, min_sev):
        print(f"NOT delivered: severity '{args.severity}' is below min_severity '{min_sev}'. "
              f"Try --severity {min_sev} or lower min_severity in config/system.yaml.")
        return 1
    print("NOT delivered (persisted to DB only). "
          "If the webhook is set, double-check the URL is valid and current.")
    return 1


def __severity_below_min(sev: str, min_sev: str) -> bool:
    order = {"info": 0, "warning": 1, "critical": 2}
    return order.get(sev, 0) < order.get(min_sev, 0)


if __name__ == "__main__":
    raise SystemExit(main())
