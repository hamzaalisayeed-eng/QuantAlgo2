"""Alert dispatch with severity levels -> Discord webhook + DB persistence (§8).

Every alert is:
  * persisted to the ``alerts`` table (with a ``delivered`` flag), and
  * sent to Discord IF its severity >= the configured ``min_severity`` AND a
    webhook URL is configured (``DISCORD_WEBHOOK_URL`` in ``.env``).

Design choices:
* Severities are ordered info < warning < critical so critical alerts (execution
  failures, kill-switch) are visually and programmatically distinct from routine
  info (e.g. "retraining completed") -- so the user isn't desensitized (§8).
* Identical alerts are de-duplicated within a short window to avoid spam, but are
  still persisted so nothing is lost.
* The network ``sender`` is injectable, so tests capture payloads without any
  network call and the system works offline (persist-only).
"""
from __future__ import annotations

import time
from typing import Callable

from common import config

SEVERITY_ORDER = {"info": 0, "warning": 1, "critical": 2}
# Discord embed colors (decimal): green / orange / red.
SEVERITY_COLOR = {"info": 3901539, "warning": 16426010, "critical": 15548997}


def now_ms() -> int:
    return int(time.time() * 1000)


def build_discord_payload(severity: str, source: str, message: str) -> dict:
    """A single-embed Discord webhook body, color-coded by severity."""
    return {
        "username": "QuantAlgo",
        "embeds": [{
            "title": f"[{severity.upper()}] {source}",
            "description": message[:4000],
            "color": SEVERITY_COLOR.get(severity, SEVERITY_COLOR["info"]),
        }],
    }


class AlertDispatcher:
    def __init__(
        self,
        db=None,
        webhook_url: str | None = None,
        min_severity: str = "info",
        sender: Callable[[str, dict], bool] | None = None,
        dedupe_seconds: int = 300,
    ) -> None:
        self.db = db
        self.webhook_url = webhook_url if webhook_url is not None else config.get_secret("DISCORD_WEBHOOK_URL")
        self.min_severity = min_severity if min_severity in SEVERITY_ORDER else "info"
        self.sender = sender or self._http_sender
        self.dedupe_seconds = dedupe_seconds
        self._recent: dict[tuple, int] = {}

    @classmethod
    def from_config(cls, db=None, sender=None) -> "AlertDispatcher":
        notif = config.load_system_config().get("notifications", {})
        # dedupe window must exceed the health-check interval, or an identical
        # persistent warning re-sends every cycle (phone spam). Configurable.
        dedupe_seconds = int(float(notif.get("dedupe_minutes", 5)) * 60)
        return cls(db=db, min_severity=notif.get("min_severity", "info"), sender=sender,
                   dedupe_seconds=dedupe_seconds)

    # -- main -----------------------------------------------------------------
    def dispatch(self, severity: str, source: str, message: str) -> bool:
        """Persist the alert and (if eligible) send it. Returns True if delivered."""
        severity = severity if severity in SEVERITY_ORDER else "info"
        ts = now_ms()
        delivered = False
        if self._eligible(severity) and not self._is_duplicate(severity, source, message, ts):
            delivered = self._send(severity, source, message)
            self._recent[(severity, source, message)] = ts
        if self.db is not None:
            self.db.insert_alert(ts, severity, source, message, int(delivered))
        return delivered

    # convenience shortcuts
    def info(self, source, message):     return self.dispatch("info", source, message)
    def warning(self, source, message):  return self.dispatch("warning", source, message)
    def critical(self, source, message): return self.dispatch("critical", source, message)

    # -- internals ------------------------------------------------------------
    def _eligible(self, severity: str) -> bool:
        return bool(self.webhook_url) and SEVERITY_ORDER[severity] >= SEVERITY_ORDER[self.min_severity]

    def _is_duplicate(self, severity, source, message, ts) -> bool:
        key = (severity, source, message)
        last = self._recent.get(key)
        return last is not None and (ts - last) < self.dedupe_seconds * 1000

    def _send(self, severity, source, message) -> bool:
        try:
            return self.sender(self.webhook_url, build_discord_payload(severity, source, message))
        except Exception:  # noqa: BLE001 - alerting must never crash the caller
            return False

    @staticmethod
    def _http_sender(url: str, payload: dict) -> bool:
        import requests
        resp = requests.post(url, json=payload, timeout=10)
        return 200 <= resp.status_code < 300
