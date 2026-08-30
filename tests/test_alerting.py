"""Alert dispatcher: severity gating, dedupe, persistence, offline-safety."""
from __future__ import annotations

import pytest

from data.storage.db import Database
from monitoring.alerting import AlertDispatcher, build_discord_payload


@pytest.fixture
def db(tmp_path):
    d = Database(tmp_path / "alerts.db")
    d.init_schema()
    yield d
    d.close()


class _Capture:
    def __init__(self, ok=True):
        self.calls = []
        self.ok = ok

    def __call__(self, url, payload):
        self.calls.append((url, payload))
        return self.ok


def test_below_min_severity_is_persisted_but_not_sent(db):
    cap = _Capture()
    disp = AlertDispatcher(db=db, webhook_url="http://hook", min_severity="warning", sender=cap)
    delivered = disp.dispatch("info", "data", "routine")
    assert delivered is False
    assert len(cap.calls) == 0
    row = db.load_alerts().iloc[0]
    assert row["severity"] == "info" and row["delivered"] == 0


def test_at_or_above_min_severity_is_sent(db):
    cap = _Capture()
    disp = AlertDispatcher(db=db, webhook_url="http://hook", min_severity="warning", sender=cap)
    assert disp.dispatch("critical", "risk", "kill switch") is True
    assert len(cap.calls) == 1
    assert db.load_alerts().iloc[0]["delivered"] == 1


def test_duplicate_within_window_not_resent_but_persisted(db):
    cap = _Capture()
    disp = AlertDispatcher(db=db, webhook_url="http://hook", min_severity="info",
                           sender=cap, dedupe_seconds=300)
    assert disp.dispatch("warning", "data", "same") is True
    assert disp.dispatch("warning", "data", "same") is False  # deduped
    assert len(cap.calls) == 1
    assert len(db.load_alerts()) == 2  # both persisted


def test_no_webhook_configured_persists_only(db):
    cap = _Capture()
    # Empty string = explicitly no webhook (None would fall back to the ambient
    # .env secret, making this test depend on the machine's config).
    disp = AlertDispatcher(db=db, webhook_url="", min_severity="info", sender=cap)
    assert disp.dispatch("critical", "risk", "boom") is False
    assert len(cap.calls) == 0
    assert db.load_alerts().iloc[0]["delivered"] == 0


def test_sender_failure_does_not_crash(db):
    def boom(url, payload):
        raise RuntimeError("network down")
    disp = AlertDispatcher(db=db, webhook_url="http://hook", min_severity="info", sender=boom)
    assert disp.dispatch("warning", "data", "x") is False
    assert db.load_alerts().iloc[0]["delivered"] == 0


def test_payload_is_color_coded():
    p = build_discord_payload("critical", "risk", "msg")
    assert p["embeds"][0]["color"] == 15548997  # red
    assert "CRITICAL" in p["embeds"][0]["title"]
    assert build_discord_payload("info", "x", "m")["embeds"][0]["color"] == 3901539  # green
