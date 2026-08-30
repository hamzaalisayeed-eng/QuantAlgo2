"""Phase 8: confirm the system ALERTS on injected failures (brief §8, §11.8).

Drives real failure scenarios through the real alert path (AlertDispatcher with a
capturing sender) and asserts a delivered alert results:
  * stale data feed        -> data alert
  * prediction collapse    -> meta_model alert
  * daily-drawdown breach  -> router fires a CRITICAL risk alert + kill-switch
The kill-switch case is the live demonstration deferred from Phase 5.
"""
from __future__ import annotations

import time

import numpy as np
import pandas as pd
import pytest

from common import config
from data.storage.db import Database
from monitoring.alerting import AlertDispatcher
from monitoring.health_checks import HealthMonitor

HOUR_MS = 3_600_000
SYS_CFG = {"data": {"timeframe": "1h"}, "execution": {"starting_equity_usd": 10_000},
           "risk": {"max_daily_drawdown_pct": 5.0}}


class _Capture:
    def __init__(self):
        self.sent = []

    def __call__(self, url, payload):
        self.sent.append(payload)
        return True


@pytest.fixture
def db(tmp_path):
    d = Database(tmp_path / "inj.db")
    d.init_schema()
    yield d
    d.close()


def _dispatcher(db):
    cap = _Capture()
    disp = AlertDispatcher(db=db, webhook_url="http://hook", min_severity="info", sender=cap)
    return disp, cap


def test_injected_stale_feed_alerts(db):
    db.upsert_ohlcv("binanceus", "BTC/USDT", "1h", [[int(time.time() * 1000) - 100 * HOUR_MS, 1, 1, 1, 1, 1]])
    disp, cap = _dispatcher(db)
    HealthMonitor(db, SYS_CFG, disp).run_all()
    assert any("stale" in p["embeds"][0]["description"] for p in cap.sent), "no stale-data alert delivered"


def test_injected_prediction_collapse_alerts(db):
    # 60 signals with identical probabilities -> confidence collapse.
    rows = [("s", "BTC/USDT", "1h", int(time.time() * 1000) - i * HOUR_MS, 1, 1.0, "{}") for i in range(60)]
    db.insert_signals(rows)
    ids = [r["id"] for r in db.query("SELECT id FROM signals")]
    db.upsert_predictions([(sid, None, 0.5, 1, 0.5) for sid in ids])
    disp, cap = _dispatcher(db)
    HealthMonitor(db, SYS_CFG, disp).run_all()
    assert any("collapse" in p["embeds"][0]["description"] for p in cap.sent)


def test_injected_kill_switch_fires_critical_alert(db, monkeypatch):
    """Force a daily-drawdown breach and confirm the router fires a CRITICAL alert
    and trips the kill-switch. Model loading is stubbed (no entries needed)."""
    import meta_labeling.registry as registry
    monkeypatch.setattr(registry, "load_latest_model", lambda db, sid: None)
    import execution.signal_router as sr
    monkeypatch.setattr(sr, "load_latest_model", lambda db, sid: None)

    # Two bars on the SAME UTC day so the daily baseline isn't reset between them.
    base = pd.Timestamp("2026-01-15 10:00", tz="UTC")
    ts1 = int(base.value // 1_000_000)
    ts2 = ts1 + HOUR_MS
    df = pd.DataFrame(
        {"ts": [ts1, ts2], "open": [100.0, 100.0], "high": [100.0, 100.0],
         "low": [100.0, 100.0], "close": [100.0, 100.0], "volume": [1.0, 1.0]},
        index=pd.to_datetime([ts1, ts2], unit="ms", utc=True))
    ohlcv_map = {"BTC/USDT": df}

    disp, cap = _dispatcher(db)
    router = sr.SignalRouter(db, config.load_system_config(), config.load_meta_model_config(),
                             ohlcv_map, on_alert=disp.dispatch, mode="paper")
    router.om.starting_equity = 10_000.0

    # Bar 1: establishes today's baseline equity at 10,000.
    router.on_bar(ts1, [])
    assert not router.kill_switch
    # Inject a 6% intraday loss (> 5% limit), same day.
    router.om.realized_pnl = -600.0
    router.on_bar(ts2, [])

    assert router.kill_switch, "kill-switch did not trip on drawdown breach"
    assert any(p["embeds"][0]["title"].startswith("[CRITICAL]") and "risk" in p["embeds"][0]["title"].lower()
               for p in cap.sent), "no critical risk alert delivered on kill-switch"
