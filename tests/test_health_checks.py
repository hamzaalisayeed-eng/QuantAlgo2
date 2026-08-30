"""Health checks: staleness, prediction collapse, feature-NaN, dispatch wiring."""
from __future__ import annotations

import json
import time

import pytest

from data.storage.db import Database
from monitoring.health_checks import HealthMonitor

SYS_CFG = {"data": {"timeframe": "1h"}, "execution": {"starting_equity_usd": 10_000},
           "risk": {"max_daily_drawdown_pct": 5.0}}
HOUR_MS = 3_600_000


class _Disp:
    def __init__(self):
        self.sent = []

    def dispatch(self, severity, source, message):
        self.sent.append((severity, source, message))
        return True


@pytest.fixture
def db(tmp_path):
    d = Database(tmp_path / "hc.db")
    d.init_schema()
    yield d
    d.close()


def _now():
    return int(time.time() * 1000)


def _seed_signals(db, n, proba=None, feature_val=1.0, bad_null=False):
    """Insert n signals + labels-free predictions/features referencing them."""
    rows = [("s", "BTC/USDT", "1h", _now() - (n - i) * HOUR_MS, 1, 1.0, "{}") for i in range(n)]
    db.insert_signals(rows)
    ids = [r["id"] for r in db.query("SELECT id FROM signals ORDER BY id")]
    if proba is not None:
        db.upsert_predictions([(sid, None, proba, 1, 0.5) for sid in ids])
    feats = {sid: json.dumps({"good": feature_val, "bad": (None if bad_null else 0.5)}) for sid in ids}
    db.upsert_features("fb_v1", feats)
    return ids


def test_data_freshness_flags_stale_series(db):
    # Old bars -> stale.
    old_ts = _now() - 100 * HOUR_MS
    db.upsert_ohlcv("binanceus", "BTC/USDT", "1h", [[old_ts, 1, 1, 1, 1, 1]])
    hc = HealthMonitor(db, SYS_CFG, _Disp())
    alerts = hc.check_data_freshness()
    assert any(sev == "critical" and "stale" in msg for sev, _, msg in alerts)


def test_fresh_data_no_alert(db):
    db.upsert_ohlcv("binanceus", "BTC/USDT", "1h", [[_now(), 1, 1, 1, 1, 1]])
    assert HealthMonitor(db, SYS_CFG, _Disp()).check_data_freshness() == []


def test_prediction_confidence_collapse_detected(db):
    _seed_signals(db, 60, proba=0.5)  # all identical -> std 0
    alerts = HealthMonitor(db, SYS_CFG, _Disp()).check_prediction_confidence()
    assert any("collapse" in msg for _, _, msg in alerts)


def test_varied_predictions_no_collapse(db):
    ids = _seed_signals(db, 60)
    db.upsert_predictions([(sid, None, (i % 10) / 10.0, 1, 0.5) for i, sid in enumerate(ids)])
    assert HealthMonitor(db, SYS_CFG, _Disp()).check_prediction_confidence() == []


def test_all_nan_feature_flagged(db):
    _seed_signals(db, 60, bad_null=True)
    alerts = HealthMonitor(db, SYS_CFG, _Disp()).check_feature_nans()
    assert any("'bad'" in msg for _, _, msg in alerts)


def test_run_all_dispatches(db):
    old_ts = _now() - 100 * HOUR_MS
    db.upsert_ohlcv("binanceus", "BTC/USDT", "1h", [[old_ts, 1, 1, 1, 1, 1]])
    disp = _Disp()
    alerts = HealthMonitor(db, SYS_CFG, disp).run_all()
    assert len(disp.sent) == len(alerts) and len(alerts) >= 1
