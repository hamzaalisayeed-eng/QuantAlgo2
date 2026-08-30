"""Storage layer: schema builds, OHLCV upsert is idempotent, loads round-trip."""
from __future__ import annotations

import pandas as pd

from data.storage.db import Database


def _rows(start_ts=1_600_000_000_000, step=3_600_000, n=5):
    # ccxt-native [ts, o, h, l, c, v]
    return [[start_ts + i * step, 100 + i, 101 + i, 99 + i, 100.5 + i, 10 + i] for i in range(n)]


def _db(tmp_path):
    db = Database(tmp_path / "test.db")
    db.init_schema()
    return db


def test_schema_creates_expected_tables(tmp_path):
    db = _db(tmp_path)
    names = {r["name"] for r in db.query("SELECT name FROM sqlite_master WHERE type='table'")}
    for t in ("ohlcv", "signals", "labels", "features", "predictions",
              "model_versions", "orders", "alerts", "ingest_state"):
        assert t in names
    db.close()


def test_upsert_is_idempotent(tmp_path):
    db = _db(tmp_path)
    rows = _rows()
    db.upsert_ohlcv("binanceus", "BTC/USDT", "1h", rows)
    db.upsert_ohlcv("binanceus", "BTC/USDT", "1h", rows)  # same rows again
    n = db.query("SELECT COUNT(*) AS c FROM ohlcv")[0]["c"]
    assert n == len(rows), "re-inserting identical bars must not duplicate"
    db.close()


def test_load_ohlcv_roundtrip_and_ordering(tmp_path):
    db = _db(tmp_path)
    rows = _rows(n=6)
    db.upsert_ohlcv("binanceus", "ETH/USDT", "1h", rows)
    df = db.load_ohlcv("ETH/USDT", "1h")
    assert len(df) == 6
    assert list(df["close"]) == sorted(df["close"])  # ascending by ts
    assert isinstance(df.index, pd.DatetimeIndex)
    assert df.index.tz is not None  # tz-aware UTC
    db.close()


def test_ingest_state_tracks_first_last(tmp_path):
    db = _db(tmp_path)
    rows = _rows(n=4)
    db.upsert_ohlcv("binanceus", "SOL/USDT", "1h", rows)
    last = db.get_last_ts("binanceus", "SOL/USDT", "1h")
    assert last == rows[-1][0]
    summary = db.ingest_summary()
    assert int(summary.loc[summary["symbol"] == "SOL/USDT", "n_bars"].iloc[0]) == 4
    db.close()
