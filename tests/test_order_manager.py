"""Order manager: paper fills, triple-barrier exits, equity/P&L, persistence."""
from __future__ import annotations

import pytest

from data.storage.db import Database
from execution.exchange_client import ExchangeClient, LiveOrdersDisabled
from execution.order_manager import OrderManager


@pytest.fixture
def db(tmp_path):
    d = Database(tmp_path / "exec.db")
    d.init_schema()
    yield d
    d.close()


def _open_long(om, entry=100.0, pt=110.0, sl=95.0, hold=5, size=1000.0):
    return om.open(signal_id=None, strategy_id="s", symbol="BTC/USDT", side=1,
                   size_usd=size, entry_ts=1000, entry_price=entry, pt_price=pt,
                   sl_price=sl, max_holding_bars=hold, meta_proba=0.6)


def test_profit_take_realizes_gain(db):
    om = OrderManager(db, starting_equity=10_000)
    _open_long(om)
    out = om.mark_bar("BTC/USDT", 2000, high=111.0, low=100.0, close=108.0)
    assert len(out) == 1 and out[0].barrier_hit == "pt" and out[0].win == 1
    # (110/100 - 1) * 1000 = +100
    assert abs(om.realized_pnl - 100.0) < 1e-6
    assert abs(om.equity - 10_100.0) < 1e-6
    assert len(om.positions) == 0
    row = db.query("SELECT status, realized_pnl FROM orders")[0]
    assert row["status"] == "closed" and abs(row["realized_pnl"] - 100.0) < 1e-6


def test_stop_loss_realizes_loss(db):
    om = OrderManager(db, starting_equity=10_000)
    _open_long(om)
    out = om.mark_bar("BTC/USDT", 2000, high=101.0, low=94.0, close=96.0)
    assert out[0].barrier_hit == "sl" and out[0].win == 0
    assert abs(om.realized_pnl - (-50.0)) < 1e-6  # (95/100-1)*1000


def test_same_bar_touch_is_stop_loss(db):
    om = OrderManager(db, starting_equity=10_000)
    _open_long(om)
    out = om.mark_bar("BTC/USDT", 2000, high=111.0, low=94.0, close=100.0)
    assert out[0].barrier_hit == "sl"


def test_vertical_barrier_after_max_holding(db):
    om = OrderManager(db, starting_equity=10_000)
    _open_long(om, hold=3)
    for i in range(2):
        assert om.mark_bar("BTC/USDT", 2000 + i, high=105.0, low=98.0, close=101.0) == []
    out = om.mark_bar("BTC/USDT", 2003, high=105.0, low=98.0, close=102.0)  # 3rd bar
    assert out[0].barrier_hit == "vertical"
    assert abs(om.realized_pnl - 20.0) < 1e-6  # (102/100-1)*1000


def test_exposure_and_open_tracking(db):
    om = OrderManager(db, starting_equity=10_000)
    _open_long(om, size=600)
    assert om.exposure_by_strategy("s") == 600
    assert om.open_symbols("BTC/USDT") and not om.open_symbols("ETH/USDT")


def test_live_orders_are_hard_disabled():
    client = ExchangeClient({"data": {"exchange": "binanceus", "quote": "USDT",
                                      "timeframe": "1h"}, "execution": {"mode": "paper"}})
    with pytest.raises(LiveOrdersDisabled):
        client.place_order(symbol="BTC/USDT", side=1, size=100)
