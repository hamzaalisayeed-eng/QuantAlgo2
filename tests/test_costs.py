"""Transaction-cost model: costs reduce returns in the engine and order manager."""
from __future__ import annotations

import pandas as pd

from backtesting.engine import run_backtest
from common import config
from data.storage.db import Database
from execution.order_manager import OrderManager

DAY_MS = 24 * 3_600_000


def _frame():
    base = 1_600_000_000_000
    return pd.DataFrame([
        ("BTC/USDT", base + 0 * DAY_MS, base + 1 * DAY_MS, 0.02, 1),
        ("BTC/USDT", base + 2 * DAY_MS, base + 3 * DAY_MS, 0.02, 1),
    ], columns=["symbol", "entry_ts", "exit_ts", "realized_ret", "decision"])


def test_costs_reduce_total_return():
    df = _frame()
    free = run_backtest(df, 10_000, cost_roundtrip=0.0)
    costed = run_backtest(df, 10_000, cost_roundtrip=0.003)  # 0.30% round-trip
    assert costed.metrics["total_return"] < free.metrics["total_return"]


def test_cost_can_flip_a_thin_edge_negative():
    # +0.20% gross per trade, 0.30% round-trip cost -> net negative.
    base = 1_600_000_000_000
    df = pd.DataFrame([
        ("BTC/USDT", base, base + DAY_MS, 0.002, 1),
        ("BTC/USDT", base + 2 * DAY_MS, base + 3 * DAY_MS, 0.002, 1),
    ], columns=["symbol", "entry_ts", "exit_ts", "realized_ret", "decision"])
    costed = run_backtest(df, 10_000, cost_roundtrip=0.003)
    assert costed.metrics["total_return"] < 0


def test_maker_cost_is_cheaper_than_taker():
    """Maker round trip (maker entry + taker exit) must be below taker (2x taker),
    and the cost model must expose both plus the fill mode."""
    cm = config.execution_cost_model()
    assert cm["fill_mode"] in ("taker", "maker")
    assert 0.0 < cm["maker_roundtrip"] < cm["taker_roundtrip"]
    # With defaults (taker 10, maker 2, slippage 5 bps): maker = (2+10+5)/1e4 = 0.0017.
    assert abs(config.maker_round_trip_cost_frac() - 0.0017) < 1e-9


def test_order_manager_deducts_cost_on_close(tmp_path):
    db = Database(tmp_path / "c.db"); db.init_schema()
    om = OrderManager(db, starting_equity=10_000, cost_roundtrip=0.003)
    om.open(signal_id=None, strategy_id="s", symbol="BTC/USDT", side=1, size_usd=1000,
            entry_ts=1000, entry_price=100.0, pt_price=110.0, sl_price=95.0,
            max_holding_bars=5, meta_proba=0.6)
    om.mark_bar("BTC/USDT", 2000, high=111.0, low=100.0, close=108.0)  # PT +10%
    # gross (110/100-1)=0.10 minus 0.003 cost = 0.097 * 1000 = 97.0
    assert abs(om.realized_pnl - 97.0) < 1e-6
    db.close()
