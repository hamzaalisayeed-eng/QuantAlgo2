"""Backtest engine: non-overlap selection, meta filter, equity/metrics sanity."""
from __future__ import annotations

import numpy as np
import pandas as pd

from backtesting.engine import compare, run_backtest

HOUR_MS = 3_600_000
DAY_MS = 24 * HOUR_MS


def _frame():
    """Three BTC signals; #1 and #2 overlap in time, #3 is later. Plus one ETH."""
    base = 1_600_000_000_000
    rows = [
        # symbol, entry, exit, ret, decision
        ("BTC/USDT", base + 0 * DAY_MS, base + 5 * DAY_MS, 0.10, 1),   # winner, taken by meta
        ("BTC/USDT", base + 2 * DAY_MS, base + 6 * DAY_MS, -0.20, 0),  # overlaps #1; meta skips
        ("BTC/USDT", base + 10 * DAY_MS, base + 12 * DAY_MS, -0.05, 1),
        ("ETH/USDT", base + 1 * DAY_MS, base + 3 * DAY_MS, 0.08, 1),
    ]
    return pd.DataFrame(rows, columns=["symbol", "entry_ts", "exit_ts", "realized_ret", "decision"])


def test_non_overlap_skips_positions_while_open():
    df = _frame()
    raw = run_backtest(df, starting_equity=10_000, use_meta=False)
    # BTC: signal #2 overlaps #1 (open until day5) -> skipped. #1 and #3 taken.
    btc_trades = raw.trades[raw.trades["symbol"] == "BTC/USDT"]
    assert len(btc_trades) == 2
    assert set(np.round(btc_trades["realized_ret"], 2)) == {0.10, -0.05}


def test_meta_filter_takes_only_decision_1():
    df = _frame()
    meta = run_backtest(df, starting_equity=10_000, use_meta=True)
    # decision==1 rows only: BTC #1, BTC #3, ETH #1  (BTC #2 excluded).
    assert len(meta.trades) == 3
    assert (meta.trades["realized_ret"] != -0.20).all()


def test_meta_beats_raw_when_it_skips_the_loser():
    df = _frame()
    res = compare(df, starting_equity=10_000)
    # RAW takes the -20% overlap? No -- non-overlap skips it too. Construct a case
    # where the loser does NOT overlap so RAW takes it but META skips it.
    base = 1_600_000_000_000
    df2 = pd.DataFrame([
        ("BTC/USDT", base + 0 * DAY_MS, base + 1 * DAY_MS, 0.10, 1),
        ("BTC/USDT", base + 2 * DAY_MS, base + 3 * DAY_MS, -0.15, 0),  # loser, non-overlapping
        ("BTC/USDT", base + 4 * DAY_MS, base + 5 * DAY_MS, 0.05, 1),
    ], columns=["symbol", "entry_ts", "exit_ts", "realized_ret", "decision"])
    res2 = compare(df2, starting_equity=10_000)
    assert res2["meta"].metrics["total_return"] > res2["raw"].metrics["total_return"]


def test_equity_curve_compounds():
    base = 1_600_000_000_000
    df = pd.DataFrame([
        ("BTC/USDT", base + 0 * DAY_MS, base + 1 * DAY_MS, 0.10, 1),
        ("BTC/USDT", base + 2 * DAY_MS, base + 3 * DAY_MS, 0.10, 1),
    ], columns=["symbol", "entry_ts", "exit_ts", "realized_ret", "decision"])
    res = run_backtest(df, starting_equity=10_000, use_meta=False)
    # Single symbol sleeve: 10000 * 1.1 * 1.1 = 12100.
    assert abs(res.equity.iloc[-1] - 12_100) < 1.0
    assert abs(res.metrics["total_return"] - 0.21) < 1e-6


def test_empty_meta_universe_is_flat():
    base = 1_600_000_000_000
    df = pd.DataFrame([
        ("BTC/USDT", base, base + DAY_MS, 0.10, 0),  # nothing approved
    ], columns=["symbol", "entry_ts", "exit_ts", "realized_ret", "decision"])
    meta = run_backtest(df, starting_equity=10_000, use_meta=True)
    assert meta.metrics["n_trades"] == 0
    assert abs(meta.equity.iloc[-1] - 10_000) < 1e-6
