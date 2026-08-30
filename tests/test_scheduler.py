"""Scheduler control state + crash-recovery of open positions."""
from __future__ import annotations

from types import SimpleNamespace

import pandas as pd
import pytest

from common import config
from data.storage.db import Database
from execution.live_runner import LiveRunner
from execution.order_manager import OrderManager
from strategies.base_strategy import SignalEvent

HOUR_MS = 3_600_000


@pytest.fixture
def db(tmp_path):
    d = Database(tmp_path / "sched.db")
    d.init_schema()
    yield d
    d.close()


def test_control_state_defaults_and_roundtrip(db):
    assert db.get_control_state() == "paused"           # safe default
    db.set_control_state("running")
    assert db.get_control_state() == "running"
    db.set_control_state("stopped", "bye")
    assert db.get_control_state() == "stopped"


def test_control_state_rejects_invalid(db):
    with pytest.raises(ValueError):
        db.set_control_state("go-brrr")


def test_orders_table_has_recovery_columns(db):
    cols = {r["name"] for r in db.query("PRAGMA table_info(orders)")}
    assert {"pt_price", "sl_price", "max_holding_bars"} <= cols


def test_recover_rebuilds_open_positions_and_pnl(db):
    # A prior closed trade (realized P&L) + an open position with barriers.
    om1 = OrderManager(db, starting_equity=10_000)
    p = om1.open(signal_id=None, strategy_id="s", symbol="BTC/USDT", side=1, size_usd=1000,
                 entry_ts=1000, entry_price=100.0, pt_price=110.0, sl_price=95.0,
                 max_holding_bars=5, meta_proba=0.6)
    om1.mark_bar("BTC/USDT", 2000, high=111.0, low=100.0, close=108.0)  # +100 closed
    om1.open(signal_id=None, strategy_id="s", symbol="ETH/USDT", side=-1, size_usd=500,
             entry_ts=3000, entry_price=50.0, pt_price=45.0, sl_price=53.0,
             max_holding_bars=8, meta_proba=0.7)  # left OPEN

    # Simulate a restart: a fresh OrderManager rebuilds from the DB.
    om2 = OrderManager(db, starting_equity=10_000)
    recovered = om2.recover()
    assert recovered == 1                              # the ETH position
    assert abs(om2.realized_pnl - 100.0) < 1e-6        # closed P&L restored
    assert om2.open_symbols("ETH/USDT")
    pos = next(iter(om2.positions.values()))
    assert pos.pt_price == 45.0 and pos.max_holding_bars == 8
    # The recovered position is still managed: hitting its stop closes it.
    out = om2.mark_bar("ETH/USDT", 4000, high=54.0, low=50.0, close=53.5)
    assert out and out[0].barrier_hit == "sl"


def test_bars_held_recompute_hook(db):
    om = OrderManager(db, starting_equity=10_000)
    om.open(signal_id=None, strategy_id="s", symbol="BTC/USDT", side=1, size_usd=100,
            entry_ts=1000, entry_price=100.0, pt_price=110.0, sl_price=95.0,
            max_holding_bars=5, meta_proba=0.5)
    om2 = OrderManager(db, starting_equity=10_000)
    om2.recover(bars_held_of=lambda sym, ets: 3)
    assert next(iter(om2.positions.values())).bars_held == 3


# -- tick self-heal: replay every backfilled bar, never skip mid-gap signals ---
def _frame(start: int, n: int, step: int = 3_600_000) -> pd.DataFrame:
    ts = [start + i * step for i in range(n)]
    df = pd.DataFrame({"ts": ts, "open": 1.0, "high": 1.0, "low": 1.0,
                       "close": 1.0, "volume": 1.0})
    df.index = pd.to_datetime(ts, unit="ms", utc=True)  # global_panel needs a DT index
    return df


def test_replay_plan_covers_every_bar_in_gap():
    """After a multi-bar gap, EVERY bar in (prev, newest] is replayed in order --
    this is the fix for signals fired while the machine slept being dropped."""
    step = 3_600_000
    omap = {"BTC/USDT": _frame(0, 10, step)}  # bars at 0,1h,2h,...,9h
    prev, newest = 2 * step, 7 * step
    bars, _ = LiveRunner._replay_plan(omap, [], prev, newest)
    # strictly (prev, newest]: excludes prev itself and everything after newest.
    assert bars == [3 * step, 4 * step, 5 * step, 6 * step, 7 * step]


def test_replay_plan_groups_signals_to_intermediate_bars():
    """A signal that fired on an intermediate (backfilled) bar is grouped to that
    bar, not lost -- the exact case the old jump-to-newest logic skipped."""
    step = 3_600_000
    omap = {"BTC/USDT": _frame(0, 6, step), "ETH/USDT": _frame(0, 6, step)}
    sigs = [
        SimpleNamespace(ts=1 * step, symbol="BTC/USDT", side=1),   # <= prev: excluded
        SimpleNamespace(ts=3 * step, symbol="ETH/USDT", side=1),   # intermediate: kept
        SimpleNamespace(ts=4 * step, symbol="BTC/USDT", side=1),   # intermediate: kept
        SimpleNamespace(ts=9 * step, symbol="BTC/USDT", side=1),   # > newest: excluded
    ]
    bars, by_ts = LiveRunner._replay_plan(omap, sigs, prev=2 * step, newest=5 * step)
    assert bars == [3 * step, 4 * step, 5 * step]
    assert [s.symbol for s in by_ts[3 * step]] == ["ETH/USDT"]
    assert [s.symbol for s in by_ts[4 * step]] == ["BTC/USDT"]
    assert 1 * step not in by_ts and 9 * step not in by_ts  # window boundaries hold


# -- audit fixes: state restored on restart + router robustness ----------------
def _paper_router(db, monkeypatch, ohlcv_map):
    """A real SignalRouter against a tmp DB, with model loading stubbed absent."""
    import execution.signal_router as sr
    monkeypatch.setattr(sr, "load_latest_model", lambda db, sid: None)
    return sr.SignalRouter(db, config.load_system_config(), config.load_meta_model_config(),
                           ohlcv_map, mode="paper")


def _insert_closed(db, strategy_id, symbol, pnl, entry_ts, exit_ts, side=1):
    oid = db.insert_order(signal_id=None, strategy_id=strategy_id, symbol=symbol, side=side,
                          mode="paper", size_usd=100.0, entry_ts=entry_ts, entry_price=100.0,
                          meta_proba=0.5, pt_price=110.0, sl_price=95.0, max_holding_bars=5)
    db.close_order(oid, exit_ts, 100.0, pnl)
    return oid


def test_seed_hitrate_repopulates_deque_from_closed_orders(db, monkeypatch):
    """After a restart the strat_hitrate feature must not be NaN: the deque is
    rebuilt from closed paper orders (win = realized_pnl > 0), oldest -> newest."""
    router = _paper_router(db, monkeypatch, {"BTC/USDT": _frame(0, 6)})
    sid = next(iter(router.hitrate))
    for i, pnl in enumerate((-5.0, +7.0, +3.0)):    # loss, win, win by exit order
        _insert_closed(db, sid, "BTC/USDT", pnl, entry_ts=i * HOUR_MS, exit_ts=(i + 1) * HOUR_MS)
    router.seed_hitrate()
    assert list(router.hitrate[sid]) == [0, 1, 1]   # chronological win flags


def test_seed_daily_baseline_survives_restart(db, monkeypatch):
    """The daily-drawdown baseline anchors to START-OF-DAY equity from persisted
    P&L, and a same-day bar after restart must NOT re-anchor it (the bug fixed)."""
    day_start_ms = int(pd.Timestamp("2026-03-10", tz="UTC").value // 1_000_000)
    router = _paper_router(db, monkeypatch, {"BTC/USDT": _frame(day_start_ms + 10 * HOUR_MS, 3)})
    sid = next(iter(router.hitrate))
    _insert_closed(db, sid, "BTC/USDT", +200.0, day_start_ms - 5 * HOUR_MS, day_start_ms - 4 * HOUR_MS)
    _insert_closed(db, sid, "BTC/USDT", -150.0, day_start_ms + 2 * HOUR_MS, day_start_ms + 3 * HOUR_MS)
    router.om.recover()                             # realized_pnl = +50 -> equity 10,050
    router.seed_daily_baseline(day_start_ms + 11 * HOUR_MS)
    # baseline = start-of-day equity = 10,000 + 200 (prior day only), NOT 10,050.
    assert abs(router.day_start_equity - 10_200.0) < 1e-6
    router.on_bar(day_start_ms + 12 * HOUR_MS, [])  # same UTC day
    assert abs(router.day_start_equity - 10_200.0) < 1e-6


def test_router_caches_evict_old_frame_lengths(db, monkeypatch):
    """Per-(symbol,len) caches must evict old lengths so the long-running scheduler
    doesn't accumulate one full-history panel per bar (an unbounded memory leak)."""
    router = _paper_router(db, monkeypatch, {"BTC/USDT": _frame(0, 30)})
    for n in range(30, 35):                         # frame grows one bar per tick
        router.ohlcv_map = {"BTC/USDT": _frame(0, n)}
        router._panel("BTC/USDT")
        router._atr_arr("BTC/USDT", 14)
    assert len([k for k in router._panels if k[0] == "BTC/USDT"]) == 1
    assert len([k for k in router._posmaps if k[0] == "BTC/USDT"]) == 1
    assert len([k for k in router._atr if k[0] == "BTC/USDT"]) == 1


def test_evaluate_skips_unknown_strategy(db, monkeypatch):
    """A signal for a strategy the router wasn't built with is skipped cleanly,
    not raised as a KeyError that would kill the whole tick."""
    router = _paper_router(db, monkeypatch, {"BTC/USDT": _frame(0, 6)})
    sig = SignalEvent(strategy_id="does_not_exist", symbol="BTC/USDT", timeframe="1h",
                      ts=3 * HOUR_MS, side=1, strength=1.0, context={})
    router._evaluate(sig, 3 * HOUR_MS)              # must not raise
    assert router.skips.get("unknown_strategy") == 1
    assert not router.om.positions
