"""Triple-barrier labeling: PT/SL/vertical resolution, ambiguity, unresolvable."""
from __future__ import annotations

import numpy as np
import pandas as pd

from meta_labeling.triple_barrier import BarrierConfig, label_signals

HOUR_MS = 3_600_000
WARMUP = 20  # flat bars so ATR converges to 1.0 (TR = 1 each bar)


def _build(after_entry, side=1):
    """OHLCV with WARMUP flat bars (ATR->1), a signal bar, an entry bar, then
    ``after_entry`` rows of (high, low, close). Returns (signals_df, ohlcv_map)."""
    rows = []
    # Warmup + signal bar: O=C=100, H=100.5, L=99.5 -> TR=1.
    for _ in range(WARMUP + 1):
        rows.append((100.0, 100.5, 99.5, 100.0))
    # Entry bar (i+1): open=100.
    rows.append((100.0, 100.5, 99.6, 100.0))
    for hi, lo, cl in after_entry:
        rows.append((100.0, hi, lo, cl))

    n = len(rows)
    ts = 1_600_000_000_000 + np.arange(n) * HOUR_MS
    df = pd.DataFrame(
        {"ts": ts,
         "open": [r[0] for r in rows], "high": [r[1] for r in rows],
         "low": [r[2] for r in rows], "close": [r[3] for r in rows],
         "volume": np.ones(n)},
        index=pd.to_datetime(ts, unit="ms", utc=True),
    )
    signal_ts = int(ts[WARMUP])  # decision bar; entry is the next bar
    signals = pd.DataFrame([{
        "id": 1, "strategy_id": "s", "symbol": "X/USDT", "ts": signal_ts,
        "side": side, "strength": 1.0, "context": "{}",
    }])
    return signals, {"X/USDT": df}


CFG = BarrierConfig(profit_take_atr=2.0, stop_loss_atr=1.0, max_holding_bars=5, atr_window=14)
# entry=100, ATR=1 -> PT=102 (long), SL=99.


def test_profit_take_hit_labels_win():
    signals, omap = _build([(100.5, 99.6, 100.0), (102.3, 100.0, 102.0)])  # bar hits 102
    out = label_signals(signals, omap, CFG)
    assert len(out) == 1
    assert out.iloc[0]["label"] == 1
    assert out.iloc[0]["barrier_hit"] == "pt"
    assert out.iloc[0]["realized_ret"] > 0


def test_stop_loss_hit_labels_loss():
    signals, omap = _build([(100.4, 98.5, 99.0)])  # low 98.5 <= 99
    out = label_signals(signals, omap, CFG)
    assert out.iloc[0]["label"] == 0
    assert out.iloc[0]["barrier_hit"] == "sl"
    assert out.iloc[0]["realized_ret"] < 0


def test_same_bar_touch_resolves_pessimistically_to_sl():
    signals, omap = _build([(102.5, 98.5, 100.0)])  # both PT and SL in one bar
    out = label_signals(signals, omap, CFG)
    assert out.iloc[0]["barrier_hit"] == "sl"
    assert out.iloc[0]["label"] == 0


def test_vertical_barrier_when_neither_hit():
    # Stay strictly inside (99, 102) for the full horizon -> vertical, label 0.
    inside = [(101.0, 99.5, 100.5)] * 5
    signals, omap = _build(inside)
    out = label_signals(signals, omap, CFG)
    assert len(out) == 1
    assert out.iloc[0]["barrier_hit"] == "vertical"
    assert out.iloc[0]["label"] == 0


def test_short_side_profit_take():
    # Short: PT below (98), SL above (101). Price drops to 97 -> win.
    signals, omap = _build([(100.0, 97.5, 98.0)], side=-1)
    out = label_signals(signals, omap, CFG)
    assert out.iloc[0]["label"] == 1
    assert out.iloc[0]["barrier_hit"] == "pt"
    assert out.iloc[0]["realized_ret"] > 0


def test_unresolvable_signal_is_dropped():
    # No barrier hit AND horizon extends past available data -> dropped.
    signals, omap = _build([(101.0, 99.5, 100.5)])  # only 1 bar after entry, horizon=5
    out = label_signals(signals, omap, CFG)
    assert out.empty, "outcome not fully observable -> must be dropped, not guessed"
