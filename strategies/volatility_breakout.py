"""Strategy 2.1 - Volatility Breakout with dynamic CUSUM event sampling.

Pipeline per symbol:
  1. Sample EVENTS with a symmetric CUSUM filter whose threshold scales to a
     rolling EWMA volatility estimate (dynamic sampling: more events in high-vol
     regimes, fewer in quiet ones).
  2. On a CUSUM-triggered bar, test whether the close broke out beyond a
     volatility-adjusted band (rolling mean +/- band_mult * ATR).
  3. Signal side = breakout direction. No breakout on the event bar => no signal.

Emits `volbreak_*`-namespaced context for the meta-labeling feature builder.
Lookahead-safe: all indicators are causal; the signal reads only bar-i values.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from strategies import indicators as ind
from strategies.base_strategy import BaseStrategy, SignalEvent


class VolatilityBreakout(BaseStrategy):
    strategy_id = "volatility_breakout"

    def signals_for_symbol(self, symbol, df, data) -> list[SignalEvent]:
        p = self.params
        cusum_cfg = p.get("cusum", {})
        brk_cfg = p.get("breakout", {})
        vol_window = int(cusum_cfg.get("vol_window", 50))
        thr_mult = float(cusum_cfg.get("threshold_mult", 1.0))
        atr_window = int(brk_cfg.get("atr_window", 14))
        band_mult = float(brk_cfg.get("band_mult", 2.0))
        range_window = int(brk_cfg.get("range_window", 20))

        close = df["close"]
        rets = ind.log_returns(close)
        vol = ind.ewma_vol(rets, vol_window)
        threshold = thr_mult * vol
        events = ind.cusum_events(close, threshold)

        atr = ind.atr(df, atr_window)
        mean = close.rolling(range_window, min_periods=range_window).mean()
        upper = mean + band_mult * atr
        lower = mean - band_mult * atr
        atr_pct = ind.rolling_percentile(atr, 100)  # ATR percentile vs trailing 100
        vol_ma = df["volume"].rolling(range_window, min_periods=range_window).mean()

        signals: list[SignalEvent] = []
        event_positions = np.flatnonzero(events["event"].to_numpy())
        prev_event_pos: int | None = None

        for pos in event_positions:
            c = close.iloc[pos]
            up = upper.iloc[pos]
            lo = lower.iloc[pos]
            a = atr.iloc[pos]
            # Need all reference values present (past warm-up).
            if not np.isfinite(up) or not np.isfinite(lo) or not np.isfinite(a) or a <= 0:
                prev_event_pos = pos
                continue

            if c > up:
                side = 1
                dist = (c - up) / a
            elif c < lo:
                side = -1
                dist = (lo - c) / a
            else:
                prev_event_pos = pos  # event fired but no breakout -> skip
                continue

            ratio = events["ratio"].iloc[pos]
            bars_since = (pos - prev_event_pos) if prev_event_pos is not None else -1
            vma = vol_ma.iloc[pos]
            vol_confirm = float(df["volume"].iloc[pos] / vma) if np.isfinite(vma) and vma > 0 else np.nan

            context = {
                "volbreak_cusum_ratio": _f(ratio),          # excursion / threshold
                "volbreak_breakout_dist_atr": _f(dist),     # how far beyond band, in ATR
                "volbreak_atr_pct": _f(atr_pct.iloc[pos]),  # ATR percentile vs history
                "volbreak_bars_since_event": int(bars_since),
                "volbreak_vol_confirm": _f(vol_confirm),    # volume vs its rolling mean
            }
            signals.append(SignalEvent(
                strategy_id=self.strategy_id, symbol=symbol, timeframe=self.timeframe,
                ts=self._ts_of(df, pos), side=side,
                strength=float(ratio) if np.isfinite(ratio) else 0.0,
                context=context,
            ))
            prev_event_pos = pos

        return signals


def _f(x) -> float | None:
    """JSON-friendly float or None for NaN."""
    return float(x) if x is not None and np.isfinite(x) else None
