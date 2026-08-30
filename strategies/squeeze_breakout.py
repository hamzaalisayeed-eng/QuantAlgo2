"""Strategy 8 - Long-only Bollinger Squeeze Breakout with Volume Confirmation.

A volatility CONTRACTION (Bollinger bandwidth compressed to a low percentile of
its recent history) tends to precede an EXPANSION. Enter LONG when, just after a
squeeze, price closes ABOVE the upper band with above-average volume confirming
real participation (which cuts false breaks). Fires earlier and more often than
the 10-day Donchian channel while staying a directional/trend entry.

Fires on ENTRY into the breakout state (0->1 transition). Side is always +1
(long-only: take upside breakouts only). Trades RAW (use_meta: false) -- like
Donchian, meta-labeling filters the rare big winners a breakout depends on.

Emits ``sqz_*`` context. Lookahead-safe: bands, bandwidth percentile, ATR and the
volume MA are causal; the squeeze condition uses ``.shift(1)`` so the current bar
never defines its own squeeze; every value is read at the signal bar.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from strategies import indicators as ind
from strategies.base_strategy import BaseStrategy, SignalEvent
from strategies.volatility_breakout import _f


class SqueezeBreakout(BaseStrategy):
    strategy_id = "squeeze_breakout"

    def signals_for_symbol(self, symbol, df, data) -> list[SignalEvent]:
        p = self.params
        bb_window = int(p.get("bb_window", 20))
        bb_num_std = float(p.get("bb_num_std", 2.0))
        bandwidth_window = int(p.get("bandwidth_window", 168))
        squeeze_window = int(p.get("squeeze_window", 24))
        squeeze_pct = float(p.get("squeeze_pct", 0.25))
        vol_window = int(p.get("vol_window", 20))
        vol_mult = float(p.get("vol_mult", 1.2))
        atr_window = int(p.get("atr_window", 14))

        close = df["close"]
        volume = df["volume"]
        mid, upper, lower, width = ind.bollinger(close, bb_window, bb_num_std)
        width_pct = ind.rolling_percentile(width, bandwidth_window)
        atr = ind.atr(df, atr_window)
        atr_pct = ind.rolling_percentile(atr, bandwidth_window)
        vol_ma = volume.rolling(vol_window, min_periods=vol_window).mean()

        # "Recently squeezed": bandwidth pctile dipped below squeeze_pct within the
        # prior `squeeze_window` bars. .shift(1) => the current (breakout) bar never
        # defines its own squeeze.
        recently_squeezed = width_pct.rolling(squeeze_window, min_periods=1).min().shift(1) < squeeze_pct
        long_cond = recently_squeezed & (close > upper) & (volume > vol_mult * vol_ma)
        decision = pd.Series(np.where(long_cond.fillna(False), 1, 0), index=close.index)
        transitions = (decision == 1) & (decision.shift(1).fillna(0) == 0)

        signals: list[SignalEvent] = []
        for pos in np.flatnonzero(transitions.to_numpy()):
            a = atr.iloc[pos]
            c = close.iloc[pos]
            if not np.isfinite(a) or a <= 0 or not np.isfinite(c) or c <= 0:
                continue
            up = upper.iloc[pos]
            vm = vol_ma.iloc[pos]
            context = {
                "sqz_bandwidth_pct": _f(width_pct.iloc[pos]),       # how compressed vol was (regime)
                "sqz_breakout_dist_atr": _f((c - up) / a),          # how decisively it broke out (ATRs)
                "sqz_volume_ratio": _f(volume.iloc[pos] / vm),      # participation vs 20-bar avg
                "sqz_atr_pct": _f(atr_pct.iloc[pos]),               # ATR pctile (regime)
                "sqz_width": _f(width.iloc[pos]),                   # raw band width
            }
            signals.append(SignalEvent(
                strategy_id=self.strategy_id, symbol=symbol, timeframe=self.timeframe,
                ts=self._ts_of(df, pos), side=1,
                strength=_f((c - up) / a) or 0.0, context=context,
            ))
        return signals
