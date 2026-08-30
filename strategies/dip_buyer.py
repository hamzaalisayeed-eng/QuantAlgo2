"""Strategy 6 - Long-only Mean-Reversion Dip Buyer (buy pullbacks in uptrends).

The diversifier for a trend-heavy roster (momentum + donchian are both trend;
this is anti-trend). It ONLY buys, and only when TWO things agree:
  1. **Uptrend filter** - price is above a long moving average, so we're buying a
     dip *within* an established up-move, not catching a falling knife in a
     downtrend (the thing that makes naive mean-reversion lose long-only).
  2. **Oversold pullback** - a short-window RSI has dropped below an oversold
     threshold (price has pulled back), signalling a likely bounce.

Fires on ENTRY into the oversold state (the 0->dip transition), not every bar it
persists, so it is low frequency. Side is always +1 (long-only by design).

Emits ``dip_*`` context. Lookahead-safe: the trend MA, RSI, ATR and rolling high
are all causal (rolling/ewm look backward) and are read only at the signal bar.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from strategies import indicators as ind
from strategies.base_strategy import BaseStrategy, SignalEvent
from strategies.volatility_breakout import _f


class DipBuyer(BaseStrategy):
    strategy_id = "dip_buyer"

    def signals_for_symbol(self, symbol, df, data) -> list[SignalEvent]:
        p = self.params
        trend_window = int(p.get("trend_window", 200))
        rsi_window = int(p.get("rsi_window", 14))
        oversold = float(p.get("rsi_oversold", 35.0))
        atr_window = int(p.get("atr_window", 14))
        high_window = int(p.get("high_window", 48))     # lookback for pullback depth
        min_above_ma = float(p.get("min_above_ma_pct", 0.0))  # require some uptrend cushion

        close = df["close"]
        trend_ma = close.rolling(trend_window, min_periods=trend_window).mean()
        dist_ma = (close - trend_ma) / trend_ma          # how far above the long MA
        rsi = ind.rsi(close, rsi_window)
        atr = ind.atr(df, atr_window)
        recent_high = close.rolling(high_window, min_periods=1).max()
        # Rising-trend slope: MA change over the last trend_window/4 bars, normalized.
        slope_bars = max(1, trend_window // 4)
        trend_slope = (trend_ma - trend_ma.shift(slope_bars)) / trend_ma

        uptrend = (close > trend_ma) & (dist_ma >= min_above_ma)
        oversold_now = rsi < oversold
        long_cond = uptrend & oversold_now

        decision = pd.Series(np.where(long_cond.fillna(False), 1, 0), index=close.index)
        # Fire only when we ENTER the dip state (0 -> 1), not while it persists.
        transitions = (decision == 1) & (decision.shift(1).fillna(0) == 0)

        signals: list[SignalEvent] = []
        for pos in np.flatnonzero(transitions.to_numpy()):
            a = atr.iloc[pos]
            c = close.iloc[pos]
            if not np.isfinite(a) or a <= 0 or not np.isfinite(c) or c <= 0:
                continue
            rsi_i = rsi.iloc[pos]
            depth_atr = (recent_high.iloc[pos] - c) / a          # pullback depth in ATRs
            context = {
                "dip_rsi": _f(rsi_i),
                "dip_rsi_extremity": _f(oversold - rsi_i),        # how far past oversold
                "dip_depth_atr": _f(depth_atr),                   # pullback size (ATRs off the high)
                "dip_dist_ma_pct": _f(dist_ma.iloc[pos]),         # cushion above the long MA (regime)
                "dip_trend_slope": _f(trend_slope.iloc[pos]),     # how strongly the trend rises
            }
            signals.append(SignalEvent(
                strategy_id=self.strategy_id, symbol=symbol, timeframe=self.timeframe,
                ts=self._ts_of(df, pos), side=1,
                strength=_f(oversold - rsi_i) or 0.0, context=context,
            ))
        return signals
