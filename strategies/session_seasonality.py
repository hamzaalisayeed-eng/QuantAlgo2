"""Strategy 9 - Long-only Intraday Time-of-Day Seasonality.

Buys a documented strong intraday UTC window and holds a few hours. The edge is
the CLOCK, not price: crypto shows persistent intraday return structure tied to
TradFi liquidity cycles (e.g. the 21:00-23:00 UTC window). Because the trigger is
the hour, it fires ~once per day per symbol -> the roster's highest-frequency,
regime-agnostic signal source (verification volume) and orthogonal to every
price-based strategy.

Side is always +1 (long-only by design). The "buy 21:00 -> sell 23:00" hold is
realized by the labeling vertical barrier (max_holding_bars), not here. Emits
``seas_*`` context. Lookahead-safe: hour / trailing-return / ATR are causal and
read only at the signal bar; fires on the entry transition so a duplicate bar
cannot double-fire.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from strategies import indicators as ind
from strategies.base_strategy import BaseStrategy, SignalEvent
from strategies.volatility_breakout import _f


class SessionSeasonality(BaseStrategy):
    strategy_id = "session_seasonality"

    def signals_for_symbol(self, symbol, df, data) -> list[SignalEvent]:
        p = self.params
        entry_hour = int(p.get("entry_hour", 21))
        atr_window = int(p.get("atr_window", 14))
        ret_window = int(p.get("ret_window", 24))

        close = df["close"]
        dt = pd.to_datetime(df["ts"], unit="ms", utc=True)
        hour = dt.dt.hour.to_numpy()
        dow = dt.dt.dayofweek.to_numpy()            # Mon=0 .. Sun=6

        atr = ind.atr(df, atr_window)
        atr_pct = ind.rolling_percentile(atr, 168)  # ATR regime percentile (1 week)
        ret_w = close / close.shift(ret_window) - 1.0

        # Fire on the entry bar of the target hour only (one per day per symbol).
        long_cond = pd.Series(hour == entry_hour, index=close.index)
        decision = pd.Series(np.where(long_cond.fillna(False), 1, 0), index=close.index)
        transitions = (decision == 1) & (decision.shift(1).fillna(0) == 0)

        signals: list[SignalEvent] = []
        for pos in np.flatnonzero(transitions.to_numpy()):
            a = atr.iloc[pos]
            c = close.iloc[pos]
            if not np.isfinite(a) or a <= 0 or not np.isfinite(c) or c <= 0:
                continue
            d = int(dow[pos])
            context = {
                "seas_hour": int(hour[pos]),
                "seas_dow": d,
                "seas_is_weekend": int(d >= 5),
                "seas_is_us_open": int(d < 5),
                "seas_ret_window": _f(ret_w.iloc[pos]),   # trailing-return regime
                "seas_atr_pct": _f(atr_pct.iloc[pos]),    # volatility regime
            }
            signals.append(SignalEvent(
                strategy_id=self.strategy_id, symbol=symbol, timeframe=self.timeframe,
                ts=self._ts_of(df, pos), side=1,
                strength=1.0, context=context,           # calendar signal: constant strength
            ))
        return signals
