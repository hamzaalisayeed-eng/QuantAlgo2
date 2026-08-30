"""Strategy 5 - Donchian Channel Trend Breakout (classic CTA / turtle logic).

Go LONG when price closes above the highest high of the prior N bars; SHORT when
it closes below the prior N-bar low. Fires only on the breakout event (not every
bar beyond the channel), so it is low frequency and captures large directional
moves that dwarf transaction costs. Paired with a wide profit-take / tighter stop
in labeling ("let winners run, cut losers").

Per-symbol. Emits ``donch_*`` context. Lookahead-safe: the channel uses
``rolling(...).shift(1)`` so it is built from bars strictly BEFORE the signal bar;
the breakout reads only bar-i's close.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from strategies import indicators as ind
from strategies.base_strategy import BaseStrategy, SignalEvent
from strategies.volatility_breakout import _f


class DonchianBreakout(BaseStrategy):
    strategy_id = "donchian_breakout"

    def signals_for_symbol(self, symbol, df, data) -> list[SignalEvent]:
        p = self.params
        window = int(p.get("channel_window", 96))
        atr_window = int(p.get("atr_window", 14))

        close = df["close"]
        # Prior N-bar channel (shift(1) excludes the current bar -> causal + classic).
        upper = df["high"].rolling(window, min_periods=window).max().shift(1)
        lower = df["low"].rolling(window, min_periods=window).min().shift(1)
        atr = ind.atr(df, atr_window)

        long_break = close > upper
        short_break = close < lower
        decision = pd.Series(
            np.where(long_break.fillna(False), 1, np.where(short_break.fillna(False), -1, 0)),
            index=close.index)
        transitions = (decision != decision.shift(1)) & (decision != 0)

        signals: list[SignalEvent] = []
        prev_pos: int | None = None
        for pos in np.flatnonzero(transitions.to_numpy()):
            a = atr.iloc[pos]
            up, lo = upper.iloc[pos], lower.iloc[pos]
            if not np.isfinite(a) or a <= 0 or not np.isfinite(up) or not np.isfinite(lo):
                prev_pos = pos
                continue
            side = int(decision.iloc[pos])
            c = close.iloc[pos]
            dist = (c - up) / a if side == 1 else (lo - c) / a
            width_atr = (up - lo) / a
            bars_since = (pos - prev_pos) if prev_pos is not None else -1
            context = {
                "donch_breakout_dist_atr": _f(dist),        # how decisively it broke out
                "donch_channel_width_atr": _f(width_atr),   # channel width (regime)
                "donch_bars_since_breakout": int(bars_since),
                "donch_side": side,
            }
            signals.append(SignalEvent(
                strategy_id=self.strategy_id, symbol=symbol, timeframe=self.timeframe,
                ts=self._ts_of(df, pos), side=side,
                strength=_f(dist) or 0.0, context=context,
            ))
            prev_pos = pos
        return signals
