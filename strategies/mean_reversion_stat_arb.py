"""Strategy 2.3 - Mean-Reversion / Stat-Arb (Bollinger Band + RSI exhaustion).

Fade extremes: go SHORT when price has sat above the upper Bollinger band for a
few bars AND RSI is overbought; go LONG at the lower band + oversold RSI. Signal
side = the reversion (fade) direction. Emits on entry into the exhaustion state
(not every bar it persists).

Emits ``meanrev_*`` context. Lookahead-safe: bands/RSI are causal, read at the
signal bar only.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from strategies import indicators as ind
from strategies.base_strategy import BaseStrategy, SignalEvent
from strategies.volatility_breakout import _f


def _run_length(mask: pd.Series) -> pd.Series:
    """Consecutive-True run length ending at each position."""
    grp = (~mask).cumsum()
    return mask.groupby(grp).cumsum()


class MeanReversionStatArb(BaseStrategy):
    strategy_id = "mean_reversion_stat_arb"

    def signals_for_symbol(self, symbol, df, data) -> list[SignalEvent]:
        p = self.params
        bb = p.get("bollinger", {})
        rsi_cfg = p.get("rsi", {})
        window = int(bb.get("window", 20))
        num_std = float(bb.get("num_std", 2.0))
        rsi_window = int(rsi_cfg.get("window", 14))
        overbought = float(rsi_cfg.get("overbought", 70))
        oversold = float(rsi_cfg.get("oversold", 30))
        min_bars = int(p.get("min_bars_outside_band", 1))

        close = df["close"]
        mid, upper, lower, width = ind.bollinger(close, window, num_std)
        rsi = ind.rsi(close, rsi_window)
        band_std = (upper - mid) / num_std  # == rolling std
        width_pct = ind.rolling_percentile(width, 100)

        above = close > upper
        below = close < lower
        run_above = _run_length(above)
        run_below = _run_length(below)

        short_cond = (run_above >= min_bars) & (rsi > overbought)
        long_cond = (run_below >= min_bars) & (rsi < oversold)
        decision = pd.Series(
            np.where(short_cond.fillna(False), -1, np.where(long_cond.fillna(False), 1, 0)),
            index=close.index,
        )
        transitions = (decision != decision.shift(1)) & (decision != 0)

        signals: list[SignalEvent] = []
        pos_index = np.flatnonzero(transitions.to_numpy())
        for pos in pos_index:
            side = int(decision.iloc[pos])
            std_i = band_std.iloc[pos]
            if not np.isfinite(std_i) or std_i <= 0:
                continue
            rsi_i = rsi.iloc[pos]
            dist_mid_std = (close.iloc[pos] - mid.iloc[pos]) / std_i
            rsi_extremity = (rsi_i - overbought) if side == -1 else (oversold - rsi_i)
            bars_outside = run_above.iloc[pos] if side == -1 else run_below.iloc[pos]
            context = {
                "meanrev_rsi": _f(rsi_i),
                "meanrev_rsi_extremity": _f(rsi_extremity),   # how far past the threshold
                "meanrev_bandwidth_pct": _f(width_pct.iloc[pos]),  # tight vs chaotic range
                "meanrev_dist_mid_std": _f(dist_mid_std),      # stds from the midline
                "meanrev_bars_outside": int(bars_outside) if np.isfinite(bars_outside) else 0,
            }
            signals.append(SignalEvent(
                strategy_id=self.strategy_id, symbol=symbol, timeframe=self.timeframe,
                ts=self._ts_of(df, pos), side=side,
                strength=_f(abs(rsi_extremity)) or 0.0, context=context,
            ))
        return signals
