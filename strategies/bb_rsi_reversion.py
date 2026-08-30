"""Strategy 7 - Long-only Bollinger + RSI Mean-Reversion Bounce.

Buy oversold pullbacks: enter LONG when price closes BELOW the lower Bollinger
band AND a short-window RSI is oversold -- the canonical crypto mean-reversion
setup. Bitcoin's returns mean-revert asymmetrically (down-moves revert faster/
harder), and meta-labeling HELPS mean-reversion in this repo, so this fires in
the choppy/down tapes where the trend roster (momentum + donchian) goes silent
or short. Wide profit-take vs a tighter stop captures the reversion.

Fires on ENTRY into the oversold-below-band state (0->1 transition), not every
bar it persists, so it is low frequency. Side is always +1 (long-only by design).

Emits ``bbrsi_*`` context. Lookahead-safe: Bollinger bands, RSI, ATR and the
bandwidth percentile are all causal (rolling/ewm look backward) and are read only
at the signal bar.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from strategies import indicators as ind
from strategies.base_strategy import BaseStrategy, SignalEvent
from strategies.volatility_breakout import _f


class BBRSIReversion(BaseStrategy):
    strategy_id = "bb_rsi_reversion"

    def signals_for_symbol(self, symbol, df, data) -> list[SignalEvent]:
        p = self.params
        bb_window = int(p.get("bb_window", 20))
        bb_num_std = float(p.get("bb_num_std", 2.0))
        rsi_window = int(p.get("rsi_window", 14))
        oversold = float(p.get("rsi_oversold", 25.0))
        atr_window = int(p.get("atr_window", 14))

        close = df["close"]
        mid, upper, lower, width = ind.bollinger(close, bb_window, bb_num_std)
        rsi = ind.rsi(close, rsi_window)
        atr = ind.atr(df, atr_window)
        bandwidth_pct = ind.rolling_percentile(width, 168)   # regime: is vol compressed?

        long_cond = (close < lower) & (rsi < oversold)
        decision = pd.Series(np.where(long_cond.fillna(False), 1, 0), index=close.index)
        # Fire only when we ENTER the oversold-below-band state (0 -> 1), not while
        # it persists across bars.
        transitions = (decision == 1) & (decision.shift(1).fillna(0) == 0)

        signals: list[SignalEvent] = []
        for pos in np.flatnonzero(transitions.to_numpy()):
            a = atr.iloc[pos]
            c = close.iloc[pos]
            if not np.isfinite(a) or a <= 0 or not np.isfinite(c) or c <= 0:
                continue
            rsi_i = rsi.iloc[pos]
            lo = lower.iloc[pos]
            md = mid.iloc[pos]
            context = {
                "bbrsi_rsi": _f(rsi_i),
                "bbrsi_rsi_extremity": _f(oversold - rsi_i),      # how far past oversold
                "bbrsi_band_dist_atr": _f((lo - c) / a),          # depth below the lower band (ATRs)
                "bbrsi_bandwidth_pct": _f(bandwidth_pct.iloc[pos]),  # band width pctile (regime)
                "bbrsi_dist_mid_pct": _f((c - md) / md),          # distance below the mean (%)
            }
            signals.append(SignalEvent(
                strategy_id=self.strategy_id, symbol=symbol, timeframe=self.timeframe,
                ts=self._ts_of(df, pos), side=1,
                strength=_f(oversold - rsi_i) or 0.0, context=context,
            ))
        return signals
