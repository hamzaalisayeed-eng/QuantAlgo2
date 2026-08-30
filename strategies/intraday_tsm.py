"""Strategy 10 - Long-only Intraday Time-Series Momentum (session momentum).

Goes long when short-session momentum turns positive AND strong AND volume-
confirmed. Documented for Bitcoin: an early session's return positively predicts
the next session's, and the effect concentrates in high-volume sessions. Fires
frequently (potentially intraday) and diversifies the roster's HORIZON (the
existing momentum sleeve is multi-day; this is intraday).

Side is always +1 (long-only: only positive momentum is actionable on spot).
Emits ``itsm_*`` context. Lookahead-safe: session return, z-score, volume MA and
ATR are causal and read only at the signal bar; fires on the positive-momentum
onset transition, not every bar it persists.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from strategies import indicators as ind
from strategies.base_strategy import BaseStrategy, SignalEvent
from strategies.volatility_breakout import _f


class IntradayTSM(BaseStrategy):
    strategy_id = "intraday_tsm"

    def signals_for_symbol(self, symbol, df, data) -> list[SignalEvent]:
        p = self.params
        mom_lookback = int(p.get("mom_lookback", 6))
        zscore_window = int(p.get("zscore_window", 168))
        min_z = float(p.get("min_z", 1.0))
        vol_window = int(p.get("vol_window", 20))
        vol_mult = float(p.get("vol_mult", 1.0))
        atr_window = int(p.get("atr_window", 14))

        close = df["close"]
        dt = pd.to_datetime(df["ts"], unit="ms", utc=True)
        hour = dt.dt.hour.to_numpy()

        session_ret = close / close.shift(mom_lookback) - 1.0
        z = ind.rolling_zscore(session_ret, zscore_window)
        vol_ma = df["volume"].rolling(vol_window, min_periods=vol_window).mean()
        atr = ind.atr(df, atr_window)
        atr_pct = ind.rolling_percentile(atr, zscore_window)

        # Long-only: only strong, volume-confirmed POSITIVE session momentum.
        long_cond = (session_ret > 0) & (z > min_z) & (df["volume"] > vol_mult * vol_ma)
        decision = pd.Series(np.where(long_cond.fillna(False), 1, 0), index=close.index)
        transitions = (decision == 1) & (decision.shift(1).fillna(0) == 0)

        signals: list[SignalEvent] = []
        for pos in np.flatnonzero(transitions.to_numpy()):
            a = atr.iloc[pos]
            c = close.iloc[pos]
            if not np.isfinite(a) or a <= 0 or not np.isfinite(c) or c <= 0:
                continue
            vm = vol_ma.iloc[pos]
            vol_ratio = _f(df["volume"].iloc[pos] / vm) if np.isfinite(vm) and vm > 0 else None
            zi = z.iloc[pos]
            context = {
                "itsm_session_ret": _f(session_ret.iloc[pos]),  # short-session momentum
                "itsm_session_z": _f(zi),                       # its trailing z-score
                "itsm_volume_ratio": vol_ratio,                 # participation vs MA
                "itsm_atr_pct": _f(atr_pct.iloc[pos]),          # volatility regime
                "itsm_hour": int(hour[pos]),
            }
            signals.append(SignalEvent(
                strategy_id=self.strategy_id, symbol=symbol, timeframe=self.timeframe,
                ts=self._ts_of(df, pos), side=1,
                strength=_f(zi) or 0.0, context=context,
            ))
        return signals
