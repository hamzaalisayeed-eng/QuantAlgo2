"""Strategy 11 - Long-only Funding-Rate Contrarian (a NON-price edge).

The first strategy here that doesn't read the chart. Perpetual **funding rate** is
what longs pay shorts (or vice-versa) to hold a perp; it is a direct sentiment /
positioning gauge that price-based technicals can't see. When funding goes deeply
NEGATIVE, shorts are crowded and *paying* longs to stay in -- a classic setup for
a short squeeze / mean-reversion bounce UP. That is the one actionable long-only
spot signal in funding (we can't short the crowded-long extreme on spot).

So: BUY when funding is both negative AND unusually low vs its recent history
(z-score). Low frequency (funding extremes are rare) + a positioning tailwind, so
the per-trade edge has a chance of clearing the cost hurdle where high-frequency
technicals don't. Side is always +1 (long-only). use_meta: true (this is a
mean-reversion-flavoured edge, which meta-labeling tends to help).

Funding is injected onto the OHLCV frame as a causal ``funding_rate`` column by
``Database.load_ohlcv(..., with_funding=True)`` (backward as-of merge from the
perp venue's 8h prints). Emits ``fund_*`` context. Lookahead-safe: every funding
statistic is a backward rolling read at the signal bar; fires on the entry
transition into the extreme-negative state.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from strategies import indicators as ind
from strategies.base_strategy import BaseStrategy, SignalEvent
from strategies.volatility_breakout import _f


class FundingCarry(BaseStrategy):
    strategy_id = "funding_carry"

    def signals_for_symbol(self, symbol, df, data) -> list[SignalEvent]:
        if "funding_rate" not in df.columns:
            return []  # no funding merged for this symbol -> nothing to trade
        p = self.params
        zscore_window = int(p.get("zscore_window", 168))   # bars (1h => ~1 week)
        z_thr = float(p.get("z_threshold", 1.0))           # how extreme (in sigmas)
        atr_window = int(p.get("atr_window", 14))
        pct_window = int(p.get("pct_window", 720))         # ~30d percentile window

        close = df["close"]
        funding = df["funding_rate"].astype(float)
        if funding.notna().sum() < zscore_window:
            return []  # not enough funding history yet

        atr = ind.atr(df, atr_window)
        fz = ind.rolling_zscore(funding, zscore_window)
        fpct = ind.rolling_percentile(funding, pct_window)
        fma = funding.rolling(zscore_window, min_periods=zscore_window).mean()
        # Consecutive bars of negative funding (positioning persistence).
        neg = (funding < 0).astype(int)
        neg_streak = neg.groupby((neg == 0).cumsum()).cumsum()

        # Contrarian long: funding is negative AND unusually low vs its own history.
        long_cond = (funding < 0) & (fz < -z_thr)
        decision = pd.Series(np.where(long_cond.fillna(False), 1, 0), index=close.index)
        # Fire only on ENTRY into the extreme-negative-funding state (0 -> 1).
        transitions = (decision == 1) & (decision.shift(1).fillna(0) == 0)

        signals: list[SignalEvent] = []
        for pos in np.flatnonzero(transitions.to_numpy()):
            a = atr.iloc[pos]
            c = close.iloc[pos]
            if not np.isfinite(a) or a <= 0 or not np.isfinite(c) or c <= 0:
                continue
            fr = funding.iloc[pos]
            context = {
                "fund_rate": _f(fr),                       # current funding rate
                "fund_z": _f(fz.iloc[pos]),                # how extreme vs recent history
                "fund_pct": _f(fpct.iloc[pos]),            # percentile of funding (regime)
                "fund_ma": _f(fma.iloc[pos]),              # trailing mean funding
                "fund_neg_streak": int(neg_streak.iloc[pos]),  # bars of negative funding
            }
            signals.append(SignalEvent(
                strategy_id=self.strategy_id, symbol=symbol, timeframe=self.timeframe,
                ts=self._ts_of(df, pos), side=1,
                strength=_f(-fz.iloc[pos]) or 0.0, context=context,
            ))
        return signals
