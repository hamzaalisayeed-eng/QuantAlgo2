"""Strategy 4 - Cross-Sectional Relative Strength (rotation).

Each rebalance (slow cadence, e.g. weekly) rank the traded universe by lookback
return and go LONG the strongest / SHORT the weakest. The return driver is
cross-sectional DISPERSION (who's outperforming whom), not aggregate trend -- so
it diversifies the time-series `cross_asset_momentum` strategy. Low frequency by
construction (only fires at rebalance points), which helps clear transaction costs.

Cross-asset, so it overrides ``generate_signals``. Emits ``xsrs_*`` context.
Lookahead-safe: lookback returns are backward-only and read at the rebalance bar.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from strategies.base_strategy import BaseStrategy, SignalEvent
from strategies.volatility_breakout import _f


class CrossSectionalRS(BaseStrategy):
    strategy_id = "cross_sectional_rs"

    def signals_for_symbol(self, symbol, df, data):  # pragma: no cover - unused
        raise NotImplementedError("cross_sectional_rs overrides generate_signals")

    def generate_signals(self, data: dict[str, pd.DataFrame]) -> list[SignalEvent]:
        p = self.params
        lookback = int(p.get("lookback", 168))
        rebalance = int(p.get("rebalance_bars", 168))
        top_k = int(p.get("top_k", 1))
        bottom_k = int(p.get("bottom_k", 1))
        min_disp = float(p.get("min_dispersion", 0.0))

        symbols = self.active_symbols(data)
        if len(symbols) < top_k + bottom_k:
            return []

        closes = pd.DataFrame({s: data[s]["close"] for s in symbols})
        lookback_ret = closes / closes.shift(lookback) - 1.0
        n = len(closes)

        signals: list[SignalEvent] = []
        for pos in range(lookback, n, rebalance):
            row = lookback_ret.iloc[pos].dropna()
            if len(row) < top_k + bottom_k:
                continue
            dispersion = float(row.std(ddof=0))
            if dispersion < min_disp:
                continue
            median = float(row.median())
            rank_pct = row.rank(pct=True)                 # 1.0 = strongest
            ranked = row.sort_values(ascending=False)
            longs = list(ranked.index[:top_k])
            shorts = list(ranked.index[-bottom_k:])
            t = closes.index[pos]

            for sym, side in [(s, 1) for s in longs] + [(s, -1) for s in shorts]:
                ts_series = data[sym]["ts"]
                if t not in ts_series.index or not np.isfinite(ts_series.loc[t]):
                    continue
                ret = float(row[sym])
                context = {
                    "xsrs_ret": _f(ret),                        # this asset's lookback return
                    "xsrs_ret_spread": _f(ret - median),        # vs cross-sectional median
                    "xsrs_rank_pct": _f(rank_pct[sym]),         # 1=strongest, 0=weakest
                    "xsrs_dispersion": _f(dispersion),          # basket return spread (regime)
                    "xsrs_side_rank": side,                     # +1 long-leg / -1 short-leg
                }
                signals.append(SignalEvent(
                    strategy_id=self.strategy_id, symbol=sym, timeframe=self.timeframe,
                    ts=int(ts_series.loc[t]), side=side,
                    strength=_f(abs(ret - median)) or 0.0, context=context,
                ))
        return signals
