"""Strategy 2.2 - Cross-Asset Momentum & Trend Following.

For each asset we z-score its cumulative return over several lookbacks (short /
medium / long) and compare against a cross-asset composite (equal-weight basket
or BTC beta). A directional signal fires when a configurable majority (or all) of
the lookbacks agree in sign with enough magnitude. To keep signals discrete
(rather than one per bar), we emit only on the bar where the agreed direction is
*established or flips*.

Cross-asset by nature, so this overrides ``generate_signals`` to consume the full
universe. Emits ``momentum_*`` context. Lookahead-safe: momentum/z-scores are
computed with backward windows and read at the signal bar only.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from strategies import indicators as ind
from strategies.base_strategy import BaseStrategy, SignalEvent
from strategies.volatility_breakout import _f


class CrossAssetMomentum(BaseStrategy):
    strategy_id = "cross_asset_momentum"

    def signals_for_symbol(self, symbol, df, data):  # pragma: no cover - unused
        # Cross-asset logic lives in generate_signals; the per-symbol hook is not
        # used but must exist to satisfy the abstract base.
        raise NotImplementedError("cross_asset_momentum overrides generate_signals")

    def generate_signals(self, data: dict[str, pd.DataFrame]) -> list[SignalEvent]:
        p = self.params
        lookbacks = [int(x) for x in p.get("lookbacks", [12, 48, 168])]
        n = len(lookbacks)
        composite_mode = p.get("composite", "equal_weight")
        rule = p.get("agreement_rule", "majority")
        z_window = int(p.get("zscore_window", 168))
        min_abs_z = float(p.get("min_abs_zscore", 0.5))
        med_lb = lookbacks[len(lookbacks) // 2]

        symbols = self.active_symbols(data)
        if not symbols:
            return []

        # Aligned close matrix (index = tz-aware datetime shared across symbols).
        closes = pd.DataFrame({s: data[s]["close"] for s in symbols})

        # Per-lookback momentum (cumulative log return) and its z-score.
        mom = {L: np.log(closes / closes.shift(L)) for L in lookbacks}
        zmom = {
            L: (m - m.rolling(z_window, min_periods=z_window).mean())
            / m.rolling(z_window, min_periods=z_window).std(ddof=0)
            for L, m in mom.items()
        }
        # Cross-asset composite momentum per lookback.
        if composite_mode == "btc_beta":
            btc = next((s for s in symbols if s.split("/")[0] == "BTC"), symbols[0])
            composite = {L: mom[L][btc] for L in lookbacks}
        else:  # equal_weight basket
            composite = {L: mom[L].mean(axis=1) for L in lookbacks}

        signals: list[SignalEvent] = []
        for symbol in symbols:
            df_s = data[symbol]
            # Signed per-lookback vote for this symbol.
            votes = pd.DataFrame({
                L: np.sign(zmom[L][symbol].where(zmom[L][symbol].abs() >= min_abs_z, 0.0))
                for L in lookbacks
            })
            pos_count = (votes == 1).sum(axis=1)
            neg_count = (votes == -1).sum(axis=1)
            if rule == "unanimous":
                decision = np.where(pos_count == n, 1, np.where(neg_count == n, -1, 0))
            else:  # majority
                decision = np.where(pos_count > n / 2, 1, np.where(neg_count > n / 2, -1, 0))
            decision = pd.Series(decision, index=closes.index)

            # Emit on establishment/flip of the agreed direction.
            transitions = (decision != decision.shift(1)) & (decision != 0)

            adx = ind.adx(df_s, 14)
            ext_pct = ind.rolling_percentile(df_s["close"], 168)
            comp_med = composite[med_lb]
            z_med = zmom[med_lb][symbol]
            ts_series = df_s["ts"]

            for t in closes.index[transitions.to_numpy()]:
                side = int(decision.loc[t])
                if t not in ts_series.index or not np.isfinite(ts_series.loc[t]):
                    continue
                agree_signed = int(pos_count.loc[t] - neg_count.loc[t])
                comp_sign = np.sign(comp_med.loc[t]) if np.isfinite(comp_med.loc[t]) else 0
                context = {
                    "momentum_agree_signed": agree_signed,          # net lookback agreement
                    "momentum_agree_frac": _f(abs(agree_signed) / n),
                    "momentum_composite_agree": int(comp_sign == side),
                    "momentum_z_med": _f(z_med.loc[t]),
                    "momentum_adx": _f(adx.loc[t]) if t in adx.index else None,
                    "momentum_extended_pct": _f(ext_pct.loc[t]) if t in ext_pct.index else None,
                }
                signals.append(SignalEvent(
                    strategy_id=self.strategy_id, symbol=symbol, timeframe=self.timeframe,
                    ts=int(ts_series.loc[t]), side=side,
                    strength=_f(z_med.loc[t]) or 0.0, context=context,
                ))

        return signals
