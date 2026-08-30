"""Shared meta-labeling feature builder (brief §3.2).

Assembles, for every signal event, the context the meta-model uses to decide
bet / no-bet:
  * strategy-specific context (already namespaced ``volbreak_* / momentum_* /
    meanrev_*``), unpacked from the signal's stored context blob;
  * shared/global features: multi-window realized vol (``vol_*``), vol-of-vol,
    ATR percentile, return autocorrelation, ADX regime, time-of-day / day-of-week
    (``session_*``), and the strategy's recent trailing hit-rate.

LOOKAHEAD SAFETY IS THE WHOLE BALLGAME (brief golden rule). Two guarantees:
  1. Global features come from a **causal panel** (backward-only rolling windows)
     read at the signal's DECISION bar -- never a later bar.
  2. The trailing hit-rate uses only prior signals whose label window CLOSED
     (``label_end_ts``) strictly BEFORE the current signal's decision time -- so
     it can never see an outcome that wasn't yet known.
Both are proven by truncation/as-of tests in ``tests/test_feature_builder.py``.
"""
from __future__ import annotations

import json
from bisect import bisect_left

import numpy as np
import pandas as pd

from strategies import indicators as ind

FEATURE_SET_VERSION = "fb_v1"

# Namespaces the builder recognises (documented for the "add a strategy" flow).
# The builder unpacks any namespaced context generically, so a new prefix "just
# works"; this list is documentation of the strategies currently in the system.
STRATEGY_NAMESPACES = ("volbreak_", "momentum_", "meanrev_", "xsrs_", "donch_", "dip_",
                       "bbrsi_", "sqz_", "seas_", "itsm_", "fund_")

# How many prior resolved signals feed the trailing hit-rate feature.
HITRATE_WINDOW = 50


class FeatureBuilder:
    version = FEATURE_SET_VERSION

    # -- global causal panel --------------------------------------------------
    def global_panel(self, df: pd.DataFrame) -> pd.DataFrame:
        """Backward-only shared features aligned to ``df.index``.

        Every column at bar i uses only bars <= i. Read at the signal's decision
        bar, this is leak-free by construction.
        """
        close = df["close"]
        r = ind.log_returns(close)
        r1 = r.shift(1)

        vol_24 = r.rolling(24, min_periods=24).std(ddof=0)
        panel = pd.DataFrame(index=df.index)
        panel["vol_ret_6"] = r.rolling(6, min_periods=6).std(ddof=0)
        panel["vol_ret_24"] = vol_24
        panel["vol_ret_168"] = r.rolling(168, min_periods=168).std(ddof=0)
        panel["vol_of_vol_168"] = vol_24.rolling(168, min_periods=168).std(ddof=0)
        panel["vol_atr_pct"] = ind.rolling_percentile(ind.atr(df, 14), 168)
        panel["regime_adx"] = ind.adx(df, 14)
        panel["regime_ret_autocorr_24"] = r.rolling(24, min_periods=24).corr(r1)

        # Time-of-day / day-of-week (cyclical). Index is tz-aware UTC.
        hour = df.index.hour.to_numpy()
        dow = df.index.dayofweek.to_numpy()
        panel["session_hour_sin"] = np.sin(2 * np.pi * hour / 24.0)
        panel["session_hour_cos"] = np.cos(2 * np.pi * hour / 24.0)
        panel["session_dow"] = dow.astype(float)
        return panel

    # -- trailing hit-rate (causal, as-of) -----------------------------------
    def _trailing_hitrate(self, signals: pd.DataFrame, labels: pd.DataFrame) -> pd.Series:
        """Per-signal mean label of the last ``HITRATE_WINDOW`` signals (same
        strategy) whose label window closed before this signal's decision ts."""
        merged = signals[["id", "strategy_id", "ts"]].merge(
            labels[["signal_id", "label", "label_end_ts"]],
            left_on="id", right_on="signal_id", how="left",
        )
        out = pd.Series(np.nan, index=signals["id"].to_numpy(), name="strat_hitrate")
        for _, grp in merged.groupby("strategy_id"):
            resolved = grp.dropna(subset=["label", "label_end_ts"]).sort_values("label_end_ts")
            end_times = resolved["label_end_ts"].to_numpy()
            labs = resolved["label"].to_numpy(dtype=float)
            for sid, ts in zip(grp["id"], grp["ts"]):
                # eligible = resolved whose label_end_ts < ts (outcome already known)
                k = bisect_left(end_times, ts)
                if k == 0:
                    continue
                window = labs[max(0, k - HITRATE_WINDOW): k]
                out.loc[sid] = float(window.mean())
        return out

    # -- main -----------------------------------------------------------------
    def build(
        self,
        signals: pd.DataFrame,
        ohlcv_map: dict[str, pd.DataFrame],
        labels: pd.DataFrame,
    ) -> pd.DataFrame:
        """Return a feature matrix indexed by ``signal_id``.

        ``signals`` needs ``id, strategy_id, symbol, ts, side, strength, context``.
        ``labels`` (for hit-rate) needs ``signal_id, label, label_end_ts``. Only
        signals present in ``labels`` are featurised (we need a resolvable target).
        """
        labeled_ids = set(labels["signal_id"].astype(int))
        signals = signals[signals["id"].isin(labeled_ids)].copy()
        if signals.empty:
            return pd.DataFrame()

        panels: dict[str, pd.DataFrame] = {}
        pos_maps: dict[str, dict[int, int]] = {}
        for symbol in signals["symbol"].unique():
            df = ohlcv_map.get(symbol)
            if df is None or df.empty:
                continue
            panels[symbol] = self.global_panel(df)
            pos_maps[symbol] = {int(t): i for i, t in enumerate(df["ts"].to_numpy())}

        hitrate = self._trailing_hitrate(signals, labels)

        records: list[dict] = []
        index: list[int] = []
        for r in signals.itertuples(index=False):
            panel = panels.get(r.symbol)
            if panel is None:
                continue
            pos = pos_maps[r.symbol].get(int(r.ts))
            if pos is None:
                continue
            feat = panel.iloc[pos].to_dict()  # global features at the decision bar

            # Strategy-specific namespaced context.
            ctx = r.context
            if isinstance(ctx, str):
                ctx = json.loads(ctx) if ctx else {}
            if ctx:
                feat.update(ctx)

            # Per-signal primitives.
            feat["sig_side"] = float(r.side)
            feat["sig_strength"] = float(r.strength) if r.strength is not None else np.nan
            feat["strat_hitrate"] = float(hitrate.get(int(r.id), np.nan))

            records.append(feat)
            index.append(int(r.id))

        X = pd.DataFrame.from_records(records, index=pd.Index(index, name="signal_id"))
        # Deterministic column order (stable across runs / model versions).
        X = X.reindex(sorted(X.columns), axis=1)
        return X
