"""Primary-strategy tests.

The headline test here is LOOKAHEAD SAFETY (brief golden rule): a signal computed
at bar i must not depend on any bar > i. We prove it by *truncation* -- regenerate
signals on the series cut off at the signal's own bar and assert the signal is
still produced identically. If a strategy secretly peeked at the future, the
truncated run would differ.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from common import config as cfgmod
from strategies.base_strategy import SignalEvent
from strategies.registry import build_enabled_strategies, build_strategy

HOUR_MS = 3_600_000

# These tests validate strategy LOGIC (signal emission, lookahead safety), which
# must hold independent of production tuning. Production configs may be tuned to
# trade rarely (few signals on real data); here we override the trigger thresholds
# with permissive values so the synthetic fixture reliably fires. The strategy
# code under test is unchanged.
_TEST_OVERRIDES = {
    "volatility_breakout": {"params": {"cusum": {"vol_window": 50, "threshold_mult": 1.0},
                                       "breakout": {"atr_window": 14, "band_mult": 2.0, "range_window": 20}}},
    "cross_asset_momentum": {"params": {"lookbacks": [12, 48, 168], "composite": "equal_weight",
                                        "agreement_rule": "majority", "zscore_window": 168, "min_abs_zscore": 0.5}},
    "mean_reversion_stat_arb": {"params": {"bollinger": {"window": 20, "num_std": 2.0},
                                           "rsi": {"window": 14, "overbought": 70, "oversold": 30},
                                           "min_bars_outside_band": 1}},
    # Permissive so the dip-buyer reliably fires on the synthetic uptrend+osc data.
    "dip_buyer": {"params": {"trend_window": 100, "rsi_window": 14, "rsi_oversold": 45.0,
                             "high_window": 48, "atr_window": 14, "min_above_ma_pct": 0.0}},
    # Research candidates: loosen triggers so the synthetic fixture reliably fires.
    "bb_rsi_reversion": {"params": {"bb_window": 20, "bb_num_std": 2.0, "rsi_window": 14,
                                    "rsi_oversold": 45.0, "atr_window": 14}},
    "squeeze_breakout": {"params": {"bb_window": 20, "bb_num_std": 2.0, "bandwidth_window": 100,
                                    "squeeze_window": 48, "squeeze_pct": 0.6, "vol_window": 20,
                                    "vol_mult": 0.5, "atr_window": 14}},
    "session_seasonality": {"params": {"entry_hour": 21, "atr_window": 14, "ret_window": 24}},
    "intraday_tsm": {"params": {"mom_lookback": 6, "zscore_window": 100, "min_z": 0.5,
                                "vol_window": 20, "vol_mult": 0.0, "atr_window": 14}},
    "funding_carry": {"params": {"zscore_window": 100, "z_threshold": 0.8,
                                 "pct_window": 300, "atr_window": 14}},
}


def _mk(sid):
    cfg = dict(cfgmod.load_strategy_config(sid))
    cfg.update(_TEST_OVERRIDES.get(sid, {}))
    return build_strategy(sid, cfg=cfg)


def _synth_ohlcv(n=1600, seed=0, phase=0.0, amp=18.0, drift=0.03):
    """Deterministic OHLCV with trend + oscillation + volatility spikes so that
    all three strategies have something to fire on."""
    rng = np.random.default_rng(seed)
    t = np.arange(n)
    trend = 100 + drift * t
    osc = amp * np.sin(t / 32.0 + phase)          # swings for mean-reversion/momentum
    noise = np.cumsum(rng.normal(0, 0.15, n))      # random-walk wander
    close = trend + osc + noise
    # Inject sharp volatility spikes (breakout events).
    for k in (350, 700, 1050, 1400):
        close[k:k + 3] += 22.0
        close[k + 3:k + 6] -= 10.0
    close = np.maximum(close, 1.0)
    open_ = np.concatenate([[close[0]], close[:-1]])
    high = np.maximum(open_, close) + 0.5
    low = np.minimum(open_, close) - 0.5
    volume = rng.uniform(100, 200, n)
    volume[350:356] *= 4  # volume confirmation on spikes
    # Synthetic perp funding: oscillates and dips negative so funding_carry fires
    # (production loads this via load_ohlcv(with_funding=True); here it's a column).
    funding = 0.0004 * np.sin(t / 40.0) - 0.00015
    ts = 1_600_000_000_000 + t * HOUR_MS
    df = pd.DataFrame(
        {"ts": ts, "open": open_, "high": high, "low": low, "close": close,
         "volume": volume, "funding_rate": funding},
        index=pd.to_datetime(ts, unit="ms", utc=True),
    )
    return df


@pytest.fixture
def universe():
    # Names match the strategy configs' symbol lists so active_symbols() selects them.
    return {
        "BTC/USDT": _synth_ohlcv(seed=1, phase=0.0),
        "ETH/USDT": _synth_ohlcv(seed=2, phase=0.6, amp=22.0, drift=0.02),
    }


@pytest.mark.parametrize("sid", [
    "volatility_breakout", "cross_asset_momentum", "mean_reversion_stat_arb",
    "cross_sectional_rs", "donchian_breakout", "dip_buyer",
    "bb_rsi_reversion", "squeeze_breakout", "session_seasonality", "intraday_tsm",
    "funding_carry",
])
def test_strategy_emits_valid_signals(universe, sid):
    strat = _mk(sid)
    signals = strat.generate_signals(universe)
    assert len(signals) > 0, f"{sid} produced no signals on synthetic data"
    for s in signals:
        assert isinstance(s, SignalEvent)
        assert s.side in (1, -1), "side must be +1/-1, never 0"
        assert s.strategy_id == sid
        assert s.symbol in universe
        assert isinstance(s.context, dict) and s.context, "context must carry meta-features"
        # context keys must be namespaced to the strategy family.
        prefix = {"volatility_breakout": "volbreak_",
                  "cross_asset_momentum": "momentum_",
                  "mean_reversion_stat_arb": "meanrev_",
                  "cross_sectional_rs": "xsrs_",
                  "donchian_breakout": "donch_",
                  "dip_buyer": "dip_",
                  "bb_rsi_reversion": "bbrsi_",
                  "squeeze_breakout": "sqz_",
                  "session_seasonality": "seas_",
                  "intraday_tsm": "itsm_",
                  "funding_carry": "fund_"}[sid]
        assert all(k.startswith(prefix) for k in s.context), f"{sid} context not namespaced"


@pytest.mark.parametrize("sid", [
    "volatility_breakout", "cross_asset_momentum", "mean_reversion_stat_arb",
    "cross_sectional_rs", "donchian_breakout", "dip_buyer",
    "bb_rsi_reversion", "squeeze_breakout", "session_seasonality", "intraday_tsm",
    "funding_carry",
])
def test_no_lookahead_by_truncation(universe, sid):
    """Regenerate on data truncated at a signal's own bar; the signal must survive.

    This is the leakage guard for primary strategies. If any indicator used a
    forward-looking window, cutting the series at bar i would change or remove the
    signal at bar i.
    """
    strat = _mk(sid)
    signals = strat.generate_signals(universe)
    # Probe several signals from the middle of the series (past all warm-ups).
    mid = len(signals) // 2
    probes = signals[mid: mid + 5] or signals[:5]
    assert probes

    for target in probes:
        truncated = {
            sym: df[df["ts"] <= target.ts].copy()
            for sym, df in universe.items()
        }
        regen = strat.generate_signals(truncated)
        match = [s for s in regen
                 if s.symbol == target.symbol and s.ts == target.ts and s.side == target.side]
        assert match, (
            f"{sid}: signal at ts={target.ts} {target.symbol} side={target.side} "
            "disappeared after truncation -> LOOKAHEAD LEAK"
        )
        # And the surviving signal's context must be identical (no future info leaked in).
        assert match[0].context == target.context, f"{sid}: context changed under truncation"


def test_signal_event_roundtrip():
    ev = SignalEvent("s", "BTC/USDT", "1h", 1_600_000_000_000, 1, 0.5, {"volbreak_x": 1.0})
    row = ev.to_row()
    assert row[0] == "s" and row[3] == 1_600_000_000_000 and row[4] == 1
    import json
    assert json.loads(row[6]) == {"volbreak_x": 1.0}


def test_registry_builds_only_enabled():
    ids = {s.strategy_id for s in build_enabled_strategies()}
    # Deployed roster (clears the 0.30% cost hurdle net of fees).
    assert {"cross_asset_momentum", "cross_sectional_rs", "donchian_breakout"} <= ids
    # Disabled: cost-losers, incl. the 2026-08 research candidates (backtested
    # negative net of cost; code+configs kept for future retune -- see
    # docs/STRATEGY_RESEARCH.md).
    for sid in ("mean_reversion_stat_arb", "volatility_breakout", "bb_rsi_reversion",
                "squeeze_breakout", "session_seasonality", "intraday_tsm", "funding_carry"):
        assert sid not in ids
