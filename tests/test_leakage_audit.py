"""Phase 8 leakage audit: prove the truncation methodology has power.

The rest of the suite asserts our REAL features/signals are invariant under
truncation (i.e. leak-free). Those tests are only meaningful if the truncation
method can actually DETECT leakage. Here we:
  * positive control -- a deliberately future-looking feature MUST change under
    truncation (audit catches it), and
  * negative control -- a genuinely causal feature MUST NOT change,
so a passing truncation test elsewhere is trustworthy evidence, not a tautology.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from meta_labeling.feature_builder import FeatureBuilder

HOUR_MS = 3_600_000


def _ohlcv(n=600, seed=7):
    rng = np.random.default_rng(seed)
    close = 100 + np.cumsum(rng.normal(0, 0.5, n))
    ts = 1_600_000_000_000 + np.arange(n) * HOUR_MS
    open_ = np.concatenate([[close[0]], close[:-1]])
    return pd.DataFrame(
        {"ts": ts, "open": open_, "high": np.maximum(open_, close) + 0.5,
         "low": np.minimum(open_, close) - 0.5, "close": close, "volume": np.ones(n)},
        index=pd.to_datetime(ts, unit="ms", utc=True))


def test_audit_detects_a_future_looking_feature():
    """POSITIVE CONTROL: a leaky feature changes when the future is removed."""
    df = _ohlcv()
    pos = 300
    ts = int(df["ts"].iloc[pos])

    # Leaky: next-bar return (peeks one bar into the future).
    leaky_full = np.log(df["close"].shift(-1) / df["close"]).iloc[pos]
    df_tr = df[df["ts"] <= ts]
    leaky_trunc = np.log(df_tr["close"].shift(-1) / df_tr["close"]).iloc[-1]

    changed = not ((np.isnan(leaky_full) and np.isnan(leaky_trunc))
                   or np.isclose(leaky_full, leaky_trunc, equal_nan=True))
    assert changed, "truncation FAILED to flag a known-leaky feature -> audit has no power"


def test_causal_feature_is_invariant_under_truncation():
    """NEGATIVE CONTROL: a backward-only feature is identical after truncation."""
    df = _ohlcv()
    pos = 300
    ts = int(df["ts"].iloc[pos])
    causal_full = df["close"].rolling(24).mean().iloc[pos]
    causal_trunc = df[df["ts"] <= ts]["close"].rolling(24).mean().iloc[-1]
    assert np.isclose(causal_full, causal_trunc)


def test_all_global_features_invariant_across_many_signals():
    """The real FeatureBuilder global panel must be truncation-invariant at every
    probed bar (broad sweep, not just one point)."""
    df = _ohlcv(n=800)
    fb = FeatureBuilder()
    probes = [200, 300, 450, 600, 700]
    signals = pd.DataFrame([
        {"id": i + 1, "strategy_id": "s", "symbol": "X/USDT", "ts": int(df["ts"].iloc[p]),
         "side": 1, "strength": 1.0, "context": "{}"} for i, p in enumerate(probes)])
    labels = pd.DataFrame([
        {"signal_id": i + 1, "label": i % 2, "label_end_ts": int(df["ts"].iloc[p + 3])}
        for i, p in enumerate(probes)])
    full = fb.build(signals, {"X/USDT": df}, labels)

    gcols = [c for c in full.columns if c.startswith(("vol_", "regime_", "session_"))]
    for i, p in enumerate(probes):
        sid = i + 1
        ts = int(df["ts"].iloc[p])
        one = fb.build(signals[signals["id"] == sid], {"X/USDT": df[df["ts"] <= ts]},
                       labels[labels["signal_id"] == sid])
        for c in gcols:
            a, b = full.loc[sid, c], one.loc[sid, c]
            assert (pd.isna(a) and pd.isna(b)) or np.isclose(a, b), f"{c} leaked at bar {p}"
