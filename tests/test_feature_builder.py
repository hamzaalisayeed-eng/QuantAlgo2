"""Feature builder: lookahead safety (truncation) + causal trailing hit-rate."""
from __future__ import annotations

import numpy as np
import pandas as pd

from meta_labeling.feature_builder import FeatureBuilder

HOUR_MS = 3_600_000


def _ohlcv(n=600, seed=3):
    rng = np.random.default_rng(seed)
    close = 100 + np.cumsum(rng.normal(0, 0.5, n))
    close = np.maximum(close, 1.0)
    open_ = np.concatenate([[close[0]], close[:-1]])
    ts = 1_600_000_000_000 + np.arange(n) * HOUR_MS
    df = pd.DataFrame(
        {"ts": ts, "open": open_, "high": np.maximum(open_, close) + 0.5,
         "low": np.minimum(open_, close) - 0.5, "close": close, "volume": rng.uniform(1, 2, n)},
        index=pd.to_datetime(ts, unit="ms", utc=True),
    )
    return df


def _signals_and_labels(df, positions):
    """Make signals at given bar positions with simple resolved labels."""
    ts = df["ts"].to_numpy()
    sig_rows, lab_rows = [], []
    for k, pos in enumerate(positions):
        sid = k + 1
        sig_rows.append({"id": sid, "strategy_id": "s", "symbol": "X/USDT",
                         "ts": int(ts[pos]), "side": 1, "strength": 1.0,
                         "context": '{"volbreak_x": 1.5}'})
        # label window closes 3 bars after the signal.
        lab_rows.append({"signal_id": sid, "label": k % 2,
                         "label_end_ts": int(ts[pos + 3])})
    return pd.DataFrame(sig_rows), pd.DataFrame(lab_rows)


def test_global_features_are_lookahead_safe_under_truncation():
    df = _ohlcv()
    positions = [200, 300, 400]
    signals, labels = _signals_and_labels(df, positions)
    fb = FeatureBuilder()
    full = fb.build(signals, {"X/USDT": df}, labels)

    # Rebuild for the middle signal on data truncated at its own bar.
    target_sid = 2
    target_ts = int(signals.loc[signals["id"] == target_sid, "ts"].iloc[0])
    df_trunc = df[df["ts"] <= target_ts].copy()
    sig_one = signals[signals["id"] == target_sid]
    lab_one = labels[labels["signal_id"] == target_sid]
    # label_end is in the future of target_ts; hit-rate uses only PRIOR outcomes,
    # so pass all labels but truncated ohlcv. Global features must be identical.
    trunc = fb.build(sig_one, {"X/USDT": df_trunc}, lab_one)

    global_cols = [c for c in full.columns if c.startswith(("vol_", "regime_", "session_"))]
    for c in global_cols:
        a = full.loc[target_sid, c]
        b = trunc.loc[target_sid, c]
        assert (pd.isna(a) and pd.isna(b)) or np.isclose(a, b), (
            f"feature {c} changed under truncation -> LOOKAHEAD LEAK ({a} vs {b})"
        )


def test_trailing_hitrate_is_causal():
    df = _ohlcv()
    # Signals spaced far apart so earlier labels resolve before later signals.
    positions = [100, 200, 300, 400, 500]
    signals, labels = _signals_and_labels(df, positions)
    fb = FeatureBuilder()

    full = fb.build(signals, {"X/USDT": df}, labels)
    # The FIRST signal has no prior resolved outcomes -> hit-rate is NaN.
    assert pd.isna(full.loc[1, "strat_hitrate"])

    # Removing signals AFTER the 3rd must not change the 3rd's hit-rate
    # (it only depends on prior, already-closed outcomes).
    prior = signals[signals["id"] <= 3]
    prior_labels = labels[labels["signal_id"] <= 3]
    partial = fb.build(prior, {"X/USDT": df}, prior_labels)
    a, b = full.loc[3, "strat_hitrate"], partial.loc[3, "strat_hitrate"]
    assert (pd.isna(a) and pd.isna(b)) or np.isclose(a, b)


def test_strategy_context_is_unpacked_and_namespaced():
    df = _ohlcv()
    signals, labels = _signals_and_labels(df, [250])
    X = FeatureBuilder().build(signals, {"X/USDT": df}, labels)
    assert "volbreak_x" in X.columns
    assert X.loc[1, "volbreak_x"] == 1.5
    assert "sig_side" in X.columns and "sig_strength" in X.columns
