"""Risk-parity portfolio combiner: causal weights + diversification effect."""
from __future__ import annotations

import numpy as np
import pandas as pd

from backtesting.portfolio import combine, risk_parity_weights, sharpe_weights


def _rets(n=400, seed=0):
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2022-01-01", periods=n, freq="1D", tz="UTC")
    # Two uncorrelated streams, one 3x more volatile than the other.
    a = pd.Series(rng.normal(0.001, 0.01, n), index=idx)
    b = pd.Series(rng.normal(0.001, 0.03, n), index=idx)
    return pd.DataFrame({"calm": a, "wild": b})


def test_weights_are_causal():
    """A weight at day i must not depend on returns at/after day i: truncating the
    future leaves earlier weights unchanged."""
    rets = _rets()
    w_full = risk_parity_weights(rets, lookback=60, rebalance=20)
    cut = 250
    w_trunc = risk_parity_weights(rets.iloc[:cut], lookback=60, rebalance=20)
    pd.testing.assert_frame_equal(w_full.iloc[:cut], w_trunc, check_dtype=False)


def test_risk_parity_downweights_the_volatile_stream():
    rets = _rets()
    w = risk_parity_weights(rets, lookback=60, rebalance=20)
    late = w.iloc[-1]
    assert late["calm"] > late["wild"], "risk parity should favor the calmer stream"
    assert abs(late.sum() - 1.0) < 1e-9


def test_combined_vol_below_the_wild_stream():
    rets = _rets()
    w = risk_parity_weights(rets, lookback=60, rebalance=20)
    port = combine(rets, w)
    # Diversified + risk-balanced portfolio must be calmer than the wild leg.
    assert port.std() < rets["wild"].std()


def test_weights_sum_to_one_each_day():
    rets = _rets()
    w = risk_parity_weights(rets, lookback=60, rebalance=20)
    sums = w.sum(axis=1)
    assert np.allclose(sums.to_numpy(), 1.0)


# -- sharpe-shrink combiner --------------------------------------------------
def _rets_calm_dud(n=400, seed=3):
    """A calm-but-unprofitable stream (~0 mean, tiny vol) vs a profitable one.
    Inverse-vol over-weights the calm dud; sharpe-shrink should not."""
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2022-01-01", periods=n, freq="1D", tz="UTC")
    dud = pd.Series(rng.normal(0.0, 0.004, n), index=idx)         # calm, no edge
    earner = pd.Series(rng.normal(0.0015, 0.02, n), index=idx)    # real positive edge
    return pd.DataFrame({"dud": dud, "earner": earner})


def test_sharpe_weights_are_causal():
    rets = _rets_calm_dud()
    w_full = sharpe_weights(rets, lookback=60, rebalance=20)
    cut = 250
    w_trunc = sharpe_weights(rets.iloc[:cut], lookback=60, rebalance=20)
    pd.testing.assert_frame_equal(w_full.iloc[:cut], w_trunc, check_dtype=False)


def test_sharpe_weights_sum_to_one():
    w = sharpe_weights(_rets_calm_dud(), lookback=60, rebalance=20)
    assert np.allclose(w.sum(axis=1).to_numpy(), 1.0)


def test_sharpe_shrink_downweights_calm_dud_vs_inverse_vol():
    """The whole point: on a calm-but-unprofitable stream, sharpe-shrink must give
    it LESS weight than pure inverse-vol would (which over-weights it for low vol)."""
    rets = _rets_calm_dud()
    iv = risk_parity_weights(rets, lookback=60, rebalance=20).iloc[-1]
    ss = sharpe_weights(rets, blend=0.5, lookback=60, rebalance=20).iloc[-1]
    assert iv["dud"] > 0.5, "inverse-vol should over-weight the calm dud (setup check)"
    assert ss["dud"] < iv["dud"], "sharpe-shrink must pull weight off the unprofitable dud"
