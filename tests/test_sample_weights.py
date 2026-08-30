"""Sample uniqueness weighting for overlapping labels."""
from __future__ import annotations

import numpy as np
import pandas as pd

from meta_labeling.sample_weights import average_uniqueness, sample_weights

HOUR_MS = 3_600_000


def _grid(n=100):
    ts = 1_600_000_000_000 + np.arange(n) * HOUR_MS
    df = pd.DataFrame({"ts": ts, "open": 1.0, "high": 1.0, "low": 1.0,
                       "close": 1.0, "volume": 1.0},
                      index=pd.to_datetime(ts, unit="ms", utc=True))
    return df, ts


def test_fully_overlapping_labels_have_half_uniqueness():
    df, ts = _grid()
    # Two identical windows [bar10, bar20] -> concurrency 2 -> uniqueness 0.5 each.
    labels = pd.DataFrame([
        {"signal_id": 1, "symbol": "X/USDT", "entry_ts": int(ts[10]), "exit_ts": int(ts[20])},
        {"signal_id": 2, "symbol": "X/USDT", "entry_ts": int(ts[10]), "exit_ts": int(ts[20])},
        {"signal_id": 3, "symbol": "X/USDT", "entry_ts": int(ts[50]), "exit_ts": int(ts[55])},
    ])
    uniq = average_uniqueness(labels, {"X/USDT": df})
    assert np.isclose(uniq.loc[1], 0.5)
    assert np.isclose(uniq.loc[2], 0.5)
    assert np.isclose(uniq.loc[3], 1.0)  # lone label -> fully unique


def test_partial_overlap_between_full_and_isolated():
    df, ts = _grid()
    # A spans [10,30]; B spans [20,25] (fully inside A). Over [20,25] concurrency=2.
    labels = pd.DataFrame([
        {"signal_id": 1, "symbol": "X/USDT", "entry_ts": int(ts[10]), "exit_ts": int(ts[30])},
        {"signal_id": 2, "symbol": "X/USDT", "entry_ts": int(ts[20]), "exit_ts": int(ts[25])},
    ])
    uniq = average_uniqueness(labels, {"X/USDT": df})
    # B is entirely double-booked -> 0.5. A is unique except the 6 shared bars.
    assert np.isclose(uniq.loc[2], 0.5)
    assert 0.5 < uniq.loc[1] < 1.0


def test_weights_normalized_to_mean_one():
    df, ts = _grid()
    labels = pd.DataFrame([
        {"signal_id": 1, "symbol": "X/USDT", "entry_ts": int(ts[10]), "exit_ts": int(ts[20]),
         "realized_ret": 0.02},
        {"signal_id": 2, "symbol": "X/USDT", "entry_ts": int(ts[10]), "exit_ts": int(ts[20]),
         "realized_ret": -0.01},
        {"signal_id": 3, "symbol": "X/USDT", "entry_ts": int(ts[50]), "exit_ts": int(ts[55]),
         "realized_ret": 0.03},
    ])
    w = sample_weights(labels, {"X/USDT": df})
    assert np.isclose(w.mean(), 1.0)
    assert (w > 0).all()
