"""Shared technical indicators + the CUSUM event filter.

LOOKAHEAD SAFETY (brief §3.2, golden rule): every function here is causal. The
value at bar ``t`` uses only bars ``<= t``. We rely on pandas ``rolling`` / ``ewm``
(which look *backward*) and never ``shift(-k)`` / ``center=True``. A strategy that
composes these and reads the value at the signal bar is therefore leak-free; the
test suite proves this by truncation (``tests/test_strategies.py``).
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def true_range(df: pd.DataFrame) -> pd.Series:
    """Wilder true range. Uses the previous close, so row 0 is NaN."""
    prev_close = df["close"].shift(1)
    tr = pd.concat(
        [
            df["high"] - df["low"],
            (df["high"] - prev_close).abs(),
            (df["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return tr


def atr(df: pd.DataFrame, window: int = 14) -> pd.Series:
    """Average true range via Wilder smoothing (EWM alpha=1/window)."""
    return true_range(df).ewm(alpha=1.0 / window, adjust=False, min_periods=window).mean()


def rsi(close: pd.Series, window: int = 14) -> pd.Series:
    """Wilder RSI in [0, 100]."""
    delta = close.diff()
    gain = delta.clip(lower=0.0)
    loss = -delta.clip(upper=0.0)
    avg_gain = gain.ewm(alpha=1.0 / window, adjust=False, min_periods=window).mean()
    avg_loss = loss.ewm(alpha=1.0 / window, adjust=False, min_periods=window).mean()
    rs = avg_gain / avg_loss.replace(0.0, np.nan)
    out = 100.0 - (100.0 / (1.0 + rs))
    # avg_loss == 0 => no losses => RSI 100 (not NaN).
    out = out.where(avg_loss != 0.0, 100.0)
    return out


def bollinger(close: pd.Series, window: int = 20, num_std: float = 2.0):
    """Return (mid, upper, lower, width) bands. width = (upper-lower)/mid."""
    mid = close.rolling(window, min_periods=window).mean()
    std = close.rolling(window, min_periods=window).std(ddof=0)
    upper = mid + num_std * std
    lower = mid - num_std * std
    width = (upper - lower) / mid
    return mid, upper, lower, width


def log_returns(close: pd.Series) -> pd.Series:
    return np.log(close / close.shift(1))


def ewma_vol(returns: pd.Series, window: int = 50) -> pd.Series:
    """EWMA volatility = sqrt of EWMA of squared returns."""
    return np.sqrt(returns.pow(2).ewm(span=window, adjust=False, min_periods=window).mean())


def rolling_zscore(series: pd.Series, window: int) -> pd.Series:
    mean = series.rolling(window, min_periods=window).mean()
    std = series.rolling(window, min_periods=window).std(ddof=0)
    return (series - mean) / std.replace(0.0, np.nan)


def rolling_percentile(series: pd.Series, window: int) -> pd.Series:
    """Percentile rank (0..1) of the current value within its trailing window."""
    return series.rolling(window, min_periods=window).apply(
        lambda w: (w <= w[-1]).mean(), raw=True
    )


def adx(df: pd.DataFrame, window: int = 14) -> pd.Series:
    """Average Directional Index — trend strength (regime proxy). Causal."""
    up = df["high"].diff()
    down = -df["low"].diff()
    plus_dm = np.where((up > down) & (up > 0), up, 0.0)
    minus_dm = np.where((down > up) & (down > 0), down, 0.0)
    tr = true_range(df)
    atr_ = tr.ewm(alpha=1.0 / window, adjust=False, min_periods=window).mean()
    plus_di = 100.0 * pd.Series(plus_dm, index=df.index).ewm(
        alpha=1.0 / window, adjust=False, min_periods=window).mean() / atr_
    minus_di = 100.0 * pd.Series(minus_dm, index=df.index).ewm(
        alpha=1.0 / window, adjust=False, min_periods=window).mean() / atr_
    dx = 100.0 * (plus_di - minus_di).abs() / (plus_di + minus_di).replace(0.0, np.nan)
    return dx.ewm(alpha=1.0 / window, adjust=False, min_periods=window).mean()


def cusum_events(close: pd.Series, threshold: pd.Series) -> pd.DataFrame:
    """Symmetric CUSUM filter on log returns with a per-bar dynamic threshold.

    López de Prado's event sampler: accumulate positive/negative runs of the
    change series and fire an event whenever a run exceeds the (vol-scaled)
    threshold, then reset that side. This samples MORE events in volatile regimes
    and fewer in quiet ones -- the whole point of §2.1.

    Returns a frame aligned to ``close.index`` with columns:
      * ``event``     bool  -- an event fired on this bar
      * ``side``      int   -- +1 upside excursion, -1 downside, 0 no event
      * ``excursion`` float -- |accumulated run| that triggered the event
      * ``threshold`` float -- the threshold in force on that bar
      * ``ratio``     float -- excursion / threshold (how strong the trigger was)

    Purely causal: bar t depends only on returns and thresholds up to t.
    """
    ret = log_returns(close)
    idx = close.index
    n = len(idx)
    event = np.zeros(n, dtype=bool)
    side = np.zeros(n, dtype=int)
    excursion = np.full(n, np.nan)
    ratio = np.full(n, np.nan)

    s_pos = 0.0
    s_neg = 0.0
    r = ret.to_numpy()
    thr = threshold.to_numpy()
    for i in range(n):
        ri = r[i]
        ti = thr[i]
        if not np.isfinite(ri) or not np.isfinite(ti) or ti <= 0:
            # warm-up (NaN returns/threshold): keep accumulators at 0.
            s_pos = 0.0
            s_neg = 0.0
            continue
        s_pos = max(0.0, s_pos + ri)
        s_neg = min(0.0, s_neg + ri)
        if s_pos > ti:
            event[i] = True
            side[i] = 1
            excursion[i] = s_pos
            ratio[i] = s_pos / ti
            s_pos = 0.0
        elif s_neg < -ti:
            event[i] = True
            side[i] = -1
            excursion[i] = -s_neg
            ratio[i] = (-s_neg) / ti
            s_neg = 0.0

    return pd.DataFrame(
        {"event": event, "side": side, "excursion": excursion,
         "threshold": thr, "ratio": ratio},
        index=idx,
    )
