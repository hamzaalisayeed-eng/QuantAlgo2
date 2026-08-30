"""Strategy-level portfolio combination (risk parity).

The per-symbol backtest engine combines trades *within* a strategy. This module
combines the *strategies* into one portfolio. The three enabled strategies are
nearly uncorrelated (avg pairwise ~+0.04), so risk-balancing across them is the
real Sharpe lever (see scripts/sizing_compare.py).

CAUSALITY MATTERS: weights are computed from a TRAILING volatility window and
rebalanced on a schedule, then applied to the FOLLOWING period's returns
(``.shift(1)``). No weight ever uses same-day or future data -- so this is what
could actually be run live, not a hindsight-optimal blend.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from backtesting import metrics
from backtesting.engine import run_backtest
from common import config
from data.storage.db import Database


def strategy_daily_returns(
    db: Database, strategies, starting_equity: float, cost: float, long_only: bool = False
) -> pd.DataFrame:
    """Per-strategy operating daily returns (meta where use_meta, else take-all)."""
    streams = {}
    for strat in strategies:
        frame = db.load_backtest_frame(strat.strategy_id)
        if frame.empty:
            continue
        if not bool(strat.config.get("use_meta", True)):
            frame = frame.copy()
            frame["decision"] = 1
        res = run_backtest(frame, starting_equity=starting_equity, use_meta=True,
                           cost_roundtrip=cost, long_only=long_only)
        daily = res.equity.resample("1D").last().ffill()
        streams[strat.strategy_id] = daily.pct_change()
    return pd.DataFrame(streams)


def risk_parity_weights(
    rets: pd.DataFrame, lookback: int = 90, rebalance: int = 21, min_periods: int = 30
) -> pd.DataFrame:
    """Causal inverse-volatility weights, rebalanced every ``rebalance`` days from
    a trailing ``lookback``-day window. Equal-weight until enough history."""
    cols = rets.columns
    n = len(rets)
    eq = pd.Series(1.0 / len(cols), index=cols)
    weights = pd.DataFrame(index=rets.index, columns=cols, dtype=float)
    current = eq.copy()
    for i in range(n):
        if i >= min_periods and i % rebalance == 0:
            window = rets.iloc[max(0, i - lookback):i]      # strictly past
            vol = window.std()
            inv = 1.0 / vol.replace(0.0, np.nan)
            w = inv / inv.sum()
            current = w.fillna(eq)
        weights.iloc[i] = current.values
    return weights


def sharpe_weights(
    rets: pd.DataFrame, blend: float = 0.5,
    lookback: int = 90, rebalance: int = 21, min_periods: int = 30,
) -> pd.DataFrame:
    """Causal return-AWARE weights: a shrinkage blend of positive-trailing-Sharpe
    and inverse-volatility.

    Pure inverse-vol over-weights a calm-but-unprofitable stream (it only sees
    vol, not return) -- that's what buried the portfolio under a low-vol
    near-zero-Sharpe strategy. Pure Sharpe-weighting is the opposite failure: it
    winner-takes-all onto the recent best (return estimates are noisy) and kills
    diversification. The shrink blend keeps inverse-vol's stability while letting
    trailing Sharpe pull weight AWAY from a stream that isn't earning:

        w ~ blend * softmax_pos(sharpe) + (1 - blend) * inverse_vol

    ``blend`` in [0, 1]: 0 == classic risk parity, 1 == pure positive-Sharpe.
    Same causal discipline as :func:`risk_parity_weights` (trailing window,
    scheduled rebalance, applied via ``combine``'s ``shift(1)``)."""
    cols = rets.columns
    n = len(rets)
    eq = pd.Series(1.0 / len(cols), index=cols)
    weights = pd.DataFrame(index=rets.index, columns=cols, dtype=float)
    current = eq.copy()
    for i in range(n):
        if i >= min_periods and i % rebalance == 0:
            window = rets.iloc[max(0, i - lookback):i]      # strictly past
            vol = window.std().replace(0.0, np.nan)
            invvol = 1.0 / vol
            iv = invvol / invvol.sum()
            s = (window.mean() / vol).clip(lower=0.0)       # positive Sharpe only
            s = s / s.sum() if s.sum() > 0 else eq.copy()
            raw = (blend * s + (1.0 - blend) * iv).fillna(0.0)
            if raw.sum() <= 0:                              # all-losing window
                raw = invvol.fillna(0.0)                    # fall back to de-risking
            current = (raw / raw.sum()).fillna(eq)
        weights.iloc[i] = current.values
    return weights


def compute_weights(
    rets: pd.DataFrame, method: str = "inverse_vol", blend: float = 0.5,
    lookback: int = 90, rebalance: int = 21,
) -> pd.DataFrame:
    """Dispatch to the configured strategy-weighting scheme.

    ``inverse_vol`` = classic risk parity (best on the trend trio alone).
    ``sharpe_shrink`` = return-aware blend so a weak low-vol stream isn't
    over-weighted just for being calm (see :func:`sharpe_weights`)."""
    if method == "sharpe_shrink":
        return sharpe_weights(rets, blend=blend, lookback=lookback, rebalance=rebalance)
    return risk_parity_weights(rets, lookback=lookback, rebalance=rebalance)


def combine(rets: pd.DataFrame, weights: pd.DataFrame) -> pd.Series:
    """Portfolio daily returns = prior-day weights applied to today's returns."""
    aligned = rets.fillna(0.0)
    return (aligned * weights.shift(1).fillna(1.0 / rets.shape[1])).sum(axis=1)


def risk_parity_portfolio(
    db: Database, strategies, starting_equity: float, cost: float,
    lookback: int | None = None, rebalance: int | None = None, long_only: bool = False,
    method: str | None = None, blend: float | None = None,
) -> dict:
    """End-to-end: per-strategy returns -> causal deployable blend -> metrics.

    The combiner (inverse-vol risk parity vs. return-aware sharpe-shrink) and its
    params come from ``system.yaml`` ``portfolio`` unless overridden here. Returns
    a dict with ``equity`` (pd.Series), ``metrics``, the latest ``weights`` (what
    you'd deploy right now), and the ``method`` used."""
    pcfg = config.portfolio_combiner()
    method = method or pcfg["combiner"]
    blend = pcfg["blend"] if blend is None else blend
    lookback = lookback or pcfg["lookback"]
    rebalance = rebalance or pcfg["rebalance"]

    rets = strategy_daily_returns(db, strategies, starting_equity, cost, long_only=long_only)
    if rets.empty:
        return {"has_data": False}
    weights = compute_weights(rets, method=method, blend=blend,
                              lookback=lookback, rebalance=rebalance)
    port_ret = combine(rets, weights)
    equity = (1.0 + port_ret).cumprod() * starting_equity
    m = {
        "total_return": metrics.total_return(equity),
        "cagr": metrics.cagr(equity),
        "sharpe": metrics.sharpe(port_ret),
        "sortino": metrics.sortino(port_ret),
        "max_drawdown": metrics.max_drawdown(equity),
        "n_days": int(len(equity)),
    }
    latest = weights.iloc[-1].to_dict()
    return {"has_data": True, "equity": equity, "metrics": m, "method": method,
            "weights": {k: float(v) for k, v in latest.items()}}
