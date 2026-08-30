"""Performance metrics computed from an equity curve / return series.

All annualization uses 365 days because crypto trades continuously (no market
close), unlike the 252-day convention for equities.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

ANN_DAYS = 365.0


def total_return(equity: pd.Series) -> float:
    if len(equity) < 2 or equity.iloc[0] == 0:
        return 0.0
    return float(equity.iloc[-1] / equity.iloc[0] - 1.0)


def cagr(equity: pd.Series) -> float:
    if len(equity) < 2 or equity.iloc[0] <= 0:
        return 0.0
    days = max((equity.index[-1] - equity.index[0]).days, 1)
    return float((equity.iloc[-1] / equity.iloc[0]) ** (ANN_DAYS / days) - 1.0)


def sharpe(daily_returns: pd.Series) -> float:
    r = daily_returns.dropna()
    sd = r.std(ddof=1)
    if len(r) < 2 or sd == 0 or not np.isfinite(sd):
        return 0.0
    return float(r.mean() / sd * np.sqrt(ANN_DAYS))


def sortino(daily_returns: pd.Series) -> float:
    r = daily_returns.dropna()
    downside = r[r < 0]
    dd = downside.std(ddof=1)
    if len(r) < 2 or dd == 0 or not np.isfinite(dd):
        return 0.0
    return float(r.mean() / dd * np.sqrt(ANN_DAYS))


def max_drawdown(equity: pd.Series) -> float:
    """Most negative peak-to-trough drawdown (e.g. -0.25 = -25%)."""
    if len(equity) < 2:
        return 0.0
    peak = equity.cummax()
    dd = equity / peak - 1.0
    return float(dd.min())


def summarize(equity: pd.Series, trade_returns: np.ndarray) -> dict:
    """Bundle the headline metrics for one backtest run."""
    daily = equity.resample("1D").last().ffill()
    daily_ret = daily.pct_change()
    n = len(trade_returns)
    wins = int((trade_returns > 0).sum()) if n else 0
    return {
        "n_trades": n,
        "total_return": total_return(equity),
        "cagr": cagr(equity),
        "sharpe": sharpe(daily_ret),
        "sortino": sortino(daily_ret),
        "max_drawdown": max_drawdown(equity),
        "win_rate": (wins / n) if n else 0.0,
        "avg_return": float(np.mean(trade_returns)) if n else 0.0,
    }
