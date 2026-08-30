"""Portfolio backtest engine (Phase 4).

Turns per-signal triple-barrier outcomes into a realistic equity curve so that
"take every signal" (RAW) and "take only meta-approved signals" (META) can be
compared apples-to-apples.

Model / assumptions (deliberately simple, documented so results aren't over-read):
* **One position per symbol at a time.** Signals arriving while a position is
  open on that symbol are skipped -- you can't re-enter what you already hold.
  This is what makes overlapping high-frequency signals into a sane equity curve
  (the Phase 2 naive backtest just summed overlapping returns -- not investable).
* **Equal-weight symbol sleeves.** Each symbol gets 1/N of capital and compounds
  its own non-overlapping trades; portfolio equity = mean of sleeve equities.
* Each trade uses the triple-barrier ``realized_ret`` already computed in
  labeling (entry next-bar-open, exit at the barrier). No costs/slippage yet.
* RAW and META run on the SAME signal universe (only OOS-scored, resolvable
  signals) so the only difference is the meta filter.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from backtesting import metrics


@dataclass
class BacktestResult:
    equity: pd.Series            # portfolio equity indexed by datetime (daily)
    trades: pd.DataFrame         # taken trades (symbol, entry_ts, exit_ts, ret)
    metrics: dict
    n_universe: int              # signals available before non-overlap/meta filter


def add_entry_vol(frame: pd.DataFrame, ohlcv_map: dict[str, pd.DataFrame],
                  atr_window: int = 14) -> pd.DataFrame:
    """Attach ``entry_vol`` = ATR/price at each trade's entry bar (a normalized
    volatility proxy used for vol-targeted sizing)."""
    from strategies import indicators as ind
    out = frame.copy()
    vol_by_sym = {}
    for sym, df in ohlcv_map.items():
        atr_pct = (ind.atr(df, atr_window) / df["close"]).to_numpy()
        ts = df["ts"].to_numpy()
        vol_by_sym[sym] = {int(t): v for t, v in zip(ts, atr_pct)}
    out["entry_vol"] = [
        vol_by_sym.get(sym, {}).get(int(ts), np.nan)
        for sym, ts in zip(out["symbol"], out["entry_ts"])
    ]
    return out


def apply_vol_target(frame: pd.DataFrame, target: float | None = None,
                     w_min: float = 0.25, w_max: float = 3.0) -> pd.DataFrame:
    """Set a per-trade ``weight`` = clip(target / entry_vol, w_min, w_max).

    Inverse-volatility sizing: smaller positions when the asset is volatile,
    larger when calm, so each trade contributes more equal risk. ``target``
    defaults to the median entry_vol (so weights centre near 1.0). Requires
    ``entry_vol`` (see :func:`add_entry_vol`)."""
    out = frame.copy()
    ev = out["entry_vol"].to_numpy(dtype=float)
    med = target if target is not None else np.nanmedian(ev)
    with np.errstate(divide="ignore", invalid="ignore"):
        w = med / ev
    w = np.clip(np.where(np.isfinite(w), w, 1.0), w_min, w_max)
    out["weight"] = w
    return out


def _select_non_overlapping(df: pd.DataFrame) -> pd.DataFrame:
    """Greedy chronological selection: skip signals while a position is open."""
    df = df.sort_values("entry_ts")
    taken_idx = []
    busy_until = -np.inf
    for row in df.itertuples(index=True):
        if row.entry_ts >= busy_until:
            taken_idx.append(row.Index)
            busy_until = row.exit_ts
    return df.loc[taken_idx]


def run_backtest(
    signals: pd.DataFrame,
    starting_equity: float = 10_000.0,
    use_meta: bool = False,
    cost_roundtrip: float = 0.0,
    long_only: bool = False,
) -> BacktestResult:
    """Run RAW (``use_meta=False``) or META (``use_meta=True``) backtest.

    ``signals`` must have columns: ``symbol, entry_ts, exit_ts, realized_ret`` and
    (for meta) ``decision`` (1 take / 0 skip). All rows are the shared universe.
    ``cost_roundtrip`` (return fraction) is deducted from every taken trade so
    reported performance is net of fees + slippage. ``long_only`` drops short
    (``side == -1``) signals so numbers match a spot (no-short) account.
    """
    universe = signals
    if long_only and "side" in universe.columns:
        universe = universe[universe["side"] == 1]
    n_universe = len(universe)
    df = universe[universe["decision"] == 1] if use_meta else universe
    if not df.empty and cost_roundtrip:
        # Net each trade's return of round-trip cost (does not change which
        # barrier was hit -- only the P&L realized from it).
        df = df.assign(realized_ret=df["realized_ret"] - cost_roundtrip)
    if not df.empty and "weight" not in df.columns:
        df = df.assign(weight=1.0)   # flat sizing unless vol-target weights supplied
    if df.empty:
        idx = pd.to_datetime([signals["entry_ts"].min(), signals["exit_ts"].max()], unit="ms", utc=True)
        flat = pd.Series([starting_equity, starting_equity], index=idx)
        return BacktestResult(flat, df.iloc[0:0], metrics.summarize(flat, np.array([])), n_universe)

    symbols = sorted(df["symbol"].unique())
    span_start = pd.to_datetime(df["entry_ts"].min(), unit="ms", utc=True).normalize()
    span_end = pd.to_datetime(df["exit_ts"].max(), unit="ms", utc=True).normalize()
    daily_index = pd.date_range(span_start, span_end, freq="1D", tz="UTC")

    sleeves = []
    all_trades = []
    for sym in symbols:
        taken = _select_non_overlapping(df[df["symbol"] == sym])
        all_trades.append(taken)
        # Build a stepwise sleeve equity: multiply at each trade's EXIT time.
        sleeve = pd.Series(1.0, index=daily_index)
        eq = 1.0
        steps = {}
        for t in taken.sort_values("exit_ts").itertuples(index=False):
            # Vol-targeted sizing: weight scales the fraction of equity deployed.
            eq *= (1.0 + t.weight * t.realized_ret)
            exit_day = pd.to_datetime(t.exit_ts, unit="ms", utc=True).normalize()
            steps[exit_day] = eq
        if steps:
            step_series = pd.Series(steps).sort_index()
            sleeve = step_series.reindex(daily_index, method="ffill").fillna(1.0)
        sleeves.append(sleeve)

    # Equal-weight portfolio = mean of sleeve equities.
    portfolio = pd.concat(sleeves, axis=1).mean(axis=1) * starting_equity
    trades = pd.concat(all_trades) if all_trades else df.iloc[0:0]
    m = metrics.summarize(portfolio, trades["realized_ret"].to_numpy())
    return BacktestResult(portfolio, trades, m, n_universe)


def compare(signals: pd.DataFrame, starting_equity: float = 10_000.0,
            cost_roundtrip: float = 0.0, long_only: bool = False) -> dict:
    """Run RAW and META on the same universe; return both results + deltas."""
    raw = run_backtest(signals, starting_equity, use_meta=False,
                       cost_roundtrip=cost_roundtrip, long_only=long_only)
    meta = run_backtest(signals, starting_equity, use_meta=True,
                        cost_roundtrip=cost_roundtrip, long_only=long_only)
    return {"raw": raw, "meta": meta, "n_universe": raw.n_universe,
            "cost_roundtrip": cost_roundtrip}
