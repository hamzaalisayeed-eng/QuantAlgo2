"""Phase 2 naive backtest: raw (pre-meta-labeling) signal frequency + P&L.

For every enabled strategy this:
  1. Generates signals over the stored OHLCV (persisting them to the DB so Phase 3
     can label/feature them).
  2. Runs a deliberately simple "take EVERY signal" backtest -- enter at the next
     bar's open, exit after the strategy's max_holding_bars at that bar's open.
     Return = side * (exit/entry - 1). No costs, no sizing, no meta-labeling.

This is the baseline the meta-model must beat. It is NOT a realistic P&L -- it
exists to sanity-check that each strategy fires a sensible number of signals with
a non-degenerate edge before we layer meta-labeling on top (brief §11.2).

Usage:
    python scripts/backtest.py                 # all enabled strategies
    python scripts/backtest.py --strategy volatility_breakout
    python scripts/backtest.py --no-store       # don't write signals to the DB
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from common import config  # noqa: E402
from data.storage.db import Database  # noqa: E402
from strategies.base_strategy import SignalEvent  # noqa: E402
from strategies.registry import build_enabled_strategies, build_strategy  # noqa: E402


def _holding_bars(strategy) -> int:
    mm = config.load_meta_model_config().get("labeling", {})
    return int(strategy.labeling.get("max_holding_bars", mm.get("max_holding_bars", 24)))


def naive_pnl(signals: list[SignalEvent], data: dict[str, pd.DataFrame], holding: int) -> pd.DataFrame:
    """Return a per-trade DataFrame: entry next-bar-open, exit +holding bars."""
    # Per-symbol ts -> positional index for O(1) entry lookup.
    pos_lookup = {sym: {int(t): i for i, t in enumerate(df["ts"].to_numpy())}
                  for sym, df in data.items()}
    rows = []
    for s in signals:
        df = data.get(s.symbol)
        if df is None:
            continue
        pos = pos_lookup[s.symbol].get(int(s.ts))
        if pos is None:
            continue
        entry_pos = pos + 1
        exit_pos = pos + 1 + holding
        if exit_pos >= len(df):
            continue  # not enough forward data to resolve the trade
        entry = float(df["open"].iloc[entry_pos])
        exit_ = float(df["open"].iloc[exit_pos])
        if entry <= 0:
            continue
        ret = s.side * (exit_ / entry - 1.0)
        rows.append({"symbol": s.symbol, "side": s.side, "ts": s.ts, "ret": ret})
    return pd.DataFrame(rows)


def summarize(name: str, n_signals: int, trades: pd.DataFrame, bars_per_year: float) -> None:
    print(f"\n=== {name} ===")
    print(f"  signals emitted        : {n_signals}")
    if trades.empty:
        print("  (no resolvable trades -- not enough forward data or no signals)")
        return
    ret = trades["ret"]
    wins = (ret > 0).sum()
    n = len(ret)
    win_rate = wins / n
    avg = ret.mean()
    total = ret.sum()
    # Naive Sharpe of per-trade returns, annualized by average trade frequency.
    sharpe = (avg / ret.std(ddof=1) * np.sqrt(bars_per_year)) if ret.std(ddof=1) > 0 else float("nan")
    n_long = int((trades["side"] == 1).sum())
    n_short = int((trades["side"] == -1).sum())
    print(f"  resolvable trades      : {n}  (long {n_long} / short {n_short})")
    print(f"  win rate               : {win_rate:6.2%}")
    print(f"  avg return / trade     : {avg:+.4%}")
    print(f"  total naive return     : {total:+.2%}   (sum of per-trade returns)")
    print(f"  ann. Sharpe (naive)    : {sharpe:6.2f}")
    # Per-symbol breakdown.
    by_sym = trades.groupby("symbol")["ret"].agg(["count", "mean", "sum"])
    print("  by symbol:")
    for sym, r in by_sym.iterrows():
        print(f"    {sym:<10} n={int(r['count']):>5}  avg={r['mean']:+.4%}  total={r['sum']:+.2%}")


def main() -> None:
    ap = argparse.ArgumentParser(description="Naive per-strategy backtest (pre meta-labeling)")
    ap.add_argument("--strategy", help="Run a single strategy id (default: all enabled)")
    ap.add_argument("--no-store", action="store_true", help="Do not persist signals to the DB")
    args = ap.parse_args()

    sys_cfg = config.load_system_config()
    dcfg = sys_cfg["data"]
    timeframe = dcfg["timeframe"]
    tf_hours = {"1m": 1 / 60, "5m": 5 / 60, "15m": 0.25, "30m": 0.5, "1h": 1, "4h": 4, "1d": 24}[timeframe]
    bars_per_year = 24 * 365 / tf_hours

    strategies = [build_strategy(args.strategy)] if args.strategy else build_enabled_strategies()

    with Database() as db:
        # Load the whole universe once; strategies pick their own subset.
        exchange = dcfg["exchange"]
        universe_symbols = [f"{b}/{dcfg['quote']}" for b in dcfg["universe"]]
        # with_funding merges a causal funding_rate column (used by funding_carry;
        # ignored by every other strategy).
        data = db.load_ohlcv_map(universe_symbols, timeframe, exchange=exchange, with_funding=True)
        if not data:
            print("No OHLCV in the store. Run: python scripts/backfill.py")
            return
        print(f"Loaded {len(data)} symbols @ {timeframe}: " +
              ", ".join(f"{s}({len(df)})" for s, df in data.items()))

        for strat in strategies:
            signals = strat.generate_signals(data)
            if not args.no_store and signals:
                written = db.insert_signals([s.to_row() for s in signals])
                store_note = f"  [{written} new stored]"
            else:
                store_note = ""
            holding = _holding_bars(strat)
            trades = naive_pnl(signals, data, holding)
            summarize(strat.strategy_id + store_note, len(signals), trades, bars_per_year)


if __name__ == "__main__":
    main()
