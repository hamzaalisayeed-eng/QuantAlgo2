"""Walk-forward robustness + cross-strategy correlation (reality check).

Two honest diagnostics before trusting the headline numbers:

1. PER-YEAR STABILITY -- split each strategy's OOS trades by calendar year and
   report return/Sharpe/trade-count per year. An edge that only shows up in one
   or two (bull-market) years is regime luck, not a robust signal.

2. CROSS-STRATEGY CORRELATION -- correlate the strategies' monthly return streams
   (in their operating mode: meta where use_meta, else raw). Low correlation is
   what makes a diversified/risk-parity portfolio improve Sharpe; high correlation
   means combining them won't help much.

Uses the same barrier realized returns + costs as the backtest, so it agrees with
scripts/backtest_pipeline.py.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from common import config  # noqa: E402
from data.storage.db import Database  # noqa: E402
from strategies.registry import build_enabled_strategies  # noqa: E402

ANN = 365.0


def _trade_returns(frame: pd.DataFrame, use_meta: bool, cost: float) -> pd.DataFrame:
    """Per-trade net returns in operating mode, indexed by exit time."""
    df = frame if not use_meta else frame[frame["decision"] == 1]
    df = df.copy()
    df["net"] = df["realized_ret"] - cost
    df["exit_dt"] = pd.to_datetime(df["exit_ts"], unit="ms", utc=True)
    return df[["exit_dt", "net"]].sort_values("exit_dt")


def _sharpe_from_trades(net: np.ndarray, trades_per_year: float) -> float:
    if len(net) < 2 or net.std(ddof=1) == 0:
        return 0.0
    return float(net.mean() / net.std(ddof=1) * np.sqrt(trades_per_year))


def main() -> None:
    cost = config.round_trip_cost_frac()
    strategies = build_enabled_strategies()
    print(f"Robustness - round-trip cost {cost*100:.2f}%\n")

    monthly = {}  # strategy -> monthly summed net return (operating mode)
    with Database() as db:
        for strat in strategies:
            sid = strat.strategy_id
            use_meta = bool(strat.config.get("use_meta", True))
            frame = db.load_backtest_frame(sid)
            if frame.empty:
                continue
            tr = _trade_returns(frame, use_meta, cost)
            mode = "meta" if use_meta else "RAW"

            # Per-year stability.
            print(f"=== {sid}  [{mode}] ===")
            print(f"  {'year':>6} {'trades':>7} {'total':>9} {'avg/tr':>9} {'Sharpe':>8}")
            tr["year"] = tr["exit_dt"].dt.year
            for yr, g in tr.groupby("year"):
                n = len(g); tpy = 365.0 / max((g["exit_dt"].max() - g["exit_dt"].min()).days / n, 0.01) if n > 1 else n
                print(f"  {yr:>6} {n:>7} {g['net'].sum():>+8.1%} {g['net'].mean():>+8.3%} "
                      f"{_sharpe_from_trades(g['net'].to_numpy(), min(tpy, 500)):>8.2f}")
            pos_years = (tr.groupby("year")["net"].sum() > 0).sum()
            tot_years = tr["year"].nunique()
            print(f"  positive years: {pos_years}/{tot_years}\n")

            # Monthly stream for correlation.
            m = tr.set_index("exit_dt")["net"].resample("1ME").sum()
            monthly[sid] = m

    # Cross-strategy correlation of monthly returns.
    if len(monthly) > 1:
        mdf = pd.DataFrame(monthly).fillna(0.0)
        corr = mdf.corr()
        print("Cross-strategy monthly-return correlation:")
        print(corr.round(2).to_string())
        avg_off = (corr.values[np.triu_indices_from(corr.values, k=1)]).mean()
        print(f"\n  avg pairwise correlation: {avg_off:+.2f}  "
              f"({'low -> diversification should help Sharpe' if avg_off < 0.3 else 'high -> limited diversification benefit'})")


if __name__ == "__main__":
    main()
