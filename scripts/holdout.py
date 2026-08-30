"""Hold-out validation: does the edge survive on a later, unseen slice?

Splits the OOS history at a date and reports the deployable risk-parity portfolio
(and each strategy) on the IN-SAMPLE vs HOLD-OUT window.

HONEST SCOPE (read this): the meta-model CV is already purged/embargoed, so the
*model* isn't the leak risk -- the risk is that the strategy CONFIGS (barriers,
thresholds, which strategies, use_meta) were chosen while seeing the whole period.
This split does NOT undo that (I can't un-see the data). It is a temporal-
generalization check: if performance holds up on the most recent slice, that is
reassuring; if it collapses, the edge was likely period-specific. A truly clean
test needs configs frozen before ever looking at the hold-out.

Usage:
    python scripts/holdout.py --split 2025-01-01
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from backtesting import metrics  # noqa: E402
from backtesting.portfolio import combine, risk_parity_weights, strategy_daily_returns  # noqa: E402
from common import config  # noqa: E402
from data.storage.db import Database  # noqa: E402
from strategies.registry import build_enabled_strategies  # noqa: E402


def _slice_metrics(daily_ret: pd.Series) -> dict:
    r = daily_ret.dropna()
    if len(r) < 5:
        return {"sharpe": 0.0, "total": 0.0, "maxdd": 0.0, "n": len(r)}
    eq = (1.0 + r).cumprod()
    return {"sharpe": metrics.sharpe(r), "total": metrics.total_return(eq),
            "maxdd": metrics.max_drawdown(eq), "n": len(r)}


def _row(name: str, is_m: dict, oos_m: dict) -> None:
    print(f"  {name:<24} {is_m['sharpe']:>7.2f} {is_m['total']:>+9.1%}   "
          f"{oos_m['sharpe']:>7.2f} {oos_m['total']:>+9.1%}")


def main() -> None:
    ap = argparse.ArgumentParser(description="Hold-out temporal-generalization check")
    ap.add_argument("--split", default="2025-01-01", help="ISO date; hold-out is on/after this")
    args = ap.parse_args()
    split = pd.Timestamp(args.split, tz="UTC")

    sys_cfg = config.load_system_config()
    start_eq = float(sys_cfg.get("execution", {}).get("starting_equity_usd", 10_000))
    cost = config.round_trip_cost_frac()
    strategies = build_enabled_strategies()

    with Database() as db:
        rets = strategy_daily_returns(db, strategies, start_eq, cost)
        if rets.empty:
            print("No data."); return
        weights = risk_parity_weights(rets)
        port = combine(rets, weights)

        print(f"Hold-out at {args.split}  (cost {cost*100:.2f}%)  "
              f"-- weights are causal (trailing-window)\n")
        print(f"  {'stream':<24} {'IS Sh':>7} {'IS ret':>9}   {'OOS Sh':>7} {'OOS ret':>9}")
        for sid in rets.columns:
            s = rets[sid]
            _row(sid, _slice_metrics(s[s.index < split]), _slice_metrics(s[s.index >= split]))
        _row("RISK-PARITY PORTFOLIO", _slice_metrics(port[port.index < split]),
             _slice_metrics(port[port.index >= split]))

        oos = _slice_metrics(port[port.index >= split])
        verdict = ("holds up" if oos["sharpe"] > 0.4 else
                   "weak" if oos["sharpe"] > 0 else "does NOT hold up")
        print(f"\n  Hold-out portfolio Sharpe {oos['sharpe']:.2f} over {oos['n']} days -> {verdict}.")
        print("  Caveat: configs were chosen seeing the full period; treat as temporal")
        print("  generalization, not a pristine hold-out.")


if __name__ == "__main__":
    main()
