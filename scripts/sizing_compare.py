"""Does volatility-targeted sizing improve the operating portfolio?

Builds the deployable operating frame (meta where use_meta, else take-all), then
runs the portfolio backtest two ways -- flat sizing vs inverse-volatility
(vol-targeted) sizing -- and prints the metrics side by side. This is the honest
answer to "will task #1 improve Sharpe?" -- measured, not assumed.
"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np  # noqa: E402

from backtesting import metrics  # noqa: E402
from backtesting.engine import add_entry_vol, apply_vol_target, run_backtest  # noqa: E402
from common import config  # noqa: E402
from data.storage.db import Database  # noqa: E402
from strategies.registry import build_enabled_strategies  # noqa: E402

_ROWS = [("total return", "total_return", "{:+.1%}"), ("CAGR", "cagr", "{:+.1%}"),
         ("Sharpe", "sharpe", "{:.2f}"), ("Sortino", "sortino", "{:.2f}"),
         ("max drawdown", "max_drawdown", "{:.1%}"), ("trades", "n_trades", "{:,d}")]


def _print(a: dict, b: dict) -> None:
    print(f"\n  {'metric':<16}{'FLAT':>14}{'VOL-TARGETED':>16}")
    for label, key, fmt in _ROWS:
        print(f"  {label:<16}{fmt.format(a[key]):>14}{fmt.format(b[key]):>16}")


def main() -> None:
    sys_cfg = config.load_system_config()
    start_eq = float(sys_cfg.get("execution", {}).get("starting_equity_usd", 10_000))
    cost = config.round_trip_cost_frac()
    dcfg = sys_cfg["data"]
    symbols = [f"{b}/{dcfg['quote']}" for b in dcfg["universe"]]

    with Database() as db:
        ohlcv_map = db.load_ohlcv_map(symbols, dcfg["timeframe"], exchange=dcfg["exchange"])
        frames = []
        strat_daily = {}   # per-strategy daily returns (operating mode)
        for strat in build_enabled_strategies():
            f = db.load_backtest_frame(strat.strategy_id)
            if f.empty:
                continue
            um = bool(strat.config.get("use_meta", True))
            if not um:
                f = f.copy(); f["decision"] = 1   # RAW strategy: take all
            frames.append(f)
            res = run_backtest(f, starting_equity=start_eq, use_meta=True, cost_roundtrip=cost)
            daily = res.equity.resample("1D").last().ffill()
            strat_daily[strat.strategy_id] = daily.pct_change()
        opf = pd.concat(frames, ignore_index=True)

        # (A) Naive operating portfolio: flat vs per-trade vol-targeted.
        flat = run_backtest(opf, starting_equity=start_eq, use_meta=True, cost_roundtrip=cost)
        opf_vt = apply_vol_target(add_entry_vol(opf, ohlcv_map))
        vt = run_backtest(opf_vt, starting_equity=start_eq, use_meta=True, cost_roundtrip=cost)
        print(f"(A) Operating portfolio - per-trade sizing (cost {cost*100:.2f}%)")
        _print(flat.metrics, vt.metrics)
        print(f"\n  per-trade vol-target: delta Sharpe {vt.metrics['sharpe']-flat.metrics['sharpe']:+.2f}, "
              f"delta maxDD {vt.metrics['max_drawdown']-flat.metrics['max_drawdown']:+.1%}")

        # (B) Strategy-level combination: blend the 3 low-correlation equity
        #     streams. Equal-weight vs inverse-vol (risk parity).
        rets = pd.DataFrame(strat_daily).fillna(0.0)
        eq_w = rets.mean(axis=1)                                   # equal weight
        vols = rets.std()
        rp_w = (1.0 / vols) / (1.0 / vols).sum()                  # risk parity
        rp = (rets * rp_w).sum(axis=1)

        def _summ(daily_ret):
            eq = (1.0 + daily_ret).cumprod()
            return {"sharpe": metrics.sharpe(daily_ret),
                    "max_drawdown": metrics.max_drawdown(eq),
                    "cagr": metrics.cagr(eq * start_eq)}

        print("\n(B) Strategy-level blend of the 3 low-correlation streams:")
        best = max(rets.columns, key=lambda k: metrics.sharpe(rets[k]))
        print(f"  {'':<22}{'Sharpe':>8}{'maxDD':>9}{'CAGR':>8}")
        for name, r in [("best single (" + best + ")", rets[best]),
                        ("equal-weight blend", eq_w), ("risk-parity blend", rp)]:
            s = _summ(r)
            print(f"  {name:<22}{s['sharpe']:>8.2f}{s['max_drawdown']:>9.1%}{s['cagr']:>+8.1%}")
        print(f"\n  risk-parity weights: " + ", ".join(f"{k}={w:.0%}" for k, w in rp_w.items()))


if __name__ == "__main__":
    main()
