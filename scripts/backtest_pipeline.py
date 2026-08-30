"""Phase 4: full-pipeline backtest -- RAW strategy vs META-labeled, side by side.

For each strategy (and the combined portfolio) this runs the portfolio backtest
twice on the SAME out-of-sample signal universe -- once taking every signal (RAW),
once taking only meta-approved signals (META) -- and prints the headline metrics
next to each other so the value the meta layer adds (or doesn't) is directly
visible. Writes ``reports/backtest_summary.json`` for the dashboard.

Usage:
    python scripts/backtest_pipeline.py
    python scripts/backtest_pipeline.py --strategy mean_reversion_stat_arb
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from backtesting.engine import compare  # noqa: E402
from backtesting.portfolio import risk_parity_portfolio  # noqa: E402
from common import config, paths  # noqa: E402
from data.storage.db import Database  # noqa: E402
from strategies.registry import build_enabled_strategies, build_strategy  # noqa: E402

_ROWS = [
    ("trades taken", "n_trades", "{:,d}"),
    ("total return", "total_return", "{:+.1%}"),
    ("CAGR", "cagr", "{:+.1%}"),
    ("win rate", "win_rate", "{:.1%}"),
    ("Sharpe", "sharpe", "{:.2f}"),
    ("Sortino", "sortino", "{:.2f}"),
    ("max drawdown", "max_drawdown", "{:.1%}"),
    ("avg / trade", "avg_return", "{:+.4%}"),
]


def _fmt(fmt: str, v) -> str:
    try:
        return fmt.format(v)
    except (ValueError, KeyError):
        return str(v)


def print_comparison(title: str, n_universe: int, raw_m: dict, meta_m: dict) -> None:
    print(f"\n=== {title} ===   universe (OOS signals): {n_universe:,}")
    print(f"  {'metric':<16}{'RAW':>14}{'META':>14}")
    for label, key, fmt in _ROWS:
        print(f"  {label:<16}{_fmt(fmt, raw_m[key]):>14}{_fmt(fmt, meta_m[key]):>14}")
    kept = meta_m["n_trades"] / raw_m["n_trades"] if raw_m["n_trades"] else 0
    dret = meta_m["total_return"] - raw_m["total_return"]
    dsharpe = meta_m["sharpe"] - raw_m["sharpe"]
    print(f"  {'meta keeps':<16}{kept:>13.0%} of RAW trades   "
          f"|  d_return {dret:+.1%}  d_Sharpe {dsharpe:+.2f}")


def _equity_points(equity: pd.Series, freq: str = "1W") -> list[list]:
    """Downsample an equity curve to [iso_date, value] points for the report."""
    s = equity.resample(freq).last().ffill()
    return [[ts.strftime("%Y-%m-%d"), round(float(v), 2)] for ts, v in s.items()]


def main() -> None:
    ap = argparse.ArgumentParser(description="RAW vs META full-pipeline backtest")
    ap.add_argument("--strategy", help="Single strategy id (default: all enabled)")
    ap.add_argument("--equity", type=float, default=None, help="Starting equity (default: system.yaml)")
    args = ap.parse_args()

    sys_cfg = config.load_system_config()
    start_eq = args.equity or float(sys_cfg.get("execution", {}).get("starting_equity_usd", 10_000))
    cost = config.round_trip_cost_frac()
    lo = config.long_only()
    strategies = [build_strategy(args.strategy)] if args.strategy else build_enabled_strategies()

    print(f"Transaction costs: {cost*100:.2f}% round-trip per trade "
          f"({'cost-free' if cost == 0 else 'net of fees + slippage'})")
    print(f"Direction: {'LONG-ONLY (shorts dropped)' if lo else 'long/short'}")

    report: dict = {"starting_equity": start_eq, "cost_roundtrip": cost,
                    "long_only": lo, "strategies": {}}
    combined_frames = []
    operating_frames = []   # meta decision where use_meta, else take-all (decision=1)

    with Database() as db:
        for strat in strategies:
            sid = strat.strategy_id
            frame = db.load_backtest_frame(sid)
            if frame.empty:
                print(f"\n[{sid}] no OOS-scored signals -- run train_meta_model.py first.")
                continue
            combined_frames.append(frame)
            use_meta = bool(strat.config.get("use_meta", True))
            op = frame.copy()
            if not use_meta:
                op["decision"] = 1  # RAW strategy: take every signal
            operating_frames.append(op)
            res = compare(frame, starting_equity=start_eq, cost_roundtrip=cost, long_only=lo)
            tag = sid + ("" if use_meta else "  [RAW — meta disabled]")
            print_comparison(tag, res["n_universe"], res["raw"].metrics, res["meta"].metrics)
            report["strategies"][sid] = {
                "n_universe": res["n_universe"],
                "raw": {"metrics": res["raw"].metrics, "equity": _equity_points(res["raw"].equity)},
                "meta": {"metrics": res["meta"].metrics, "equity": _equity_points(res["meta"].equity)},
            }

        if len(combined_frames) > 1:
            allf = pd.concat(combined_frames, ignore_index=True)
            res = compare(allf, starting_equity=start_eq, cost_roundtrip=cost, long_only=lo)
            print_comparison("PORTFOLIO (meta forced on all — diagnostic)", res["n_universe"],
                             res["raw"].metrics, res["meta"].metrics)
            report["portfolio"] = {
                "n_universe": res["n_universe"],
                "raw": {"metrics": res["raw"].metrics, "equity": _equity_points(res["raw"].equity)},
                "meta": {"metrics": res["meta"].metrics, "equity": _equity_points(res["meta"].equity)},
            }
            # The DEPLOYABLE portfolio: meta where use_meta, raw otherwise. The
            # "META" column below is that operating result.
            opf = pd.concat(operating_frames, ignore_index=True)
            res_op = compare(opf, starting_equity=start_eq, cost_roundtrip=cost, long_only=lo)
            print_comparison("OPERATING PORTFOLIO (deployable: per-strategy meta/raw)",
                             res_op["n_universe"], res_op["raw"].metrics, res_op["meta"].metrics)
            report["operating"] = {
                "n_universe": res_op["n_universe"],
                "metrics": res_op["meta"].metrics,
                "equity": _equity_points(res_op["meta"].equity),
            }

            # The DEPLOYABLE portfolio: causal risk-parity blend across strategies.
            rp = risk_parity_portfolio(db, strategies, start_eq, cost, long_only=lo)
            if rp.get("has_data"):
                m = rp["metrics"]
                print(f"\n=== RISK-PARITY PORTFOLIO (deployable, causal weights) ===")
                print(f"  total return {m['total_return']:+.1%}   CAGR {m['cagr']:+.1%}   "
                      f"Sharpe {m['sharpe']:.2f}   Sortino {m['sortino']:.2f}   maxDD {m['max_drawdown']:.1%}")
                print("  current weights: " + ", ".join(f"{k}={v:.0%}" for k, v in rp["weights"].items()))
                report["risk_parity"] = {"metrics": m, "weights": rp["weights"],
                                         "equity": _equity_points(rp["equity"])}

    reports_dir = paths.ROOT / "reports"
    reports_dir.mkdir(exist_ok=True)
    out = reports_dir / "backtest_summary.json"
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nWrote {out}")


if __name__ == "__main__":
    main()
