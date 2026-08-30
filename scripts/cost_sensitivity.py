"""Cost-sensitivity sweep: portfolio return vs round-trip transaction cost.

Answers "at what cost level does the edge survive?" by re-running the RAW and META
portfolio backtest across a range of round-trip costs on whatever signals/models
are currently in the DB. Prints a table and the break-even cost for META.

Usage:
    python scripts/cost_sensitivity.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from backtesting.engine import compare  # noqa: E402
from common import config  # noqa: E402
from data.storage.db import Database  # noqa: E402
from strategies.registry import build_enabled_strategies  # noqa: E402

COST_GRID_BPS = [0, 5, 10, 15, 20, 30, 40, 50, 75, 100]  # round-trip, basis points


def main() -> None:
    sys_cfg = config.load_system_config()
    start_eq = float(sys_cfg.get("execution", {}).get("starting_equity_usd", 10_000))
    with Database() as db:
        frames = [db.load_backtest_frame(s.strategy_id) for s in build_enabled_strategies()]
        frames = [f for f in frames if not f.empty]
        if not frames:
            print("No OOS-scored signals. Run train_meta_model.py first."); return
        allf = pd.concat(frames, ignore_index=True)

        print(f"Cost sensitivity - portfolio, {len(allf):,} OOS signals\n")
        print(f"  {'round-trip':>10} {'RAW ret':>12} {'META ret':>12} {'RAW avg/tr':>12} {'META avg/tr':>12}")
        prev_meta = None
        breakeven = None
        for bps in COST_GRID_BPS:
            cost = bps / 10_000.0  # grid values are already round-trip bps
            res = compare(allf, starting_equity=start_eq, cost_roundtrip=cost)
            rm, mm = res["raw"].metrics, res["meta"].metrics
            print(f"  {bps:>8}bp {rm['total_return']:>+11.1%} {mm['total_return']:>+11.1%} "
                  f"{rm['avg_return']:>+11.4%} {mm['avg_return']:>+11.4%}")
            if prev_meta is not None and breakeven is None and prev_meta > 0 >= mm["total_return"]:
                breakeven = bps
            prev_meta = mm["total_return"]

        print()
        if breakeven is not None:
            print(f"  META break-even is between {breakeven - 5} and {breakeven} bps round-trip.")
        elif prev_meta > 0:
            print("  META stays positive across the whole grid.")
        else:
            print("  META is negative even at 0 bps — the edge does not survive any cost "
                  "(or is absent before costs).")


if __name__ == "__main__":
    main()
