"""Honest MAKER-execution backtest: does limit-order execution actually help?

The maker-cost SWEEP (reports/maker_cost_sensitivity.md) just plugged a lower cost
number into the *taker* fills -- it assumed a maker order fills like a market order.
It doesn't. A resting limit only fills if price comes back to it (ADVERSE SELECTION:
you fill on the trades that tick against you, and MISS the ones that run in your
favour). This script re-simulates every signal as a limit order:

  * entry limit = signal-bar close; it fills only if, within `maker_fill_window`
    bars, price trades through it (long: a later bar's low <= limit). Else the
    signal is MISSED (no trade) -- that is the adverse-selection cost.
  * a filled entry pays the maker fee (no entry slippage); the triple-barrier exit
    is modeled as a taker fill (fee + slippage). Round trip = maker+taker+slippage.

It prints, per strategy, TAKER (market at next open, 0.30%) vs MAKER (limit fills,
~0.17%) per-trade net return, win rate, fill rate, and total -- so the REAL maker
effect (fee saving minus adverse selection) is visible, not the optimistic sweep.

Usage:  python scripts/maker_backtest.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from common import config  # noqa: E402
from data.storage.db import Database  # noqa: E402
from meta_labeling.triple_barrier import BarrierConfig  # noqa: E402
from strategies import indicators as ind  # noqa: E402
from strategies.registry import build_strategy  # noqa: E402

# Strategies to evaluate: the two maker-unlock candidates + the deployed trio for
# reference (maker should barely help the low-frequency trio and may hurt momentum
# via adverse selection).
STRATS = ["bb_rsi_reversion", "intraday_tsm",
          "cross_asset_momentum", "cross_sectional_rs", "donchian_breakout"]
USE_META = {"bb_rsi_reversion": True, "intraday_tsm": True, "cross_asset_momentum": True,
            "cross_sectional_rs": True, "donchian_breakout": False}


def _barrier_from(side, fill_pos, entry, atr_val, cfg, h, l, c, n):
    """Triple-barrier gross return from a fill at ``entry`` price at ``fill_pos``."""
    if not (np.isfinite(entry) and entry > 0 and np.isfinite(atr_val) and atr_val > 0):
        return None
    pt = entry + side * cfg.profit_take_atr * atr_val
    sl = entry - side * cfg.stop_loss_atr * atr_val
    horizon = fill_pos + cfg.max_holding_bars
    last = min(horizon, n - 1)
    for j in range(fill_pos, last + 1):
        hi, lo = h[j], l[j]
        pt_hit = (hi >= pt) if side == 1 else (lo <= pt)
        sl_hit = (lo <= sl) if side == 1 else (hi >= sl)
        if pt_hit and sl_hit:
            return side * (sl / entry - 1.0)      # same-bar: pessimistic -> SL
        if pt_hit:
            return side * (pt / entry - 1.0)
        if sl_hit:
            return side * (sl / entry - 1.0)
    if horizon > n - 1:
        return None                                # outcome not fully observable
    return side * (c[horizon] / entry - 1.0)       # vertical


def main() -> None:
    cm = config.execution_cost_model()
    taker_rt, maker_rt = cm["taker_roundtrip"], cm["maker_roundtrip"]
    fill_window = cm["maker_fill_window"]
    mm_lab = config.load_meta_model_config().get("labeling", {})
    print(f"Taker round-trip {taker_rt*100:.2f}%  |  Maker round-trip {maker_rt*100:.2f}%  "
          f"|  maker fill window {fill_window} bars\n")
    print(f"  {'strategy':<22}{'n':>6}{'fill%':>7}"
          f"{'TAKER net/tr':>14}{'MAKER net/tr':>14}{'TAKER tot':>11}{'MAKER tot':>11}")

    with Database() as db:
        for sid in STRATS:
            frame = db.load_backtest_frame(sid)
            if frame.empty:
                print(f"  {sid:<22}  no frame"); continue
            strat = build_strategy(sid)
            cfg = BarrierConfig.from_configs(strat.labeling, mm_lab)
            if USE_META[sid]:
                frame = frame[frame["decision"] == 1]
            frame = frame[frame["side"] == 1]              # long-only deployable set
            if frame.empty:
                print(f"  {sid:<22}  no meta-approved longs"); continue

            # Per-symbol OHLCV panels (arrays + ts->pos + ATR at decision bar).
            omap = db.load_ohlcv_map(sorted(frame["symbol"].unique()), "1h", with_funding=True)
            panels = {}
            for sym, df in omap.items():
                panels[sym] = {
                    "h": df["high"].to_numpy(float), "l": df["low"].to_numpy(float),
                    "c": df["close"].to_numpy(float),
                    "atr": ind.atr(df, cfg.atr_window).to_numpy(float),
                    "pos": {int(t): i for i, t in enumerate(df["ts"].to_numpy())},
                }

            taker_rets, maker_rets = [], []
            n = 0
            for r in frame.itertuples(index=False):
                p = panels.get(r.symbol)
                if p is None:
                    continue
                dec_pos = p["pos"].get(int(r.ts))
                if dec_pos is None:
                    continue
                n += 1
                taker_rets.append(float(r.realized_ret) - taker_rt)  # taker baseline
                # maker limit fill
                N = len(p["c"])
                limit = p["c"][dec_pos]
                side = int(r.side)
                fill_pos = None
                for j in range(dec_pos + 1, min(dec_pos + fill_window, N - 1) + 1):
                    if (side == 1 and p["l"][j] <= limit) or (side == -1 and p["h"][j] >= limit):
                        fill_pos = j
                        break
                if fill_pos is None:
                    continue                                   # unfilled -> missed
                gross = _barrier_from(side, fill_pos, limit, p["atr"][dec_pos], cfg,
                                      p["h"], p["l"], p["c"], N)
                if gross is not None:
                    maker_rets.append(gross - maker_rt)

            taker = np.array(taker_rets)
            maker = np.array(maker_rets)
            fill_rate = len(maker) / n if n else 0.0
            print(f"  {sid:<22}{n:>6}{fill_rate*100:>6.0f}%"
                  f"{taker.mean()*100:>13.4f}%{(maker.mean()*100 if len(maker) else float('nan')):>13.4f}%"
                  f"{taker.sum()*100:>10.1f}%{(maker.sum()*100 if len(maker) else float('nan')):>10.1f}%")

    print("\nMAKER net/tr is per FILLED trade; MAKER tot is summed over filled trades")
    print("only (missed signals contribute nothing). A strategy only 'wins' from")
    print("maker if net/tr stays positive AND enough signals fill to matter.")


if __name__ == "__main__":
    main()
