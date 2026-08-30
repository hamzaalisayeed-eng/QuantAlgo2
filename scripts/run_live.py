"""Phase 5 execution loop: primary -> meta-model -> risk -> paper order manager.

Two modes:
  --simulate   Replay stored historical bars through the SAME router the live loop
               uses (fast, deterministic; the way to verify the engine end-to-end).
  (default)    Live PAPER loop: poll the exchange for new closed bars and process
               them. Real orders stay hard-gated (see exchange_client).

Examples:
    python scripts/run_live.py --simulate --bars 4000 --reset
    python scripts/run_live.py --simulate --bars 0        # replay all history
    python scripts/run_live.py --once                     # one live paper tick
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from common import config  # noqa: E402
from data.ingestion.exchange_source import timeframe_ms  # noqa: E402
from data.storage.db import Database, now_ms  # noqa: E402
from execution.exchange_client import ExchangeClient  # noqa: E402
from execution.signal_router import SignalRouter  # noqa: E402
from monitoring.alerting import AlertDispatcher  # noqa: E402
from strategies.registry import build_enabled_strategies  # noqa: E402


def _precompute_signals(ohlcv_map) -> dict[int, list]:
    """Run every enabled strategy over the history; index signals by bar ts."""
    index: dict[int, list] = {}
    for strat in build_enabled_strategies():
        for sig in strat.generate_signals(ohlcv_map):
            index.setdefault(int(sig.ts), []).append(sig)
    return index


def _print_summary(router: SignalRouter, mode_label: str) -> None:
    s = router.summary()
    print(f"\n=== paper session summary ({mode_label}) ===")
    print(f"  starting equity : {router.om.starting_equity:,.0f}")
    print(f"  final equity    : {s['equity']:,.0f}   ({s['equity']/router.om.starting_equity-1:+.2%})")
    print(f"  realized P&L    : {s['realized_pnl']:+,.0f}")
    print(f"  trades closed   : {s['n_closed']}   open at end: {s['n_open']}")
    print(f"  kill-switch     : {'TRIPPED' if s['kill_switch'] else 'ok'}")
    if s["skips"]:
        print("  signals skipped by reason:")
        for reason, n in s["skips"].items():
            print(f"    {reason:<26} {n}")


def run_simulate(bars: int, reset: bool) -> None:
    sys_cfg = config.load_system_config()
    mm_cfg = config.load_meta_model_config()
    dcfg = sys_cfg["data"]
    tf = dcfg["timeframe"]
    symbols = [f"{b}/{dcfg['quote']}" for b in dcfg["universe"]]

    with Database() as db:
        if reset:
            db.execute("DELETE FROM orders WHERE mode='paper'")
        ohlcv_map = db.load_ohlcv_map(symbols, tf, exchange=dcfg["exchange"])
        if not ohlcv_map:
            print("No OHLCV. Run scripts/backfill.py first."); return

        print(f"Precomputing signals over {len(ohlcv_map)} symbols ...", flush=True)
        signals_index = _precompute_signals(ohlcv_map)

        # Replay window: last `bars` bars (0 = all), across a union timeline.
        all_ts = sorted({int(t) for df in ohlcv_map.values() for t in df["ts"].to_numpy()})
        if bars and bars < len(all_ts):
            all_ts = all_ts[-bars:]
        start_dt = pd.to_datetime(all_ts[0], unit="ms", utc=True)
        end_dt = pd.to_datetime(all_ts[-1], unit="ms", utc=True)
        print(f"Replaying {len(all_ts)} bars: {start_dt:%Y-%m-%d} -> {end_dt:%Y-%m-%d}\n", flush=True)

        dispatcher = AlertDispatcher.from_config(db)
        router = SignalRouter(db, sys_cfg, mm_cfg, ohlcv_map, on_alert=dispatcher.dispatch, mode="paper")
        for ts in all_ts:
            router.on_bar(ts, signals_index.get(ts, []))

        # Flatten any still-open positions at the last close for a clean summary.
        last_prices = {sym: float(df["close"].iloc[-1]) for sym, df in ohlcv_map.items()}
        router.om.force_close_all(last_prices, all_ts[-1])
        _print_summary(router, f"simulate {len(all_ts)} bars")


def run_live(once: bool, max_iters: int | None) -> None:
    sys_cfg = config.load_system_config()
    mm_cfg = config.load_meta_model_config()
    dcfg = sys_cfg["data"]
    tf = dcfg["timeframe"]
    bar_ms = timeframe_ms(tf)
    symbols_base = dcfg["universe"]
    symbols = [f"{b}/{dcfg['quote']}" for b in symbols_base]
    client = ExchangeClient(sys_cfg, live=False)  # paper only

    print(f"Live PAPER loop @ {tf}. Mode={sys_cfg.get('execution', {}).get('mode')}. "
          "Real orders are disabled.\n")
    with Database() as db:
        ohlcv_map = db.load_ohlcv_map(symbols, tf, exchange=dcfg["exchange"])
        dispatcher = AlertDispatcher.from_config(db)
        router = SignalRouter(db, sys_cfg, mm_cfg, ohlcv_map, on_alert=dispatcher.dispatch, mode="paper")
        last_ts = max((db.get_last_ts(dcfg["exchange"], s, tf) or 0) for s in symbols)

        it = 0
        while True:
            it += 1
            # Pull the latest few bars per symbol; store new closed bars.
            newest = last_ts
            for base, sym in zip(symbols_base, symbols):
                try:
                    rows = client.fetch_recent(base, limit=3)
                except Exception as exc:  # noqa: BLE001
                    router.alert("warning", "data", f"fetch failed for {sym}: {exc}")
                    continue
                closed = [r for r in rows if r[0] + bar_ms <= now_ms()]  # only closed bars
                if closed:
                    db.upsert_ohlcv(dcfg["exchange"], sym, tf, closed)
                    newest = max(newest, max(int(r[0]) for r in closed))

            if newest > last_ts:
                # Refresh data + signals for the new bar and process it.
                ohlcv_map = db.load_ohlcv_map(symbols, tf, exchange=dcfg["exchange"])
                router.ohlcv_map = ohlcv_map
                signals_index = _precompute_signals(ohlcv_map)
                router.on_bar(newest, signals_index.get(int(newest), []))
                last_ts = newest
                s = router.summary()
                print(f"[{pd.to_datetime(newest, unit='ms', utc=True):%Y-%m-%d %H:%M}] "
                      f"equity={s['equity']:,.0f} open={s['n_open']} closed={s['n_closed']}")

            if once or (max_iters and it >= max_iters):
                break
            time.sleep(min(bar_ms / 1000.0, 300))  # poll cadence, capped at 5 min

        _print_summary(router, "live paper")


def main() -> None:
    ap = argparse.ArgumentParser(description="Paper trading execution loop")
    ap.add_argument("--simulate", action="store_true", help="Replay stored history")
    ap.add_argument("--bars", type=int, default=4000, help="Replay window in bars (0=all)")
    ap.add_argument("--reset", action="store_true", help="Clear existing paper orders first")
    ap.add_argument("--once", action="store_true", help="Live mode: process one tick and exit")
    ap.add_argument("--max-iters", type=int, default=None, help="Live mode: stop after N ticks")
    args = ap.parse_args()

    if args.simulate:
        run_simulate(args.bars, args.reset)
    else:
        run_live(args.once, args.max_iters)


if __name__ == "__main__":
    main()
