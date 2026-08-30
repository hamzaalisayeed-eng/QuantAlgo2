"""Historical OHLCV backfill for the configured universe.

Reads the universe / exchange / timeframe from config/system.yaml, pulls history
from the configured start date (or resumes from the last stored bar), and writes
it idempotently into the local store.

Usage:
    python scripts/init_db.py          # once, to create tables
    python scripts/backfill.py         # backfill everything in the universe
    python scripts/backfill.py --symbols BTC ETH   # subset
    python scripts/backfill.py --full  # ignore stored progress, re-pull from start
"""
from __future__ import annotations

import argparse
import sys
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from common import config, paths  # noqa: E402
from data.ingestion.exchange_source import ExchangeSource, timeframe_ms  # noqa: E402
from data.storage.db import Database, now_ms  # noqa: E402


def _parse_iso_ms(s: str) -> int:
    dt = datetime.fromisoformat(s.replace("Z", "+00:00"))
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return int(dt.timestamp() * 1000)


def _fmt(ts_ms: int | None) -> str:
    if ts_ms is None:
        return "-"
    return datetime.fromtimestamp(ts_ms / 1000, tz=timezone.utc).strftime("%Y-%m-%d %H:%M")


def main() -> None:
    ap = argparse.ArgumentParser(description="Backfill historical OHLCV")
    ap.add_argument("--symbols", nargs="*", help="Subset of base symbols (default: universe)")
    ap.add_argument("--full", action="store_true", help="Re-pull from backfill_start, ignore progress")
    args = ap.parse_args()

    sys_cfg = config.load_system_config()
    dcfg = sys_cfg["data"]
    exchange_id = dcfg["exchange"]
    timeframe = dcfg["timeframe"]
    universe = args.symbols or dcfg["universe"]
    start_ms = _parse_iso_ms(dcfg["backfill_start"])

    paths.ensure_dirs()
    src = ExchangeSource(
        exchange_id=exchange_id,
        quote=dcfg["quote"],
        rate_limit_ms=dcfg.get("rate_limit_ms", 1200),
        api_key=config.get_secret("EXCHANGE_API_KEY"),
        api_secret=config.get_secret("EXCHANGE_API_SECRET"),
    )

    print(f"Backfill: exchange={exchange_id} tf={timeframe} quote={dcfg['quote']}")
    print(f"Universe: {', '.join(universe)}\n")

    with Database() as db:
        db.init_schema()  # safe if already created
        for base in universe:
            symbol = src.to_symbol(base)
            if not src.symbol_available(base):
                print(f"  [skip] {symbol} not listed on {exchange_id}")
                continue

            # Resume from last stored bar unless --full.
            resume_from = start_ms
            if not args.full:
                last = db.get_last_ts(exchange_id, symbol, timeframe)
                if last is not None:
                    resume_from = last + timeframe_ms(timeframe)

            if resume_from >= now_ms():
                print(f"  [ok]   {symbol} already up to date ({_fmt(db.get_last_ts(exchange_id, symbol, timeframe))})")
                continue

            written = {"n": 0}

            def _persist(page: list[list[float]]) -> None:
                written["n"] += db.upsert_ohlcv(exchange_id, symbol, timeframe, page)

            print(f"  [..]   {symbol} from {_fmt(resume_from)} ...", flush=True)
            try:
                src.fetch_ohlcv_since(base, timeframe, resume_from, on_page=_persist)
            except Exception as exc:  # noqa: BLE001 - surface, keep going per-symbol
                print(f"  [ERR]  {symbol}: {exc}")
                continue
            print(f"  [done] {symbol} wrote {written['n']} bars")

        print("\nCoverage summary:")
        summary = db.ingest_summary()
        if summary.empty:
            print("  (no data)")
        else:
            for _, r in summary.iterrows():
                print(
                    f"  {r['symbol']:<12} {int(r['n_bars']):>7} bars  "
                    f"{_fmt(r['first_ts'])} -> {_fmt(r['last_ts'])}"
                )


if __name__ == "__main__":
    main()
