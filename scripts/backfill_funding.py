"""Backfill perpetual FUNDING-RATE history into the `funding` table.

Spot venues (binanceus) have no funding, so we pull perp funding from a futures
venue as a non-price sentiment/carry signal for the `funding_carry` strategy. OKX
exposes public funding history via ccxt from US IPs (binance/bybit are geo-blocked
here); it settles every 8h. Symbols are normalized to the spot base/quote
("BTC/USDT") so they join onto OHLCV.

Usage:
    python scripts/backfill_funding.py                       # all universe symbols
    python scripts/backfill_funding.py --since 2022-01-01
    python scripts/backfill_funding.py --venue okx --base BTC
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import ccxt
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from common import config  # noqa: E402
from data.storage.db import Database  # noqa: E402


def _resolve_perp(client, base: str) -> str | None:
    """Find the venue's linear perpetual for ``base`` (quote convention varies:
    OKX uses USDT, Hyperliquid USDC), preferring USDT then USDC."""
    candidates = []
    for sym, m in client.markets.items():
        if m.get("base") == base and m.get("swap") and m.get("linear"):
            candidates.append((sym, m.get("quote")))
    if not candidates:
        return None
    for pref in ("USDT", "USDC"):
        for sym, q in candidates:
            if q == pref:
                return sym
    return candidates[0][0]


def fetch_funding(client, symbol: str, since_ms: int, rate_limit_ms: int,
                  page_limit: int = 500) -> list[tuple[int, float]]:
    """Page funding-rate history forward from ``since_ms`` to now."""
    out: list[tuple[int, float]] = []
    cursor = since_ms
    now = client.milliseconds()
    last_seen = -1
    while cursor < now:
        page = client.fetch_funding_rate_history(symbol, since=cursor, limit=page_limit)
        if not page:
            break
        newest = page[-1]["timestamp"]
        if newest is None or newest <= last_seen:
            break  # venue ignored `since` / no progress -> stop (avoid infinite loop)
        last_seen = newest
        for r in page:
            ts, rate = r.get("timestamp"), r.get("fundingRate")
            if ts is not None and rate is not None:
                out.append((int(ts), float(rate)))
        cursor = newest + 1
        time.sleep(rate_limit_ms / 1000.0)
        if len(page) < page_limit:
            break
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description="Backfill perp funding-rate history")
    ap.add_argument("--venue", default="hyperliquid",
                    help="ccxt futures venue (default hyperliquid: deepest history + hourly)")
    ap.add_argument("--since", default="2021-01-01", help="ISO start date (UTC)")
    ap.add_argument("--base", help="Single base asset (default: whole universe)")
    ap.add_argument("--rate-limit-ms", type=int, default=400)
    args = ap.parse_args()

    sys_cfg = config.load_system_config()
    dc = sys_cfg["data"]
    quote = dc["quote"]
    bases = [args.base] if args.base else dc["universe"]
    since_ms = int(pd.Timestamp(args.since, tz="UTC").value // 1_000_000)

    client = getattr(ccxt, args.venue)({"enableRateLimit": True, "timeout": 20000})
    client.load_markets()

    with Database() as db:
        db.init_schema()  # ensure the funding table exists
        for base in bases:
            perp = _resolve_perp(client, base)
            if perp is None:
                print(f"  {base}: no linear perp on {args.venue} -- skipped")
                continue
            rows = fetch_funding(client, perp, since_ms, args.rate_limit_ms)
            spot_symbol = f"{base}/{quote}"
            n = db.upsert_funding(args.venue, spot_symbol, rows)
            if rows:
                first = pd.to_datetime(rows[0][0], unit="ms", utc=True)
                last = pd.to_datetime(rows[-1][0], unit="ms", utc=True)
                print(f"  {base}: {n} funding rows  {first:%Y-%m-%d} .. {last:%Y-%m-%d}")
            else:
                print(f"  {base}: no funding rows returned")
    print("Funding backfill done.")


if __name__ == "__main__":
    main()
