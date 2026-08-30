"""ccxt-backed market-data source.

Why ccxt: it abstracts exchange REST/WS quirks behind one unified OHLCV API, so
the venue is a config choice (system.yaml `data.exchange`) rather than a code
rewrite. Public OHLCV needs no API key.

Why `since`-based pagination: exchanges cap candles-per-request (binance ~1000,
coinbase ~300). To backfill years of history we walk forward from a start time,
requesting a page at a time until we reach "now". NOTE: Kraken only serves ~720
recent candles regardless of `since`, so it is unsuitable for deep backfill --
binanceus (default) and coinbase paginate properly.
"""
from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Callable

import ccxt


# ccxt timeframe string -> milliseconds, for computing page steps / gap checks.
_TIMEFRAME_MS = {
    "1m": 60_000,
    "5m": 5 * 60_000,
    "15m": 15 * 60_000,
    "30m": 30 * 60_000,
    "1h": 60 * 60_000,
    "4h": 4 * 60 * 60_000,
    "1d": 24 * 60 * 60_000,
}


def timeframe_ms(timeframe: str) -> int:
    if timeframe not in _TIMEFRAME_MS:
        raise ValueError(f"Unsupported timeframe {timeframe!r}; add it to _TIMEFRAME_MS")
    return _TIMEFRAME_MS[timeframe]


@dataclass
class ExchangeSource:
    """Wraps a ccxt exchange for OHLCV backfill.

    Parameters mirror system.yaml `data`. `api_key`/`api_secret` are optional and
    only needed for private endpoints (not used for public OHLCV).
    """

    exchange_id: str
    quote: str = "USDT"
    rate_limit_ms: int = 1200
    api_key: str | None = None
    api_secret: str | None = None

    def __post_init__(self) -> None:
        if not hasattr(ccxt, self.exchange_id):
            raise ValueError(f"Unknown ccxt exchange id: {self.exchange_id!r}")
        klass = getattr(ccxt, self.exchange_id)
        params: dict = {"enableRateLimit": True}
        if self.api_key and self.api_secret:
            params["apiKey"] = self.api_key
            params["secret"] = self.api_secret
        self.client = klass(params)

    # -- symbol helpers -------------------------------------------------------
    def to_symbol(self, base: str) -> str:
        """Map a base asset (e.g. 'BTC') to a ccxt unified symbol ('BTC/USDT')."""
        return f"{base}/{self.quote}"

    def markets_loaded(self) -> bool:
        return bool(getattr(self.client, "markets", None))

    def symbol_available(self, base: str) -> bool:
        if not self.markets_loaded():
            self.client.load_markets()
        return self.to_symbol(base) in self.client.markets

    # -- backfill -------------------------------------------------------------
    def fetch_ohlcv_since(
        self,
        base: str,
        timeframe: str,
        since_ms: int,
        until_ms: int | None = None,
        page_limit: int = 1000,
        on_page: Callable[[list[list[float]]], None] | None = None,
    ) -> list[list[float]]:
        """Page OHLCV forward from ``since_ms`` up to ``until_ms`` (default: now).

        Returns the full list of ccxt rows ``[ts, o, h, l, c, v]`` (deduped,
        ascending). If ``on_page`` is given it is called with each page as it
        arrives so callers can stream to storage instead of buffering everything.
        """
        symbol = self.to_symbol(base)
        step = timeframe_ms(timeframe)
        until = until_ms if until_ms is not None else self.client.milliseconds()

        all_rows: list[list[float]] = []
        cursor = since_ms
        last_seen_ts = -1

        while cursor < until:
            page = self.client.fetch_ohlcv(symbol, timeframe, since=cursor, limit=page_limit)
            if not page:
                break

            # Guard against exchanges that ignore `since` and return the same
            # recent window forever (e.g. Kraken) -> avoid an infinite loop.
            newest = page[-1][0]
            if newest <= last_seen_ts:
                break
            last_seen_ts = newest

            fresh = [r for r in page if r[0] < until]
            if on_page and fresh:
                on_page(fresh)
            all_rows.extend(fresh)

            # Advance cursor one step past the newest bar we got.
            cursor = newest + step

            # Respect exchange rate limits with an explicit extra pause on top of
            # ccxt's built-in enableRateLimit throttle.
            time.sleep(self.rate_limit_ms / 1000.0)

            # Short final page => we've caught up to the present.
            if len(page) < page_limit:
                break

        return all_rows

    def fetch_latest(self, base: str, timeframe: str, limit: int = 2) -> list[list[float]]:
        """Fetch the most recent ``limit`` bars (for live/incremental updates)."""
        return self.client.fetch_ohlcv(self.to_symbol(base), timeframe, limit=limit)
