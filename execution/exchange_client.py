"""Exchange client: market data for the live loop + a HARD-GATED order stub.

Data (public OHLCV) reuses the ccxt ExchangeSource. Order placement is the one
place real funds could move -- it is disabled unless BOTH:
  * system.yaml ``execution.mode == 'live'``, AND
  * the env var ``QUANTALGO_ALLOW_LIVE_ORDERS == 'I_UNDERSTAND'``.
Even then this stub raises NotImplementedError: wiring real fills is a deliberate,
separate step the user must request explicitly (brief §12). Paper fills are
simulated by the OrderManager against bar prices, never here.
"""
from __future__ import annotations

from common import config
from data.ingestion.exchange_source import ExchangeSource


class LiveOrdersDisabled(RuntimeError):
    pass


class ExchangeClient:
    def __init__(self, sys_cfg: dict, live: bool = False) -> None:
        dcfg = sys_cfg["data"]
        self.timeframe = dcfg["timeframe"]
        self.mode = sys_cfg.get("execution", {}).get("mode", "paper")
        self.live = live and self.mode == "live"
        self.source = ExchangeSource(
            exchange_id=dcfg["exchange"], quote=dcfg["quote"],
            rate_limit_ms=dcfg.get("rate_limit_ms", 1200),
            api_key=config.get_secret("EXCHANGE_API_KEY"),
            api_secret=config.get_secret("EXCHANGE_API_SECRET"),
        )

    def fetch_recent(self, base: str, limit: int = 3) -> list[list[float]]:
        """Most recent bars for incremental live updates."""
        return self.source.fetch_latest(base, self.timeframe, limit=limit)

    def place_order(self, *args, **kwargs):  # noqa: ANN002, ANN003
        """Refuse real order placement. Paper trading simulates fills elsewhere."""
        allow = config.get_secret("QUANTALGO_ALLOW_LIVE_ORDERS")
        if not (self.live and allow == "I_UNDERSTAND"):
            raise LiveOrdersDisabled(
                "Real order placement is disabled. This build is paper-only; wiring "
                "live fills is a separate, explicitly-requested step."
            )
        raise NotImplementedError(
            "Live order execution is intentionally not implemented. Requires an "
            "explicit, reviewed implementation before any real funds move."
        )
