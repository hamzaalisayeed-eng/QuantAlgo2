"""BaseStrategy: the common interface every primary strategy implements.

Design goals (brief §4, §9):
* A new strategy is added purely by subclassing + adding a YAML config -- no
  edits elsewhere. See CLAUDE.md "adding a new primary strategy".
* Strategies decide SIDE ONLY and emit structured ``SignalEvent``s. They NEVER
  place trades -- that is the meta-model + execution layer's job (brief §12).
* The interface supports both per-symbol strategies AND cross-asset strategies:
  ``generate_signals`` receives the full ``{symbol: OHLCV}`` mapping, so a
  strategy that needs the whole universe (e.g. cross-asset momentum) has it,
  while per-symbol strategies just get their own frame via the default loop.

TIME / LOOKAHEAD CONVENTION
---------------------------
A signal computed from bar ``i`` (open-ts ``t_i``) is "decided at the close of
bar i". Its ``SignalEvent.ts`` == ``t_i`` (the bar it was computed on). Entry for
labeling/backtest happens at the OPEN of bar ``i+1`` (next bar) so no decision
uses information from its own outcome window. Features/indicators read at bar i
may use only bars ``<= i``. This is enforced by the truncation test in
``tests/test_strategies.py``.
"""
from __future__ import annotations

import json
from abc import ABC, abstractmethod
from dataclasses import asdict, dataclass, field
from typing import Any

import pandas as pd

LONG = 1
SHORT = -1


@dataclass
class SignalEvent:
    """A single primary-strategy signal. Direction only; not a trade."""

    strategy_id: str
    symbol: str            # ccxt unified symbol, e.g. "BTC/USDT"
    timeframe: str
    ts: int                # decision bar open-ts, epoch ms UTC
    side: int              # +1 long, -1 short
    strength: float        # raw strategy score (unnormalized is fine)
    context: dict[str, Any] = field(default_factory=dict)  # meta-labeling inputs

    def to_row(self) -> tuple:
        """Row tuple matching db.insert_signals expectations."""
        return (
            self.strategy_id, self.symbol, self.timeframe, int(self.ts),
            int(self.side), float(self.strength), json.dumps(self.context),
        )

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


class BaseStrategy(ABC):
    """Abstract primary strategy.

    Subclasses implement :meth:`signals_for_symbol`. Cross-asset strategies may
    instead override :meth:`generate_signals` to consume the whole universe, but
    the per-symbol hook already receives the full ``data`` mapping for context.
    """

    #: unique id; defaults to the config ``id`` (which defaults to the filename).
    strategy_id: str = "base"

    def __init__(self, config: dict[str, Any]) -> None:
        self.config = config
        self.strategy_id = config.get("id", self.strategy_id)
        self.timeframe: str = config.get("timeframe", "1h")
        self._configured_symbols: list[str] = config.get("symbols", []) or []
        self.params: dict[str, Any] = config.get("params", {})
        # Per-strategy triple-barrier overrides (consumed in Phase 3).
        self.labeling: dict[str, Any] = config.get("labeling", {})

    # -- symbol handling ------------------------------------------------------
    def active_symbols(self, data: dict[str, pd.DataFrame]) -> list[str]:
        """Which available symbols this strategy runs on.

        ``symbols`` in config is a list of BASE assets ("BTC"); ``data`` is keyed
        by ccxt symbols ("BTC/USDT"). An empty config list means "all available".
        """
        if not self._configured_symbols:
            return list(data.keys())
        bases = set(self._configured_symbols)
        return [s for s in data if s.split("/")[0] in bases]

    # -- main entry point -----------------------------------------------------
    def generate_signals(self, data: dict[str, pd.DataFrame]) -> list[SignalEvent]:
        """Produce all signals across the strategy's active symbols.

        Default: iterate per symbol, passing the full ``data`` mapping through so
        cross-asset context is available. Override for wholly cross-asset logic.
        """
        out: list[SignalEvent] = []
        for symbol in self.active_symbols(data):
            df = data.get(symbol)
            if df is None or df.empty:
                continue
            out.extend(self.signals_for_symbol(symbol, df, data))
        return out

    @abstractmethod
    def signals_for_symbol(
        self,
        symbol: str,
        df: pd.DataFrame,
        data: dict[str, pd.DataFrame],
    ) -> list[SignalEvent]:
        """Return signals for ``symbol``. ``df`` is its OHLCV; ``data`` is the
        full universe mapping for cross-asset context. Must be lookahead-safe."""
        raise NotImplementedError

    # -- helpers for subclasses ----------------------------------------------
    def _ts_of(self, df: pd.DataFrame, i: int) -> int:
        """Epoch-ms open-ts of row ``i`` (the ``ts`` column preserved by db.load)."""
        return int(df["ts"].iloc[i])
