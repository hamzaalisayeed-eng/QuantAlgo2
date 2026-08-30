"""Order manager: paper position lifecycle, P&L, equity/drawdown tracking.

Opens paper positions, marks them each bar against the same triple-barrier exits
used in labeling (PT / SL / vertical), realizes P&L, and persists to the ``orders``
table. Real order placement is NOT here -- it is hard-gated in exchange_client.

Equity here is realized-only (closed-trade) equity; unrealized MTM of open
positions is intentionally excluded from the daily-drawdown kill-switch in v1
(documented so it isn't mistaken for a bug).
"""
from __future__ import annotations

from dataclasses import dataclass, field

from data.storage.db import Database


@dataclass
class Position:
    order_id: int
    strategy_id: str
    symbol: str
    side: int                 # +1 long, -1 short
    size_usd: float
    entry_ts: int
    entry_price: float
    pt_price: float
    sl_price: float
    max_holding_bars: int
    meta_proba: float
    bars_held: int = 0


@dataclass
class ClosedOutcome:
    strategy_id: str
    symbol: str
    win: int                  # 1 if realized_pnl > 0
    realized_pnl: float
    barrier_hit: str


@dataclass
class OrderManager:
    db: Database
    starting_equity: float
    mode: str = "paper"

    cost_roundtrip: float = 0.0        # fees + slippage as a return fraction
    realized_pnl: float = 0.0
    positions: dict[int, Position] = field(default_factory=dict)  # keyed by order_id
    n_closed: int = 0

    # -- equity ---------------------------------------------------------------
    @property
    def equity(self) -> float:
        return self.starting_equity + self.realized_pnl

    def exposure_by_strategy(self, strategy_id: str) -> float:
        return sum(p.size_usd for p in self.positions.values() if p.strategy_id == strategy_id)

    def open_symbols(self, symbol: str) -> bool:
        return any(p.symbol == symbol for p in self.positions.values())

    # -- open -----------------------------------------------------------------
    def open(self, *, signal_id, strategy_id, symbol, side, size_usd, entry_ts,
             entry_price, pt_price, sl_price, max_holding_bars, meta_proba) -> Position:
        order_id = self.db.insert_order(
            signal_id=signal_id, strategy_id=strategy_id, symbol=symbol, side=side,
            mode=self.mode, size_usd=size_usd, entry_ts=entry_ts,
            entry_price=entry_price, meta_proba=meta_proba,
            pt_price=pt_price, sl_price=sl_price, max_holding_bars=max_holding_bars,
        )
        pos = Position(
            order_id=order_id, strategy_id=strategy_id, symbol=symbol, side=side,
            size_usd=size_usd, entry_ts=entry_ts, entry_price=entry_price,
            pt_price=pt_price, sl_price=sl_price, max_holding_bars=max_holding_bars,
            meta_proba=meta_proba,
        )
        self.positions[order_id] = pos
        return pos

    # -- mark / close ---------------------------------------------------------
    def mark_bar(self, symbol: str, bar_ts: int, high: float, low: float, close: float) -> list[ClosedOutcome]:
        """Advance and possibly close all open positions on ``symbol`` for this bar.

        Same-bar PT & SL touch resolves to SL (pessimistic), matching labeling.
        """
        outcomes: list[ClosedOutcome] = []
        for order_id, pos in list(self.positions.items()):
            if pos.symbol != symbol:
                continue
            pos.bars_held += 1

            exit_price = None
            barrier = None
            if pos.side == 1:
                pt_hit, sl_hit = high >= pos.pt_price, low <= pos.sl_price
            else:
                pt_hit, sl_hit = low <= pos.pt_price, high >= pos.sl_price

            if pt_hit and sl_hit:
                barrier, exit_price = "sl", pos.sl_price
            elif pt_hit:
                barrier, exit_price = "pt", pos.pt_price
            elif sl_hit:
                barrier, exit_price = "sl", pos.sl_price
            elif pos.bars_held >= pos.max_holding_bars:
                barrier, exit_price = "vertical", close

            if barrier is not None:
                outcomes.append(self._close(pos, bar_ts, exit_price, barrier))
        return outcomes

    def _close(self, pos: Position, exit_ts: int, exit_price: float, barrier: str) -> ClosedOutcome:
        ret = pos.side * (exit_price / pos.entry_price - 1.0) - self.cost_roundtrip
        pnl = ret * pos.size_usd
        self.realized_pnl += pnl
        self.n_closed += 1
        self.db.close_order(pos.order_id, exit_ts, exit_price, pnl)
        del self.positions[pos.order_id]
        return ClosedOutcome(pos.strategy_id, pos.symbol, int(pnl > 0), pnl, barrier)

    def recover(self, bars_held_of=None) -> int:
        """Rebuild in-memory state from the DB after a restart (crash-safety).

        Restores realized P&L / closed count from closed orders, and re-loads open
        positions (with their barrier prices) so the scheduler keeps managing them.
        ``bars_held_of(symbol, entry_ts) -> int`` lets the caller recompute how many
        bars each open position has already been held (from OHLCV); without it,
        recovery assumes 0 (a position may then be held slightly longer than its
        max_holding -- acceptable for a rare restart).
        Returns the number of open positions recovered.
        """
        agg = self.db.query(
            "SELECT COALESCE(SUM(realized_pnl),0) p, COUNT(*) n FROM orders "
            "WHERE status='closed' AND mode=?", (self.mode,))
        self.realized_pnl = float(agg[0]["p"] or 0.0)
        self.n_closed = int(agg[0]["n"] or 0)

        recovered = 0
        for r in self.db.load_open_orders(mode=self.mode):
            if r["pt_price"] is None or r["sl_price"] is None:
                continue  # pre-migration order without barriers -> can't manage
            bh = bars_held_of(r["symbol"], r["entry_ts"]) if bars_held_of else 0
            self.positions[int(r["id"])] = Position(
                order_id=int(r["id"]), strategy_id=r["strategy_id"], symbol=r["symbol"],
                side=int(r["side"]), size_usd=float(r["size_usd"]), entry_ts=int(r["entry_ts"]),
                entry_price=float(r["entry_price"]), pt_price=float(r["pt_price"]),
                sl_price=float(r["sl_price"]), max_holding_bars=int(r["max_holding_bars"] or 24),
                meta_proba=float(r["meta_proba"] or 0.0), bars_held=int(bh),
            )
            recovered += 1
        return recovered

    def force_close_all(self, price_map: dict[str, float], ts: int) -> list[ClosedOutcome]:
        """Close every open position at a provided price (end-of-run / flatten)."""
        outcomes = []
        for pos in list(self.positions.values()):
            px = price_map.get(pos.symbol, pos.entry_price)
            outcomes.append(self._close(pos, ts, px, "flatten"))
        return outcomes
