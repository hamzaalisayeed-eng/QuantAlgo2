"""Risk manager: position/exposure limits, daily-drawdown kill-switch (brief §6).

Pure decision logic (no I/O) so it is exhaustively unit-testable. The router
consults it before every entry and after every bar. Failures are meant to be
LOUD -- the router logs a critical alert when the kill-switch trips (Phase 6).
"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass
class RiskManager:
    max_position_size_usd: float = 1000.0
    max_concurrent_positions: int = 5
    max_daily_drawdown_pct: float = 5.0
    per_strategy_exposure_usd: float = 2000.0

    @classmethod
    def from_config(cls, risk_cfg: dict) -> "RiskManager":
        return cls(
            max_position_size_usd=float(risk_cfg.get("max_position_size_usd", 1000)),
            max_concurrent_positions=int(risk_cfg.get("max_concurrent_positions", 5)),
            max_daily_drawdown_pct=float(risk_cfg.get("max_daily_drawdown_pct", 5.0)),
            per_strategy_exposure_usd=float(risk_cfg.get("per_strategy_exposure_usd", 2000)),
        )

    def can_open(self, *, kill_switch: bool, n_open: int, strategy_exposure_usd: float) -> tuple[bool, str | None]:
        """Gate a new entry. Returns (allowed, reason_if_blocked)."""
        if kill_switch:
            return False, "kill_switch_active"
        if n_open >= self.max_concurrent_positions:
            return False, "max_concurrent_positions"
        if strategy_exposure_usd >= self.per_strategy_exposure_usd:
            return False, "per_strategy_exposure"
        return True, None

    def clamp_size(self, desired_usd: float, strategy_exposure_usd: float) -> float:
        """Shrink a desired position to satisfy per-position and per-strategy caps.
        Returns 0.0 if no room remains."""
        room = self.per_strategy_exposure_usd - strategy_exposure_usd
        size = min(desired_usd, self.max_position_size_usd, max(room, 0.0))
        return max(size, 0.0)

    def daily_drawdown_breached(self, equity: float, day_start_equity: float) -> bool:
        """True if equity has fallen more than the daily limit from the day's start."""
        if day_start_equity <= 0:
            return False
        dd_pct = (day_start_equity - equity) / day_start_equity * 100.0
        return dd_pct >= self.max_daily_drawdown_pct
