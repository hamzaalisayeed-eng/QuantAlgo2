"""Risk manager: entry gates, sizing caps, daily-drawdown kill-switch."""
from __future__ import annotations

from execution.risk_manager import RiskManager


def _rm():
    return RiskManager(max_position_size_usd=1000, max_concurrent_positions=3,
                       max_daily_drawdown_pct=5.0, per_strategy_exposure_usd=2000)


def test_can_open_blocks_on_kill_switch():
    ok, reason = _rm().can_open(kill_switch=True, n_open=0, strategy_exposure_usd=0)
    assert not ok and reason == "kill_switch_active"


def test_can_open_blocks_on_max_concurrent():
    ok, reason = _rm().can_open(kill_switch=False, n_open=3, strategy_exposure_usd=0)
    assert not ok and reason == "max_concurrent_positions"


def test_can_open_blocks_on_strategy_exposure():
    ok, reason = _rm().can_open(kill_switch=False, n_open=0, strategy_exposure_usd=2000)
    assert not ok and reason == "per_strategy_exposure"


def test_can_open_allows_within_limits():
    ok, reason = _rm().can_open(kill_switch=False, n_open=1, strategy_exposure_usd=500)
    assert ok and reason is None


def test_clamp_size_respects_position_and_strategy_caps():
    rm = _rm()
    # Desired 5000 -> capped by max_position_size 1000.
    assert rm.clamp_size(5000, strategy_exposure_usd=0) == 1000
    # Only 300 of per-strategy room left -> clamp to 300.
    assert rm.clamp_size(1000, strategy_exposure_usd=1700) == 300
    # No room -> 0.
    assert rm.clamp_size(1000, strategy_exposure_usd=2000) == 0


def test_daily_drawdown_breach():
    rm = _rm()
    assert not rm.daily_drawdown_breached(equity=9600, day_start_equity=10000)  # -4%
    assert rm.daily_drawdown_breached(equity=9500, day_start_equity=10000)      # -5%
    assert rm.daily_drawdown_breached(equity=9000, day_start_equity=10000)      # -10%
