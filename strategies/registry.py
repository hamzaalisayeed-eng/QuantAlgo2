"""Strategy registry: maps strategy ids to classes and builds instances.

Data-driven so the rest of the system (backtest, execution, dashboard) iterates
over "whatever strategies are enabled in config" rather than hardcoding three.
Adding a strategy = add its class to ``_REGISTRY`` and drop in a YAML config.
(See CLAUDE.md "adding a new primary strategy".)
"""
from __future__ import annotations

from typing import Type

from common import config
from strategies.base_strategy import BaseStrategy
from strategies.bb_rsi_reversion import BBRSIReversion
from strategies.cross_asset_momentum import CrossAssetMomentum
from strategies.cross_sectional_rs import CrossSectionalRS
from strategies.dip_buyer import DipBuyer
from strategies.donchian_breakout import DonchianBreakout
from strategies.funding_carry import FundingCarry
from strategies.intraday_tsm import IntradayTSM
from strategies.mean_reversion_stat_arb import MeanReversionStatArb
from strategies.session_seasonality import SessionSeasonality
from strategies.squeeze_breakout import SqueezeBreakout
from strategies.volatility_breakout import VolatilityBreakout

# id -> class. The id must match the ``id`` field in the strategy's YAML.
_REGISTRY: dict[str, Type[BaseStrategy]] = {
    VolatilityBreakout.strategy_id: VolatilityBreakout,
    CrossAssetMomentum.strategy_id: CrossAssetMomentum,
    MeanReversionStatArb.strategy_id: MeanReversionStatArb,
    CrossSectionalRS.strategy_id: CrossSectionalRS,
    DonchianBreakout.strategy_id: DonchianBreakout,
    DipBuyer.strategy_id: DipBuyer,
    # Research candidates (2026-08): see docs/STRATEGY_RESEARCH.md.
    BBRSIReversion.strategy_id: BBRSIReversion,
    SqueezeBreakout.strategy_id: SqueezeBreakout,
    SessionSeasonality.strategy_id: SessionSeasonality,
    IntradayTSM.strategy_id: IntradayTSM,
    FundingCarry.strategy_id: FundingCarry,
}


def available_strategy_ids() -> list[str]:
    return list(_REGISTRY.keys())


def build_strategy(strategy_id: str, cfg: dict | None = None) -> BaseStrategy:
    if strategy_id not in _REGISTRY:
        raise KeyError(f"Unknown strategy id {strategy_id!r}; registered: {available_strategy_ids()}")
    cfg = cfg if cfg is not None else config.load_strategy_config(strategy_id)
    return _REGISTRY[strategy_id](cfg)


def build_enabled_strategies() -> list[BaseStrategy]:
    """Instantiate every enabled strategy that has both a config and a class."""
    out: list[BaseStrategy] = []
    for sid, cfg in config.load_all_strategy_configs(enabled_only=True).items():
        if sid in _REGISTRY:
            out.append(_REGISTRY[sid](cfg))
    return out
