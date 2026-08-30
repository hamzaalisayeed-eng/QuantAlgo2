"""Config loading: YAML files + `.env` secrets.

Design notes
------------
* All tunables live in ``config/*.yaml`` so parameters change without code edits.
* Secrets NEVER live in YAML or code -- only in a gitignored ``.env`` (see §12 of
  the brief). ``get_secret`` reads from the process environment (populated by
  python-dotenv from ``.env`` if present).
* ``load_system_config`` applies a small number of env overrides (e.g. DB path)
  so deployment-specific values can differ from the checked-in defaults.
"""
from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml

from common import paths

try:
    from dotenv import load_dotenv

    # Load .env from repo root once at import time. Non-fatal if missing.
    load_dotenv(paths.ROOT / ".env")
except ImportError:  # python-dotenv not installed yet -- env vars still work.
    pass


def _read_yaml(path: Path) -> dict[str, Any]:
    if not path.exists():
        raise FileNotFoundError(f"Config file not found: {path}")
    with path.open("r", encoding="utf-8") as fh:
        data = yaml.safe_load(fh) or {}
    if not isinstance(data, dict):
        raise ValueError(f"Config {path} must be a YAML mapping, got {type(data)}")
    return data


@lru_cache(maxsize=None)
def load_system_config() -> dict[str, Any]:
    """Load ``config/system.yaml`` with env overrides applied."""
    cfg = _read_yaml(paths.CONFIG_DIR / "system.yaml")

    # Env override for DB path so a machine can point at a different location
    # without editing the committed YAML.
    db_override = os.environ.get("QUANTALGO_DB_PATH")
    if db_override:
        cfg.setdefault("database", {})["path"] = db_override
    return cfg


@lru_cache(maxsize=None)
def load_meta_model_config() -> dict[str, Any]:
    return _read_yaml(paths.CONFIG_DIR / "meta_model.yaml")


@lru_cache(maxsize=None)
def load_strategy_config(strategy_id: str) -> dict[str, Any]:
    """Load a single strategy config by id (filename stem)."""
    return _read_yaml(paths.STRATEGY_CONFIG_DIR / f"{strategy_id}.yaml")


def load_all_strategy_configs(enabled_only: bool = True) -> dict[str, dict[str, Any]]:
    """Discover every ``config/strategies/*.yaml``.

    Data-driven so a newly added strategy config is picked up automatically
    (see CLAUDE.md "adding a strategy"). Keyed by strategy id.
    """
    out: dict[str, dict[str, Any]] = {}
    for path in sorted(paths.STRATEGY_CONFIG_DIR.glob("*.yaml")):
        cfg = _read_yaml(path)
        sid = cfg.get("id", path.stem)
        if enabled_only and not cfg.get("enabled", True):
            continue
        out[sid] = cfg
    return out


def resolve_db_path() -> Path:
    """Absolute path to the SQLite database file."""
    raw = load_system_config().get("database", {}).get("path", "data/storage/quantalgo.db")
    p = Path(raw)
    return p if p.is_absolute() else (paths.ROOT / p)


def round_trip_cost_frac() -> float:
    """Round-trip transaction cost as a return fraction (entry + exit).

    = 2 * (taker_fee_bps + slippage_bps) / 10_000. Applied to every trade's
    realized return in the backtest engine and to paper P&L in the order manager,
    so reported performance is net of costs (see system.yaml `execution.costs`).
    """
    costs = load_system_config().get("execution", {}).get("costs", {})
    per_side_bps = float(costs.get("taker_fee_bps", 0.0)) + float(costs.get("slippage_bps", 0.0))
    return 2.0 * per_side_bps / 10_000.0


def maker_round_trip_cost_frac() -> float:
    """Round-trip cost (return fraction) for a MAKER entry + TAKER exit.

    = (maker_fee_bps + taker_fee_bps + slippage_bps) / 10_000. A limit entry pays
    the (low) maker fee with no slippage; the barrier exit is modeled as a taker
    fill (fee + slippage). Cheaper than 2x taker, but the maker fill model also
    drops unfilled signals -- see the fill model in scripts/maker_backtest.py.
    """
    costs = load_system_config().get("execution", {}).get("costs", {})
    bps = (float(costs.get("maker_fee_bps", 0.0)) + float(costs.get("taker_fee_bps", 0.0))
           + float(costs.get("slippage_bps", 0.0)))
    return bps / 10_000.0


def execution_cost_model() -> dict[str, Any]:
    """Execution/fill config (see system.yaml `execution`).

    Keys: fill_mode (taker|maker), maker_fill_window (bars), taker_roundtrip and
    maker_roundtrip (return fractions). Lets the order manager / backtests pick the
    cost + fill behaviour without re-reading raw bps everywhere."""
    ex = load_system_config().get("execution", {})
    return {
        "fill_mode": ex.get("fill_mode", "taker"),
        "maker_fill_window": int(ex.get("maker_fill_window", 3)),
        "taker_roundtrip": round_trip_cost_frac(),
        "maker_roundtrip": maker_round_trip_cost_frac(),
    }


def portfolio_combiner() -> dict[str, Any]:
    """Strategy-level portfolio combiner config (see system.yaml `portfolio`).

    Returns keys: ``combiner`` (inverse_vol|sharpe_shrink), ``blend`` (float),
    ``lookback`` (int days), ``rebalance`` (int days), with safe defaults so the
    section is optional."""
    p = load_system_config().get("portfolio", {})
    return {
        "combiner": p.get("combiner", "inverse_vol"),
        "blend": float(p.get("blend", 0.5)),
        "lookback": int(p.get("lookback", 90)),
        "rebalance": int(p.get("rebalance", 21)),
    }


def long_only() -> bool:
    """Whether to trade long-only (drop short signals).

    Spot crypto can't be shorted without margin/futures, so this gates shorts out
    of both the live decision path and every backtest/dashboard number so they
    reflect what's actually tradeable (see system.yaml `execution.long_only`)."""
    return bool(load_system_config().get("execution", {}).get("long_only", False))


def get_secret(name: str, default: str | None = None) -> str | None:
    """Read a secret from the environment (populated from .env). Never from YAML."""
    return os.environ.get(name, default)
