"""Config layer: files load, universe is sane, secrets never come from YAML."""
from __future__ import annotations

from common import config


def test_system_config_loads_and_has_universe():
    cfg = config.load_system_config()
    assert cfg["data"]["timeframe"] == "1h"
    universe = cfg["data"]["universe"]
    assert isinstance(universe, list) and len(universe) >= 2
    assert "BTC" in universe


def test_strategy_configs_discovered():
    strategies = config.load_all_strategy_configs(enabled_only=False)
    # The three primary strategies from the brief must be present.
    for sid in ("volatility_breakout", "cross_asset_momentum", "mean_reversion_stat_arb"):
        assert sid in strategies, f"missing strategy config: {sid}"
        assert strategies[sid]["id"] == sid


def test_meta_model_validation_uses_purge_and_embargo():
    mm = config.load_meta_model_config()
    val = mm["validation"]
    # Non-negotiable per brief: purge + embargo, never random split.
    assert val["purge"] is True
    assert val["embargo_bars"] >= mm["labeling"]["max_holding_bars"] or val["embargo_bars"] > 0


def test_db_path_env_override(monkeypatch, tmp_path):
    config.load_system_config.cache_clear()
    override = tmp_path / "custom.db"
    monkeypatch.setenv("QUANTALGO_DB_PATH", str(override))
    assert config.resolve_db_path() == override
    config.load_system_config.cache_clear()  # don't leak the override to other tests


def test_secrets_read_from_env_not_yaml(monkeypatch):
    monkeypatch.setenv("EXCHANGE_API_KEY", "from-env")
    assert config.get_secret("EXCHANGE_API_KEY") == "from-env"
    assert config.get_secret("DEFINITELY_NOT_SET") is None
