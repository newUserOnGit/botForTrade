from __future__ import annotations

from pathlib import Path

from tradingbot.config import load_exchange_config


def test_demo_defaults_to_false_when_absent_from_yaml() -> None:
    cfg = load_exchange_config(Path("config/exchange.yaml"))

    assert cfg.demo is False


def test_demo_config_loads_true() -> None:
    cfg = load_exchange_config(Path("config/exchange.demo.yaml"))

    assert cfg.demo is True
    assert cfg.testnet is False
