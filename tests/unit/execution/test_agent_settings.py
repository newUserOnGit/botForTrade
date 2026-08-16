from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path

from tradingbot.data.storage import init_db
from tradingbot.execution.agent_settings import (
    AgentSettings,
    apply_field_delta,
    default_agent_settings,
    duration_preset_hours,
    load_agent_settings,
    read_agent_settings,
    save_agent_settings,
    with_duration_preset,
)
from tradingbot.risk.config import RiskConfig
from tradingbot.strategy.ema_cross import EmaCrossParams


def _db(tmp_path: Path) -> Path:
    db_path = tmp_path / "test.sqlite3"
    init_db(db_path, schema_path=Path("db/schema.sql"))
    return db_path


def _default() -> AgentSettings:
    return default_agent_settings(
        symbol="BTCUSDT",
        strategy_params=EmaCrossParams(fast_period=10, slow_period=30, trend_filter_period=100),
        risk_config=RiskConfig(
            risk_per_trade_pct=0.005,
            stop_loss_pct=0.02,
            daily_loss_limit_pct=0.03,
            max_drawdown_kill_switch_pct=0.20,
            max_concurrent_positions=1,
            max_exposure_per_symbol_pct=1.0,
        ),
        now=datetime(2024, 1, 1, tzinfo=UTC),
    )


def test_default_agent_settings_reproduces_current_behaviour() -> None:
    settings = _default()

    assert settings.capital_limit_usd is None
    assert settings.duration_preset == "none"
    assert settings.fast_period == 10


def test_read_agent_settings_returns_none_when_missing(tmp_path: Path) -> None:
    db_path = _db(tmp_path)

    assert read_agent_settings(db_path) is None


def test_load_agent_settings_seeds_default_on_first_run(tmp_path: Path) -> None:
    db_path = _db(tmp_path)

    loaded = load_agent_settings(db_path, default=_default())

    assert loaded == _default()
    assert read_agent_settings(db_path) == _default()


def test_load_agent_settings_returns_existing_row_not_default(tmp_path: Path) -> None:
    db_path = _db(tmp_path)
    changed = with_duration_preset(_default(), "4h")
    save_agent_settings(db_path, changed)

    loaded = load_agent_settings(db_path, default=_default())

    assert loaded.duration_preset == "4h"


def test_apply_field_delta_increments_ema_period() -> None:
    settings = _default()

    updated = apply_field_delta(settings, "fast_period", "+")

    assert updated is not None
    assert updated.fast_period == 11


def test_apply_field_delta_rejects_invalid_ema_ordering() -> None:
    settings = default_agent_settings(
        symbol="BTCUSDT",
        strategy_params=EmaCrossParams(fast_period=29, slow_period=30, trend_filter_period=100),
        risk_config=RiskConfig(
            risk_per_trade_pct=0.005,
            stop_loss_pct=0.02,
            daily_loss_limit_pct=0.03,
            max_drawdown_kill_switch_pct=0.20,
            max_concurrent_positions=1,
            max_exposure_per_symbol_pct=1.0,
        ),
    )

    # fast_period уже 29, slow_period 30 — +1 сделает fast_period == slow_period
    updated = apply_field_delta(settings, "fast_period", "+")

    assert updated is None


def test_apply_field_delta_capital_limit_resets_to_none_at_zero() -> None:
    settings = _default()

    increased = apply_field_delta(settings, "capital_limit", "+")
    assert increased is not None
    assert increased.capital_limit_usd == 100.0

    decreased = apply_field_delta(increased, "capital_limit", "-")
    assert decreased is not None
    assert decreased.capital_limit_usd is None


def test_apply_field_delta_unknown_field_returns_none() -> None:
    settings = _default()

    assert apply_field_delta(settings, "not_a_field", "+") is None


def test_with_duration_preset_updates_field() -> None:
    settings = _default()

    updated = with_duration_preset(settings, "24h")

    assert updated.duration_preset == "24h"
    assert settings.duration_preset == "none"  # исходный объект не меняется (frozen)


def test_duration_preset_hours_mapping() -> None:
    assert duration_preset_hours("1h") == 1
    assert duration_preset_hours("4h") == 4
    assert duration_preset_hours("24h") == 24
    assert duration_preset_hours("none") is None
