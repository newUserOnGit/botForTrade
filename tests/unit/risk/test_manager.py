from __future__ import annotations

from typing import Any

import pandas as pd
import pytest

from tradingbot.risk.config import RiskConfig
from tradingbot.risk.manager import RiskManager


def _config(**overrides: Any) -> RiskConfig:
    base: dict[str, Any] = {
        "risk_per_trade_pct": 0.005,
        "stop_loss_pct": 0.02,
        "daily_loss_limit_pct": 0.03,
        "max_drawdown_kill_switch_pct": 0.20,
        "max_concurrent_positions": 1,
        "max_exposure_per_symbol_pct": 1.0,
    }
    base.update(overrides)
    return RiskConfig(**base)


def test_plan_position_sizes_from_risk_per_trade() -> None:
    rm = RiskManager(_config(), initial_capital=10_000.0)

    plan = rm.plan_position(equity=10_000.0, entry_price=100.0, side="long")

    # риск 0.5% * 10000 = 50; stop_distance = 100*0.02 = 2; qty = 50/2 = 25
    assert plan.qty == pytest.approx(25.0)
    assert plan.stop_loss_price == pytest.approx(98.0)


def test_plan_position_short_stop_is_above_entry() -> None:
    rm = RiskManager(_config(), initial_capital=10_000.0)

    plan = rm.plan_position(equity=10_000.0, entry_price=100.0, side="short")

    assert plan.stop_loss_price == pytest.approx(102.0)


def test_plan_position_capped_by_max_exposure() -> None:
    rm = RiskManager(_config(risk_per_trade_pct=0.5, stop_loss_pct=0.001), initial_capital=10_000.0)

    plan = rm.plan_position(equity=10_000.0, entry_price=100.0, side="long")

    assert plan.qty * 100.0 <= 10_000.0 + 1e-6


def test_plan_position_zero_equity_gives_zero_qty() -> None:
    rm = RiskManager(_config(), initial_capital=10_000.0)

    plan = rm.plan_position(equity=0.0, entry_price=100.0, side="long")

    assert plan.qty == 0.0


def test_plan_position_uses_explicit_stop_distance_over_config_pct() -> None:
    rm = RiskManager(_config(), initial_capital=10_000.0)

    plan = rm.plan_position(equity=10_000.0, entry_price=100.0, side="long", stop_distance=5.0)

    # риск 0.5% * 10000 = 50; stop_distance = 5 (не 100*0.02=2 из конфига); qty = 50/5 = 10
    assert plan.qty == pytest.approx(10.0)
    assert plan.stop_loss_price == pytest.approx(95.0)


def test_plan_position_explicit_stop_distance_short_side() -> None:
    rm = RiskManager(_config(), initial_capital=10_000.0)

    plan = rm.plan_position(equity=10_000.0, entry_price=100.0, side="short", stop_distance=5.0)

    assert plan.stop_loss_price == pytest.approx(105.0)


def test_plan_position_zero_or_negative_stop_distance_falls_back_to_config() -> None:
    rm = RiskManager(_config(), initial_capital=10_000.0)

    plan_zero = rm.plan_position(equity=10_000.0, entry_price=100.0, side="long", stop_distance=0.0)
    plan_negative = rm.plan_position(
        equity=10_000.0, entry_price=100.0, side="long", stop_distance=-1.0
    )
    plan_default = rm.plan_position(equity=10_000.0, entry_price=100.0, side="long")

    assert plan_zero.stop_loss_price == pytest.approx(plan_default.stop_loss_price)
    assert plan_negative.stop_loss_price == pytest.approx(plan_default.stop_loss_price)


def test_plan_position_zero_entry_price_does_not_crash() -> None:
    rm = RiskManager(_config(), initial_capital=10_000.0)

    plan = rm.plan_position(equity=10_000.0, entry_price=0.0, side="long")

    assert plan.qty == 0.0


def test_can_open_position_allowed_by_default() -> None:
    rm = RiskManager(_config(), initial_capital=10_000.0)

    assert rm.can_open_position(10_000.0).allowed


def test_can_open_position_rejected_on_zero_equity() -> None:
    rm = RiskManager(_config(), initial_capital=10_000.0)

    decision = rm.can_open_position(0.0)

    assert not decision.allowed
    assert decision.reason is not None


def test_can_open_position_rejected_at_max_concurrent_positions() -> None:
    rm = RiskManager(_config(max_concurrent_positions=1), initial_capital=10_000.0)
    rm.on_position_opened()

    decision = rm.can_open_position(10_000.0)

    assert not decision.allowed
    assert decision.reason is not None
    assert "одновременных позиций" in decision.reason


def test_kill_switch_triggers_and_stays_triggered() -> None:
    rm = RiskManager(_config(max_drawdown_kill_switch_pct=0.20), initial_capital=10_000.0)
    rm.on_bar_start(pd.Timestamp("2024-01-01T00:00:00Z"), 10_000.0)

    assert not rm.check_kill_switch(8_500.0)  # просадка 15% — ещё не триггер
    assert rm.check_kill_switch(7_900.0)  # просадка 21% — триггер

    # даже если эквити восстановилась выше порога, kill-switch не сбрасывается сам
    assert rm.check_kill_switch(9_900.0)
    decision = rm.can_open_position(9_900.0)
    assert not decision.allowed
    assert decision.reason is not None
    assert "kill-switch" in decision.reason


def test_daily_loss_limit_triggers_and_resets_next_day() -> None:
    rm = RiskManager(_config(daily_loss_limit_pct=0.03), initial_capital=10_000.0)
    day1 = pd.Timestamp("2024-01-01T00:00:00Z")
    rm.on_bar_start(day1, 10_000.0)

    assert not rm.check_daily_loss_limit(9_750.0)  # -2.5%, ещё не триггер
    assert rm.check_daily_loss_limit(9_600.0)  # -4%, триггер

    decision = rm.can_open_position(9_600.0)
    assert not decision.allowed
    assert decision.reason is not None
    assert "дневной лимит" in decision.reason

    day2 = pd.Timestamp("2024-01-02T00:00:00Z")
    rm.on_bar_start(day2, 9_600.0)

    assert not rm.check_daily_loss_limit(9_600.0)
    assert rm.can_open_position(9_600.0).allowed


def test_on_bar_start_tracks_peak_equity_without_falling() -> None:
    rm = RiskManager(_config(), initial_capital=10_000.0)
    rm.on_bar_start(pd.Timestamp("2024-01-01T00:00:00Z"), 12_000.0)

    assert rm.peak_equity == 12_000.0

    rm.on_bar_start(pd.Timestamp("2024-01-01T01:00:00Z"), 11_000.0)

    assert rm.peak_equity == 12_000.0
