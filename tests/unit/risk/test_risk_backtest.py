from __future__ import annotations

from typing import Any

import pandas as pd
import pytest

from tradingbot.backtest.engine import BacktestConfig, Signal
from tradingbot.risk.config import RiskConfig
from tradingbot.risk.manager import RiskManager
from tradingbot.risk.risk_backtest import run_risk_managed_backtest


class ScriptedStrategy:
    """Тестовый двойник: отдаёт заранее заданные сигналы по индексу бара."""

    def __init__(self, signals: dict[int, Signal]) -> None:
        self._signals = signals
        self._last: Signal = "flat"

    def generate(self, df: pd.DataFrame, i: int) -> Signal:
        self._last = self._signals.get(i, self._last)
        return self._last


class ScriptedStrategyWithStop(ScriptedStrategy):
    """Как ScriptedStrategy, но дополнительно сообщает свою (фиксированную для теста)
    ATR-подобную дистанцию стопа — проверяет, что run_risk_managed_backtest реально
    её подхватывает вместо stop_loss_pct из конфига."""

    def __init__(self, signals: dict[int, Signal], stop_distance: float) -> None:
        super().__init__(signals)
        self._stop_distance = stop_distance

    def stop_distance(self, df: pd.DataFrame, i: int) -> float:
        return self._stop_distance


def _make_df(bars: list[tuple[str, float, float, float, float]]) -> pd.DataFrame:
    rows = [
        {
            "open_time": ts,
            "open": o,
            "high": h,
            "low": low,
            "close": c,
            "volume": 1.0,
            "turnover": c,
        }
        for ts, o, h, low, c in bars
    ]
    df = pd.DataFrame(rows)
    df["open_time"] = pd.to_datetime(df["open_time"], utc=True)
    return df


def _risk_config(**overrides: Any) -> RiskConfig:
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


def test_position_sized_from_risk_not_full_equity() -> None:
    bars = [
        ("2024-01-01T00:00:00Z", 100, 100, 100, 100),
        ("2024-01-01T01:00:00Z", 100, 100, 100, 100),
        ("2024-01-01T02:00:00Z", 100, 100, 100, 100),
        ("2024-01-01T03:00:00Z", 100, 100, 100, 100),
    ]
    df = _make_df(bars)
    config = BacktestConfig(initial_capital=10_000.0, taker_fee=0.0, slippage_pct=0.0)
    rm = RiskManager(_risk_config(), config.initial_capital)

    result = run_risk_managed_backtest(
        df, ScriptedStrategy({0: "long", 1: "flat"}), risk_manager=rm, backtest_config=config
    )

    # риск 0.5% от 10000 = 50; стоп 2% от 100 = 2; qty = 50/2 = 25 — не 100 (вся equity/цена)
    assert result.trades[0].qty == pytest.approx(25.0)


def test_strategy_stop_distance_overrides_config_stop_loss_pct() -> None:
    bars = [
        ("2024-01-01T00:00:00Z", 100, 100, 100, 100),
        ("2024-01-01T01:00:00Z", 100, 100, 100, 100),
        ("2024-01-01T02:00:00Z", 100, 100, 100, 100),
        ("2024-01-01T03:00:00Z", 100, 100, 100, 100),
    ]
    df = _make_df(bars)
    config = BacktestConfig(initial_capital=10_000.0, taker_fee=0.0, slippage_pct=0.0)
    # config stop_loss_pct=0.02 дал бы стоп 98 и qty=25; stop_distance=5.0 -> стоп 95, qty=10
    rm = RiskManager(_risk_config(stop_loss_pct=0.02), config.initial_capital)

    result = run_risk_managed_backtest(
        df,
        ScriptedStrategyWithStop({0: "long", 1: "flat"}, stop_distance=5.0),
        risk_manager=rm,
        backtest_config=config,
    )

    assert result.trades[0].qty == pytest.approx(10.0)


def test_stop_loss_closes_position_before_strategy_signal() -> None:
    bars = [
        ("2024-01-01T00:00:00Z", 100, 100, 100, 100),
        ("2024-01-01T01:00:00Z", 100, 101, 99, 100.5),
        # low=97 пробивает исходный стоп 98 (вход по 100). Сигнал "long" не меняется,
        # поэтому движок честно перезаходит на этом же баре по open=99 с новым стопом
        # 99*0.98=97.02 — low=97.5 этот новый стоп уже не пробивает, вторая позиция
        # остаётся открытой. Так тест проверяет именно "стоп сработал раньше сигнала
        # стратегии", не смешивая это с логикой немедленного повторного стоп-аута.
        ("2024-01-01T02:00:00Z", 99, 99.5, 97.5, 98),
        ("2024-01-01T03:00:00Z", 98, 98, 98, 98),
    ]
    df = _make_df(bars)
    config = BacktestConfig(initial_capital=10_000.0, taker_fee=0.0, slippage_pct=0.0)
    rm = RiskManager(_risk_config(stop_loss_pct=0.02), config.initial_capital)

    # сигнал "long" держится всё время — без стопа стратегия сама бы не вышла
    result = run_risk_managed_backtest(
        df, ScriptedStrategy({0: "long"}), risk_manager=rm, backtest_config=config
    )

    assert len(result.trades) == 1
    trade = result.trades[0]
    assert trade.exit_price == pytest.approx(98.0)
    assert trade.exit_index == 2


def test_sticky_signal_reenters_immediately_after_stop_out() -> None:
    """Сигнал стратегии не меняется (всё ещё "long") после стоп-аута — движок трактует
    это как новый вход, а не "остаться в позиции", и на том же баре считает новый стоп
    от новой цены входа. Если этот новый стоп тоже пробит внутри бара — закрывается
    сразу же. Это тот же принцип, что и в backtest.engine (сигнал — это желаемое
    состояние, а не разовая команда), явно задокументирован здесь, чтобы не путать
    с багом."""
    bars = [
        ("2024-01-01T00:00:00Z", 100, 100, 100, 100),
        ("2024-01-01T01:00:00Z", 100, 101, 99, 100.5),
        ("2024-01-01T02:00:00Z", 99, 99.5, 97, 98),  # low=97 пробивает и старый, и новый стоп
        ("2024-01-01T03:00:00Z", 98, 98, 98, 98),
    ]
    df = _make_df(bars)
    config = BacktestConfig(initial_capital=10_000.0, taker_fee=0.0, slippage_pct=0.0)
    rm = RiskManager(_risk_config(stop_loss_pct=0.02), config.initial_capital)

    result = run_risk_managed_backtest(
        df, ScriptedStrategy({0: "long"}), risk_manager=rm, backtest_config=config
    )

    assert len(result.trades) == 2
    first, second = result.trades
    assert first.entry_price == pytest.approx(100.0)
    assert first.exit_price == pytest.approx(98.0)
    assert second.entry_price == pytest.approx(99.0)
    assert second.exit_price == pytest.approx(99.0 * 0.98)
    assert second.entry_index == second.exit_index == 2


def test_gap_through_stop_exits_at_worse_open_price() -> None:
    bars = [
        ("2024-01-01T00:00:00Z", 100, 100, 100, 100),
        ("2024-01-01T01:00:00Z", 100, 100, 100, 100),
        ("2024-01-05T00:00:00Z", 50, 55, 45, 50),  # гэп по времени и по цене вниз через стоп
        ("2024-01-05T01:00:00Z", 50, 50, 50, 50),
    ]
    df = _make_df(bars)
    config = BacktestConfig(initial_capital=10_000.0, taker_fee=0.0, slippage_pct=0.0)
    rm = RiskManager(_risk_config(stop_loss_pct=0.02), config.initial_capital)

    result = run_risk_managed_backtest(
        df, ScriptedStrategy({0: "long"}), risk_manager=rm, backtest_config=config
    )

    assert len(result.trades) == 1
    # стоп формально на 98, но бар открылся гэпом на 50 — исполнение по худшей (реальной) цене
    assert result.trades[0].exit_price == pytest.approx(50.0)


def test_duplicate_signal_does_not_open_second_position() -> None:
    bars = [
        ("2024-01-01T00:00:00Z", 100, 100, 100, 100),
        ("2024-01-01T01:00:00Z", 100, 100, 100, 100),
        ("2024-01-01T02:00:00Z", 100, 100, 100, 100),
        ("2024-01-01T03:00:00Z", 100, 100, 100, 100),
    ]
    df = _make_df(bars)
    config = BacktestConfig(initial_capital=10_000.0, taker_fee=0.0, slippage_pct=0.0)
    rm = RiskManager(_risk_config(), config.initial_capital)

    result = run_risk_managed_backtest(
        df,
        ScriptedStrategy({0: "long", 1: "long", 2: "long"}),
        risk_manager=rm,
        backtest_config=config,
    )

    assert rm.open_positions == 1
    assert result.trades == []  # позиция всё ещё открыта к концу серии, ни разу не задвоилась


def test_daily_halt_blocks_new_entries() -> None:
    bars = [
        ("2024-01-01T00:00:00Z", 100, 100, 100, 100),
        ("2024-01-01T01:00:00Z", 100, 100, 100, 100),
        ("2024-01-01T02:00:00Z", 100, 100, 100, 100),
    ]
    df = _make_df(bars)
    config = BacktestConfig(initial_capital=10_000.0, taker_fee=0.0, slippage_pct=0.0)
    rm = RiskManager(_risk_config(), config.initial_capital)
    rm.current_day = df["open_time"].iloc[0].date()
    rm.daily_halt_active = True

    result = run_risk_managed_backtest(
        df, ScriptedStrategy({0: "long"}), risk_manager=rm, backtest_config=config
    )

    assert result.trades == []
    assert result.final_equity == 10_000.0


def test_kill_switch_blocks_new_entries() -> None:
    bars = [
        ("2024-01-01T00:00:00Z", 100, 100, 100, 100),
        ("2024-01-01T01:00:00Z", 100, 100, 100, 100),
        ("2024-01-01T02:00:00Z", 100, 100, 100, 100),
    ]
    df = _make_df(bars)
    config = BacktestConfig(initial_capital=10_000.0, taker_fee=0.0, slippage_pct=0.0)
    rm = RiskManager(_risk_config(), config.initial_capital)
    rm.kill_switch_triggered = True

    result = run_risk_managed_backtest(
        df, ScriptedStrategy({0: "long"}), risk_manager=rm, backtest_config=config
    )

    assert result.trades == []
    assert result.final_equity == 10_000.0


def test_zero_initial_capital_does_not_crash() -> None:
    bars = [
        ("2024-01-01T00:00:00Z", 100, 100, 100, 100),
        ("2024-01-01T01:00:00Z", 100, 100, 100, 100),
        ("2024-01-01T02:00:00Z", 100, 100, 100, 100),
    ]
    df = _make_df(bars)
    config = BacktestConfig(initial_capital=0.0, taker_fee=0.0, slippage_pct=0.0)
    rm = RiskManager(_risk_config(), config.initial_capital)

    result = run_risk_managed_backtest(
        df, ScriptedStrategy({0: "long"}), risk_manager=rm, backtest_config=config
    )

    assert result.trades == []
    assert result.final_equity == 0.0


def test_raises_when_not_enough_bars() -> None:
    df = _make_df([("2024-01-01T00:00:00Z", 100, 100, 100, 100)])
    config = BacktestConfig()
    rm = RiskManager(_risk_config(), config.initial_capital)

    with pytest.raises(ValueError, match="недостаточно баров"):
        run_risk_managed_backtest(df, ScriptedStrategy({}), risk_manager=rm, backtest_config=config)
