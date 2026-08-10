from __future__ import annotations

import pandas as pd
import pytest

from tradingbot.backtest.engine import BacktestConfig, Signal, run_backtest


class ScriptedStrategy:
    """Тестовый двойник: отдаёт заранее заданные сигналы по индексу бара."""

    def __init__(self, signals: dict[int, Signal]) -> None:
        self._signals = signals
        self._last: Signal = "flat"

    def generate(self, df: pd.DataFrame, i: int) -> Signal:
        self._last = self._signals.get(i, self._last)
        return self._last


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


def test_flat_strategy_produces_no_trades() -> None:
    bars = [(f"2024-01-01T{h:02d}:00:00Z", 100 + h, 101 + h, 99 + h, 100.5 + h) for h in range(5)]
    df = _make_df(bars)
    config = BacktestConfig(taker_fee=0.0, slippage_pct=0.0)

    result = run_backtest(df, ScriptedStrategy({}), config=config)

    assert result.trades == []
    assert (result.equity_curve == 10_000.0).all()
    assert result.final_equity == 10_000.0


def test_entry_and_exit_use_next_bar_open() -> None:
    bars = [
        ("2024-01-01T00:00:00Z", 100, 120, 90, 110),
        ("2024-01-01T01:00:00Z", 200, 210, 195, 205),
        ("2024-01-01T02:00:00Z", 300, 310, 295, 305),
    ]
    df = _make_df(bars)
    config = BacktestConfig(taker_fee=0.0, slippage_pct=0.0)

    result = run_backtest(df, ScriptedStrategy({0: "long", 1: "flat"}), config=config)

    assert len(result.trades) == 1
    trade = result.trades[0]
    # сигнал сгенерирован на баре 0, но вход — по open бара 1 (200), а не close бара 0 (110)
    assert trade.entry_price == pytest.approx(200.0)
    assert trade.exit_price == pytest.approx(300.0)
    assert trade.entry_index == 1
    assert trade.exit_index == 2


def test_slippage_reduces_pnl_as_expected() -> None:
    bars = [
        ("2024-01-01T00:00:00Z", 100, 100, 100, 100),
        ("2024-01-01T01:00:00Z", 100, 100, 100, 100),
        ("2024-01-01T02:00:00Z", 100, 100, 100, 100),
    ]
    df = _make_df(bars)
    config = BacktestConfig(initial_capital=10_000.0, taker_fee=0.0, slippage_pct=0.01)

    result = run_backtest(df, ScriptedStrategy({0: "long", 1: "flat"}), config=config)

    entry_price = 100 * 1.01
    exit_price = 100 * 0.99
    qty = 10_000.0 / entry_price
    expected_pnl = qty * (exit_price - entry_price)

    trade = result.trades[0]
    assert trade.entry_price == pytest.approx(entry_price)
    assert trade.exit_price == pytest.approx(exit_price)
    assert trade.pnl == pytest.approx(expected_pnl)
    assert result.final_equity == pytest.approx(10_000.0 + expected_pnl)


def test_commission_charged_on_entry_and_exit() -> None:
    bars = [
        ("2024-01-01T00:00:00Z", 100, 100, 100, 100),
        ("2024-01-01T01:00:00Z", 100, 100, 100, 100),
        ("2024-01-01T02:00:00Z", 100, 100, 100, 100),
    ]
    df = _make_df(bars)
    config = BacktestConfig(initial_capital=10_000.0, taker_fee=0.001, slippage_pct=0.0)

    result = run_backtest(df, ScriptedStrategy({0: "long", 1: "flat"}), config=config)

    entry_fee = 10_000.0 * config.taker_fee
    qty = (10_000.0 - entry_fee) / 100.0
    exit_fee = qty * 100.0 * config.taker_fee
    expected_pnl = -exit_fee  # цена не изменилась — весь убыток от комиссий

    trade = result.trades[0]
    assert trade.fee == pytest.approx(exit_fee)
    assert trade.pnl == pytest.approx(expected_pnl)
    assert result.final_equity == pytest.approx(10_000.0 - entry_fee + expected_pnl)


def test_short_trade_profits_when_price_falls() -> None:
    bars = [
        ("2024-01-01T00:00:00Z", 100, 100, 100, 100),
        ("2024-01-01T01:00:00Z", 100, 100, 100, 100),
        ("2024-01-01T02:00:00Z", 80, 80, 80, 80),
    ]
    df = _make_df(bars)
    config = BacktestConfig(taker_fee=0.0, slippage_pct=0.0)

    result = run_backtest(df, ScriptedStrategy({0: "short", 1: "flat"}), config=config)

    trade = result.trades[0]
    assert trade.side == "short"
    assert trade.pnl > 0


def test_open_position_at_series_end_is_marked_but_not_closed() -> None:
    bars = [
        ("2024-01-01T00:00:00Z", 100, 100, 100, 100),
        ("2024-01-01T01:00:00Z", 100, 100, 100, 100),
        ("2024-01-01T02:00:00Z", 120, 120, 120, 120),
    ]
    df = _make_df(bars)
    config = BacktestConfig(taker_fee=0.0, slippage_pct=0.0)

    result = run_backtest(df, ScriptedStrategy({0: "long"}), config=config)

    assert result.trades == []
    assert result.final_equity > 10_000.0


def test_raises_when_not_enough_bars() -> None:
    df = _make_df([("2024-01-01T00:00:00Z", 100, 100, 100, 100)])

    with pytest.raises(ValueError, match="недостаточно баров"):
        run_backtest(df, ScriptedStrategy({}))
