from __future__ import annotations

import pandas as pd
import pytest

from tradingbot.backtest.engine import BacktestResult, Signal, Trade
from tradingbot.backtest.metrics import Metrics, compute_metrics, periods_per_year, sanity_warnings


def _equity(values: list[float]) -> pd.Series:
    idx = pd.date_range(pd.Timestamp("2024-01-01T00:00:00Z"), periods=len(values), freq="h")
    return pd.Series(values, index=idx, name="equity")


def _trade(pnl: float, bars_held: int = 1, side: Signal = "long") -> Trade:
    entry_time = pd.Timestamp("2024-01-01T00:00:00Z")
    return Trade(
        side=side,
        entry_index=0,
        exit_index=bars_held,
        entry_time=entry_time,
        exit_time=entry_time + pd.Timedelta(hours=bars_held),
        entry_price=100.0,
        exit_price=100.0 + pnl,
        qty=1.0,
        fee=0.0,
        pnl=pnl,
    )


def test_periods_per_year() -> None:
    assert periods_per_year("1h") == pytest.approx(8760.0)
    assert periods_per_year("1d") == pytest.approx(365.0)
    assert periods_per_year("4h") == pytest.approx(2190.0)


def test_total_return_with_no_trades() -> None:
    equity = _equity([10_000.0, 10_500.0, 11_000.0])
    result = BacktestResult(equity_curve=equity, trades=[], final_equity=11_000.0)

    metrics = compute_metrics(result, timeframe="1h")

    assert metrics.total_return_pct == pytest.approx(10.0)
    assert metrics.num_trades == 0
    assert metrics.win_rate_pct == 0.0
    assert metrics.profit_factor == 0.0


def test_max_drawdown_and_duration() -> None:
    equity = _equity([100.0, 90.0, 80.0, 95.0, 100.0, 70.0, 110.0])
    result = BacktestResult(equity_curve=equity, trades=[], final_equity=110.0)

    metrics = compute_metrics(result, timeframe="1h")

    assert metrics.max_drawdown_pct == pytest.approx(-30.0)
    assert metrics.max_drawdown_duration_bars == 3


def test_trade_based_metrics() -> None:
    trades = [_trade(100.0, bars_held=2), _trade(-50.0, bars_held=4), _trade(200.0, bars_held=6)]
    equity = _equity([10_000.0, 10_100.0, 10_050.0, 10_250.0])
    result = BacktestResult(equity_curve=equity, trades=trades, final_equity=10_250.0)

    metrics = compute_metrics(result, timeframe="1h")

    assert metrics.num_trades == 3
    assert metrics.profit_factor == pytest.approx(300.0 / 50.0)
    assert metrics.win_rate_pct == pytest.approx(200 / 3)
    assert metrics.expectancy == pytest.approx(250 / 3)
    assert metrics.avg_bars_in_position == pytest.approx(4.0)


def test_profit_factor_infinite_when_no_losses() -> None:
    trades = [_trade(50.0), _trade(30.0)]
    equity = _equity([10_000.0, 10_080.0])
    result = BacktestResult(equity_curve=equity, trades=trades, final_equity=10_080.0)

    metrics = compute_metrics(result, timeframe="1h")

    assert metrics.profit_factor == float("inf")


def test_sanity_warnings_flag_suspicious_sharpe_and_drawdown() -> None:
    metrics = Metrics(
        total_return_pct=50.0,
        cagr_pct=20.0,
        sharpe=5.0,
        sortino=5.0,
        max_drawdown_pct=-2.0,
        max_drawdown_duration_bars=1,
        profit_factor=3.0,
        win_rate_pct=60.0,
        expectancy=10.0,
        num_trades=100,
        avg_bars_in_position=5.0,
    )

    warnings = sanity_warnings(metrics)

    assert any("Sharpe" in w for w in warnings)
    assert any("просадка" in w for w in warnings)


def test_sanity_warnings_empty_for_realistic_metrics() -> None:
    metrics = Metrics(
        total_return_pct=15.0,
        cagr_pct=12.0,
        sharpe=1.2,
        sortino=1.5,
        max_drawdown_pct=-18.0,
        max_drawdown_duration_bars=40,
        profit_factor=1.4,
        win_rate_pct=45.0,
        expectancy=5.0,
        num_trades=300,
        avg_bars_in_position=10.0,
    )

    assert sanity_warnings(metrics) == []


def test_sanity_warnings_skipped_when_no_trades() -> None:
    metrics = Metrics(
        total_return_pct=0.0,
        cagr_pct=0.0,
        sharpe=10.0,
        sortino=10.0,
        max_drawdown_pct=0.0,
        max_drawdown_duration_bars=0,
        profit_factor=0.0,
        win_rate_pct=0.0,
        expectancy=0.0,
        num_trades=0,
        avg_bars_in_position=0.0,
    )

    assert sanity_warnings(metrics) == []
