from __future__ import annotations

from typing import Any

from tradingbot.backtest.metrics import Metrics
from tradingbot.validation.verdict import ValidationThresholds, evaluate_thresholds


def _metrics(**overrides: Any) -> Metrics:
    base: dict[str, Any] = {
        "total_return_pct": 20.0,
        "cagr_pct": 15.0,
        "sharpe": 1.5,
        "sortino": 1.8,
        "max_drawdown_pct": -12.0,
        "max_drawdown_duration_bars": 50,
        "profit_factor": 1.5,
        "win_rate_pct": 45.0,
        "expectancy": 5.0,
        "num_trades": 350,
        "avg_bars_in_position": 10.0,
    }
    base.update(overrides)
    return Metrics(**base)


def test_passes_when_all_thresholds_met() -> None:
    verdict = evaluate_thresholds(_metrics())
    assert verdict.passed
    assert verdict.reasons == []


def test_fails_on_too_few_trades() -> None:
    verdict = evaluate_thresholds(_metrics(num_trades=100))
    assert not verdict.passed
    assert any("сделок" in r for r in verdict.reasons)


def test_fails_on_low_sharpe() -> None:
    verdict = evaluate_thresholds(_metrics(sharpe=0.5))
    assert not verdict.passed
    assert any("Sharpe" in r for r in verdict.reasons)


def test_fails_on_deep_drawdown() -> None:
    verdict = evaluate_thresholds(_metrics(max_drawdown_pct=-25.0))
    assert not verdict.passed
    assert any("drawdown" in r for r in verdict.reasons)


def test_fails_on_low_profit_factor() -> None:
    verdict = evaluate_thresholds(_metrics(profit_factor=1.1))
    assert not verdict.passed
    assert any("profit factor" in r for r in verdict.reasons)


def test_custom_thresholds() -> None:
    thresholds = ValidationThresholds(
        min_trades=10, min_sharpe=0.1, max_drawdown_pct=90.0, min_profit_factor=0.5
    )
    metrics = _metrics(num_trades=50, sharpe=0.2, max_drawdown_pct=-50.0, profit_factor=0.9)

    assert evaluate_thresholds(metrics, thresholds).passed
