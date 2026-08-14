from __future__ import annotations

from tradingbot.backtest.metrics import Metrics
from tradingbot.ops.baseline import BaselineMetrics
from tradingbot.ops.regression import compare_to_baseline


def _metrics(**overrides: float) -> Metrics:
    base: dict[str, float] = dict(
        total_return_pct=10.0,
        cagr_pct=20.0,
        sharpe=1.2,
        sortino=1.5,
        max_drawdown_pct=-10.0,
        max_drawdown_duration_bars=50,
        profit_factor=1.3,
        win_rate_pct=45.0,
        expectancy=1.0,
        num_trades=300,
        avg_bars_in_position=8.0,
    )
    base.update(overrides)
    return Metrics(**base)  # type: ignore[arg-type]


def _baseline(**overrides: float | int) -> BaselineMetrics:
    base: dict[str, float | int | str] = dict(
        symbol="BTCUSDT",
        timeframe="1h",
        generated_at="2026-01-01T00:00:00+00:00",
        total_return_pct=10.0,
        cagr_pct=20.0,
        sharpe=1.2,
        max_drawdown_pct=-10.0,
        profit_factor=1.3,
        num_trades=300,
    )
    base.update(overrides)
    return BaselineMetrics(**base)  # type: ignore[arg-type]


def test_identical_metrics_are_within_tolerance() -> None:
    deviations = compare_to_baseline(_metrics(), _baseline(), tolerance_pct=10.0)
    assert all(d.within_tolerance for d in deviations)


def test_small_drift_within_generous_tolerance() -> None:
    metrics = _metrics(sharpe=1.25, num_trades=302)
    deviations = compare_to_baseline(metrics, _baseline(), tolerance_pct=25.0)
    assert all(d.within_tolerance for d in deviations)


def test_large_drift_flagged_outside_tolerance() -> None:
    metrics = _metrics(sharpe=-2.0)
    deviations = compare_to_baseline(metrics, _baseline(), tolerance_pct=25.0)
    sharpe_dev = next(d for d in deviations if d.name == "sharpe")
    assert sharpe_dev.within_tolerance is False


def test_both_infinite_profit_factor_is_within_tolerance() -> None:
    metrics = _metrics(profit_factor=float("inf"))
    baseline = _baseline(profit_factor=float("inf"))
    deviations = compare_to_baseline(metrics, baseline, tolerance_pct=10.0)
    pf_dev = next(d for d in deviations if d.name == "profit_factor")
    assert pf_dev.within_tolerance is True


def test_one_infinite_profit_factor_is_outside_tolerance() -> None:
    metrics = _metrics(profit_factor=float("inf"))
    baseline = _baseline(profit_factor=1.3)
    deviations = compare_to_baseline(metrics, baseline, tolerance_pct=10.0)
    pf_dev = next(d for d in deviations if d.name == "profit_factor")
    assert pf_dev.within_tolerance is False


def test_zero_baseline_uses_absolute_tolerance() -> None:
    metrics = _metrics(max_drawdown_pct=-0.001)
    baseline = _baseline(max_drawdown_pct=0.0)
    deviations = compare_to_baseline(metrics, baseline, tolerance_pct=10.0)
    dd_dev = next(d for d in deviations if d.name == "max_drawdown_pct")
    assert dd_dev.within_tolerance is True
