from __future__ import annotations

from pathlib import Path

from tradingbot.backtest.metrics import Metrics
from tradingbot.ops.baseline import load_baseline_metrics, write_baseline_metrics


def _metrics(**overrides: float) -> Metrics:
    base: dict[str, float] = dict(
        total_return_pct=12.0,
        cagr_pct=36.5,
        sharpe=1.5,
        sortino=1.8,
        max_drawdown_pct=-15.0,
        max_drawdown_duration_bars=100,
        profit_factor=1.4,
        win_rate_pct=45.0,
        expectancy=2.0,
        num_trades=300,
        avg_bars_in_position=10.0,
    )
    base.update(overrides)
    return Metrics(**base)  # type: ignore[arg-type]


def test_load_baseline_metrics_returns_none_when_missing(tmp_path: Path) -> None:
    assert load_baseline_metrics(tmp_path / "missing.json") is None


def test_write_then_load_roundtrip(tmp_path: Path) -> None:
    path = tmp_path / "baseline.json"
    write_baseline_metrics(path, symbol="BTCUSDT", timeframe="1h", metrics=_metrics())

    baseline = load_baseline_metrics(path)

    assert baseline is not None
    assert baseline.symbol == "BTCUSDT"
    assert baseline.timeframe == "1h"
    assert baseline.cagr_pct == 36.5
    assert baseline.num_trades == 300


def test_expected_daily_return_pct_positive_cagr(tmp_path: Path) -> None:
    path = tmp_path / "baseline.json"
    write_baseline_metrics(path, symbol="BTCUSDT", timeframe="1h", metrics=_metrics(cagr_pct=36.5))
    baseline = load_baseline_metrics(path)
    assert baseline is not None

    assert 0.0 < baseline.expected_daily_return_pct < 1.0


def test_expected_daily_return_pct_nan_cagr_is_zero(tmp_path: Path) -> None:
    path = tmp_path / "baseline.json"
    write_baseline_metrics(
        path, symbol="BTCUSDT", timeframe="1h", metrics=_metrics(cagr_pct=float("nan"))
    )
    baseline = load_baseline_metrics(path)
    assert baseline is not None

    assert baseline.expected_daily_return_pct == 0.0


def test_write_baseline_metrics_creates_parent_dirs(tmp_path: Path) -> None:
    path = tmp_path / "nested" / "baseline.json"
    write_baseline_metrics(path, symbol="BTCUSDT", timeframe="1h", metrics=_metrics())

    assert path.exists()
