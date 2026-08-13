from __future__ import annotations

import numpy as np
import pandas as pd

from tradingbot.backtest.engine import BacktestConfig
from tradingbot.strategy.ema_cross import EmaCrossParams
from tradingbot.validation.sensitivity import (
    SensitivityCell,
    _check_overfit,
    run_sensitivity_analysis,
)


def _cell(fd: float, sd: float, sharpe: float, is_base: bool = False) -> SensitivityCell:
    return SensitivityCell(
        fast_delta=fd,
        slow_delta=sd,
        fast_period=10,
        slow_period=30,
        sharpe=sharpe,
        total_return_pct=0.0,
        max_drawdown_pct=-10.0,
        num_trades=50,
        is_base=is_base,
    )


def test_check_overfit_flags_narrow_peak() -> None:
    base = _cell(0.0, 0.0, sharpe=2.0, is_base=True)
    neighbors = [_cell(fd, sd, sharpe=0.1) for fd in (-0.1, 0.1) for sd in (-0.1, 0.1)]

    assert _check_overfit(
        [base, *neighbors], 2.0, robust_neighbor_frac=0.5, robust_neighbor_threshold=0.5
    )


def test_check_overfit_does_not_flag_robust_result() -> None:
    base = _cell(0.0, 0.0, sharpe=2.0, is_base=True)
    neighbors = [_cell(fd, sd, sharpe=1.8) for fd in (-0.1, 0.1) for sd in (-0.1, 0.1)]

    assert not _check_overfit(
        [base, *neighbors], 2.0, robust_neighbor_frac=0.5, robust_neighbor_threshold=0.5
    )


def test_check_overfit_skips_non_positive_base() -> None:
    cells = [_cell(0.0, 0.0, sharpe=-0.5, is_base=True), _cell(0.1, 0.1, sharpe=-2.0)]

    assert not _check_overfit(cells, -0.5, robust_neighbor_frac=0.5, robust_neighbor_threshold=0.5)


def _trending_df(n: int, seed: int = 1) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    close = 100 + np.cumsum(rng.normal(0.05, 1.0, size=n))
    idx = pd.date_range(pd.Timestamp("2024-01-01T00:00:00Z"), periods=n, freq="h")
    return pd.DataFrame(
        {
            "open_time": idx,
            "open": close,
            "high": close + 0.5,
            "low": close - 0.5,
            "close": close,
            "volume": 1.0,
            "turnover": close,
        }
    )


def test_run_sensitivity_analysis_smoke() -> None:
    df = _trending_df(1500)
    base = EmaCrossParams(fast_period=10, slow_period=30, trend_filter_period=100)
    config = BacktestConfig(warmup_bars=100)

    result = run_sensitivity_analysis(
        df,
        base,
        timeframe="1h",
        backtest_config=config,
        fast_deltas=[-0.1, 0.0, 0.1],
        slow_deltas=[-0.1, 0.0, 0.1],
    )

    assert len(result.cells) == 9
    assert any(c.is_base for c in result.cells)
    heatmap = result.as_heatmap("sharpe")
    assert heatmap.shape[0] > 0
    assert heatmap.shape[1] > 0
