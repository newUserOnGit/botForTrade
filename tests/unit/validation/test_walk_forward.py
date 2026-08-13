from __future__ import annotations

from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from tradingbot.backtest.engine import BacktestConfig, run_backtest
from tradingbot.backtest.metrics import compute_metrics
from tradingbot.strategy.ema_cross import EmaCrossParams, EmaCrossStrategy
from tradingbot.validation.walk_forward import _select_best_params, run_walk_forward


def _synthetic_df(n: int, seed: int = 7) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    close = 100 + np.cumsum(rng.normal(0.02, 1.0, size=n))
    idx = pd.date_range(pd.Timestamp("2022-01-01T00:00:00Z"), periods=n, freq="h")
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


def test_windows_do_not_overlap_and_slide_correctly() -> None:
    df = _synthetic_df(24 * 365 * 2)
    base = EmaCrossParams(fast_period=10, slow_period=30, trend_filter_period=50)
    config = BacktestConfig()

    result = run_walk_forward(
        df,
        param_grid=[base],
        timeframe="1h",
        backtest_config=config,
        train_months=6,
        test_months=2,
        indicator_buffer_bars=50,
    )

    assert len(result.windows) >= 2
    for w in result.windows:
        assert w.train_end == w.test_start
        assert w.train_start < w.train_end < w.test_end

    for prev, nxt in zip(result.windows, result.windows[1:], strict=False):
        assert nxt.test_start == prev.test_end


def test_combined_equity_compounds_across_windows() -> None:
    df = _synthetic_df(24 * 365 * 2)
    base = EmaCrossParams(fast_period=10, slow_period=30, trend_filter_period=50)
    initial_capital = 10_000.0
    config = BacktestConfig(initial_capital=initial_capital)

    result = run_walk_forward(
        df,
        param_grid=[base],
        timeframe="1h",
        backtest_config=config,
        train_months=6,
        test_months=2,
        indicator_buffer_bars=50,
    )

    assert result.combined_result is not None
    expected = initial_capital
    for w in result.windows:
        expected *= 1 + w.test_metrics.total_return_pct / 100
    assert result.combined_result.final_equity == pytest.approx(expected, rel=1e-6)


def test_select_best_params_picks_highest_in_sample_sharpe() -> None:
    df = _synthetic_df(24 * 200)
    params_a = EmaCrossParams(fast_period=5, slow_period=15, trend_filter_period=30)
    params_b = EmaCrossParams(fast_period=50, slow_period=100, trend_filter_period=150)
    config = BacktestConfig()

    best_params, _ = _select_best_params(
        df,
        [params_a, params_b],
        timeframe="1h",
        backtest_config=config,
        warmup_bars=150,
        min_trades=0,
    )

    cfg = replace(config, warmup_bars=150)
    metrics_a = compute_metrics(
        run_backtest(df, EmaCrossStrategy(params_a), config=cfg), timeframe="1h"
    )
    metrics_b = compute_metrics(
        run_backtest(df, EmaCrossStrategy(params_b), config=cfg), timeframe="1h"
    )
    expected_best = params_a if metrics_a.sharpe >= metrics_b.sharpe else params_b

    assert best_params == expected_best
