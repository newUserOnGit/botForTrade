from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from tradingbot.backtest.engine import BacktestConfig, run_backtest
from tradingbot.backtest.lookahead_check import find_lookahead_bias
from tradingbot.backtest.metrics import compute_metrics
from tradingbot.strategy.ema_cross import EmaCrossParams, EmaCrossStrategy, load_ema_cross_params


def _trending_df(n: int, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    steps = rng.normal(loc=0.05, scale=1.0, size=n)
    close = 100 + np.cumsum(steps)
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


def test_params_reject_non_increasing_periods() -> None:
    with pytest.raises(ValueError, match="slow_period"):
        EmaCrossParams(fast_period=50, slow_period=20, trend_filter_period=200)
    with pytest.raises(ValueError, match="trend_filter_period"):
        EmaCrossParams(fast_period=20, slow_period=50, trend_filter_period=50)


def test_params_accept_valid_periods() -> None:
    params = EmaCrossParams(fast_period=20, slow_period=50, trend_filter_period=200)
    assert params.fast_period == 20
    assert params.slow_period == 50
    assert params.trend_filter_period == 200


def test_load_params_from_yaml() -> None:
    params = load_ema_cross_params(Path("config/strategies/example_ma_cross.yaml"))
    assert params.fast_period < params.slow_period < params.trend_filter_period


def test_strategy_produces_long_entries_in_uptrend() -> None:
    df = _trending_df(1000)
    params = EmaCrossParams(fast_period=10, slow_period=30, trend_filter_period=100)
    strategy = EmaCrossStrategy(params)

    positions = [strategy.generate(df, i) for i in range(len(df))]

    assert "long" in positions


def test_strategy_passes_lookahead_check() -> None:
    df = _trending_df(1500)
    params = EmaCrossParams(fast_period=10, slow_period=30, trend_filter_period=100)
    strategy = EmaCrossStrategy(params)

    result = find_lookahead_bias(strategy, df, warmup_bars=100, num_checkpoints=5, lookback_bars=50)

    assert result.passed, result.mismatches[:5]


def test_ema_cross_strategy_runs_in_backtest_engine() -> None:
    df = _trending_df(500)
    params = EmaCrossParams(fast_period=10, slow_period=30, trend_filter_period=100)
    strategy = EmaCrossStrategy(params)

    result = run_backtest(df, strategy, config=BacktestConfig(warmup_bars=100))
    metrics = compute_metrics(result, timeframe="1h")

    assert len(result.equity_curve) > 0
    assert metrics.num_trades >= 0
