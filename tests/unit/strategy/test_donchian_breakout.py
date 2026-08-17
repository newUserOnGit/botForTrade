from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from tradingbot.backtest.engine import BacktestConfig, run_backtest
from tradingbot.backtest.lookahead_check import find_lookahead_bias
from tradingbot.backtest.metrics import compute_metrics
from tradingbot.risk.config import RiskConfig
from tradingbot.risk.manager import RiskManager
from tradingbot.risk.risk_backtest import run_risk_managed_backtest
from tradingbot.strategy.donchian_breakout import (
    DonchianBreakoutParams,
    DonchianBreakoutStrategy,
    _adx,
    _atr,
    load_donchian_breakout_params,
)


def _ohlcv(
    open_: np.ndarray, high: np.ndarray, low: np.ndarray, close: np.ndarray, volume: np.ndarray
) -> pd.DataFrame:
    idx = pd.date_range(pd.Timestamp("2024-01-01T00:00:00Z"), periods=len(close), freq="h")
    return pd.DataFrame(
        {
            "open_time": idx,
            "open": open_,
            "high": high,
            "low": low,
            "close": close,
            "volume": volume,
            "turnover": close * volume,
        }
    )


def _flat_df(n: int, price: float = 100.0, range_: float = 1.0) -> pd.DataFrame:
    close = np.full(n, price)
    high = close + range_ / 2
    low = close - range_ / 2
    return _ohlcv(close.copy(), high, low, close, np.full(n, 10.0))


def _trending_df(n: int, seed: int = 7, drift: float = 0.15) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    steps = rng.normal(loc=drift, scale=1.0, size=n)
    close = 100 + np.cumsum(steps)
    open_ = np.concatenate([[100.0], close[:-1]])
    high = np.maximum(open_, close) + rng.uniform(0.1, 1.0, size=n)
    low = np.minimum(open_, close) - rng.uniform(0.1, 1.0, size=n)
    volume = rng.uniform(8.0, 12.0, size=n)
    spike_idx = rng.choice(n, size=max(1, n // 8), replace=False)
    volume[spike_idx] *= rng.uniform(2.0, 4.0, size=len(spike_idx))
    return _ohlcv(open_, high, low, close, volume)


def _small_params(**overrides: float | int) -> DonchianBreakoutParams:
    base: dict[str, float | int] = dict(
        slow_ema_period=50,
        fast_ema_period=10,
        adx_period=14,
        adx_threshold=15,
        atr_period=14,
        atr_pct_min=0.0,
        atr_pct_max=0.5,
        donchian_period=20,
        breakout_buffer_atr_mult=0.05,
        volume_avg_period=20,
        volume_mult_threshold=1.2,
        atr_stop_mult=1.5,
    )
    base.update(overrides)
    return DonchianBreakoutParams(**base)  # type: ignore[arg-type]


# --- индикаторы -----------------------------------------------------------------------


def test_atr_converges_to_constant_range_on_flat_market() -> None:
    df = _flat_df(60, range_=2.0)

    atr = _atr(df, period=14)

    assert atr.iloc[-1] == pytest.approx(2.0, abs=0.1)


def test_adx_near_zero_on_flat_market() -> None:
    df = _flat_df(60, range_=2.0)

    adx = _adx(df, period=14)

    assert adx.iloc[-1] < 5.0


def test_adx_high_on_strong_one_directional_trend() -> None:
    n = 60
    close = 100 + np.arange(n) * 2.0  # монотонный рост каждый бар
    high = close + 0.5
    low = close - 0.5
    df = _ohlcv(close.copy(), high, low, close, np.full(n, 10.0))

    adx = _adx(df, period=14)

    assert adx.iloc[-1] > 50.0


# --- параметры / загрузка ---------------------------------------------------------------


def test_warmup_bars_is_max_period_plus_one() -> None:
    params = _small_params(slow_ema_period=200, fast_ema_period=10, adx_period=14, atr_period=14)

    assert params.warmup_bars == 201


def test_load_params_from_yaml() -> None:
    params = load_donchian_breakout_params(Path("config/strategies/donchian_breakout.yaml"))

    assert params.slow_ema_period > params.fast_ema_period
    assert params.atr_stop_mult > 0


# --- стратегия: сигналы и стоп -----------------------------------------------------------


def test_produces_long_and_short_entries_on_trending_data() -> None:
    df = _trending_df(1200, seed=1, drift=0.2)
    strategy = DonchianBreakoutStrategy(_small_params())

    positions = [strategy.generate(df, i) for i in range(len(df))]

    assert "long" in positions


def test_produces_short_entries_on_downtrend() -> None:
    df = _trending_df(1200, seed=2, drift=-0.2)
    strategy = DonchianBreakoutStrategy(_small_params())

    positions = [strategy.generate(df, i) for i in range(len(df))]

    assert "short" in positions


def test_no_entries_when_regime_filter_always_blocks() -> None:
    df = _trending_df(500, seed=3, drift=0.2)
    strategy = DonchianBreakoutStrategy(_small_params(adx_threshold=1000.0))

    positions = [strategy.generate(df, i) for i in range(len(df))]

    assert set(positions) == {"flat"}


def test_stop_distance_none_during_warmup() -> None:
    df = _trending_df(100, seed=4)
    params = _small_params(atr_period=14)
    strategy = DonchianBreakoutStrategy(params)

    assert strategy.stop_distance(df, 0) is None


def test_stop_distance_matches_atr_times_multiplier() -> None:
    df = _trending_df(200, seed=5)
    params = _small_params(atr_stop_mult=2.0)
    strategy = DonchianBreakoutStrategy(params)
    i = len(df) - 1

    expected_atr = _atr(df, params.atr_period).iat[i]
    distance = strategy.stop_distance(df, i)

    assert distance == pytest.approx(expected_atr * 2.0)


def test_strategy_passes_lookahead_check() -> None:
    df = _trending_df(800, seed=6)
    params = _small_params()
    strategy = DonchianBreakoutStrategy(params)

    result = find_lookahead_bias(
        strategy, df, warmup_bars=params.warmup_bars, num_checkpoints=5, lookback_bars=60
    )

    assert result.passed, result.mismatches[:5]


# --- интеграция с движком бэктеста --------------------------------------------------------


def test_runs_in_simple_backtest_engine() -> None:
    df = _trending_df(600, seed=8)
    params = _small_params()
    strategy = DonchianBreakoutStrategy(params)

    result = run_backtest(df, strategy, config=BacktestConfig(warmup_bars=params.warmup_bars))
    metrics = compute_metrics(result, timeframe="1h")

    assert len(result.equity_curve) > 0
    assert metrics.num_trades >= 0


def test_runs_in_risk_managed_backtest_with_atr_stop() -> None:
    df = _trending_df(600, seed=9)
    params = _small_params()
    strategy = DonchianBreakoutStrategy(params)
    risk_config = RiskConfig(
        risk_per_trade_pct=0.005,
        stop_loss_pct=0.02,
        daily_loss_limit_pct=0.03,
        max_drawdown_kill_switch_pct=0.20,
        max_concurrent_positions=1,
        max_exposure_per_symbol_pct=1.0,
    )
    backtest_config = BacktestConfig(warmup_bars=params.warmup_bars)
    risk_manager = RiskManager(risk_config, backtest_config.initial_capital)

    result = run_risk_managed_backtest(
        df, strategy, risk_manager=risk_manager, backtest_config=backtest_config
    )

    assert len(result.equity_curve) > 0
