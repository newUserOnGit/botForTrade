from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import pandas as pd

from tradingbot.backtest.engine import BacktestResult
from tradingbot.data.interval import timeframe_delta

_DAYS_PER_YEAR = 365


def periods_per_year(timeframe: str) -> float:
    delta = timeframe_delta(timeframe)
    return (_DAYS_PER_YEAR * 24 * 3600) / delta.total_seconds()


@dataclass(frozen=True)
class Metrics:
    total_return_pct: float
    cagr_pct: float
    sharpe: float
    sortino: float
    max_drawdown_pct: float
    max_drawdown_duration_bars: int
    profit_factor: float
    win_rate_pct: float
    expectancy: float
    num_trades: int
    avg_bars_in_position: float


def compute_metrics(
    result: BacktestResult, *, timeframe: str, risk_free_rate: float = 0.0
) -> Metrics:
    """Считает метрики бэктеста по equity curve (mark-to-market) и списку закрытых сделок."""
    equity = result.equity_curve
    if len(equity) < 2:
        raise ValueError("equity_curve слишком короткая для расчёта метрик")

    initial = float(equity.iloc[0])
    final = float(equity.iloc[-1])
    total_return_pct = (final / initial - 1) * 100 if initial else 0.0

    ppy = periods_per_year(timeframe)
    years = (len(equity) - 1) / ppy if ppy else 0.0
    if initial > 0 and final > 0 and years > 0:
        cagr_pct = ((final / initial) ** (1 / years) - 1) * 100
    else:
        cagr_pct = float("nan")

    bar_returns = equity.pct_change().dropna()
    sharpe = _annualized_sharpe(bar_returns, ppy, risk_free_rate)
    sortino = _annualized_sortino(bar_returns, ppy, risk_free_rate)

    drawdown = equity / equity.cummax() - 1
    max_drawdown_pct = float(drawdown.min() * 100)
    max_drawdown_duration_bars = _max_drawdown_duration(drawdown)

    trades = result.trades
    num_trades = len(trades)
    wins = [t for t in trades if t.pnl > 0]
    losses = [t for t in trades if t.pnl <= 0]
    win_rate_pct = (len(wins) / num_trades * 100) if num_trades else 0.0

    gross_profit = sum(t.pnl for t in wins)
    gross_loss = abs(sum(t.pnl for t in losses))
    if gross_loss > 0:
        profit_factor = gross_profit / gross_loss
    else:
        profit_factor = float("inf") if gross_profit > 0 else 0.0

    expectancy = (sum(t.pnl for t in trades) / num_trades) if num_trades else 0.0
    avg_bars_in_position = sum(t.bars_held for t in trades) / num_trades if num_trades else 0.0

    return Metrics(
        total_return_pct=total_return_pct,
        cagr_pct=cagr_pct,
        sharpe=sharpe,
        sortino=sortino,
        max_drawdown_pct=max_drawdown_pct,
        max_drawdown_duration_bars=max_drawdown_duration_bars,
        profit_factor=profit_factor,
        win_rate_pct=win_rate_pct,
        expectancy=expectancy,
        num_trades=num_trades,
        avg_bars_in_position=avg_bars_in_position,
    )


def _annualized_sharpe(bar_returns: pd.Series, ppy: float, risk_free_rate: float) -> float:
    if len(bar_returns) < 2:
        return 0.0
    excess = bar_returns - risk_free_rate / ppy
    std = excess.std()
    if not std or math.isnan(std):
        return 0.0
    return float(excess.mean() / std * np.sqrt(ppy))


def _annualized_sortino(bar_returns: pd.Series, ppy: float, risk_free_rate: float) -> float:
    if len(bar_returns) < 2:
        return 0.0
    excess = bar_returns - risk_free_rate / ppy
    downside_std = excess[excess < 0].std()
    if not downside_std or math.isnan(downside_std):
        return 0.0
    return float(excess.mean() / downside_std * np.sqrt(ppy))


def _max_drawdown_duration(drawdown: pd.Series) -> int:
    max_duration = 0
    current = 0
    for value in drawdown:
        if value < 0:
            current += 1
            max_duration = max(max_duration, current)
        else:
            current = 0
    return max_duration


def sanity_warnings(metrics: Metrics) -> list[str]:
    """Sharpe > 3 или просадка < 5% на бэктесте — по правилам проекта считается багом."""
    warnings: list[str] = []
    if metrics.num_trades > 0 and metrics.sharpe > 3:
        warnings.append(
            f"Sharpe {metrics.sharpe:.2f} > 3 — подозрительно хорошо для реальной стратегии. "
            "Скорее всего баг: look-ahead bias, ошибка в комиссиях/проскальзывании или в сайзинге."
        )
    if metrics.num_trades > 0 and abs(metrics.max_drawdown_pct) < 5:
        warnings.append(
            f"Максимальная просадка {metrics.max_drawdown_pct:.2f}% — подозрительно мало. "
            "Проверьте, не подглядывает ли стратегия в будущее и правильно ли считается equity."
        )
    return warnings
