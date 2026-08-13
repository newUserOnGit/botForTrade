from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from tradingbot.backtest.engine import Trade

_PERCENTILES = (5, 25, 50, 75, 95)


@dataclass(frozen=True)
class MonteCarloResult:
    max_drawdown_pct_samples: np.ndarray
    final_equity_samples: np.ndarray
    original_max_drawdown_pct: float
    original_final_equity: float

    @property
    def max_drawdown_pct_percentiles(self) -> dict[int, float]:
        return {p: float(np.percentile(self.max_drawdown_pct_samples, p)) for p in _PERCENTILES}


def run_monte_carlo(
    trades: list[Trade],
    *,
    initial_capital: float,
    num_simulations: int = 1000,
    seed: int | None = None,
) -> MonteCarloResult:
    """Перемешивает порядок реализованных сделок num_simulations раз и считает распределение
    max drawdown / итогового капитала.

    Работает только с реализованным PnL сделок (та же последовательность исходов, другой
    порядок) — саму стратегию заново не гоняет. Отвечает на вопрос "насколько нам повезло
    с порядком сделок", а не "насколько хороша стратегия".
    """
    if not trades:
        raise ValueError("нет сделок для Monte Carlo симуляции")

    pnls = np.array([t.pnl for t in trades], dtype=float)
    rng = np.random.default_rng(seed)

    max_dd_samples = np.empty(num_simulations)
    final_equity_samples = np.empty(num_simulations)
    for i in range(num_simulations):
        shuffled = rng.permutation(pnls)
        max_dd_samples[i], final_equity_samples[i] = _drawdown_and_final(shuffled, initial_capital)

    original_dd, original_final = _drawdown_and_final(pnls, initial_capital)

    return MonteCarloResult(
        max_drawdown_pct_samples=max_dd_samples,
        final_equity_samples=final_equity_samples,
        original_max_drawdown_pct=original_dd,
        original_final_equity=original_final,
    )


def _drawdown_and_final(pnls: np.ndarray, initial_capital: float) -> tuple[float, float]:
    equity = initial_capital + np.cumsum(pnls)
    running_max = np.maximum.accumulate(np.concatenate(([initial_capital], equity)))[1:]
    drawdown = equity / running_max - 1
    return float(drawdown.min() * 100), float(equity[-1])
