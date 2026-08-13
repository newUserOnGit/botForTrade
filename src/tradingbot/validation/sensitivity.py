from __future__ import annotations

from dataclasses import dataclass, field

import pandas as pd

from tradingbot.backtest.engine import BacktestConfig, run_backtest
from tradingbot.backtest.metrics import compute_metrics
from tradingbot.strategy.ema_cross import EmaCrossParams, EmaCrossStrategy
from tradingbot.validation.param_grid import DEFAULT_DELTAS, build_param_grid


@dataclass(frozen=True)
class SensitivityCell:
    fast_delta: float
    slow_delta: float
    fast_period: int
    slow_period: int
    sharpe: float
    total_return_pct: float
    max_drawdown_pct: float
    num_trades: int
    is_base: bool


@dataclass(frozen=True)
class SensitivityResult:
    cells: list[SensitivityCell] = field(default_factory=list)
    base_sharpe: float = 0.0
    is_overfit: bool = False

    def as_heatmap(self, metric: str = "sharpe") -> pd.DataFrame:
        """Пивот-таблица fast_period (строки) x slow_period (столбцы) для heatmap."""
        rows = [
            {
                "fast_period": c.fast_period,
                "slow_period": c.slow_period,
                "value": getattr(c, metric),
            }
            for c in self.cells
        ]
        df = pd.DataFrame(rows)
        return df.pivot_table(index="fast_period", columns="slow_period", values="value")


def run_sensitivity_analysis(
    df: pd.DataFrame,
    base_params: EmaCrossParams,
    *,
    timeframe: str,
    backtest_config: BacktestConfig,
    fast_deltas: list[float] = DEFAULT_DELTAS,
    slow_deltas: list[float] = DEFAULT_DELTAS,
    robust_neighbor_frac: float = 0.5,
    robust_neighbor_threshold: float = 0.5,
) -> SensitivityResult:
    """Прогоняет бэктест по сетке параметров вокруг base_params и решает, не переобучена ли
    стратегия под конкретную точку.

    Эвристика переобучения: смотрим на все соседние ячейки сетки (кроме самой базовой точки).
    Если базовый Sharpe положительный, но меньше robust_neighbor_frac (по умолчанию половины)
    соседей сохраняют хотя бы robust_neighbor_threshold (по умолчанию половину) от базового
    Sharpe — результат живёт в узкой точке, помечаем как переобучение. Это осознанное
    упрощение: строгая проверка переобучения (walk-forward analysis, PBO) реализована отдельно
    в validation.walk_forward — sensitivity здесь даёт быстрый, наглядный первый сигнал.
    """
    grid = build_param_grid(base_params, fast_deltas=fast_deltas, slow_deltas=slow_deltas)

    cells: list[SensitivityCell] = []
    base_sharpe = 0.0
    for fd, sd, params in grid:
        strategy = EmaCrossStrategy(params)
        result = run_backtest(df, strategy, config=backtest_config)
        metrics = compute_metrics(result, timeframe=timeframe)
        is_base = fd == 0.0 and sd == 0.0
        if is_base:
            base_sharpe = metrics.sharpe
        cells.append(
            SensitivityCell(
                fast_delta=fd,
                slow_delta=sd,
                fast_period=params.fast_period,
                slow_period=params.slow_period,
                sharpe=metrics.sharpe,
                total_return_pct=metrics.total_return_pct,
                max_drawdown_pct=metrics.max_drawdown_pct,
                num_trades=metrics.num_trades,
                is_base=is_base,
            )
        )

    is_overfit = _check_overfit(cells, base_sharpe, robust_neighbor_frac, robust_neighbor_threshold)
    return SensitivityResult(cells=cells, base_sharpe=base_sharpe, is_overfit=is_overfit)


def _check_overfit(
    cells: list[SensitivityCell],
    base_sharpe: float,
    robust_neighbor_frac: float,
    robust_neighbor_threshold: float,
) -> bool:
    if base_sharpe <= 0:
        return False
    neighbors = [c for c in cells if not c.is_base]
    if not neighbors:
        return False
    robust = sum(1 for c in neighbors if c.sharpe >= robust_neighbor_threshold * base_sharpe)
    return (robust / len(neighbors)) < robust_neighbor_frac
