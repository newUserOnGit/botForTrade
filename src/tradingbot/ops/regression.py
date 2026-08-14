from __future__ import annotations

import math
from dataclasses import dataclass

from tradingbot.backtest.metrics import Metrics
from tradingbot.ops.baseline import BaselineMetrics


@dataclass(frozen=True)
class MetricDeviation:
    name: str
    baseline: float
    actual: float
    tolerance_pct: float

    @property
    def within_tolerance(self) -> bool:
        if math.isinf(self.baseline) or math.isinf(self.actual):
            return self.baseline == self.actual
        if math.isnan(self.baseline) or math.isnan(self.actual):
            return False
        if self.baseline == 0:
            return abs(self.actual) <= max(self.tolerance_pct / 100, 1e-9)
        return abs(self.actual - self.baseline) / abs(self.baseline) <= self.tolerance_pct / 100


def compare_to_baseline(
    metrics: Metrics, baseline: BaselineMetrics, *, tolerance_pct: float
) -> list[MetricDeviation]:
    """Сравнение свежего бэктеста с зафиксированным в git baseline — щедрый допуск
    по умолчанию (см. cli.py::backtest_regression_check): это smoke-тест пайплайна
    для ежедневного CI ("данные всё ещё грузятся, стратегия всё ещё считается так
    же, метрики не разъехались на порядок"), не строгая статистика на один лишний
    день новых данных."""
    pairs: list[tuple[str, float, float]] = [
        ("total_return_pct", baseline.total_return_pct, metrics.total_return_pct),
        ("sharpe", baseline.sharpe, metrics.sharpe),
        ("max_drawdown_pct", baseline.max_drawdown_pct, metrics.max_drawdown_pct),
        ("profit_factor", baseline.profit_factor, metrics.profit_factor),
        ("num_trades", float(baseline.num_trades), float(metrics.num_trades)),
    ]
    return [
        MetricDeviation(name=name, baseline=b, actual=a, tolerance_pct=tolerance_pct)
        for name, b, a in pairs
    ]
