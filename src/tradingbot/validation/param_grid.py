from __future__ import annotations

from pydantic import ValidationError

from tradingbot.strategy.ema_cross import EmaCrossParams

DEFAULT_DELTAS: list[float] = [-0.2, -0.1, 0.0, 0.1, 0.2]


def build_param_grid(
    base: EmaCrossParams,
    *,
    fast_deltas: list[float] = DEFAULT_DELTAS,
    slow_deltas: list[float] = DEFAULT_DELTAS,
) -> list[tuple[float, float, EmaCrossParams]]:
    """2D-сетка вокруг базовых fast/slow_period (±10/20% и т.п.), trend_filter_period фиксирован.

    Используется и для sensitivity-heatmap, и как пространство поиска параметров на
    train-окне walk-forward — оба процесса работают в одном и том же пространстве параметров.
    Невалидные комбинации (например slow_period <= fast_period после округления) пропускаются.
    Возвращает (fast_delta, slow_delta, params) — дельты нужны, чтобы потом разложить
    результат в 2D-таблицу для heatmap.
    """
    grid: list[tuple[float, float, EmaCrossParams]] = []
    for fd in fast_deltas:
        fast = max(round(base.fast_period * (1 + fd)), 1)
        for sd in slow_deltas:
            slow = max(round(base.slow_period * (1 + sd)), 1)
            try:
                params = EmaCrossParams(
                    fast_period=fast,
                    slow_period=slow,
                    trend_filter_period=base.trend_filter_period,
                )
            except ValidationError:
                continue
            grid.append((fd, sd, params))
    return grid
