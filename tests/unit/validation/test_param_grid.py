from __future__ import annotations

from tradingbot.strategy.ema_cross import EmaCrossParams
from tradingbot.validation.param_grid import build_param_grid


def test_grid_contains_base_point() -> None:
    base = EmaCrossParams(fast_period=20, slow_period=50, trend_filter_period=200)
    grid = build_param_grid(base, fast_deltas=[-0.1, 0.0, 0.1], slow_deltas=[-0.1, 0.0, 0.1])

    base_cells = [params for fd, sd, params in grid if fd == 0.0 and sd == 0.0]
    assert len(base_cells) == 1
    assert base_cells[0] == base


def test_grid_skips_invalid_combinations() -> None:
    base = EmaCrossParams(fast_period=20, slow_period=22, trend_filter_period=200)
    grid = build_param_grid(base, fast_deltas=[0.0], slow_deltas=[-0.5, 0.0])

    assert all(params.slow_period > params.fast_period for _, _, params in grid)
    assert len(grid) < 2


def test_grid_trend_filter_fixed() -> None:
    base = EmaCrossParams(fast_period=20, slow_period=50, trend_filter_period=200)
    grid = build_param_grid(base, fast_deltas=[-0.1, 0.1], slow_deltas=[-0.1, 0.1])

    assert grid
    assert all(params.trend_filter_period == 200 for _, _, params in grid)
