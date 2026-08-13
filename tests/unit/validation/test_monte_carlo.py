from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from tradingbot.backtest.engine import Trade
from tradingbot.validation.monte_carlo import run_monte_carlo


def _trade(pnl: float) -> Trade:
    ts = pd.Timestamp("2024-01-01T00:00:00Z")
    return Trade(
        side="long",
        entry_index=0,
        exit_index=1,
        entry_time=ts,
        exit_time=ts,
        entry_price=100.0,
        exit_price=100.0 + pnl,
        qty=1.0,
        fee=0.0,
        pnl=pnl,
    )


def test_monte_carlo_final_equity_independent_of_order() -> None:
    trades = [_trade(100.0), _trade(-50.0), _trade(200.0), _trade(-30.0)]
    result = run_monte_carlo(trades, initial_capital=10_000.0, num_simulations=200, seed=1)

    expected_final = 10_000.0 + sum(t.pnl for t in trades)
    assert result.original_final_equity == pytest.approx(expected_final)
    assert np.allclose(result.final_equity_samples, expected_final)


def test_monte_carlo_drawdown_varies_with_order() -> None:
    trades = [_trade(500.0), _trade(-400.0), _trade(500.0), _trade(-400.0)]
    result = run_monte_carlo(trades, initial_capital=10_000.0, num_simulations=500, seed=2)

    assert result.max_drawdown_pct_samples.min() != result.max_drawdown_pct_samples.max()


def test_monte_carlo_percentiles_are_sorted() -> None:
    trades = [_trade(pnl) for pnl in [50, -20, 80, -60, 30, -10, 100, -40]]
    result = run_monte_carlo(trades, initial_capital=10_000.0, num_simulations=500, seed=3)

    pcts = result.max_drawdown_pct_percentiles
    values = [pcts[p] for p in sorted(pcts)]
    assert values == sorted(values)


def test_monte_carlo_raises_on_empty_trades() -> None:
    with pytest.raises(ValueError, match="нет сделок"):
        run_monte_carlo([], initial_capital=10_000.0)
