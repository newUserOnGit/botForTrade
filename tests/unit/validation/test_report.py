from __future__ import annotations

import pandas as pd

from tradingbot.backtest.engine import BacktestResult, Trade
from tradingbot.backtest.metrics import compute_metrics
from tradingbot.validation.monte_carlo import run_monte_carlo
from tradingbot.validation.report import render_validation_report_html
from tradingbot.validation.sensitivity import SensitivityCell, SensitivityResult
from tradingbot.validation.verdict import evaluate_thresholds
from tradingbot.validation.walk_forward import WalkForwardResult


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


def test_render_validation_report_html_contains_key_sections() -> None:
    idx = pd.date_range(pd.Timestamp("2024-01-01T00:00:00Z"), periods=5, freq="h")
    equity = pd.Series([10_000.0, 10_100.0, 10_050.0, 10_200.0, 10_150.0], index=idx, name="equity")
    trades = [_trade(100.0), _trade(-50.0), _trade(200.0)]
    combined_result = BacktestResult(equity_curve=equity, trades=trades, final_equity=10_150.0)
    combined_metrics = compute_metrics(combined_result, timeframe="1h")

    wf_result = WalkForwardResult(windows=[], combined_result=combined_result)
    sens_result = SensitivityResult(
        cells=[
            SensitivityCell(0.0, 0.0, 20, 50, 1.0, 10.0, -10.0, 30, True),
            SensitivityCell(0.1, 0.1, 22, 55, 0.8, 8.0, -12.0, 28, False),
        ],
        base_sharpe=1.0,
        is_overfit=False,
    )
    mc_result = run_monte_carlo(trades, initial_capital=10_000.0, num_simulations=50, seed=1)
    verdict = evaluate_thresholds(combined_metrics)

    html = render_validation_report_html(
        symbol="BTCUSDT",
        timeframe="1h",
        verdict=verdict,
        combined_metrics=combined_metrics,
        wf_result=wf_result,
        sens_result=sens_result,
        mc_result=mc_result,
    )

    assert "Валидация: BTCUSDT / 1h" in html
    assert "OOS equity curve" in html
    assert "Чувствительность к параметрам" in html
    assert "Monte Carlo" in html
