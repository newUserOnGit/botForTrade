from __future__ import annotations

import pandas as pd

from tradingbot.backtest.engine import BacktestConfig, Signal, run_backtest
from tradingbot.backtest.metrics import compute_metrics
from tradingbot.backtest.report import render_backtest_report_html


class AlwaysLongStrategy:
    def generate(self, df: pd.DataFrame, i: int) -> Signal:
        return "long"


def _make_df(n: int) -> pd.DataFrame:
    idx = pd.date_range(pd.Timestamp("2024-01-01T00:00:00Z"), periods=n, freq="h")
    close = [100.0 + i * 0.1 for i in range(n)]
    return pd.DataFrame(
        {
            "open_time": idx,
            "open": close,
            "high": [c + 1 for c in close],
            "low": [c - 1 for c in close],
            "close": close,
            "volume": [1.0] * n,
            "turnover": close,
        }
    )


def test_render_backtest_report_html_contains_key_sections() -> None:
    df = _make_df(50)
    result = run_backtest(df, AlwaysLongStrategy(), config=BacktestConfig())
    metrics = compute_metrics(result, timeframe="1h")

    html = render_backtest_report_html(result, metrics, df, symbol="BTCUSDT", timeframe="1h")

    assert "Бэктест: BTCUSDT / 1h" in html
    assert "Equity curve" in html
    assert "Просадка" in html
    assert "Сделки на графике цены" in html
