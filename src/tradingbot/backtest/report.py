from __future__ import annotations

from pathlib import Path

import pandas as pd
import plotly.graph_objects as go

from tradingbot.backtest.engine import BacktestResult
from tradingbot.backtest.metrics import Metrics, sanity_warnings

_METRIC_ROWS: list[tuple[str, str]] = [
    ("total_return_pct", "Итоговая доходность"),
    ("cagr_pct", "CAGR"),
    ("sharpe", "Sharpe"),
    ("sortino", "Sortino"),
    ("max_drawdown_pct", "Max drawdown"),
    ("max_drawdown_duration_bars", "Длительность просадки, баров"),
    ("profit_factor", "Profit factor"),
    ("win_rate_pct", "Win rate"),
    ("expectancy", "Expectancy, USDT/сделка"),
    ("num_trades", "Число сделок"),
    ("avg_bars_in_position", "Среднее время в позиции, баров"),
]

_PCT_FIELDS = {"total_return_pct", "cagr_pct", "max_drawdown_pct", "win_rate_pct"}
_INT_FIELDS = {"max_drawdown_duration_bars", "num_trades"}


def _format_metric(name: str, value: float) -> str:
    if name in _INT_FIELDS:
        return str(int(value))
    if name in _PCT_FIELDS:
        return f"{value:.2f}%"
    return f"{value:.2f}"


def _equity_figure(equity: pd.Series) -> go.Figure:
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=equity.index, y=equity.values, mode="lines", name="Equity"))
    fig.update_layout(
        title="Equity curve", xaxis_title="Время", yaxis_title="USDT", template="plotly_white"
    )
    return fig


def _drawdown_figure(equity: pd.Series) -> go.Figure:
    drawdown = (equity / equity.cummax() - 1) * 100
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=drawdown.index, y=drawdown.values, mode="lines", fill="tozeroy", name="Drawdown"
        )
    )
    fig.update_layout(
        title="Просадка", xaxis_title="Время", yaxis_title="%", template="plotly_white"
    )
    return fig


def _pnl_histogram_figure(result: BacktestResult) -> go.Figure:
    pnl_values = [t.pnl for t in result.trades]
    fig = go.Figure()
    fig.add_trace(go.Histogram(x=pnl_values, nbinsx=40, name="PnL"))
    fig.update_layout(
        title="Распределение PnL по сделкам",
        xaxis_title="PnL, USDT",
        yaxis_title="Число сделок",
        template="plotly_white",
    )
    return fig


def _price_with_trades_figure(df: pd.DataFrame, result: BacktestResult) -> go.Figure:
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=df["open_time"], y=df["close"], mode="lines", name="Close", line={"color": "#888"}
        )
    )

    longs = [t for t in result.trades if t.side == "long"]
    shorts = [t for t in result.trades if t.side == "short"]
    if longs:
        fig.add_trace(
            go.Scatter(
                x=[t.entry_time for t in longs],
                y=[t.entry_price for t in longs],
                mode="markers",
                name="Long entry",
                marker={"symbol": "triangle-up", "color": "green", "size": 9},
            )
        )
    if shorts:
        fig.add_trace(
            go.Scatter(
                x=[t.entry_time for t in shorts],
                y=[t.entry_price for t in shorts],
                mode="markers",
                name="Short entry",
                marker={"symbol": "triangle-down", "color": "red", "size": 9},
            )
        )
    if result.trades:
        fig.add_trace(
            go.Scatter(
                x=[t.exit_time for t in result.trades],
                y=[t.exit_price for t in result.trades],
                mode="markers",
                name="Exit",
                marker={"symbol": "x", "color": "black", "size": 7},
            )
        )
    fig.update_layout(
        title="Сделки на графике цены",
        xaxis_title="Время",
        yaxis_title="Цена",
        template="plotly_white",
    )
    return fig


def render_backtest_report_html(
    result: BacktestResult,
    metrics: Metrics,
    df: pd.DataFrame,
    *,
    symbol: str,
    timeframe: str,
) -> str:
    warnings = sanity_warnings(metrics)
    warnings_block = (
        "<div class='warn'><strong>Проверьте на баг:</strong><ul>"
        + "".join(f"<li>{w}</li>" for w in warnings)
        + "</ul></div>"
        if warnings
        else ""
    )

    metrics_rows = "".join(
        f"<tr><td>{label}</td><td>{_format_metric(name, getattr(metrics, name))}</td></tr>"
        for name, label in _METRIC_ROWS
    )

    equity_html = _equity_figure(result.equity_curve).to_html(
        full_html=False, include_plotlyjs=True
    )
    drawdown_html = _drawdown_figure(result.equity_curve).to_html(
        full_html=False, include_plotlyjs=False
    )
    pnl_html = _pnl_histogram_figure(result).to_html(full_html=False, include_plotlyjs=False)
    price_html = _price_with_trades_figure(df, result).to_html(
        full_html=False, include_plotlyjs=False
    )

    return f"""<!doctype html>
<html lang="ru">
<head>
<meta charset="utf-8">
<title>Отчёт бэктеста: {symbol} {timeframe}</title>
<style>
:root {{ color-scheme: light; }}
body {{ font-family: system-ui, sans-serif; margin: 2rem; color: #1f2328; background: #ffffff; }}
table {{ border-collapse: collapse; margin: 1rem 0; }}
td, th {{ border: 1px solid #d0d7de; padding: 6px 14px; text-align: left; font-size: 14px; }}
.warn {{ background: #fff8c5; border: 1px solid #d4a72c; padding: 12px 16px; border-radius: 6px; }}
.chart {{ margin: 2rem 0; }}
</style>
</head>
<body>
<h1>Бэктест: {symbol} / {timeframe}</h1>
{warnings_block}
<table>{metrics_rows}</table>
<h2>Equity curve</h2>
<div class="chart">{equity_html}</div>
<h2>Просадка</h2>
<div class="chart">{drawdown_html}</div>
<h2>Распределение PnL по сделкам</h2>
<div class="chart">{pnl_html}</div>
<h2>Сделки на графике цены</h2>
<div class="chart">{price_html}</div>
</body>
</html>
"""


def write_backtest_report_html(
    result: BacktestResult,
    metrics: Metrics,
    df: pd.DataFrame,
    path: Path,
    *,
    symbol: str,
    timeframe: str,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    html = render_backtest_report_html(result, metrics, df, symbol=symbol, timeframe=timeframe)
    path.write_text(html, encoding="utf-8")
