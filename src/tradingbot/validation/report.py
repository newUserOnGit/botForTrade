from __future__ import annotations

from pathlib import Path

import plotly.graph_objects as go

from tradingbot.backtest.metrics import Metrics
from tradingbot.validation.monte_carlo import MonteCarloResult
from tradingbot.validation.sensitivity import SensitivityResult
from tradingbot.validation.verdict import ValidationVerdict
from tradingbot.validation.walk_forward import WalkForwardResult


def _verdict_block(verdict: ValidationVerdict) -> str:
    label = "PASS" if verdict.passed else "FAIL"
    color = "#1a7f37" if verdict.passed else "#cf222e"
    reasons_html = (
        "<ul>" + "".join(f"<li>{r}</li>" for r in verdict.reasons) + "</ul>"
        if verdict.reasons
        else ""
    )
    return f'<p class="verdict" style="color:{color}">{label}</p>{reasons_html}'


def _summary_table_html(wf_result: WalkForwardResult) -> str:
    table = wf_result.summary_table()
    if table.empty:
        return "<p>Недостаточно истории для walk-forward-окон.</p>"
    header = "".join(f"<th>{col}</th>" for col in table.columns)
    rows = "".join(
        "<tr>" + "".join(f"<td>{v}</td>" for v in row) + "</tr>"
        for row in table.itertuples(index=False)
    )
    return f"<table><tr>{header}</tr>{rows}</table>"


def _combined_equity_figure(wf_result: WalkForwardResult) -> go.Figure:
    fig = go.Figure()
    if wf_result.combined_result is not None:
        equity = wf_result.combined_result.equity_curve
        fig.add_trace(go.Scatter(x=equity.index, y=equity.values, mode="lines", name="OOS equity"))
    fig.update_layout(
        title="Сшитая out-of-sample equity curve (walk-forward)",
        xaxis_title="Время",
        yaxis_title="USDT",
        template="plotly_white",
    )
    return fig


def _sensitivity_heatmap_figure(sens_result: SensitivityResult) -> go.Figure:
    pivot = sens_result.as_heatmap("sharpe")
    fig = go.Figure(
        data=go.Heatmap(
            z=pivot.values,
            x=[str(c) for c in pivot.columns],
            y=[str(r) for r in pivot.index],
            colorscale="RdYlGn",
            zmid=0,
            colorbar={"title": "Sharpe"},
        )
    )
    fig.update_layout(
        title="Чувствительность Sharpe к fast/slow_period",
        xaxis_title="slow_period",
        yaxis_title="fast_period",
        template="plotly_white",
    )
    return fig


def _monte_carlo_figure(mc_result: MonteCarloResult) -> go.Figure:
    fig = go.Figure()
    fig.add_trace(go.Histogram(x=mc_result.max_drawdown_pct_samples, nbinsx=40, name="Max DD, %"))
    fig.add_vline(
        x=mc_result.original_max_drawdown_pct,
        line_color="#cf222e",
        annotation_text="фактический порядок сделок",
    )
    fig.update_layout(
        title="Monte Carlo: распределение max drawdown при перемешивании сделок",
        xaxis_title="Max drawdown, %",
        yaxis_title="Число симуляций",
        template="plotly_white",
    )
    return fig


def render_validation_report_html(
    *,
    symbol: str,
    timeframe: str,
    verdict: ValidationVerdict,
    combined_metrics: Metrics,
    wf_result: WalkForwardResult,
    sens_result: SensitivityResult,
    mc_result: MonteCarloResult,
) -> str:
    overfit_html = (
        "<div class='warn'><strong>Возможен оверфит:</strong> результат живёт в узкой "
        "окрестности базовых параметров — соседние комбинации в сетке заметно хуже.</div>"
        if sens_result.is_overfit
        else ""
    )

    mc_pcts = mc_result.max_drawdown_pct_percentiles
    mc_table = "".join(
        f"<tr><td>p{p}</td><td>{v:.2f}%</td></tr>" for p, v in sorted(mc_pcts.items())
    )

    metrics_rows = "".join(
        f"<tr><td>{label}</td><td>{value}</td></tr>"
        for label, value in [
            ("Сделок (OOS)", combined_metrics.num_trades),
            ("Sharpe (OOS)", f"{combined_metrics.sharpe:.2f}"),
            ("Sortino (OOS)", f"{combined_metrics.sortino:.2f}"),
            ("Max drawdown (OOS)", f"{combined_metrics.max_drawdown_pct:.2f}%"),
            ("Profit factor (OOS)", f"{combined_metrics.profit_factor:.2f}"),
            ("Win rate (OOS)", f"{combined_metrics.win_rate_pct:.2f}%"),
            ("Итоговая доходность (OOS)", f"{combined_metrics.total_return_pct:.2f}%"),
        ]
    )

    equity_html = _combined_equity_figure(wf_result).to_html(full_html=False, include_plotlyjs=True)
    heatmap_html = _sensitivity_heatmap_figure(sens_result).to_html(
        full_html=False, include_plotlyjs=False
    )
    mc_html = _monte_carlo_figure(mc_result).to_html(full_html=False, include_plotlyjs=False)

    return f"""<!doctype html>
<html lang="ru">
<head>
<meta charset="utf-8">
<title>Отчёт валидации: {symbol} {timeframe}</title>
<style>
:root {{ color-scheme: light; }}
body {{ font-family: system-ui, sans-serif; margin: 2rem; color: #1f2328; background: #ffffff; }}
table {{ border-collapse: collapse; margin: 1rem 0; }}
td, th {{ border: 1px solid #d0d7de; padding: 6px 12px; text-align: left; font-size: 13px; }}
.verdict {{ font-size: 1.6rem; font-weight: 700; }}
.warn {{ background: #fff8c5; border: 1px solid #d4a72c; padding: 12px 16px; border-radius: 6px; }}
.chart {{ margin: 2rem 0; }}
</style>
</head>
<body>
<h1>Валидация: {symbol} / {timeframe}</h1>
{_verdict_block(verdict)}
{overfit_html}

<h2>Метрики out-of-sample (сшитый walk-forward)</h2>
<table>{metrics_rows}</table>

<h2>Walk-forward: сводная таблица по окнам</h2>
{_summary_table_html(wf_result)}

<h2>OOS equity curve</h2>
<div class="chart">{equity_html}</div>

<h2>Чувствительность к параметрам</h2>
<div class="chart">{heatmap_html}</div>

<h2>Monte Carlo: распределение max drawdown</h2>
<div class="chart">{mc_html}</div>
<table>
<tr><th>Перцентиль</th><th>Max drawdown</th></tr>
{mc_table}
<tr><td>фактический порядок</td><td>{mc_result.original_max_drawdown_pct:.2f}%</td></tr>
</table>
</body>
</html>
"""


def write_validation_report_html(
    path: Path,
    *,
    symbol: str,
    timeframe: str,
    verdict: ValidationVerdict,
    combined_metrics: Metrics,
    wf_result: WalkForwardResult,
    sens_result: SensitivityResult,
    mc_result: MonteCarloResult,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    html = render_validation_report_html(
        symbol=symbol,
        timeframe=timeframe,
        verdict=verdict,
        combined_metrics=combined_metrics,
        wf_result=wf_result,
        sens_result=sens_result,
        mc_result=mc_result,
    )
    path.write_text(html, encoding="utf-8")
