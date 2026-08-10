from __future__ import annotations

from pathlib import Path

from tradingbot.data.validator import DataQualityReport


def render_quality_report_html(report: DataQualityReport) -> str:
    verdict = "PASS" if report.is_clean else "FAIL"
    color = "#1a7f37" if report.is_clean else "#cf222e"

    gaps_rows = (
        "".join(
            f"<tr><td>{g.after}</td><td>{g.before}</td><td>{g.missing_candles}</td></tr>"
            for g in report.gaps
        )
        or "<tr><td colspan='3'>нет</td></tr>"
    )

    anomaly_rows = (
        "".join(
            f"<tr><td>{a.open_time}</td><td>{a.severity}</td><td>{a.reason}</td></tr>"
            for a in report.anomalies
        )
        or "<tr><td colspan='3'>нет</td></tr>"
    )

    shown_zero_vol = report.zero_volume_timestamps[:50]
    zero_vol = ", ".join(str(ts) for ts in shown_zero_vol) or "нет"
    if len(report.zero_volume_timestamps) > 50:
        zero_vol += f" … и ещё {len(report.zero_volume_timestamps) - 50}"

    return f"""<!doctype html>
<html lang="ru">
<head>
<meta charset="utf-8">
<title>Отчёт о качестве данных: {report.symbol} {report.timeframe}</title>
<style>
:root {{ color-scheme: light; }}
body {{ font-family: system-ui, sans-serif; margin: 2rem; color: #1f2328; background: #ffffff; }}
table {{ border-collapse: collapse; margin: 1rem 0; width: 100%; }}
td, th {{ border: 1px solid #d0d7de; padding: 6px 10px; text-align: left; font-size: 14px; }}
.verdict {{ font-size: 1.4rem; font-weight: 700; color: {color}; }}
.meta {{ color: #57606a; }}
</style>
</head>
<body>
<h1>Качество данных: {report.symbol} / {report.timeframe}</h1>
<p class="verdict">{verdict}</p>
<p class="meta">Свечей: {report.total_candles} | Период: {report.start} — {report.end}</p>
<p class="meta">
  Дубликатов: {report.duplicate_count} |
  Пропущено свечей (в гэпах): {report.missing_candles_total} |
  Аномалий: {len(report.anomalies)} |
  Нулевой объём: {len(report.zero_volume_timestamps)}
</p>

<h2>Пропуски ({len(report.gaps)})</h2>
<table><tr><th>После</th><th>До</th><th>Пропущено свечей</th></tr>{gaps_rows}</table>

<h2>Аномальные свечи ({len(report.anomalies)})</h2>
<p class="meta">structural — повреждённые данные (валит проверку). statistical — крупное, но
возможно настоящее движение рынка, требует ручного просмотра.</p>
<table><tr><th>Время</th><th>Тип</th><th>Причина</th></tr>{anomaly_rows}</table>

<h2>Свечи с нулевым объёмом ({len(report.zero_volume_timestamps)})</h2>
<p>{zero_vol}</p>
</body>
</html>
"""


def write_quality_report_html(report: DataQualityReport, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(render_quality_report_html(report), encoding="utf-8")
