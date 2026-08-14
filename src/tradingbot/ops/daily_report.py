from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

from tradingbot.ops.baseline import BaselineMetrics, load_baseline_metrics
from tradingbot.ops.pnl import EquityChange, RealizedPnl, today_equity_change, today_realized_pnl


@dataclass(frozen=True)
class DailyReport:
    symbol: str
    mode: str
    generated_at: str
    equity_change: EquityChange
    realized: RealizedPnl
    baseline: BaselineMetrics | None

    @property
    def actual_pct(self) -> float | None:
        if self.equity_change.pnl is None or not self.equity_change.equity_start:
            return None
        return self.equity_change.pnl / self.equity_change.equity_start * 100

    @property
    def deviation_pct_points(self) -> float | None:
        """Фактическая доходность дня минус ожидаемая из CAGR бэктеста, в п.п. Не
        строгая статистика (один день — маленькая выборка, дневная доходность сильно
        шумит даже у рабочей стратегии), а грубый сигнал "не разъехалось ли живое
        исполнение с бэктестом на порядок" — резкое отклонение стоит посмотреть
        глазами, не автоматически считать поломкой на основании одного дня."""
        if self.actual_pct is None or self.baseline is None:
            return None
        return self.actual_pct - self.baseline.expected_daily_return_pct


def build_daily_report(
    db_path: Path, *, symbol: str, mode: str, baseline_path: Path
) -> DailyReport:
    return DailyReport(
        symbol=symbol,
        mode=mode,
        generated_at=datetime.now(UTC).isoformat(),
        equity_change=today_equity_change(db_path, mode=mode),
        realized=today_realized_pnl(db_path, symbol=symbol, mode=mode),
        baseline=load_baseline_metrics(baseline_path),
    )


def format_daily_report_text(report: DailyReport) -> str:
    lines = [f"Дневной отчёт {report.symbol} ({report.mode}) — {report.generated_at}"]

    if report.equity_change.pnl is None:
        lines.append("Нет снимков эквити за сегодня — недостаточно данных.")
    else:
        lines.append(
            f"Equity: {report.equity_change.equity_start:.2f} -> "
            f"{report.equity_change.equity_now:.2f} "
            f"({report.equity_change.pnl:+.2f}, {report.actual_pct:+.2f}%)"
        )

    lines.append(
        f"Закрытых сделок за день: {report.realized.num_trades}, "
        f"реализованный PnL: {report.realized.pnl:+.2f}"
    )

    if report.baseline is None:
        lines.append(
            "Бейзлайн бэктеста не найден — сравнение недоступно "
            "(запустите `tradingbot backtest run`)."
        )
    elif report.deviation_pct_points is not None:
        lines.append(
            f"Ожидание из бэктеста (CAGR {report.baseline.cagr_pct:.1f}%): "
            f"~{report.baseline.expected_daily_return_pct:+.3f}%/день, "
            f"отклонение сегодня: {report.deviation_pct_points:+.3f} п.п."
        )

    return "\n".join(lines)
