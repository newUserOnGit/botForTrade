from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path

from tradingbot.backtest.metrics import Metrics


@dataclass(frozen=True)
class BaselineMetrics:
    symbol: str
    timeframe: str
    generated_at: str
    total_return_pct: float
    cagr_pct: float
    sharpe: float
    max_drawdown_pct: float
    profit_factor: float
    num_trades: int

    @property
    def expected_daily_return_pct(self) -> float:
        """Грубая оценка средней доходности за календарный день, выведенная из CAGR
        бэктеста — не точная статистика (реальная доходность дня сильно шумит), а
        база для сравнения с фактическим результатом дня в ops/daily_report.py."""
        if math.isnan(self.cagr_pct) or self.cagr_pct <= -100:
            return 0.0
        return ((1 + self.cagr_pct / 100) ** (1 / 365) - 1) * 100


def write_baseline_metrics(path: Path, *, symbol: str, timeframe: str, metrics: Metrics) -> None:
    """Пишется в конце `tradingbot backtest run` (только для риск-managed прогона —
    именно так фактически торгует live/paper) — снимок метрик, с которым потом
    сравнивается ежедневный отчёт. Перезаписывается на каждый запуск backtest run:
    baseline всегда отражает ПОСЛЕДНИЙ прогнанный бэктест, не историю версий."""
    baseline = BaselineMetrics(
        symbol=symbol,
        timeframe=timeframe,
        generated_at=datetime.now(UTC).isoformat(),
        total_return_pct=metrics.total_return_pct,
        cagr_pct=metrics.cagr_pct,
        sharpe=metrics.sharpe,
        max_drawdown_pct=metrics.max_drawdown_pct,
        profit_factor=metrics.profit_factor,
        num_trades=metrics.num_trades,
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(asdict(baseline), ensure_ascii=False, indent=2), encoding="utf-8")


def load_baseline_metrics(path: Path) -> BaselineMetrics | None:
    if not path.exists():
        return None
    raw = json.loads(path.read_text(encoding="utf-8"))
    return BaselineMetrics(**raw)
