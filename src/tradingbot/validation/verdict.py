from __future__ import annotations

from dataclasses import dataclass, field

from tradingbot.backtest.metrics import Metrics


@dataclass(frozen=True)
class ValidationThresholds:
    min_trades: int = 300
    min_sharpe: float = 1.0
    max_drawdown_pct: float = 20.0
    min_profit_factor: float = 1.3


@dataclass(frozen=True)
class ValidationVerdict:
    passed: bool
    reasons: list[str] = field(default_factory=list)


def evaluate_thresholds(
    metrics: Metrics, thresholds: ValidationThresholds | None = None
) -> ValidationVerdict:
    """PASS/FAIL по порогам проекта. Применяется к сшитому out-of-sample результату
    walk-forward, а не к бэктесту на всей истории — иначе вердикт был бы оптимистичным
    (in-sample результат почти всегда лучше настоящего)."""
    thresholds = thresholds or ValidationThresholds()
    reasons: list[str] = []
    if metrics.num_trades < thresholds.min_trades:
        reasons.append(f"сделок {metrics.num_trades} < {thresholds.min_trades}")
    if metrics.sharpe <= thresholds.min_sharpe:
        reasons.append(f"Sharpe {metrics.sharpe:.2f} <= {thresholds.min_sharpe}")
    if abs(metrics.max_drawdown_pct) >= thresholds.max_drawdown_pct:
        reasons.append(
            f"max drawdown {abs(metrics.max_drawdown_pct):.2f}% >= {thresholds.max_drawdown_pct}%"
        )
    if metrics.profit_factor <= thresholds.min_profit_factor:
        reasons.append(
            f"profit factor {metrics.profit_factor:.2f} <= {thresholds.min_profit_factor}"
        )

    return ValidationVerdict(passed=not reasons, reasons=reasons)
