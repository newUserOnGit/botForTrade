from __future__ import annotations

from dataclasses import dataclass
from datetime import date

import pandas as pd

from tradingbot.backtest.engine import Signal
from tradingbot.risk.config import RiskConfig


@dataclass(frozen=True)
class PositionPlan:
    qty: float
    stop_loss_price: float


@dataclass(frozen=True)
class RiskDecision:
    allowed: bool
    reason: str | None = None


class RiskManager:
    """Считает размер позиции от риска и проверяет лимиты перед каждым ордером.

    Стратегия ничего не знает про размер позиции, стопы или лимиты — она только
    генерирует направление (long/short/flat). Всё остальное — здесь, отдельно от
    strategy/, как того требует архитектура проекта. Состояние риск-менеджера
    (дневной якорь эквити, пик эквити, статус kill-switch, число открытых позиций)
    живёт в этом объекте и должно создаваться заново на каждый прогон бэктеста —
    kill-switch, однажды сработав, не сбрасывается сам (нужен "ручной перезапуск",
    то есть новый RiskManager).
    """

    def __init__(self, config: RiskConfig, initial_capital: float) -> None:
        self.config = config
        self.peak_equity = initial_capital
        self.day_anchor_equity = initial_capital
        self.current_day: date | None = None
        self.kill_switch_triggered = False
        self.daily_halt_active = False
        self.open_positions = 0

    def on_bar_start(self, timestamp: pd.Timestamp, equity: float) -> None:
        """Обновляет дневной якорь эквити (при смене календарного дня, снимает дневной
        стоп) и пик эквити для kill-switch. Вызывается один раз в начале обработки бара,
        до любых решений об ордерах."""
        bar_day = timestamp.date()
        if self.current_day is None or bar_day != self.current_day:
            self.current_day = bar_day
            self.day_anchor_equity = equity
            self.daily_halt_active = False

        if equity > self.peak_equity:
            self.peak_equity = equity

    def check_kill_switch(self, equity: float) -> bool:
        """True, если kill-switch активен (уже был или срабатывает прямо сейчас).
        Необратимо в рамках одного прогона — сбрасывается только новым RiskManager."""
        if self.kill_switch_triggered:
            return True
        if self.peak_equity <= 0:
            return False
        drawdown = equity / self.peak_equity - 1
        if drawdown <= -self.config.max_drawdown_kill_switch_pct:
            self.kill_switch_triggered = True
        return self.kill_switch_triggered

    def check_daily_loss_limit(self, equity: float) -> bool:
        """True, если дневной лимит убытка исчерпан (уже был или срабатывает сейчас).
        Снимается автоматически на первом баре следующего календарного дня."""
        if self.daily_halt_active:
            return True
        if self.day_anchor_equity <= 0:
            return False
        loss = 1 - equity / self.day_anchor_equity
        if loss >= self.config.daily_loss_limit_pct:
            self.daily_halt_active = True
        return self.daily_halt_active

    def can_open_position(self, equity: float) -> RiskDecision:
        """Проверка перед КАЖДЫМ новым ордером на открытие позиции."""
        if self.kill_switch_triggered:
            return RiskDecision(False, "kill-switch активен: нужен ручной перезапуск")
        if self.daily_halt_active:
            return RiskDecision(False, "дневной лимит убытка исчерпан, торговля до следующего дня")
        if self.open_positions >= self.config.max_concurrent_positions:
            return RiskDecision(
                False,
                f"лимит одновременных позиций ({self.config.max_concurrent_positions}) достигнут",
            )
        if equity <= 0:
            return RiskDecision(False, "эквити <= 0, торговать нечем")
        return RiskDecision(True)

    def plan_position(
        self,
        *,
        equity: float,
        entry_price: float,
        side: Signal,
        stop_distance: float | None = None,
    ) -> PositionPlan:
        """qty от риска на сделку: срабатывание стопа стоит ровно risk_per_trade_pct
        от equity. Дополнительно капается лимитом экспозиции на инструмент (при
        default 100% это равносильно жёсткому 1x — плечо в проекте отключено).

        stop_distance (в ценовых единицах, не в процентах) — опциональная дистанция
        стопа от стратегии (например, ATR-based, см. Strategy.stop_distance). Если не
        задана или <= 0, используется фиксированный stop_loss_pct из config/risk.yaml
        — прежнее поведение, обратная совместимость для стратегий без своего стопа."""
        if entry_price <= 0 or equity <= 0:
            return PositionPlan(qty=0.0, stop_loss_price=entry_price)

        distance = (
            stop_distance
            if stop_distance is not None and stop_distance > 0
            else entry_price * self.config.stop_loss_pct
        )
        risk_amount = equity * self.config.risk_per_trade_pct
        qty_from_risk = risk_amount / distance if distance > 0 else 0.0

        max_notional = equity * self.config.max_exposure_per_symbol_pct
        qty = min(qty_from_risk, max_notional / entry_price, equity / entry_price)
        qty = max(qty, 0.0)

        stop_loss_price = entry_price - distance if side == "long" else entry_price + distance

        return PositionPlan(qty=qty, stop_loss_price=stop_loss_price)

    def on_position_opened(self) -> None:
        self.open_positions += 1

    def on_position_closed(self) -> None:
        self.open_positions = max(0, self.open_positions - 1)
