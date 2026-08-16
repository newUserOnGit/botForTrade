from __future__ import annotations

from pathlib import Path
from typing import Literal

from tradingbot.execution.broker import Broker, BrokerPosition, OrderRequest, OrderResult
from tradingbot.execution.reconciliation import ReconciliationResult, reconcile_positions

BrokerMode = Literal["paper", "live"]


class BrokerSwitch:
    """Переключение paper/live в рантайме по кнопке из Telegram (Фаза 8), вместо выбора
    брокера один раз при старте процесса.

    Всегда стартует в paper, независимо от того, сконструирован ли реальный брокер —
    реальный счёт нужно включить явным действием на каждый запуск, а не унаследовать
    от прошлого состояния. `live` может быть None (нет `--live`/dry_run:false/ключей в
    .env — те же два статических предохранителя, что и раньше, см. cli.py::live_run) —
    тогда switch_to_live() недоступен вообще, до рестарта процесса с нужными флагами.

    positions (db/schema.sql) — общая на symbol таблица, её пишет только PaperBroker;
    BybitBroker её не трогает и не читает. Поэтому reconcile_positions против реального
    брокера имеет смысл, только когда там сейчас лежит актуальное "плоско" значение —
    отсюда проверка paper.get_position().side == "flat" перед сверкой: если в paper
    открыта позиция, локальная таблица её отражает, и сверка с реальной биржей будет
    сравнивать не то, что нужно (и наоборот, реальная позиция, открытая мимо бота,
    осталась бы незамеченной).
    """

    def __init__(self, *, paper: Broker, live: Broker | None, symbol: str, db_path: Path) -> None:
        self._paper = paper
        self._live = live
        self._symbol = symbol
        self._db_path = db_path
        self._active: BrokerMode = "paper"

    # Делегирующие методы делают BrokerSwitch взаимозаменяемым с Broker (структурная
    # совместимость с execution/broker.py::Broker) — его можно передать напрямую всюду,
    # где ожидается брокер (TradingState, run_decision_cycle/run_live_loop), и переключение
    # на реальный счёт подхватится на следующем же вызове без отдельного "get_broker".
    def place_order(
        self, request: OrderRequest, *, reference_price: float | None = None
    ) -> OrderResult:
        return self.get_active().place_order(request, reference_price=reference_price)

    def get_position(self, symbol: str) -> BrokerPosition:
        return self.get_active().get_position(symbol)

    def get_equity(self, *, reference_price: float | None = None) -> float:
        return self.get_active().get_equity(reference_price=reference_price)

    def get_active(self) -> Broker:
        if self._active == "live" and self._live is not None:
            return self._live
        return self._paper

    def active_mode(self) -> BrokerMode:
        return self._active

    def can_go_live(self) -> bool:
        return self._live is not None

    def switch_to_live(self) -> ReconciliationResult:
        """Сверяет реальную позицию с локальной БД и переключает активный брокер только
        при совпадении — та же защита, что раньше была при старте процесса с --live."""
        if self._live is None:
            raise RuntimeError(
                "реальный брокер недоступен для этого запуска "
                "(нужны --live, dry_run: false и ключи в .env)"
            )

        paper_position = self._paper.get_position(self._symbol)
        if paper_position.side != "flat":
            live_position = self._live.get_position(self._symbol)
            return ReconciliationResult(
                matches=False,
                exchange_position=live_position,
                local_position=paper_position,
                detail=(
                    "в demo-режиме сейчас открыта позиция — дождитесь её закрытия или "
                    "остановите агента перед переключением на реальный счёт"
                ),
            )

        result = reconcile_positions(self._live, self._symbol, self._db_path)
        if result.matches:
            self._active = "live"
        return result

    def switch_to_paper(self) -> None:
        self._active = "paper"
