from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum
from typing import Literal, Protocol

OrderSide = Literal["buy", "sell"]
PositionSide = Literal["long", "short", "flat"]


class OrderStatus(StrEnum):
    NEW = "new"
    FILLED = "filled"
    PARTIALLY_FILLED = "partially_filled"
    REJECTED = "rejected"
    CANCELLED = "cancelled"


@dataclass(frozen=True)
class OrderRequest:
    client_order_id: str
    symbol: str
    side: OrderSide
    qty: float
    reduce_only: bool = False


@dataclass(frozen=True)
class OrderResult:
    client_order_id: str
    exchange_order_id: str | None
    status: OrderStatus
    filled_qty: float
    avg_fill_price: float | None
    reason: str | None = None


@dataclass(frozen=True)
class BrokerPosition:
    symbol: str
    side: PositionSide
    qty: float
    entry_price: float | None


class Broker(Protocol):
    """Единый интерфейс брокера: paper (execution/paper_broker.py, безопасен без
    ключей) и real (execution/bybit_broker.py, реальные ордера на Bybit).

    reference_price в place_order/get_equity нужен только PaperBroker (у него нет
    собственного источника цены — он не подключён к бирже) — реальный брокер сам
    знает текущую рыночную цену и параметр игнорирует. Единый интерфейс проще, чем
    отдельная абстракция "поставщик цены" ради одного метода.
    """

    def place_order(
        self, request: OrderRequest, *, reference_price: float | None = None
    ) -> OrderResult: ...

    def get_position(self, symbol: str) -> BrokerPosition: ...

    def get_equity(self, *, reference_price: float | None = None) -> float: ...
