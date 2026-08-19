from __future__ import annotations

import contextlib
import sqlite3
import time
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Protocol

from pybit.exceptions import FailedRequestError, InvalidRequestError
from pybit.unified_trading import HTTP

from tradingbot.execution.broker import (
    BrokerPosition,
    OrderRequest,
    OrderResult,
    OrderStatus,
    PositionSide,
)
from tradingbot.execution.config import ExecutionConfig


class BybitHttpClient(Protocol):
    """Подмножество pybit.unified_trading.HTTP, которое использует BybitBroker —
    достаточно, чтобы подменять реальный клиент фейком в тестах (никакой сети)."""

    def place_order(self, **kwargs: Any) -> dict[str, Any]: ...
    def get_open_orders(self, **kwargs: Any) -> dict[str, Any]: ...
    def get_order_history(self, **kwargs: Any) -> dict[str, Any]: ...
    def get_positions(self, **kwargs: Any) -> dict[str, Any]: ...
    def get_wallet_balance(self, **kwargs: Any) -> dict[str, Any]: ...


_STATUS_MAP: dict[str, OrderStatus] = {
    "New": OrderStatus.NEW,
    "PartiallyFilled": OrderStatus.PARTIALLY_FILLED,
    "Filled": OrderStatus.FILLED,
    "Rejected": OrderStatus.REJECTED,
    "Cancelled": OrderStatus.CANCELLED,
    "Deactivated": OrderStatus.CANCELLED,
}


def _parse_order_status(client_order_id: str, order: dict[str, Any]) -> OrderResult:
    exchange_status = order.get("orderStatus", "New")
    status = _STATUS_MAP.get(exchange_status, OrderStatus.NEW)
    avg_price_raw = order.get("avgPrice")
    return OrderResult(
        client_order_id=client_order_id,
        exchange_order_id=order.get("orderId"),
        status=status,
        filled_qty=float(order.get("cumExecQty", 0) or 0),
        avg_fill_price=float(avg_price_raw) if avg_price_raw else None,
        reason=order.get("rejectReason") if status == OrderStatus.REJECTED else None,
    )


class BybitBroker:
    """Реальный брокер поверх pybit (Bybit v5 unified trading).

    ВАЖНО: логика построена на реальном исходном коде установленного pybit (проверено
    инспекцией `pybit._http_manager`/`pybit.exceptions` — не догадки), но ни разу не
    прогонялась против настоящего Bybit (testnet/mainnet) — на момент реализации у
    проекта нет API-ключей. Перед первым реальным использованием обязательно прогнать
    smoke-тест на testnet и свериться с фактическими ответами (см. TODO.md, Фаза 6).

    pybit сам ретраит сетевые ошибки и часть кодов биржи (10002, 10006, rate-limit и
    т.п.) фиксированной паузой (по умолчанию 3 раза по 3с) — это его внутренний
    механизм устойчивости, не наш. Поверх него мы добавляем СВОЙ ретрай с
    экспоненциальным backoff (order_max_retries/order_retry_*_delay_sec из
    config/execution.yaml) — это то, что явно требуют жёсткие правила проекта, и это
    даёт нам контроль над политикой ретраев независимо от настроек pybit.

    Идемпотентность: orderLinkId = client_order_id. При ЛЮБОЙ ошибке размещения ордера
    (business-отказ InvalidRequestError или исчерпанные сетевые ретраи FailedRequestError)
    прежде чем сдаться, запрашиваем реальный статус ордера по orderLinkId — так безопаснее,
    чем гадать по тексту ошибки, был ли ордер на самом деле принят биржей.
    """

    def __init__(
        self,
        *,
        api_key: str,
        api_secret: str,
        testnet: bool,
        category: str,
        execution_config: ExecutionConfig,
        sleep: Callable[[float], None] = time.sleep,
        http_client: BybitHttpClient | None = None,
        db_path: Path | None = None,
        demo: bool = False,
    ) -> None:
        self._http: BybitHttpClient = http_client or HTTP(
            api_key=api_key, api_secret=api_secret, testnet=testnet, demo=demo
        )
        self._category = category
        self._config = execution_config
        self._sleep = sleep
        # db_path (Фаза 8) — только для best-effort лога в trades ради экрана истории
        # сделок в Telegram (ops/trade_history.py). Источник истины для equity/позиции
        # остаётся биржа (get_wallet_balance/get_positions), см. _record_local_trade.
        self._db_path = db_path

    def place_order(
        self, request: OrderRequest, *, reference_price: float | None = None
    ) -> OrderResult:
        delay = self._config.order_retry_initial_delay_sec

        for attempt in range(self._config.order_max_retries + 1):
            try:
                response = self._http.place_order(
                    category=self._category,
                    symbol=request.symbol,
                    side="Buy" if request.side == "buy" else "Sell",
                    orderType="Market",
                    qty=str(request.qty),
                    orderLinkId=request.client_order_id,
                    reduceOnly=request.reduce_only,
                )
                order_id = response.get("result", {}).get("orderId")
                result = self._fetch_order_status(request.client_order_id, order_id)
                self._record_local_trade(request, result)
                return result

            except InvalidRequestError as exc:
                existing = self._try_fetch_order_status(request.client_order_id)
                if existing is not None:
                    self._record_local_trade(request, existing)
                    return existing
                return OrderResult(
                    client_order_id=request.client_order_id,
                    exchange_order_id=None,
                    status=OrderStatus.REJECTED,
                    filled_qty=0.0,
                    avg_fill_price=None,
                    reason=exc.message,
                )

            except FailedRequestError:
                existing = self._try_fetch_order_status(request.client_order_id)
                if existing is not None:
                    self._record_local_trade(request, existing)
                    return existing
                if attempt >= self._config.order_max_retries:
                    raise
                self._sleep(delay)
                delay = min(delay * 2, self._config.order_retry_max_delay_sec)

        raise RuntimeError("place_order: исчерпаны попытки без результата — не должно происходить")

    def _try_fetch_order_status(self, client_order_id: str) -> OrderResult | None:
        """Как _fetch_order_status, но None вместо исключения/заглушки, если ордер
        нигде не нашёлся — используется, чтобы понять, был ли ордер реально принят
        биржей после ошибки на нашей стороне."""
        try:
            orders = self._query_orders(client_order_id)
        except (InvalidRequestError, FailedRequestError):
            return None
        if not orders:
            return None
        return _parse_order_status(client_order_id, orders[0])

    def _fetch_order_status(
        self, client_order_id: str, exchange_order_id: str | None
    ) -> OrderResult:
        orders = self._query_orders(client_order_id)
        if not orders:
            return OrderResult(
                client_order_id=client_order_id,
                exchange_order_id=exchange_order_id,
                status=OrderStatus.NEW,
                filled_qty=0.0,
                avg_fill_price=None,
                reason="статус ордера не найден на бирже сразу после отправки",
            )
        return _parse_order_status(client_order_id, orders[0])

    def _query_orders(self, client_order_id: str) -> list[dict[str, Any]]:
        response = self._http.get_open_orders(category=self._category, orderLinkId=client_order_id)
        orders: list[dict[str, Any]] = response.get("result", {}).get("list", [])
        if not orders:
            response = self._http.get_order_history(
                category=self._category, orderLinkId=client_order_id
            )
            orders = response.get("result", {}).get("list", [])
        return orders

    def get_position(self, symbol: str) -> BrokerPosition:
        response = self._http.get_positions(category=self._category, symbol=symbol)
        positions = response.get("result", {}).get("list", [])
        if not positions or float(positions[0].get("size", 0) or 0) == 0:
            return BrokerPosition(symbol=symbol, side="flat", qty=0.0, entry_price=None)

        pos = positions[0]
        side: PositionSide = "long" if pos.get("side") == "Buy" else "short"
        avg_price = pos.get("avgPrice")
        return BrokerPosition(
            symbol=symbol,
            side=side,
            qty=float(pos["size"]),
            entry_price=float(avg_price) if avg_price else None,
        )

    def get_equity(self, *, reference_price: float | None = None) -> float:
        response = self._http.get_wallet_balance(accountType="UNIFIED")
        result_list = response.get("result", {}).get("list", [])
        if not result_list:
            raise RuntimeError("не удалось получить баланс кошелька с биржи")
        return float(result_list[0]["totalEquity"])

    def _record_local_trade(self, request: OrderRequest, result: OrderResult) -> None:
        """Best-effort лог в trades ТОЛЬКО для экрана истории сделок в Telegram (Фаза 8,
        ops/trade_history.py) — не источник истины для equity/позиции (та остаётся
        get_wallet_balance/get_positions, см. выше). Любая ошибка здесь молча
        проглатывается: локальный лог не должен ронять и не должен ретраить реальную
        торговлю, которая уже состоялась на бирже."""
        if self._db_path is None or result.filled_qty <= 0:
            return
        with contextlib.suppress(Exception):
            self._write_local_trade(request, result)

    def _write_local_trade(self, request: OrderRequest, result: OrderResult) -> None:
        assert self._db_path is not None
        conn = sqlite3.connect(self._db_path)
        conn.row_factory = sqlite3.Row
        try:
            now = datetime.now(UTC).isoformat()
            fill_price = result.avg_fill_price or 0.0

            if request.reduce_only:
                open_trade = conn.execute(
                    """SELECT * FROM trades WHERE symbol = ? AND mode = 'live' AND status = 'open'
                       ORDER BY opened_at DESC LIMIT 1""",
                    (request.symbol,),
                ).fetchone()
                if open_trade is None:
                    return
                entry_price = open_trade["entry_price"]
                if open_trade["side"] == "buy":
                    pnl = result.filled_qty * (fill_price - entry_price)
                else:
                    pnl = result.filled_qty * (entry_price - fill_price)
                conn.execute(
                    """UPDATE trades SET exit_price = ?, closed_at = ?, pnl = ?, status = 'closed'
                       WHERE client_order_id = ?""",
                    (fill_price, now, pnl, open_trade["client_order_id"]),
                )
            else:
                conn.execute(
                    """INSERT OR IGNORE INTO trades
                       (client_order_id, symbol, side, qty, entry_price, opened_at, fee, status,
                        strategy, mode)
                       VALUES (?, ?, ?, ?, ?, ?, 0, 'open', 'bybit-live', 'live')""",
                    (
                        request.client_order_id,
                        request.symbol,
                        request.side,
                        result.filled_qty,
                        fill_price,
                        now,
                    ),
                )
            conn.commit()
        finally:
            conn.close()
