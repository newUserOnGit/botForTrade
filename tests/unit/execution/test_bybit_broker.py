from __future__ import annotations

import sqlite3
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
from pybit.exceptions import FailedRequestError, InvalidRequestError

from tradingbot.data.storage import init_db
from tradingbot.execution.broker import OrderRequest, OrderStatus
from tradingbot.execution.bybit_broker import BybitBroker
from tradingbot.execution.config import ExecutionConfig


def _execution_config(**overrides: Any) -> ExecutionConfig:
    base: dict[str, Any] = {
        "dry_run": False,
        "poll_interval_sec": 1.0,
        "order_max_retries": 3,
        "order_retry_initial_delay_sec": 1.0,
        "order_retry_max_delay_sec": 10.0,
        "ws_reconnect_initial_delay_sec": 0.01,
        "ws_reconnect_max_delay_sec": 0.1,
        "ws_heartbeat_timeout_sec": 5.0,
    }
    base.update(overrides)
    return ExecutionConfig(**base)


class FakeHttpClient:
    """Фейковый pybit HTTP-клиент. Никакой сети — поведение задаётся тестом заранее.

    Пока в place_order_responses остались запланированные ошибки, get_open_orders/
    get_order_history тоже "недоступны" (моделирует общий сетевой сбой, а не только
    у одного эндпоинта) — это даёт честно проверить именно ретраи, а не мгновенное
    восстановление через поиск статуса по orderLinkId.
    """

    def __init__(self) -> None:
        self.place_order_calls: list[dict[str, Any]] = []
        self.place_order_responses: list[Any] = []
        self.open_orders: dict[str, dict[str, Any]] = {}
        self.order_history: dict[str, dict[str, Any]] = {}
        self.positions: list[dict[str, Any]] = []
        self.wallet_total_equity = "10000"

    def place_order(self, **kwargs: Any) -> dict[str, Any]:
        self.place_order_calls.append(kwargs)
        if self.place_order_responses:
            response = self.place_order_responses.pop(0)
            if isinstance(response, Exception):
                raise response
            return response
        return {
            "retCode": 0,
            "retMsg": "OK",
            "result": {"orderId": "exch-1", "orderLinkId": kwargs["orderLinkId"]},
        }

    def _status_unavailable(self) -> bool:
        return bool(self.place_order_responses)

    def get_open_orders(self, **kwargs: Any) -> dict[str, Any]:
        if self._status_unavailable():
            raise FailedRequestError(
                request="x", message="network down", status_code=500, time="t", resp_headers=None
            )
        link_id = kwargs.get("orderLinkId")
        order = self.open_orders.get(link_id)
        return {"retCode": 0, "result": {"list": [order] if order else []}}

    def get_order_history(self, **kwargs: Any) -> dict[str, Any]:
        if self._status_unavailable():
            raise FailedRequestError(
                request="x", message="network down", status_code=500, time="t", resp_headers=None
            )
        link_id = kwargs.get("orderLinkId")
        order = self.order_history.get(link_id)
        return {"retCode": 0, "result": {"list": [order] if order else []}}

    def get_positions(self, **kwargs: Any) -> dict[str, Any]:
        return {"retCode": 0, "result": {"list": self.positions}}

    def get_wallet_balance(self, **kwargs: Any) -> dict[str, Any]:
        return {"retCode": 0, "result": {"list": [{"totalEquity": self.wallet_total_equity}]}}


def _broker(
    http: FakeHttpClient,
    *,
    sleep: Callable[[float], None] = lambda _: None,
    db_path: Path | None = None,
    **overrides: Any,
) -> BybitBroker:
    return BybitBroker(
        api_key="x",
        api_secret="y",
        testnet=True,
        category="linear",
        execution_config=_execution_config(**overrides),
        sleep=sleep,
        http_client=http,
        db_path=db_path,
    )


def test_demo_flag_selects_demo_trading_endpoint() -> None:
    """Без http_client BybitBroker сам строит pybit.HTTP — проверяем, что demo=True
    даёт домен api-demo (Bybit Demo Trading), а не api-testnet/api (обычный testnet/
    mainnet). Только построение URL — сети не бывает (pybit не стучится наружу в
    __init__)."""
    broker_demo = BybitBroker(
        api_key="x",
        api_secret="y",
        testnet=False,
        demo=True,
        category="linear",
        execution_config=_execution_config(),
    )
    broker_mainnet = BybitBroker(
        api_key="x", api_secret="y", testnet=False, category="linear",
        execution_config=_execution_config(),
    )

    assert "api-demo" in broker_demo._http.endpoint  # type: ignore[attr-defined]
    assert "api-demo" not in broker_mainnet._http.endpoint  # type: ignore[attr-defined]


def test_place_order_success_fetches_filled_status() -> None:
    http = FakeHttpClient()
    http.order_history["oid-1"] = {
        "orderId": "exch-1",
        "orderLinkId": "oid-1",
        "orderStatus": "Filled",
        "cumExecQty": "1.0",
        "avgPrice": "100.5",
    }
    broker = _broker(http)

    result = broker.place_order(
        OrderRequest(client_order_id="oid-1", symbol="BTCUSDT", side="buy", qty=1.0)
    )

    assert result.status == OrderStatus.FILLED
    assert result.filled_qty == pytest.approx(1.0)
    assert result.avg_fill_price == pytest.approx(100.5)
    assert len(http.place_order_calls) == 1
    assert http.place_order_calls[0]["orderLinkId"] == "oid-1"
    assert http.place_order_calls[0]["side"] == "Buy"


def test_place_order_business_rejection_returns_rejected_without_retry() -> None:
    http = FakeHttpClient()
    http.place_order_responses = [
        InvalidRequestError(
            request="x",
            message="insufficient balance",
            status_code=110007,
            time="t",
            resp_headers=None,
        )
    ]
    broker = _broker(http)

    result = broker.place_order(
        OrderRequest(client_order_id="oid-1", symbol="BTCUSDT", side="buy", qty=1.0)
    )

    assert result.status == OrderStatus.REJECTED
    assert result.reason == "insufficient balance"
    assert len(http.place_order_calls) == 1


def test_place_order_network_error_retries_with_exponential_backoff() -> None:
    http = FakeHttpClient()
    error = FailedRequestError(
        request="x", message="timeout", status_code=400, time="t", resp_headers=None
    )
    http.place_order_responses = [error, error]  # 2 неудачи, 3-я попытка — успех по умолчанию
    sleeps: list[float] = []
    broker = _broker(
        http,
        sleep=sleeps.append,
        order_max_retries=3,
        order_retry_initial_delay_sec=1.0,
        order_retry_max_delay_sec=10.0,
    )

    result = broker.place_order(
        OrderRequest(client_order_id="oid-1", symbol="BTCUSDT", side="buy", qty=1.0)
    )

    assert result.status == OrderStatus.NEW  # заглушка: статус не найден сразу после отправки
    assert len(http.place_order_calls) == 3
    assert sleeps == [1.0, 2.0]


def test_place_order_network_error_exhausts_retries_and_raises() -> None:
    http = FakeHttpClient()
    error = FailedRequestError(
        request="x", message="timeout", status_code=400, time="t", resp_headers=None
    )
    http.place_order_responses = [error, error, error]
    broker = _broker(
        http, order_max_retries=2, order_retry_initial_delay_sec=0.01, order_retry_max_delay_sec=0.1
    )

    with pytest.raises(FailedRequestError):
        broker.place_order(
            OrderRequest(client_order_id="oid-1", symbol="BTCUSDT", side="buy", qty=1.0)
        )

    assert len(http.place_order_calls) == 3  # 1 исходная попытка + 2 ретрая


def test_place_order_recovers_via_status_lookup_after_network_error() -> None:
    """Если сетевая ошибка произошла ПОСЛЕ того, как биржа реально приняла ордер (ответ
    не дошёл до клиента), запрос статуса по orderLinkId должен найти его без повторной
    отправки того же ордера."""
    http = FakeHttpClient()
    http.place_order_responses = [
        FailedRequestError(
            request="x", message="timeout", status_code=400, time="t", resp_headers=None
        )
    ]
    http.open_orders["oid-1"] = {
        "orderId": "exch-1",
        "orderLinkId": "oid-1",
        "orderStatus": "New",
        "cumExecQty": "0",
        "avgPrice": None,
    }
    broker = _broker(http)

    result = broker.place_order(
        OrderRequest(client_order_id="oid-1", symbol="BTCUSDT", side="buy", qty=1.0)
    )

    # place_order вызвался один раз (и упал) — единственная очередь ошибок уже
    # исчерпана к моменту recovery-проверки, поэтому статус находится и ордер не
    # отправляется повторно
    assert result.status == OrderStatus.NEW
    assert len(http.place_order_calls) == 1


def test_get_position_flat_when_no_positions() -> None:
    http = FakeHttpClient()
    broker = _broker(http)

    position = broker.get_position("BTCUSDT")

    assert position.side == "flat"
    assert position.qty == 0.0


def test_get_position_parses_long_position() -> None:
    http = FakeHttpClient()
    http.positions = [{"symbol": "BTCUSDT", "side": "Buy", "size": "0.5", "avgPrice": "100.0"}]
    broker = _broker(http)

    position = broker.get_position("BTCUSDT")

    assert position.side == "long"
    assert position.qty == pytest.approx(0.5)
    assert position.entry_price == pytest.approx(100.0)


def test_get_equity_reads_wallet_balance() -> None:
    http = FakeHttpClient()
    http.wallet_total_equity = "12345.67"
    broker = _broker(http)

    assert broker.get_equity() == pytest.approx(12345.67)


# --- best-effort лог в trades для экрана истории (Фаза 8) ---------------------------


def _db(tmp_path: Path) -> Path:
    db_path = tmp_path / "test.sqlite3"
    init_db(db_path, schema_path=Path("db/schema.sql"))
    return db_path


def _trades_rows(db_path: Path) -> list[sqlite3.Row]:
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    try:
        return conn.execute("SELECT * FROM trades WHERE mode = 'live'").fetchall()
    finally:
        conn.close()


def test_place_order_without_db_path_does_not_write_locally(tmp_path: Path) -> None:
    http = FakeHttpClient()
    http.order_history["oid-1"] = {
        "orderId": "exch-1",
        "orderLinkId": "oid-1",
        "orderStatus": "Filled",
        "cumExecQty": "1.0",
        "avgPrice": "100.5",
    }
    broker = _broker(http)  # db_path=None по умолчанию

    broker.place_order(OrderRequest(client_order_id="oid-1", symbol="BTCUSDT", side="buy", qty=1.0))

    db_path = _db(tmp_path)  # пустая БД — просто чтобы убедиться, что broker её не тронул
    assert _trades_rows(db_path) == []


def test_place_order_open_fill_writes_local_trade_row(tmp_path: Path) -> None:
    db_path = _db(tmp_path)
    http = FakeHttpClient()
    http.order_history["oid-1"] = {
        "orderId": "exch-1",
        "orderLinkId": "oid-1",
        "orderStatus": "Filled",
        "cumExecQty": "1.0",
        "avgPrice": "100.5",
    }
    broker = _broker(http, db_path=db_path)

    broker.place_order(OrderRequest(client_order_id="oid-1", symbol="BTCUSDT", side="buy", qty=1.0))

    rows = _trades_rows(db_path)
    assert len(rows) == 1
    assert rows[0]["status"] == "open"
    assert rows[0]["side"] == "buy"
    assert rows[0]["entry_price"] == pytest.approx(100.5)


def test_place_order_close_fill_updates_open_row_with_pnl(tmp_path: Path) -> None:
    db_path = _db(tmp_path)
    http = FakeHttpClient()
    http.order_history["oid-open"] = {
        "orderId": "exch-1",
        "orderLinkId": "oid-open",
        "orderStatus": "Filled",
        "cumExecQty": "1.0",
        "avgPrice": "100.0",
    }
    http.order_history["oid-close"] = {
        "orderId": "exch-2",
        "orderLinkId": "oid-close",
        "orderStatus": "Filled",
        "cumExecQty": "1.0",
        "avgPrice": "110.0",
    }
    broker = _broker(http, db_path=db_path)
    broker.place_order(
        OrderRequest(client_order_id="oid-open", symbol="BTCUSDT", side="buy", qty=1.0)
    )

    broker.place_order(
        OrderRequest(
            client_order_id="oid-close", symbol="BTCUSDT", side="sell", qty=1.0, reduce_only=True
        )
    )

    rows = _trades_rows(db_path)
    assert len(rows) == 1
    assert rows[0]["status"] == "closed"
    assert rows[0]["pnl"] == pytest.approx(10.0)


def test_place_order_close_fill_without_open_row_is_ignored(tmp_path: Path) -> None:
    db_path = _db(tmp_path)
    http = FakeHttpClient()
    http.order_history["oid-close"] = {
        "orderId": "exch-1",
        "orderLinkId": "oid-close",
        "orderStatus": "Filled",
        "cumExecQty": "1.0",
        "avgPrice": "110.0",
    }
    broker = _broker(http, db_path=db_path)

    broker.place_order(
        OrderRequest(
            client_order_id="oid-close", symbol="BTCUSDT", side="sell", qty=1.0, reduce_only=True
        )
    )

    assert _trades_rows(db_path) == []


def test_local_logging_failure_does_not_break_place_order(tmp_path: Path) -> None:
    """db_path указывает на несуществующую директорию — sqlite3.connect упадёт, но это
    не должно повлиять на результат уже состоявшегося реального ордера."""
    http = FakeHttpClient()
    http.order_history["oid-1"] = {
        "orderId": "exch-1",
        "orderLinkId": "oid-1",
        "orderStatus": "Filled",
        "cumExecQty": "1.0",
        "avgPrice": "100.5",
    }
    broken_db_path = tmp_path / "does-not-exist" / "test.sqlite3"
    broker = _broker(http, db_path=broken_db_path)

    result = broker.place_order(
        OrderRequest(client_order_id="oid-1", symbol="BTCUSDT", side="buy", qty=1.0)
    )

    assert result.status == OrderStatus.FILLED
