from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from tradingbot.data.storage import init_db
from tradingbot.execution.broker import OrderRequest, OrderStatus
from tradingbot.execution.paper_broker import PaperBroker


def _make_broker(tmp_path: Path, **overrides: Any) -> PaperBroker:
    db_path = tmp_path / "test.sqlite3"
    init_db(db_path, schema_path=Path("db/schema.sql"))
    defaults: dict[str, Any] = {
        "db_path": db_path,
        "symbol": "BTCUSDT",
        "strategy_name": "test",
        "initial_capital": 10_000.0,
        "taker_fee": 0.0,
        "slippage_pct": 0.0,
    }
    defaults.update(overrides)
    return PaperBroker(**defaults)


def test_initial_position_is_flat(tmp_path: Path) -> None:
    broker = _make_broker(tmp_path)

    position = broker.get_position("BTCUSDT")

    assert position.side == "flat"
    assert position.qty == 0.0


def test_initial_equity_equals_initial_capital(tmp_path: Path) -> None:
    broker = _make_broker(tmp_path)

    assert broker.get_equity() == 10_000.0


def test_place_open_order_updates_position(tmp_path: Path) -> None:
    broker = _make_broker(tmp_path)

    result = broker.place_order(
        OrderRequest(client_order_id="open-1", symbol="BTCUSDT", side="buy", qty=1.0),
        reference_price=100.0,
    )

    assert result.status == OrderStatus.FILLED
    assert result.avg_fill_price == pytest.approx(100.0)

    position = broker.get_position("BTCUSDT")
    assert position.side == "long"
    assert position.qty == pytest.approx(1.0)
    assert position.entry_price == pytest.approx(100.0)


def test_slippage_applied_to_fill_price(tmp_path: Path) -> None:
    broker = _make_broker(tmp_path, slippage_pct=0.01)

    result = broker.place_order(
        OrderRequest(client_order_id="open-1", symbol="BTCUSDT", side="buy", qty=1.0),
        reference_price=100.0,
    )

    assert result.avg_fill_price == pytest.approx(101.0)


def test_duplicate_client_order_id_is_idempotent(tmp_path: Path) -> None:
    broker = _make_broker(tmp_path)
    request = OrderRequest(client_order_id="open-1", symbol="BTCUSDT", side="buy", qty=1.0)

    first = broker.place_order(request, reference_price=100.0)
    second = broker.place_order(request, reference_price=999.0)  # другая цена — не учитывается

    assert first == second
    position = broker.get_position("BTCUSDT")
    assert position.qty == pytest.approx(1.0)


def test_open_then_close_computes_pnl_and_flattens(tmp_path: Path) -> None:
    broker = _make_broker(tmp_path)
    broker.place_order(
        OrderRequest(client_order_id="open-1", symbol="BTCUSDT", side="buy", qty=1.0),
        reference_price=100.0,
    )

    close_result = broker.place_order(
        OrderRequest(
            client_order_id="close-1", symbol="BTCUSDT", side="sell", qty=1.0, reduce_only=True
        ),
        reference_price=110.0,
    )

    assert close_result.status == OrderStatus.FILLED
    position = broker.get_position("BTCUSDT")
    assert position.side == "flat"
    assert broker.get_equity() == pytest.approx(10_010.0)


def test_fees_reduce_equity(tmp_path: Path) -> None:
    broker = _make_broker(tmp_path, taker_fee=0.001)
    broker.place_order(
        OrderRequest(client_order_id="open-1", symbol="BTCUSDT", side="buy", qty=1.0),
        reference_price=100.0,
    )
    broker.place_order(
        OrderRequest(
            client_order_id="close-1", symbol="BTCUSDT", side="sell", qty=1.0, reduce_only=True
        ),
        reference_price=100.0,
    )

    # цена не изменилась — весь минус от комиссий: open fee=0.1, close fee=0.1
    assert broker.get_equity() == pytest.approx(10_000.0 - 0.2)


def test_close_without_open_raises(tmp_path: Path) -> None:
    broker = _make_broker(tmp_path)

    with pytest.raises(ValueError, match="нет открытой сделки"):
        broker.place_order(
            OrderRequest(
                client_order_id="close-1", symbol="BTCUSDT", side="sell", qty=1.0, reduce_only=True
            ),
            reference_price=100.0,
        )


def test_place_order_without_reference_price_raises(tmp_path: Path) -> None:
    broker = _make_broker(tmp_path)

    with pytest.raises(ValueError, match="reference_price"):
        broker.place_order(OrderRequest(client_order_id="x", symbol="BTCUSDT", side="buy", qty=1.0))


def test_unrealized_pnl_included_only_when_reference_price_given(tmp_path: Path) -> None:
    broker = _make_broker(tmp_path)
    broker.place_order(
        OrderRequest(client_order_id="open-1", symbol="BTCUSDT", side="buy", qty=2.0),
        reference_price=100.0,
    )

    assert broker.get_equity() == pytest.approx(10_000.0)
    assert broker.get_equity(reference_price=110.0) == pytest.approx(10_020.0)


def test_state_survives_new_broker_instance_same_db(tmp_path: Path) -> None:
    db_path = tmp_path / "test.sqlite3"
    init_db(db_path, schema_path=Path("db/schema.sql"))
    kwargs: dict[str, Any] = {
        "db_path": db_path,
        "symbol": "BTCUSDT",
        "strategy_name": "t",
        "initial_capital": 10_000.0,
        "taker_fee": 0.0,
        "slippage_pct": 0.0,
    }
    broker1 = PaperBroker(**kwargs)
    broker1.place_order(
        OrderRequest(client_order_id="open-1", symbol="BTCUSDT", side="buy", qty=1.0),
        reference_price=100.0,
    )

    broker2 = PaperBroker(**kwargs)
    position = broker2.get_position("BTCUSDT")

    assert position.side == "long"
    assert position.qty == pytest.approx(1.0)


def test_zero_initial_capital_does_not_crash(tmp_path: Path) -> None:
    broker = _make_broker(tmp_path, initial_capital=0.0)

    assert broker.get_equity() == 0.0

    result = broker.place_order(
        OrderRequest(client_order_id="open-1", symbol="BTCUSDT", side="buy", qty=0.0),
        reference_price=100.0,
    )
    assert result.status == OrderStatus.FILLED
