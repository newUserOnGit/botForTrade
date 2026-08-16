from __future__ import annotations

from pathlib import Path
from typing import Any

from tradingbot.data.storage import init_db
from tradingbot.execution.broker import BrokerPosition, OrderRequest, OrderResult, OrderStatus
from tradingbot.execution.broker_switch import BrokerSwitch


class FakeBroker:
    def __init__(self, *, position: BrokerPosition, equity: float) -> None:
        self._position = position
        self.equity = equity
        self.orders: list[OrderRequest] = []

    def get_position(self, symbol: str) -> BrokerPosition:
        return self._position

    def get_equity(self, *, reference_price: float | None = None) -> float:
        return self.equity

    def place_order(
        self, request: OrderRequest, *, reference_price: float | None = None
    ) -> OrderResult:
        self.orders.append(request)
        return OrderResult(
            client_order_id=request.client_order_id,
            exchange_order_id="x",
            status=OrderStatus.FILLED,
            filled_qty=request.qty,
            avg_fill_price=reference_price,
        )


def _flat(symbol: str = "BTCUSDT") -> BrokerPosition:
    return BrokerPosition(symbol=symbol, side="flat", qty=0.0, entry_price=None)


def _db(tmp_path: Path) -> Path:
    db_path = tmp_path / "test.sqlite3"
    init_db(db_path, schema_path=Path("db/schema.sql"))
    return db_path


def _switch(tmp_path: Path, *, live: Any | None) -> tuple[BrokerSwitch, FakeBroker]:
    paper = FakeBroker(position=_flat(), equity=10_000.0)
    switch = BrokerSwitch(paper=paper, live=live, symbol="BTCUSDT", db_path=_db(tmp_path))
    return switch, paper


def test_starts_in_paper_even_when_live_available(tmp_path: Path) -> None:
    live = FakeBroker(position=_flat(), equity=20_000.0)
    switch, paper = _switch(tmp_path, live=live)

    assert switch.active_mode() == "paper"
    assert switch.get_active() is paper


def test_can_go_live_false_without_live_broker(tmp_path: Path) -> None:
    switch, _ = _switch(tmp_path, live=None)

    assert switch.can_go_live() is False


def test_switch_to_live_succeeds_when_positions_match(tmp_path: Path) -> None:
    live = FakeBroker(position=_flat(), equity=20_000.0)
    switch, _ = _switch(tmp_path, live=live)

    result = switch.switch_to_live()

    assert result.matches is True
    assert switch.active_mode() == "live"
    assert switch.get_active() is live


def test_switch_to_live_blocked_when_exchange_position_mismatches_local(tmp_path: Path) -> None:
    live = FakeBroker(
        position=BrokerPosition(symbol="BTCUSDT", side="long", qty=1.0, entry_price=100.0),
        equity=20_000.0,
    )
    switch, _ = _switch(tmp_path, live=live)

    result = switch.switch_to_live()

    assert result.matches is False
    assert switch.active_mode() == "paper"


def test_switch_to_live_blocked_while_paper_position_open(tmp_path: Path) -> None:
    live = FakeBroker(position=_flat(), equity=20_000.0)
    paper = FakeBroker(
        position=BrokerPosition(symbol="BTCUSDT", side="long", qty=1.0, entry_price=100.0),
        equity=10_000.0,
    )
    switch = BrokerSwitch(paper=paper, live=live, symbol="BTCUSDT", db_path=_db(tmp_path))

    result = switch.switch_to_live()

    assert result.matches is False
    assert "demo" in (result.detail or "").lower()
    assert switch.active_mode() == "paper"


def test_switch_to_paper_reverts_active_broker(tmp_path: Path) -> None:
    live = FakeBroker(position=_flat(), equity=20_000.0)
    switch, paper = _switch(tmp_path, live=live)
    switch.switch_to_live()
    assert switch.active_mode() == "live"

    switch.switch_to_paper()

    assert switch.active_mode() == "paper"
    assert switch.get_active() is paper


def test_delegates_place_order_get_position_get_equity_to_active_broker(tmp_path: Path) -> None:
    live = FakeBroker(position=_flat(), equity=20_000.0)
    switch, paper = _switch(tmp_path, live=live)

    assert switch.get_equity() == 10_000.0
    assert switch.get_position("BTCUSDT").side == "flat"
    switch.place_order(OrderRequest(client_order_id="a", symbol="BTCUSDT", side="buy", qty=1.0))
    assert len(paper.orders) == 1
    assert len(live.orders) == 0

    switch.switch_to_live()
    assert switch.get_equity() == 20_000.0
    switch.place_order(OrderRequest(client_order_id="b", symbol="BTCUSDT", side="buy", qty=1.0))
    assert len(live.orders) == 1
